"""Abliteration for Qwen4-35B-A3B on SGLang (GB10_ABLATE): a published edit
basis applied to the checkpoint's tensors as SGLang loads them; the files on
disk stay as they are.

GB10_ABLATE=<edit_basis.safetensors>   the format of yanauto/Qwen4-35B-A3B-Heretic
    (Apache-2.0; its apply_edit_basis.py rebuilds the published BF16 weights
    from the stock model bit for bit). Per edited layer L a rank-k orthonormal
    basis B_L [hidden, k] ("layer_L.basis") and the routed experts' strengths
    a_L [num_experts] ("layer_L.routed_alpha"); in the metadata (params_json)
    start_layer / end_layer, alpha_attn, alpha_shared, layer_taper, norm_mode.
    Each writer into the residual stream gets
        W' = W - a B (B^T W)
    and, with norm_mode "col", every input column rescaled to its old norm:
        W'[:, j] *= ||W[:, j]|| / ||W'[:, j]||
    Writers: the attention block's output (GDN linear_attn.out_proj, QSA
    self_attn.o_proj) with a = alpha_attn x taper(L); the shared expert's
    down_proj with alpha_shared x taper(L) (0 in Heretic's release: untouched);
    each routed expert's down_proj with its own a_L[e].

    The column rescaling is not a projection of the writer's output (each input
    channel gets its own factor), so this edits the weights rather than
    hooking the outputs as the GigaChat 4 lane does. In the FP8 checkpoint
    the attention writers and the shared expert are BF16: edited exactly as
    the published script does. The routed experts are FP8 with 128 x 128
    block scales: dequantized, edited in float32 and quantized again with new
    block scales (one more FP8 rounding of the edited weight, the same size as
    the checkpoint's own). A BF16 checkpoint's fused experts.down_proj
    [E, hidden, inter] is edited as it is.

GB10_ABLATE_ALPHA (default 1) multiplies every strength.

Only Qwen4ExpForConditionalGeneration's own layers are edited (not mtp.*, not
the vision tower); the MTP / DFlash2 draft is not, so its acceptance may drop.
Written against the SGLang of lmsysorg/sglang:qwen4 (b69214f, qwen4_exp.py).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re

import torch

logger = logging.getLogger("sglang.gb10_qwen4_ablate")

FP8_MAX = 448.0
# checkpoint names: model.language_model.layers.L.<...>; mtp.* and the vision tower are not ours
ATTN = re.compile(r"(?:^|\.)layers\.(\d+)\.(?:linear_attn\.out_proj|self_attn\.o_proj)\.weight$")
SHARED = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.shared_expert\.down_proj\.weight$")
EXPERT = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.weight$")
FUSED = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.down_proj$")


def layer_taper(li, start, end, taper):
    """The published taper: 1 - t at the ends of the edited range, 1 in its middle."""
    if taper <= 1e-6 or end - start <= 2:
        return 1.0
    pos = (li - start) / max(end - start - 1, 1)
    return (1.0 - taper) + taper * math.sin(math.pi * pos)


def project(w, B, a, norm_mode="col"):
    """W - a B (B^T W), columns back to their norms with norm_mode col; float32 in,
    float32 out. w: [hidden, in] or [E, hidden, in]; a: a number, or one per expert."""
    if w.ndim == 2:
        new = w - a * (B @ (B.T @ w))
        dim = 0
    elif w.ndim == 3:
        a = a.view(-1, 1, 1) if isinstance(a, torch.Tensor) else a
        new = w - a * torch.einsum("hk,eki->ehi", B, torch.einsum("hk,ehi->eki", B, w))
        dim = 1
    else:
        raise ValueError(f"a writer of {w.ndim} dimensions")
    if norm_mode == "col":
        new = new * (torch.linalg.vector_norm(w, dim=dim, keepdim=True).clamp_min(1e-8)
                     / torch.linalg.vector_norm(new, dim=dim, keepdim=True).clamp_min(1e-8))
    elif norm_mode == "row":
        d = dim + 1
        new = new * (torch.linalg.vector_norm(w, dim=d, keepdim=True).clamp_min(1e-8)
                     / torch.linalg.vector_norm(new, dim=d, keepdim=True).clamp_min(1e-8))
    elif norm_mode not in ("none", "", None):
        raise ValueError(f"norm_mode {norm_mode!r}")
    return new


def _block(shape, scale_shape):
    return tuple(math.ceil(n / s) for n, s in zip(shape, scale_shape))


def fp8_dequant(q, scale_inv):
    """A block-FP8 weight [rows, cols] with scale_inv [ceil(rows/br), ceil(cols/bc)] -> float32."""
    br, bc = _block(q.shape, scale_inv.shape)
    s = scale_inv.float().repeat_interleave(br, 0)[: q.shape[0]].repeat_interleave(bc, 1)[:, : q.shape[1]]
    return q.float() * s


def fp8_quant(w, scale_shape, dtype, scale_dtype):
    """float32 [rows, cols] -> (FP8 weight, scale_inv) with blocks of the checkpoint's size."""
    rows, cols = w.shape
    br, bc = _block(w.shape, scale_shape)
    pr, pc = scale_shape[0] * br - rows, scale_shape[1] * bc - cols
    wp = torch.nn.functional.pad(w, (0, pc, 0, pr)) if pr or pc else w
    blocks = wp.view(scale_shape[0], br, scale_shape[1], bc)
    scale = (blocks.abs().amax(dim=(1, 3)) / FP8_MAX).clamp_min(1e-12)
    q = (blocks / scale[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).to(dtype)
    return q.view(wp.shape)[:rows, :cols].contiguous(), scale.to(scale_dtype)


class Edit:
    """An edit basis: per layer B, the attention / shared strengths and the routed ones."""

    def __init__(self, path, alpha=1.0):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "params_json" not in meta:
                raise ValueError(f"{path}: no params_json metadata: not an edit basis of this format")
            self.params = json.loads(meta["params_json"])
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        p = self.params
        self.start, self.end = int(p["start_layer"]), int(p["end_layer"])
        self.norm_mode = str(p.get("norm_mode", "col"))
        self.alpha = float(alpha)
        self.basis, self.attn, self.shared, self.routed = {}, {}, {}, {}
        for li in range(self.start, self.end):
            if f"layer_{li}.basis" not in tensors:
                raise ValueError(f"{path}: no layer_{li}.basis though the edit covers {self.start}..{self.end - 1}")
            B = tensors[f"layer_{li}.basis"].float()
            if B.ndim == 1:
                B = B[:, None]
            gram = B.T @ B
            if not torch.allclose(gram, torch.eye(gram.shape[0]), atol=1e-3):
                raise ValueError(f"{path}: layer_{li}.basis is not orthonormal")
            self.basis[li] = B
            t = layer_taper(li, self.start, self.end, float(p.get("layer_taper", 0.0)))
            self.attn[li] = float(p.get("alpha_attn", 0.0)) * t * self.alpha
            self.shared[li] = float(p.get("alpha_shared", 0.0)) * t * self.alpha
            if f"layer_{li}.routed_alpha" in tensors:
                self.routed[li] = tensors[f"layer_{li}.routed_alpha"].float() * self.alpha
        with open(path, "rb") as fh:
            self.fingerprint = hashlib.sha256(fh.read()).hexdigest()[:16]
        self.rank = next(iter(self.basis.values())).shape[1] if self.basis else 0

    def summary(self):
        r = torch.cat(list(self.routed.values())) if self.routed else torch.zeros(1)
        return (f"layers {self.start}..{self.end - 1}, rank {self.rank}, norm {self.norm_mode}, "
                f"attention {min(self.attn.values()):.2f}-{max(self.attn.values()):.2f}, "
                f"shared {max(self.shared.values()):.2f}, routed {r.min():.2f}-{r.max():.2f} (mean {r.mean():.2f}), "
                f"alpha x{self.alpha:g}, fingerprint {self.fingerprint}")


def _device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _edit_dense(t, B, a, norm_mode, dev):
    if abs(float(a)) <= 1e-9:
        return t
    out = project(t.to(dev, torch.float32), B.to(dev), a, norm_mode)
    return out.to(t.dtype).to(t.device)


def edit_weights(weights, edit, counts=None, device=None):
    """The checkpoint's (name, tensor) stream with the writers edited; FP8 experts are
    held until their weight_scale_inv arrives (either order), then both are yielded."""
    dev = device or _device()
    counts = counts if counts is not None else {}
    for k in ("attn", "shared", "experts", "fused"):
        counts.setdefault(k, 0)
    pending = {}  # weight name -> {"w": (name, t), "s": (name, t)}

    def fp8_pair(entry):
        (wn, w), (sn, s) = entry["w"], entry["s"]
        m = EXPERT.search(wn)
        li, e = int(m.group(1)), int(m.group(2))
        a = edit.routed[li][e]
        deq = fp8_dequant(w.to(dev), s.to(dev))
        new = project(deq, edit.basis[li].to(dev), float(a), edit.norm_mode)
        q, sc = fp8_quant(new, tuple(s.shape), w.dtype, s.dtype)
        counts["experts"] += 1
        return [(wn, q.to(w.device)), (sn, sc.to(s.device))]

    for name, t in weights:
        if name.startswith(("mtp.", "model.visual.", "visual.")):
            yield name, t
            continue
        m = ATTN.search(name)
        if m and int(m.group(1)) in edit.basis:
            li = int(m.group(1))
            if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                raise ValueError(f"{name}: an FP8 attention writer; this edit expects BF16 there")
            counts["attn"] += 1
            yield name, _edit_dense(t, edit.basis[li], edit.attn[li], edit.norm_mode, dev)
            continue
        m = SHARED.search(name)
        if m and int(m.group(1)) in edit.basis:
            li = int(m.group(1))
            if abs(edit.shared[li]) > 1e-9:
                counts["shared"] += 1
                yield name, _edit_dense(t, edit.basis[li], edit.shared[li], edit.norm_mode, dev)
            else:
                yield name, t
            continue
        m = FUSED.search(name)
        if m and int(m.group(1)) in edit.routed:
            li = int(m.group(1))
            counts["fused"] += 1
            out = project(t.to(dev, torch.float32), edit.basis[li].to(dev), edit.routed[li].to(dev), edit.norm_mode)
            yield name, out.to(t.dtype).to(t.device)
            continue
        m = EXPERT.search(name)
        if m and int(m.group(1)) in edit.routed:
            if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                entry = pending.setdefault(name, {})
                entry["w"] = (name, t)
                if "s" in entry:
                    yield from fp8_pair(pending.pop(name))
            else:
                li, e = int(m.group(1)), int(m.group(2))
                counts["experts"] += 1
                yield name, _edit_dense(t, edit.basis[li], edit.routed[li][e], edit.norm_mode, dev)
            continue
        if name.endswith(".down_proj.weight_scale_inv"):
            wn = name[: -len("_scale_inv")]
            m = EXPERT.search(wn)
            if m and int(m.group(1)) in edit.routed:
                entry = pending.setdefault(wn, {})
                entry["s"] = (name, t)
                if "w" in entry:
                    yield from fp8_pair(pending.pop(wn))
                continue
        yield name, t
    left = [k for k, v in pending.items() if not ("w" in v and "s" in v)]
    if left:
        raise ValueError(f"GB10_ABLATE: {len(left)} FP8 expert weights without their scale (or the reverse), "
                         f"e.g. {left[0]}")


def install(model_cls):
    """Wrap model_cls.load_weights so the checkpoint stream passes through the edit."""
    path = os.environ.get("GB10_ABLATE")
    if not path:
        return
    alpha = float(os.environ.get("GB10_ABLATE_ALPHA", "1") or 1)
    edit = Edit(path, alpha)
    original = model_cls.load_weights
    if getattr(original, "_gb10_ablate", False):
        return

    def load_weights(self, weights):
        counts = {}
        result = original(self, edit_weights(weights, edit, counts))
        n_layers = edit.end - edit.start
        experts = getattr(getattr(self, "config", None), "num_experts", None) or \
            getattr(getattr(getattr(self, "config", None), "text_config", None), "num_experts", None)
        logger.warning("GB10_ABLATE %s: %s; edited %d attention writers, %d shared experts, %d routed experts "
                       "(%d fused)", os.path.basename(path), edit.summary(), counts["attn"], counts["shared"],
                       counts["experts"], counts["fused"])
        want_experts = n_layers * experts if experts else None
        if counts["attn"] != n_layers or (counts["fused"] != n_layers and want_experts is not None
                                          and counts["experts"] != want_experts):
            raise RuntimeError(f"GB10_ABLATE: expected {n_layers} attention writers and {n_layers} layers of "
                               f"routed experts, edited {counts}: a checkpoint this edit does not fit")
        return result

    load_weights._gb10_ablate = True
    model_cls.load_weights = load_weights
    logger.warning("GB10_ABLATE: %s on %s.load_weights (%s)", path, model_cls.__name__, edit.summary())
