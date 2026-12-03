"""Inference-time edits for GigaChat 4 on SGLang: a Lucid abliteration (GB10_ABLATE)
and additive control vectors (GB10_STEER). No weights change; the hooks act on
what the FP8 model actually computes.

GB10_ABLATE=<edit .npz>   A Lucid edit file (github.com/fakerybakery/lucid, the
    realignment-edit / edit-trial*.npz next to its GGUF LoRA, e.g.
    kabachuha/GigaChat-4-37B-Lucid-LoRA-GGUF): Q [n_layer, n_embd, k] (a basis
    per layer), scales [n_layer, n_comps], comps (attn / mlp / exp), and
    optionally G [n_layer, n_comps, n_embd] (the post-norm gains). Lucid edits
    each writer's weight, W' = W - s P P^T W, with P = orth(g * Q) when G is
    there (the sandwich norm's gain, so the direction is gone after the norm)
    and P = Q otherwise. That is the same as editing the writer's output:
        y' = y - s P (P^T y)
    which is what this module does, on the output each writer really produced:
      attn  the attention block's output (MLA o_proj / GDN out_proj), before
            its post-norm;
      mlp   the shared expert's output (the dense MLP's in a dense layer);
      exp   the routed experts' output. SGLang adds the routed output into the
            shared expert's tensor (shared.add_(routed)), so the MLP's total
            T = R + S' is projected with the routed strength after the shared
            expert has had its own: T' = T - s_e P_e (P_e^T T - P_e^T S'),
            where P_e^T S' is kept from the shared expert's call.
    Because the hook projects the computed output, the FP8 weights' rounding
    does not leave a residue the way a LoRA computed on BF16 weights does.
    GB10_ABLATE_ALPHA (default 1) multiplies every strength: 1 is the edit as
    published; less is weaker, more is not "stronger removal" (s = 1 removes,
    2 reflects).

GB10_STEER=<file>:<scale>[,<file>:<scale>...]   llama.cpp control vectors
    (GGUF, general.architecture = controlvector, tensors direction.<layer>) or
    .npz with one array per layer index. As llama.cpp's --control-vector-scaled
    does, the sum of scale * vector is added to the residual stream after each
    layer that has one: here to the stream's written residual, before the next
    boundary adds the layer's (post-normed) contribution, so the vector enters
    the stream once and unnormalised. kabachuha/GigaChat4-37B-A4B-control-vectors
    says to load each axis with its *debias* file at 1.0.

Only the target model (GigaChat4ForCausalLM) is edited; the MTP / DFlash2
draft is not, so its acceptance may drop. Written against SGLang daba845f
(models/gigachat4.py, gigachat35.py, deepseek_v2.py, layer_boundary/residual).
"""

from __future__ import annotations

import hashlib
import logging
import os

import numpy as np

logger = logging.getLogger("sglang.gb10_gigachat4_edit")

COMPS = ("attn", "mlp", "exp")


# ---- loading (numpy only, testable without a GPU) ------------------------------


def projection_bases(Q, G, comp_idx):
    """P [n_embd, k] for one layer and component: orth(g * Q) with gains, Q without."""
    Q = np.asarray(Q, dtype=np.float64)
    if G is None:
        return Q
    scaled = np.asarray(G[comp_idx], dtype=np.float64).reshape(-1, 1) * Q
    P, R = np.linalg.qr(scaled, mode="reduced")
    return P * np.where(np.diag(R) < 0, -1.0, 1.0)[None, :]


def load_ablation(path, alpha=1.0):
    """{layer: {comp: (P float32 [n_embd, k], s)}} for every nonzero strength, and a summary."""
    z = np.load(path, allow_pickle=False)
    for key in ("Q", "scales", "comps"):
        if key not in z.files:
            raise ValueError(f"{path}: not a Lucid edit file (no {key!r}; has {z.files})")
    Q = z["Q"]
    if Q.ndim == 2:
        Q = Q[:, :, None]
    scales = np.asarray(z["scales"], dtype=np.float64) * float(alpha)
    comps = [str(c) for c in z["comps"]]
    unknown = [c for c in comps if c not in COMPS]
    if unknown:
        raise ValueError(f"{path}: components {unknown} are not ones this hook edits ({COMPS})")
    G = z["G"] if "G" in z.files else None
    if "norm_preserving" in z.files and bool(z["norm_preserving"]):
        raise ValueError(f"{path}: a norm-preserving edit is not a projection; not supported")
    n_layer = Q.shape[0]
    edits = {}
    for il in range(n_layer):
        for ci, comp in enumerate(comps):
            s = float(scales[il, ci])
            if s == 0.0:
                continue
            P = projection_bases(Q[il], None if G is None else G[il], ci)
            edits.setdefault(il, {})[comp] = (P.astype(np.float32), s)
    # Lucid's provenance fingerprint (EditSpec.fingerprint), the one its model cards print
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(z["Q"], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(z["scales"], dtype=np.float32).tobytes())
    h.update(",".join(comps).encode("utf-8"))
    if G is not None:
        h.update(np.ascontiguousarray(G, dtype=np.float32).tobytes())
    fp = h.hexdigest()[:16]
    info = {"n_layer": n_layer, "n_embd": Q.shape[1], "rank": Q.shape[2], "gains": G is not None,
            "fingerprint": fp, "layers": sorted(edits),
            "ranges": {c: (float(scales[:, i][scales[:, i] != 0].min()), float(scales[:, i].max()))
                       for i, c in enumerate(comps) if np.any(scales[:, i] != 0)}}
    return edits, info


def _read_controlvector(path):
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        return {int(k): np.asarray(z[k], dtype=np.float32) for k in z.files}
    import gguf  # a dependency of SGLang

    reader = gguf.GGUFReader(path)
    arch = reader.fields.get("general.architecture")
    if arch is not None:
        name = bytes(arch.parts[arch.data[0]]).decode()
        if name != "controlvector":
            raise ValueError(f"{path}: general.architecture is {name!r}, not 'controlvector'")
    out = {}
    for t in reader.tensors:
        if not t.name.startswith("direction."):
            continue
        out[int(t.name.split(".")[1])] = np.array(t.data, dtype=np.float32).reshape(-1)
    if not out:
        raise ValueError(f"{path}: no direction.<layer> tensors")
    return out


def parse_steer(spec):
    """'a.gguf:1.0,b.gguf:1.5' -> [(path, scale)]; a bare path means scale 1."""
    items = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        path, sep, scale = part.rpartition(":")
        if not sep or not path:
            path, scale = part, "1"
        try:
            items.append((path, float(scale)))
        except ValueError:
            raise ValueError(f"GB10_STEER: {part!r} is not <file>:<scale>") from None
    return items


def load_steering(spec):
    """{layer: vector float32 [n_embd]}: the scaled sum of every file's vector at that layer."""
    total = {}
    for path, scale in parse_steer(spec):
        for il, v in _read_controlvector(path).items():
            if il in total and total[il].shape != v.shape:
                raise ValueError(f"{path}: layer {il} has {v.shape}, another file {total[il].shape}")
            total[il] = total.get(il, 0) + scale * v
    return {il: v for il, v in total.items() if np.any(v != 0)}


# ---- the hooks -------------------------------------------------------------------


def _project_(y, P, s):
    """In place: y -= s * (y @ P) @ P^T, coefficients in P's dtype (fp32); returns P^T y before the edit."""
    import torch

    coef = torch.matmul(y.to(P.dtype), P)                 # [N, k], in P's dtype (fp32)
    y.sub_(torch.matmul(coef * s, P.t()).to(y.dtype))
    return coef


def _wrap_attention(attn, P, s):
    orig = attn.forward

    def forward(*args, **kwargs):
        out = orig(*args, **kwargs)
        y = out[0] if isinstance(out, tuple) else out
        _project_(y, P, s)
        return out

    attn.forward = forward


def _wrap_mlp(mlp, shared, routed):
    """shared / routed: (P, s) or None. In a dense layer only `shared` (the mlp component)."""
    has_shared = getattr(mlp, "shared_experts", None) is not None
    state = {"aS": None}

    if has_shared and (shared is not None or routed is not None):
        orig_shared = mlp.shared_experts.forward

        def shared_forward(*args, **kwargs):
            out = orig_shared(*args, **kwargs)
            if shared is not None:
                _project_(out, *shared)
            if routed is not None:
                import torch

                # P_e^T S' (after its own edit): the routed projection below takes it off
                state["aS"] = torch.matmul(out.to(routed[0].dtype), routed[0])
            return out

        mlp.shared_experts.forward = shared_forward

    orig = mlp.forward

    def forward(*args, **kwargs):
        state["aS"] = None
        out = orig(*args, **kwargs)
        import torch

        if not isinstance(out, torch.Tensor):
            raise TypeError("gb10 edit: this MoE path returned a deferred handoff; the routed-expert "
                            "projection needs the output tensor (unset GB10_ABLATE or report the path)")
        if not has_shared and shared is not None:
            _project_(out, *shared)                        # a dense MLP: the mlp component
        if routed is not None:
            P, s = routed
            coef = torch.matmul(out.to(P.dtype), P)
            if state["aS"] is not None:
                coef = coef - state["aS"]                  # P^T R = P^T T - P^T S'
            out.sub_(torch.matmul(coef * s, P.t()).to(out.dtype))
        return out

    mlp.forward = forward


def _wrap_steer(layer, vec):
    orig = layer.forward

    def forward(*args, **kwargs):
        out = orig(*args, **kwargs)
        fb = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
        stream = getattr(fb, "residual_stream", None)
        if stream is None:
            raise RuntimeError("gb10 steer: no forward_batch.residual_stream after the layer")
        if stream.pending is None:
            out.add_(vec)                                  # written stream: out is the residual
        elif stream.residual is not None:
            stream.residual = stream.residual + vec        # the next boundary adds the contribution
        else:
            raise RuntimeError("gb10 steer: a pending contribution with no residual")
        return out

    layer.forward = forward


def apply_to(model, ablation=None, steering=None):
    """Install the hooks on a GigaChat4ForCausalLM's layers; returns (#ablation hooks, #steered layers)."""
    import torch

    inner = model.model
    layers = inner.layers
    device = next((p.device for p in model.parameters() if p.device.type != "meta"),
                  torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None)
    n_hooks = 0
    for il, comps in (ablation or {}).items():
        if not inner.start_layer <= il < inner.end_layer:
            continue
        layer = layers[il]
        t = {c: (torch.from_numpy(P).to(device), s) for c, (P, s) in comps.items()}
        if "attn" in t:
            _wrap_attention(layer.self_attn, *t["attn"])
            n_hooks += 1
        if "mlp" in t or "exp" in t:
            if getattr(layer.mlp, "shared_experts", None) is None and "exp" in t:
                raise ValueError(f"gb10 edit: layer {il} has an 'exp' strength but no routed experts")
            _wrap_mlp(layer.mlp, t.get("mlp"), t.get("exp"))
            n_hooks += ("mlp" in t) + ("exp" in t)
    n_steer = 0
    embed = getattr(inner, "embed_tokens", None)
    dtype = getattr(getattr(embed, "weight", None), "dtype", torch.bfloat16)   # the stream's dtype
    for il, v in (steering or {}).items():
        if not inner.start_layer <= il < inner.end_layer:
            continue
        _wrap_steer(layers[il], torch.from_numpy(v).to(device=device, dtype=dtype))
        n_steer += 1
    return n_hooks, n_steer


def install(cls):
    """Wrap cls.__init__ so each instance gets the hooks GB10_ABLATE / GB10_STEER ask for."""
    if getattr(cls, "_gb10_edit_installed", False):
        return
    ablate = os.environ.get("GB10_ABLATE", "")
    steer = os.environ.get("GB10_STEER", "")
    if not ablate and not steer:
        return
    alpha = float(os.environ.get("GB10_ABLATE_ALPHA", "1") or 1)
    ablation = info = steering = None
    if ablate:
        ablation, info = load_ablation(ablate, alpha)
    if steer:
        steering = load_steering(steer)
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if type(self) is not cls:
            return
        n_embd = self.config.hidden_size
        if info is not None and info["n_embd"] != n_embd:
            raise ValueError(f"GB10_ABLATE: {ablate} is for n_embd {info['n_embd']}, the model has {n_embd}")
        for il, v in (steering or {}).items():
            if v.shape[0] != n_embd:
                raise ValueError(f"GB10_STEER: layer {il} vector has {v.shape[0]} dims, the model {n_embd}")
        n_hooks, n_steer = apply_to(self, ablation, steering)
        if info is not None:
            ranges = ", ".join(f"{c} {lo:.2f}-{hi:.2f}" for c, (lo, hi) in info["ranges"].items())
            logger.warning("GB10_ABLATE: %s (fingerprint %s, rank %d, gains %s), alpha %g: %d hooks on layers "
                           "%d-%d; strengths %s", ablate, info["fingerprint"], info["rank"],
                           "yes" if info["gains"] else "no", alpha, n_hooks,
                           info["layers"][0], info["layers"][-1], ranges)
        if steering:
            norms = {il: float(np.linalg.norm(v)) for il, v in steering.items()}
            logger.warning("GB10_STEER: %s: %d layers %d-%d, |v| up to %.2f", steer, n_steer,
                           min(norms), max(norms), max(norms.values()))

    cls.__init__ = __init__
    cls._gb10_edit_installed = True
