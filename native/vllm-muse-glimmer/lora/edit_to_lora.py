#!/usr/bin/env python3
"""A directional edit of Muse Glimmer 1.5 as a PEFT LoRA on Meta's own weights.

A projection edit W' = (I - V diag(s) V^T) W of a writer into the residual stream
(V: [out, k] orthonormal columns, s: k strengths) changes W by
dW = -V diag(s) V^T W, which is exactly a LoRA of rank k:
    lora_B = V                          [out, k]
    lora_A = -diag(s) V^T W             [k, in]
with lora_alpha = r, so PEFT's scaling alpha / r is 1. vLLM then applies it on top
of the unchanged NVFP4 (or BF16) checkpoint, as ../serve.sh's LORAS serves it.
OpenUncensored's abliteration (rank 1, o_proj and down_proj of the 52 layers) is
one such edit; grumd0's adapter is that edit built this way, and `--check`
recomputes it from the edit file and Meta's weights to compare.

    python3 edit_to_lora.py --base /models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
        --edit abliteration_edit.safetensors --out /models/me/my-edit-lora
    python3 edit_to_lora.py --base ... --edit ... --check /models/grumd0/Muse-...-LoRA

The edit file (safetensors): for each layer i and writer w in {attn, mlp}
  V.layers.<i>.<w>.V   [out] or [out, k]   the directions, orthonormal columns
  V.layers.<i>.<w>.s   [] or [k]           their strengths (1: remove, 2: reflect)
(OpenUncensored's layout; a missing key leaves that writer unedited). attn is
self_attn.o_proj, mlp is mlp.down_proj. Muse Glimmer normalises each writer's
output (post_attention_layernorm / post_feedforward_layernorm, gain 1 + w)
before the residual add, so a direction r meant for the residual stream is
(1 + w) * r / |(1 + w) * r| here; OpenUncensored's V already is.

W is read from the checkpoint: BF16 / F32 as is, ModelOpt NVFP4 dequantized
(E2M1 codes two per byte, low nibble first; an FP8 E4M3 scale per 16 weights; a
per-tensor FP32 weight_scale_2). Needs torch and safetensors (the vLLM image has
both: docker run --rm --entrypoint python3 -v ...).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WRITERS = {"attn": "self_attn.o_proj", "mlp": "mlp.down_proj"}
PREFIX = "model.language_model.layers"
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def dequant_nvfp4(packed, scale, scale2):
    """[out, in / 2] uint8 codes, [out, in / 16] FP8 E4M3 scales, FP32 scale_2 -> [out, in] FP32."""
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    vals = E2M1[codes & 7] * (1.0 - 2.0 * ((codes >> 3) & 1).float())
    s = scale.view(torch.float8_e4m3fn).float() if scale.dtype == torch.uint8 else scale.float()
    out, cols = vals.shape
    if s.shape != (out, cols // 16):
        raise ValueError(f"block scales {tuple(s.shape)} do not fit weights {out}x{cols} in blocks of 16")
    return (vals.reshape(out, cols // 16, 16) * s.unsqueeze(-1) * scale2.float().reshape(())).reshape(out, cols)


class Checkpoint:
    def __init__(self, base):
        self.base = Path(base)
        self.map = json.loads((self.base / "model.safetensors.index.json").read_text())["weight_map"]
        cfg = json.loads((self.base / "config.json").read_text())
        self.layers = int((cfg.get("text_config") or cfg)["num_hidden_layers"])
        self.handles = {}

    def tensor(self, name):
        shard = self.map[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.base / shard), framework="pt")
        return self.handles[shard].get_tensor(name)

    def weight(self, prefix, rows=None):
        """The writer's weight [out, in] in FP32 (rows: only that slice of output rows)."""
        w = self.tensor(prefix + ".weight")
        sl = slice(None) if rows is None else rows
        if w.dtype == torch.uint8:  # ModelOpt NVFP4
            return dequant_nvfp4(w[sl], self.tensor(prefix + ".weight_scale")[sl], self.tensor(prefix + ".weight_scale_2"))
        if w.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return w[sl].float()
        raise ValueError(f"{prefix}.weight: {w.dtype} is not BF16 / F32 / NVFP4")

    def project(self, prefix, V, chunk=512):
        """V^T W [k, in] for the writer's W, dequantized a block of rows at a time (a 6656 x 19968
        down_proj never sits in FP32 whole); also its output width."""
        out = self.tensor(prefix + ".weight").shape[0]
        if V.shape[0] != out:
            raise ValueError(f"V has {V.shape[0]} rows, {prefix} writes {out}")
        acc = None
        for r0 in range(0, out, chunk):
            part = V[r0:r0 + chunk].T @ self.weight(prefix, slice(r0, r0 + chunk))
            acc = part if acc is None else acc + part
        return acc


def build(ckpt, edit, scale=1.0, layers=None):
    """The adapter's tensors {name: tensor} and its rank, from the edit (only `layers` when given)."""
    out, rank = {}, 0
    for i in range(ckpt.layers) if layers is None else layers:
        for w, module in WRITERS.items():
            key = f"V.layers.{i}.{w}"
            if key + ".V" not in edit:
                continue
            V = edit[key + ".V"].float()
            V = V.reshape(-1, 1) if V.dim() == 1 else V
            s = edit[key + ".s"].float().reshape(-1) * scale if key + ".s" in edit else torch.full((V.shape[1],), scale)
            if s.numel() == 1 and V.shape[1] > 1:
                s = s.expand(V.shape[1])
            if s.numel() != V.shape[1]:
                raise ValueError(f"{key}: {V.shape[1]} directions, {s.numel()} strengths")
            gram = V.T @ V
            if (gram - torch.eye(V.shape[1])).abs().max() > 1e-3:
                raise ValueError(f"{key}.V: columns are not orthonormal (max |V^T V - I| {float((gram - torch.eye(V.shape[1])).abs().max()):.2e})")
            prefix = f"{PREFIX}.{i}.{module}"
            try:
                VtW = ckpt.project(prefix, V)
            except ValueError as e:
                raise ValueError(f"{key}.V: {e}") from None
            name = f"base_model.model.{prefix}"
            out[name + ".lora_A.weight"] = (-(s.unsqueeze(1) * VtW)).contiguous()
            out[name + ".lora_B.weight"] = V.contiguous()
            rank = max(rank, V.shape[1])
    if not out:
        raise ValueError("the edit file has no V.layers.<i>.<attn|mlp>.V entries")
    return out, rank


def pad(tensors, rank):
    """Adapters of mixed rank: zero columns / rows up to the largest (PEFT wants one r)."""
    for name, t in list(tensors.items()):
        if name.endswith("lora_A.weight") and t.shape[0] < rank:
            tensors[name] = torch.cat([t, t.new_zeros(rank - t.shape[0], t.shape[1])])
        if name.endswith("lora_B.weight") and t.shape[1] < rank:
            tensors[name] = torch.cat([t, t.new_zeros(t.shape[0], rank - t.shape[1])], dim=1)
    return tensors


def config(rank, base_name):
    return {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank, "lora_dropout": 0.0,
        "bias": "none", "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
        "target_modules": ["o_proj", "down_proj"], "base_model_name_or_path": base_name, "inference_mode": True,
    }


def factors(tensors, scaling):
    """{module: (B * scaling, A)} of an adapter's tensors, in float64."""
    out = {}
    for name, t in tensors.items():
        if name.endswith(".lora_A.weight"):
            m = name[: -len(".lora_A.weight")]
            out[m] = (tensors[m + ".lora_B.weight"].double() * scaling, t.double())
    return out


def lowrank_rel_diff(f1, f2):
    """|B1 A1 - B2 A2|_F / |B1 A1|_F from the factors alone (traces of r x r products), so two
    rank-r deltas of a 6656 x 19968 writer are compared without forming either."""
    (B1, A1), (B2, A2) = f1, f2
    n11 = torch.trace((B1.T @ B1) @ (A1 @ A1.T))
    n22 = torch.trace((B2.T @ B2) @ (A2 @ A2.T))
    n12 = torch.trace((B1.T @ B2) @ (A2 @ A1.T))
    return float(torch.sqrt(torch.clamp(n11 - 2 * n12 + n22, min=0)) / max(float(torch.sqrt(n11)), 1e-30))


def compare(mine, rank, path, only_ours=False):
    """Max relative difference of each module's B A between ours and the adapter at path (only_ours: the
    adapter's other modules are not counted as extra, for a check of some layers)."""
    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    theirs = load_file(str(path / "adapter_model.safetensors"))
    a = factors(mine, 1.0)
    b = factors(theirs, float(cfg.get("lora_alpha", cfg["r"])) / float(cfg["r"]))
    missing, extra = sorted(set(a) - set(b)), [] if only_ours else sorted(set(b) - set(a))
    worst, where = 0.0, None
    for m in sorted(set(a) & set(b)):
        rel = lowrank_rel_diff(a[m], b[m])
        if rel > worst:
            worst, where = rel, m
    return {"modules": len(set(a) & set(b)), "missing_in_theirs": missing, "extra_in_theirs": extra,
            "max_rel_diff": worst, "at": where}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="Meta's checkpoint directory (NVFP4 or BF16)")
    ap.add_argument("--edit", required=True, help="the edit, safetensors (V.layers.<i>.<attn|mlp>.V / .s)")
    ap.add_argument("--out", help="write the PEFT adapter here")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies every strength (default 1)")
    ap.add_argument("--base-name", default="meta-models/Muse-Glimmer-1.5-30B-NVFP4", help="adapter_config's base model")
    ap.add_argument("--check", help="compare with this adapter directory; exit 1 if they differ by more than --tol")
    ap.add_argument("--tol", type=float, default=1e-3, help="max relative difference per module for --check")
    ap.add_argument("--layers", help="only these layers, comma-separated (a check of some; the base needs only theirs)")
    a = ap.parse_args(argv)
    if not a.out and not a.check:
        ap.error("--out, --check, or both")
    ckpt = Checkpoint(a.base)
    edit = load_file(a.edit)
    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    tensors, rank = build(ckpt, edit, a.scale, layers)
    tensors = pad(tensors, rank)
    print(f"{len(tensors) // 2} modules edited, rank {rank}, from {a.edit}")
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out / "adapter_model.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps(config(rank, a.base_name), indent=2) + "\n")
        prov = {"tool": "vllm-muse-glimmer/lora/edit_to_lora.py", "formula": "dW = -V diag(s) V^T W; B = V, A = -diag(s) V^T W",
                "edit": {"file": Path(a.edit).name, "sha256": hashlib.sha256(Path(a.edit).read_bytes()).hexdigest()},
                "base": {"dir": str(ckpt.base), "index_sha256": hashlib.sha256((ckpt.base / "model.safetensors.index.json").read_bytes()).hexdigest()},
                "scale": a.scale, "rank": rank, "modules": len(tensors) // 2}
        (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
        print(f"wrote {out}")
    if a.check:
        r = compare(tensors, rank, a.check, only_ours=layers is not None)
        print(json.dumps(r))
        if r["missing_in_theirs"] or r["extra_in_theirs"] or r["max_rel_diff"] > a.tol:
            print(f"DIFFERS from {a.check}", file=sys.stderr)
            return 1
        print(f"matches {a.check} (max relative difference {r['max_rel_diff']:.2e} over {r['modules']} modules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
