#!/usr/bin/env python3
"""Rewrite a PEFT LoRA adapter's GDN input projections for SGLang: in_proj_qkv +
in_proj_z (transformers' Qwen 3.5 / Qwen4 names, what PEFT writes) become one
in_proj_qkvz, the module SGLang runs.

    python3 scripts/lora-fuse-gdn.py ADAPTER_DIR OUT_DIR

SGLang takes a fused in_proj_qkvz adapter with one A shared by its four output
slices (q, k, v, z) and a full-height B. Two adapters with their own A's are
that exactly at twice the rank: A = [A_qkv; A_z], B = [[B_qkv, 0], [0, B_z]],
so B A gives B_qkv A_qkv on the q/k/v rows and B_z A_z on the z rows. Every
other module is padded to the same rank with zero rows in A and zero columns
in B (SGLang sizes one rank per adapter), and alpha is doubled (alpha / sqrt 2
more with rslora) so the scale stays alpha / r. Nothing else changes: the
output adapter computes what the input one does.

An adapter without in_proj_qkv is refused (nothing to do: serve it as it is).
Needs torch and safetensors.
"""

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

try:
    import torch
    from safetensors.torch import load_file, save_file
except ImportError as e:
    sys.exit(f"needs torch and safetensors ({e}); run it inside the serving container")

PAIR = re.compile(r"^(?P<module>.+)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapter_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()

    cfg = json.loads((a.adapter_dir / "adapter_config.json").read_text())
    for key in ("rank_pattern", "alpha_pattern"):
        if cfg.get(key):
            sys.exit(f"{key} is set: per-module ranks are not handled here")
    if cfg.get("use_dora"):
        sys.exit("DoRA adapters are not handled here")
    w = load_file(str(a.adapter_dir / "adapter_model.safetensors"))
    pairs = {}
    for name, t in w.items():
        m = PAIR.match(name)
        if not m:
            sys.exit(f"{name}: not a lora_A / lora_B weight")
        pairs.setdefault(m["module"], {})[m["ab"]] = t
    if not any(mod.endswith(".in_proj_qkv") for mod in pairs):
        sys.exit("no in_proj_qkv in this adapter: nothing to fuse, serve it as it is")

    r = int(cfg["r"])
    out = {}
    fused = 0
    for mod, ab in sorted(pairs.items()):
        if mod.endswith(".in_proj_z"):
            if mod[: -len("in_proj_z")] + "in_proj_qkv" not in pairs:
                sys.exit(f"{mod}: in_proj_z without its in_proj_qkv")
            continue
        A, B = ab["A"], ab["B"]
        if A.shape[0] != r or B.shape[1] != r:
            sys.exit(f"{mod}: rank {A.shape[0]} / {B.shape[1]}, adapter_config says {r}")
        if mod.endswith(".in_proj_qkv"):
            z = pairs.get(mod[: -len("in_proj_qkv")] + "in_proj_z")
            if z is None:
                sys.exit(f"{mod}: in_proj_qkv without its in_proj_z")
            Az, Bz = z["A"], z["B"]
            A2 = torch.cat((A, Az.to(A.dtype)), 0)
            B2 = torch.zeros(B.shape[0] + Bz.shape[0], 2 * r, dtype=B.dtype)
            B2[: B.shape[0], :r] = B
            B2[B.shape[0]:, r:] = Bz.to(B.dtype)
            mod = mod[: -len("in_proj_qkv")] + "in_proj_qkvz"
            fused += 1
        else:
            A2 = torch.cat((A, torch.zeros_like(A)), 0)
            B2 = torch.cat((B, torch.zeros_like(B)), 1)
        out[mod + ".lora_A.weight"] = A2.contiguous()
        out[mod + ".lora_B.weight"] = B2.contiguous()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, str(a.out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg2 = dict(cfg)
    cfg2["r"] = 2 * r
    cfg2["lora_alpha"] = float(cfg["lora_alpha"]) * (math.sqrt(2) if cfg.get("use_rslora") else 2)
    tm = cfg.get("target_modules")
    if isinstance(tm, list):
        cfg2["target_modules"] = sorted({"in_proj_qkvz" if t.split(".")[-1] in ("in_proj_qkv", "in_proj_z") else t
                                         for t in tm})
    (a.out_dir / "adapter_config.json").write_text(json.dumps(cfg2, indent=2) + "\n")
    for extra in ("tokenizer_config.json", "chat_template.jinja", "README.md"):
        if (a.adapter_dir / extra).exists():
            shutil.copy2(a.adapter_dir / extra, a.out_dir / extra)
    print(f"fused {fused} GDN in_proj_qkv + in_proj_z pairs into in_proj_qkvz; rank {r} -> {2 * r}, "
          f"alpha {cfg['lora_alpha']} -> {cfg2['lora_alpha']:g} -> {a.out_dir}")


if __name__ == "__main__":
    main()
