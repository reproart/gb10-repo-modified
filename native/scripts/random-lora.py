#!/usr/bin/env python3
"""Write a PEFT LoRA adapter with random (or zero) weights for a checkpoint's own
module names and shapes: a serving smoke test before any training.

    python3 scripts/random-lora.py /models/Qwen/Qwen4-35B-A3B-FP8 /tmp/lora-random
    python3 scripts/random-lora.py MODEL_DIR OUT_DIR --zero      # B = 0: must not change answers

Serve it (e.g. sglang-qwen4/serve.sh LORA=random does this by itself) and run
bench/lora_check.py: a random adapter must change the answers a little and
stay readable, a zero adapter must leave them byte-identical. That checks that
the engine loads adapters with these names (what PEFT on transformers writes
for this model: "base_model.model.<module>.lora_A.weight"), routes them per
request, and what the LoRA kernels cost in decode speed.

The size: delta W = (alpha / r) B A with A ~ N(0, 1/in) and B scaled so that
the delta's RMS is --rel times the base weight's RMS (0.05 = a mild nudge),
module by module. Only 2-D BF16 / FP16 / FP32 weights are targeted: an FP8 or
packed FP4 target would need its scales, and on Qwen4's FP8 and NVFP4
checkpoints the default targets (attention, GDN, shared expert) are BF16.

Not by default: the shared expert's gate / up / down. SGLang reads gate_up_proj
and down_proj in an adapter's targets as a LoRA on the MoE layers and sizes
buffers for every routed expert (Qwen4: 256 x 40 layers, ~34 GB for 8 adapter
slots at rank 32), so an adapter on the shared expert costs that memory.

Needs torch and safetensors (the serving containers have both).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as e:
    sys.exit(f"needs torch and safetensors ({e}); run it inside the serving container")

DEFAULT_TARGETS = ("self_attn.q_proj,self_attn.k_proj,self_attn.v_proj,self_attn.o_proj,"
                   "linear_attn.in_proj_qkv,linear_attn.in_proj_z,linear_attn.out_proj")
DEFAULT_PREFIX = r"model\.language_model\.layers\.\d+\."
FLOAT = {"BF16", "F16", "F32"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--targets", default=DEFAULT_TARGETS,
                    help="comma-separated module name suffixes (default: attention and GDN; "
                         "add shared_expert.gate_proj,... for the shared expert, but see the note)")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX,
                    help="regex a module path must start with (default: the text layers, not MTP or vision)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--rel", type=float, default=0.05, help="delta RMS / weight RMS per module")
    ap.add_argument("--zero", action="store_true", help="B = 0: an adapter that changes nothing")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    index = a.model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        single = a.model_dir / "model.safetensors"
        if not single.exists():
            sys.exit(f"no model.safetensors(.index.json) in {a.model_dir}")
        with safe_open(single, "pt") as f:
            weight_map = dict.fromkeys(f.keys(), "model.safetensors")

    targets = [t for t in a.targets.split(",") if t]
    prefix = re.compile(a.prefix)
    picked = {}  # module -> shard
    for name, shard in weight_map.items():
        if not name.endswith(".weight"):
            continue
        module = name[: -len(".weight")]
        if prefix.match(module) and any(module.endswith("." + t) for t in targets):
            picked[module] = shard
    if not picked:
        sys.exit(f"no weight matches --prefix {a.prefix!r} and --targets {a.targets!r}")
    missing = [t for t in targets if not any(m.endswith("." + t) for m in picked)]
    if missing:
        print(f"note: no module for {', '.join(missing)}", file=sys.stderr)

    gen = torch.Generator().manual_seed(a.seed)
    scale = a.alpha / a.rank
    tensors, shapes = {}, {}
    by_shard = {}
    for module, shard in picked.items():
        by_shard.setdefault(shard, []).append(module)
    for shard, modules in sorted(by_shard.items()):
        with safe_open(a.model_dir / shard, "pt") as f:
            for module in sorted(modules):
                sl = f.get_slice(module + ".weight")
                dtype, shape = sl.get_dtype(), sl.get_shape()
                if dtype not in FLOAT or len(shape) != 2:
                    sys.exit(f"{module}: {dtype} {shape}, not a 2-D float weight (quantized?); "
                             "pick BF16 targets or the BF16 checkpoint")
                out_f, in_f = shape
                A = torch.randn(a.rank, in_f, generator=gen) / math.sqrt(in_f)
                if a.zero:
                    B = torch.zeros(out_f, a.rank)
                else:
                    rms = f.get_tensor(module + ".weight").float().pow(2).mean().sqrt().item()
                    s = a.rel * rms / (scale * math.sqrt(a.rank / in_f))
                    B = torch.randn(out_f, a.rank, generator=gen) * s
                key = "base_model.model." + module
                tensors[key + ".lora_A.weight"] = A.to(torch.bfloat16).contiguous()
                tensors[key + ".lora_B.weight"] = B.to(torch.bfloat16).contiguous()
                shapes[module.rsplit(".", 1)[-1]] = (out_f, in_f)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(a.out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(a.model_dir),
        "r": a.rank,
        "lora_alpha": a.alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "use_dora": False,
        "target_modules": sorted(shapes),
    }
    (a.out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    params = sum(t.numel() for t in tensors.values())
    print(f"{'zero' if a.zero else 'random'} LoRA r={a.rank} alpha={a.alpha:g}"
          f"{'' if a.zero else f' rel={a.rel:g}'}: {len(picked)} modules"
          f" ({', '.join(f'{k} {v[0]}x{v[1]}' for k, v in sorted(shapes.items()))}),"
          f" {params / 1e6:.1f}M parameters -> {a.out_dir}")


if __name__ == "__main__":
    main()
