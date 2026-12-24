#!/usr/bin/env python3
"""Meta's Muse Glimmer 1.5 NVFP4 checkpoint as a BF16 checkpoint of the same weights:
the base to train LoRA adapters against, so that they are trained on the weights
vLLM serves (the QAD student), not on the BF16 release (its teacher).

    python3 dequant_base.py --src /models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
        --out /models/me/Muse-Glimmer-1.5-30B-NVFP4-as-BF16

What it writes to --out:
  * model-NNNNN-of-NNNNN.safetensors + model.safetensors.index.json: every tensor the
    BF16 release has, under the same names, in BF16, loadable by transformers'
    MuseGlimmerForConditionalGeneration (transformers >= 5.27):
      - ModelOpt NVFP4 (text linears, embeddings, lm_head, the vision MLP's fc1):
        E2M1 codes x FP8 E4M3 block scale (16) x FP32 weight_scale_2, in FP32, then
        rounded once to BF16. Code x block scale fits BF16 exactly; the product with the
        per-tensor scale rounds to BF16, at most 2^-8 relative (half a BF16 step; an NVFP4
        step is 1/3 to 1/12 of a value): the largest such rounding is printed;
      - MXFP8 (the vision encoder's attention and fc2): E4M3 x 2^(E8M0 - 127) per 32
        inputs, exact in BF16;
      - BF16 / F32 tensors (norms, the vision adapter and projection) as they are;
  * act_scales.safetensors: the MLPs' static NVFP4 input scales (input_scale of
    mlp.{gate,up,down}_proj of each layer), which vLLM's W4A4 kernels quantize their
    inputs with; a training run can fake-quantize the MLP inputs with them
    (../train/muse_lora_probe.py), so that its forward is vLLM's;
  * config.json without quantization_config (dtype bfloat16), the tokenizer, chat
    template, generation and processor configs copied, and provenance.json.

Needs torch and safetensors (the vLLM image has both). Reads one tensor at a time and
dequantizes in blocks of rows; holds one output shard (--shard-gib, default 4) in memory.
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_to_lora import dequant_nvfp4  # noqa: E402

AUX = (".weight_scale", ".weight_scale_2", ".weight_scale_inv", ".input_scale")
COPY = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
        "processor_config.json", "preprocessor_config.json", "special_tokens_map.json")
ROWS = 4096


class Src:
    def __init__(self, path):
        self.path = Path(path)
        self.map = json.loads((self.path / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}

    def has(self, name):
        return name in self.map

    def handle(self, name):
        shard = self.map[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.path / shard), framework="pt")
        return self.handles[shard]

    def get(self, name):
        return self.handle(name).get_tensor(name)

    def shape(self, name):
        return list(self.handle(name).get_slice(name).get_shape())

    def dtype(self, name):
        return self.handle(name).get_slice(name).get_dtype()


def kind(src, name):
    """nvfp4, mxfp8, aux (a scale, folded or kept apart) or plain."""
    if name.endswith(AUX):
        return "aux"
    if name.endswith(".weight"):
        base = name[: -len(".weight")]
        dt = src.dtype(name)
        if dt == "U8" and src.has(base + ".weight_scale") and src.has(base + ".weight_scale_2"):
            return "nvfp4"
        if dt == "F8_E4M3" and src.has(base + ".weight_scale_inv"):
            return "mxfp8"
    return "plain"


def out_shape(src, name, k):
    s = src.shape(name)
    return [s[0], s[1] * 2] if k == "nvfp4" else s


def dequant_mxfp8(w, scale_inv):
    """[out, in] E4M3 x 2^(E8M0 - 127) per 32 inputs -> FP32."""
    e = scale_inv.to(torch.int32) - 127
    s = torch.pow(2.0, e.float())
    out, cols = w.shape
    if s.shape != (out, math.ceil(cols / 32)):
        raise ValueError(f"MXFP8 scales {tuple(s.shape)} do not fit weights {out}x{cols} in blocks of 32")
    return (w.float().reshape(out, -1, 32) * s.unsqueeze(-1)).reshape(out, cols) if cols % 32 == 0 else \
        w.float() * s.repeat_interleave(32, dim=1)[:, :cols]


def convert(src, name, k, stats):
    """The tensor in BF16 (plain tensors keep their dtype)."""
    if k == "plain":
        return src.get(name)
    base = name[: -len(".weight")]
    w = src.get(name)
    if k == "mxfp8":
        return dequant_mxfp8(w.view(torch.float8_e4m3fn) if w.dtype == torch.uint8 else w,
                             src.get(base + ".weight_scale_inv")).to(torch.bfloat16)
    scale, scale2 = src.get(base + ".weight_scale"), src.get(base + ".weight_scale_2")
    parts = []
    for r0 in range(0, w.shape[0], ROWS):
        f = dequant_nvfp4(w[r0:r0 + ROWS], scale[r0:r0 + ROWS], scale2)
        b = f.to(torch.bfloat16)
        nz = f != 0
        if nz.any():
            rel = float(((b.float() - f).abs()[nz] / f.abs()[nz]).max())
            if rel > stats["max_rel"]:
                stats["max_rel"], stats["at"] = rel, name
        parts.append(b)
    stats["nvfp4"] += 1
    return torch.cat(parts)


def plan(src, names, shard_bytes):
    """Output shards: lists of (name, kind), in the source's order, about shard_bytes each."""
    shards, cur, size = [], [], 0
    for n in names:
        k = kind(src, n)
        if k == "aux":
            continue
        dt = src.dtype(n)
        b = math.prod(out_shape(src, n, k)) * (2 if k in ("nvfp4", "mxfp8") or dt in ("BF16", "F16") else 4)
        if cur and size + b > shard_bytes:
            shards.append(cur)
            cur, size = [], 0
        cur.append((n, k))
        size += b
    if cur:
        shards.append(cur)
    return shards


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the NVFP4 checkpoint directory")
    ap.add_argument("--out", required=True, help="the BF16 checkpoint to write (a new or empty directory)")
    ap.add_argument("--shard-gib", type=float, default=4.0)
    a = ap.parse_args(argv)
    src = Src(a.src)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    names = list(src.map)
    shards = plan(src, names, int(a.shard_gib * 2**30))
    total = len(shards)
    stats = {"nvfp4": 0, "max_rel": 0.0, "at": None}
    weight_map, mx = {}, 0
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{total:05d}.safetensors"
        tensors = {}
        for n, k in shard:
            tensors[n] = convert(src, n, k, stats).contiguous()
            mx += k == "mxfp8"
            weight_map[n] = fname
        save_file(tensors, str(out / fname), metadata={"format": "pt"})
        print(f"{fname}: {len(tensors)} tensors", flush=True)
    size = sum((out / f).stat().st_size for f in set(weight_map.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": size}, "weight_map": weight_map}, indent=1))

    scales = {n: src.get(n).float().reshape(()) for n in names if n.endswith(".input_scale") and ".mlp." in n}
    save_file(scales, str(out / "act_scales.safetensors"))
    cfg = json.loads((src.path / "config.json").read_text())
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "bfloat16"
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"].pop("quantization_config", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in COPY:
        if (src.path / f).exists():
            shutil.copy2(src.path / f, out / f)
    prov = {
        "tool": "vllm-muse-glimmer/lora/dequant_base.py",
        "source": str(src.path),
        "source_index_sha256": hashlib.sha256((src.path / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "source_config_sha256": hashlib.sha256((src.path / "config.json").read_bytes()).hexdigest(),
        "nvfp4_tensors": stats["nvfp4"], "mxfp8_tensors": mx, "tensors": len(weight_map),
        "act_scales": len(scales),
        "bf16_rounding_max_rel": stats["max_rel"], "bf16_rounding_max_rel_at": stats["at"],
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"wrote {out}: {len(weight_map)} tensors ({stats['nvfp4']} NVFP4, {mx} MXFP8 dequantized) in {total} shards, "
          f"{size / 2**30:.1f} GiB; {len(scales)} MLP input scales; largest BF16 rounding of an NVFP4 value "
          f"{stats['max_rel']:.2e} relative ({stats['at']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
