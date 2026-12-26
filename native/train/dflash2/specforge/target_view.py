#!/usr/bin/env python3
"""A view of a target checkpoint for SpecForge: the two tables a DFlash draft binds (the
token embedding and the head) in BF16 in one model.safetensors, a config.json without the
logit settings SpecForge refuses for a draft that binds the target's head (and without its
quantization_config: the view's tensors are not quantized), and every other non-weight file
(tokenizer, template, ...) as a symlink.

    python target_view.py /models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 ~/.cache/gb10-train/dflash2/muse-target-view

From an NVFP4 checkpoint (Muse's stores both tables as ModelOpt W4A16 NVFP4: E2M1 codes two
per byte, an FP8 E4M3 scale per 16, an FP32 scale_2) the two are dequantized here, in blocks
of rows, the way SGLang's NVFP4 embedding does on gather (code x (scale x scale_2), FP32,
then BF16): the draft binds the numbers the target is served with. An unquantized checkpoint
(a BF16 base) is copied as is.

Why only two tensors: SpecForge reads nothing else from the target (training/canonical.py:
TargetWeights.resolve("embed_tokens") for the draft's embedding, resolve("lm_head") for the
draft's and the teacher's head); the hidden states come from the capture server. And it
refuses an index whose shards resolve outside the checkpoint directory
(checkpoint/layout.py), so symlinked shards do not do (the first smoke run: "maps a tensor
to the shard 'model-00001-of-00015.safetensors', which leaves the checkpoint directory").
For Muse that is 2 x 202048 x 6656 BF16, ~5 GiB on disk (the BF16 base's 62 GB are not needed).

Why dropping the logit cap is safe for Muse Glimmer 1.5 (final_logit_softcapping 20 in its
text config, also written as output_soft_cap_temp): SpecForge accepts a target head only
when its logit settings are neutral (config/draft/codec/target.py), because a draft bound
to that head would otherwise compute different logits than the target. Here:
- the served draft does not cap its logits either: SGLang's DFlash draft reads
  final_logit_softcapping from the draft's own config.json, and Meta's has none;
- the DFlash training loss is cross-entropy on the data's tokens (the target's own
  answers), so the target's cap does not enter it;
- the teacher head is used for metrics only (algorithms/metrics/dflash.py): its argmax is
  unchanged by a cap (tanh is monotone), its probabilities move slightly where logits
  exceed ~10.

Run again, it says the view is current (same source) and stops; an older view of this
script's (symlinks and config.json only) is replaced.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

DROPPED = ("final_logit_softcapping", "output_soft_cap_temp", "quantization_config")
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ROWS = 8192  # rows dequantized at a time: ~0.5 GiB of temporaries at Muse's width
MARKER = ".gb10-target-view.json"
WEIGHTS = "model.safetensors"
WEIGHT_FILE = re.compile(r"\.(safetensors|bin|pt|pth|part)$|\.index\.json$")
TABLES = {  # a key ending so, outside any vision / audio tower
    "embed_tokens": re.compile(r"(^|\.)(embed_tokens|word_embeddings)\.weight$"),
    "lm_head": re.compile(r"(^|\.)lm_head\.weight$"),
}
NOT_TEXT = ("vision", "visual", "audio", "image", "patch_embed")


def strip(cfg):
    """Remove DROPPED from the config and its text_config; returns the removed values."""
    removed = {}
    for section, where in ((cfg, ""), (cfg.get("text_config"), "text_config.")):
        if isinstance(section, dict):
            for k in DROPPED:
                if k in section:
                    removed[where + k] = section.pop(k)
    return removed


def dequant_nvfp4(packed, scale, scale2, dtype):
    """ModelOpt NVFP4 [rows, cols / 2] uint8 (low nibble first), [rows, cols / 16] E4M3 scales,
    an FP32 scale_2 -> [rows, cols] dtype, ROWS rows at a time."""
    import torch

    rows, half = packed.shape
    cols = half * 2
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e4m3fn)
    if tuple(scale.shape) != (rows, cols // 16):
        sys.exit(f"block scales {tuple(scale.shape)} do not fit weights {rows}x{cols} in blocks of 16")
    lut = torch.tensor(E2M1, dtype=torch.float32)
    s2 = scale2.float().reshape(())
    out = torch.empty(rows, cols, dtype=dtype)
    for i in range(0, rows, ROWS):
        p = packed[i:i + ROWS]
        codes = torch.stack((p & 0x0F, p >> 4), dim=-1).reshape(p.shape[0], cols)
        mag = lut[(codes & 7).long()]
        vals = torch.where((codes & 8) != 0, -mag, mag)
        eff = scale[i:i + ROWS].float() * s2
        out[i:i + ROWS] = (vals.view(-1, cols // 16, 16) * eff.unsqueeze(-1)).view(-1, cols).to(dtype)
    return out


def tied(cfg):
    return any(isinstance(s, dict) and s.get("tie_word_embeddings") is True
               for s in (cfg, cfg.get("text_config")))


def weight_files(src):
    """{tensor key: shard path} for the source checkpoint (an index or one file)."""
    index = src / "model.safetensors.index.json"
    if index.is_file():
        wm = json.loads(index.read_text())["weight_map"]
        return {k: src / v for k, v in wm.items()}
    single = src / WEIGHTS
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt") as h:
            return dict.fromkeys(h.keys(), single)
    sys.exit(f"no model.safetensors(.index.json) in {src}")


def pick(keys, cfg):
    """{table: key} for the embedding and the head; the head may be absent when tied."""
    found = {}
    for table, pattern in TABLES.items():
        hits = [k for k in keys if pattern.search(k) and not any(w in k for w in NOT_TEXT)]
        if len(hits) > 1:
            sys.exit(f"{table}: more than one candidate key: {hits}")
        if hits:
            found[table] = hits[0]
    if "embed_tokens" not in found:
        sys.exit("no token embedding in the source checkpoint")
    if "lm_head" not in found and not tied(cfg):
        sys.exit("no lm_head in the source checkpoint, and the config does not tie it")
    return found


def is_old_view(out):
    """A view this script wrote before: symlinks, config.json, the marker, a partial write."""
    return all(e.is_symlink() or e.name in ("config.json", MARKER, WEIGHTS + ".part")
               for e in out.iterdir())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="the target checkpoint directory (NVFP4 or unquantized)")
    ap.add_argument("out", help="a new or empty directory for the view (or a view of this script's)")
    a = ap.parse_args()
    src, out = Path(a.source).resolve(), Path(a.out)
    if not (src / "config.json").is_file():
        sys.exit(f"no config.json in {src}")
    if out.exists() and any(out.iterdir()):
        marker, weights = out / MARKER, out / WEIGHTS
        if marker.is_file() and weights.is_file() and not weights.is_symlink():
            if json.loads(marker.read_text()).get("source") == str(src):
                print(f"view    {out} is current (from {src})")
                return
            weights.unlink()  # another source: rebuilt below
        if not is_old_view(out):
            sys.exit(f"{out} exists, is not empty and is not a view of this script's")
        for e in out.iterdir():
            e.unlink()  # symlinks themselves (never their targets), config.json, the marker
        print(f"view    {out}: the old view removed")
    out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    files = weight_files(src)
    keys = pick(files, cfg)

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    def get(key):
        with safe_open(str(files[key]), framework="pt") as h:
            return h.get_tensor(key)

    tensors = {}
    for table, key in keys.items():
        t, how = get(key), "copied"
        base = key[: -len(".weight")]
        if t.dtype == torch.uint8 and f"{base}.weight_scale" in files and f"{base}.weight_scale_2" in files:
            t, how = dequant_nvfp4(t, get(f"{base}.weight_scale"), get(f"{base}.weight_scale_2"), torch.bfloat16), "NVFP4 dequantized"
        elif not t.is_floating_point() or t.element_size() < 2:
            sys.exit(f"{key} is {t.dtype} without NVFP4 scales beside it: not a format this view reads")
        tensors[key] = t.contiguous()
        print(f"        {table:12s} {key} {tuple(t.shape)} {t.dtype} ({how})")
    tmp = out / (WEIGHTS + ".part")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    del tensors
    os.replace(tmp, out / WEIGHTS)
    size = (out / WEIGHTS).stat().st_size

    removed = strip(cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    n = 0
    for f in sorted(src.iterdir()):
        if f.name in ("config.json", "hf_quant_config.json") or f.name.startswith(".") or WEIGHT_FILE.search(f.name):
            continue
        os.symlink(f, out / f.name)
        n += 1
    (out / MARKER).write_text(json.dumps({"source": str(src), "tensors": list(keys.values())}, indent=2) + "\n")
    print(f"view    {out}: {WEIGHTS} with {len(keys)} tensors ({size / 2**30:.1f} GiB), "
          f"config.json without {', '.join(removed) or 'nothing (already neutral)'}, {n} other files linked from {src}")


if __name__ == "__main__":
    main()
