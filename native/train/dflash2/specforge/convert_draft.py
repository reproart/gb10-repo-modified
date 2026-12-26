#!/usr/bin/env python3
"""A DFlash2 draft from SGLang's serving layout into a SpecForge canonical
checkpoint we can fine-tune, checked by exporting it back: RadixArk's for
Qwen4-35B-A3B (the default), or Meta's for Muse Glimmer 1.5 (--muse).

    python convert_draft.py --target /models/Qwen/Qwen4-35B-A3B-FP8 --out DIR
    python convert_draft.py --target ... --draft /path/to/local/copy --out DIR
    python convert_draft.py --muse --target /models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 --out DIR

Muse's draft is ModelOpt NVFP4 W4A16 (36 linears: E2M1 codes two per byte, an
FP8 E4M3 scale per 16 weights, an FP32 scale per tensor). Those are dequantized
to BF16 (exactly: every E2M1 x E4M3 x FP32 product is a BF16 value only when it
rounds, so the check compares against the dequantized BF16 tensors) and the
round trip is checked against them; the exported config is checked against
Meta's for the fields the draft's shape depends on.

SpecForge loads canonical checkpoints only ("SGLang artifacts are rejected");
its SGLang exporter is a one-way rename (backbone.layers. -> layers.,
backbone.final_norm. -> norm., fusion. -> nothing) plus a config conversion.
This script builds the draft from qwen4-35b-a3b-dflash2.yaml, inverts that
rename on the empty (meta) model, so every canonical name is accounted for,
loads RadixArk's tensors under the canonical names and saves the result with
SpecForge's own save_draft. Then it checks the round trip: SpecForge's
exporter on the saved checkpoint must give back RadixArk's tensors bit for bit
and its config.json field for field (but `quantization_config: null`, which
the older converter of RadixArk's file did not write, and the artifact stamp).

Runs in the SpecForge environment (setup.sh); CPU only, ~2 GB of memory.
"""

import argparse
import gc
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
REVISION = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
MUSE_DRAFT = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
MUSE_REVISION = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
IGNORED = {"specforge_artifact", "quantization_config", "torch_dtype", "dtype"}
# Meta's config.json for the draft carries fields SpecForge's exporter writes differently or not at
# all (Qwen3-style serving hints); the fields that fix the draft's shape and behaviour must match.
MUSE_MUST_MATCH = ["architectures", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                   "num_key_value_heads", "head_dim", "rms_norm_eps", "vocab_size", "hidden_act",
                   "attention_bias", "is_causal", "sliding_window", "dflash_config"]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# SGLang captures Muse's layer inputs; Meta's draft config numbers HF layer outputs
MUSE_LAYER_SHIFT = 1


def dequant_nvfp4(packed, scale, scale2):
    """ModelOpt NVFP4: [out, in / 2] uint8 codes (low nibble first), [out, in / 16] FP8 E4M3
    scales, an FP32 scale_2 -> [out, in] float32."""
    lut = torch.tensor(E2M1, dtype=torch.float32)
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1).long()
    vals = lut[codes & 7] * (1.0 - 2.0 * ((codes >> 3) & 1).float())
    s = scale.view(torch.float8_e4m3fn).float() if scale.dtype == torch.uint8 else scale.float()
    out, cols = vals.shape
    if s.shape != (out, cols // 16):
        raise SystemExit(f"block scales {tuple(s.shape)} do not fit weights {out}x{cols} in blocks of 16")
    return (vals.reshape(out, cols // 16, 16) * s.unsqueeze(-1) * scale2.float().reshape(())).reshape(out, cols)


def dequantize(tensors, dtype=torch.bfloat16):
    """Every NVFP4 linear (name.weight uint8 + .weight_scale + .weight_scale_2) to one dtype tensor;
    returns the new dict and the number of linears dequantized."""
    out, n = {}, 0
    for k, v in tensors.items():
        if k.endswith((".weight_scale", ".weight_scale_2")):
            continue
        base = k[: -len(".weight")] if k.endswith(".weight") else None
        if base and v.dtype == torch.uint8 and f"{base}.weight_scale" in tensors:
            out[k] = dequant_nvfp4(v, tensors[f"{base}.weight_scale"], tensors[f"{base}.weight_scale_2"]).to(dtype)
            n += 1
        else:
            out[k] = v
    left = [k for k in tensors if k.endswith((".weight_scale", ".weight_scale_2"))
            and k.rsplit(".weight_scale", 1)[0] + ".weight" not in tensors]
    if left:
        raise SystemExit(f"scales without a weight: {left[:5]}")
    return out, n


def fetch(source, revision):
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(source, revision=revision, allow_patterns=["*.json", "*.safetensors"]))


def digest(t):
    """A tensor's dtype, shape and a hash of its bytes: what the round trip has to give back."""
    return str(t.dtype), tuple(t.shape), hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def serving_tensors(directory):
    out = {}
    for f in sorted(Path(directory).glob("*.safetensors")):
        out.update(load_file(f))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, help="the target checkpoint (its config.json is read)")
    ap.add_argument("--muse", action="store_true", help=f"Meta's Muse Glimmer draft ({MUSE_DRAFT}), dequantized")
    ap.add_argument("--draft", default=None, help=f"SGLang-layout draft: a directory or a Hub repo (default {DRAFT})")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--preset", default=None)
    ap.add_argument("--out", required=True, help="new or empty directory for the canonical checkpoint")
    ap.add_argument("--force", action="store_true", help="convert again over an existing --out (deleted first)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.is_dir() and any(out.iterdir()) and not a.force:
        print(f"{out} is already there (converted before); nothing to do. --force converts it again")
        return
    a.draft = a.draft or (MUSE_DRAFT if a.muse else DRAFT)
    a.revision = a.revision or (MUSE_REVISION if a.muse else REVISION)
    a.preset = a.preset or str(HERE / ("muse-glimmer-dflash2.yaml" if a.muse else "qwen4-35b-a3b-dflash2.yaml"))

    from specforge.checkpoint import save_draft
    from specforge.checkpoint.formats.sglang.converters import serving_weights
    from specforge.checkpoint.resolve import target_configuration
    from specforge.config.draft.codec import parse_draft
    from specforge.export.to_sglang import export_to_sglang
    from specforge.modeling import build_draft_model

    target_config = target_configuration(Path(a.target))
    config = parse_draft(yaml.safe_load(Path(a.preset).read_text()), target_config=target_config)
    src = fetch(a.draft, a.revision)
    src_config = json.loads((src / "config.json").read_text())
    tensors = serving_tensors(src)
    print(f"draft   {src}: {len(tensors)} tensors")
    tensors, nq = dequantize(tensors)
    if nq:
        print(f"        {nq} NVFP4 linears dequantized to BF16")
    print(f"        {len(tensors)} tensors, {sum(t.numel() for t in tensors.values()) / 1e6:.0f}M parameters")

    # canonical name -> serving name, from the exporter itself; must be one to one
    names = list(build_draft_model(config, device="meta").state_dict())
    forward = {n: next(iter(serving_weights(config, {n: torch.empty(0)}))) for n in names}
    if len(set(forward.values())) != len(forward):
        raise SystemExit("the exporter's rename is not one to one; cannot invert it")
    back = {v: k for k, v in forward.items()}
    if set(back) != set(tensors):
        raise SystemExit(f"names differ: only in the preset {sorted(set(back) - set(tensors))[:5]}, "
                         f"only in the draft {sorted(set(tensors) - set(back))[:5]}")

    dtypes = {t.dtype for t in tensors.values()}
    if len(dtypes) != 1:
        raise SystemExit(f"mixed dtypes in the draft: {dtypes}")
    # built on the meta device and given the tensors themselves (assign): one copy of the
    # weights in memory, not two (Muse's draft is 5.5 GB in BF16)
    dtypes.pop()
    model = build_draft_model(config, device="meta")
    missing, unexpected = model.load_state_dict({back[k]: v for k, v in tensors.items()}, strict=False, assign=True)
    if missing or unexpected:
        raise SystemExit(f"load: missing {missing[:5]}, unexpected {unexpected[:5]}")
    if out.is_dir() and any(out.iterdir()):  # --force, and the new draft is built: only now
        shutil.rmtree(out)
        print(f"removed {out} (--force)")
    save_draft(model, a.out)
    print(f"saved   {a.out} (canonical)")
    want = {k: digest(v) for k, v in tensors.items()}
    del model, tensors
    gc.collect()

    # the round trip: SpecForge's exporter must give the serving tensors back (dequantized for Muse),
    # compared by hash, one exported tensor at a time
    from safetensors import safe_open
    with tempfile.TemporaryDirectory() as tmp:
        exported = Path(tmp) / "sglang"
        export_to_sglang(a.out, str(exported))
        got = {}
        for f in sorted(exported.glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                for k in h.keys():  # noqa: SIM118 - a safetensors handle, not a dict
                    got[k] = digest(h.get_tensor(k))
        bad = [k for k in want if got.get(k) != want[k]]
        new_config = json.loads((exported / "config.json").read_text())
    keys = MUSE_MUST_MATCH if a.muse else (set(src_config) | set(new_config)) - IGNORED
    if a.muse:
        # SpecForge's exporter writes dflash_config in full (its defaults made explicit: mask_token
        # "<|MASK|>", which SGLang assumes when it is absent, as in Meta's file; num_target_layers,
        # used by SGLang only to warn): Meta's keys must keep their values
        meta_dc, new_dc = src_config.get("dflash_config") or {}, dict(new_config.get("dflash_config") or {})
        # the preset numbers the layers as SGLang captures them (inputs), Meta as HF outputs: +1
        # (muse-glimmer-dflash2.yaml explains; muse_export.py writes Meta's numbering back)
        meta_dc = dict(meta_dc, target_layer_ids=[i + MUSE_LAYER_SHIFT for i in meta_dc.get("target_layer_ids", [])])
        src_config = dict(src_config, dflash_config=meta_dc)
        extra = {k: new_dc.pop(k) for k in list(new_dc) if k not in meta_dc}
        new_config = dict(new_config, dflash_config=new_dc)
        print(f"        dflash_config fields the export adds (defaults): {extra}")
    differ = {k: (src_config.get(k), new_config.get(k)) for k in keys if src_config.get(k) != new_config.get(k)}
    if a.muse:
        rest = sorted(k for k in (set(src_config) | set(new_config)) - IGNORED - set(MUSE_MUST_MATCH)
                      if src_config.get(k) != new_config.get(k))
        print(f"        other config fields that differ from Meta's (serving hints, not the shape): {rest}")
    if bad or len(got) != len(want) or differ:
        print(f"ROUND TRIP FAILED: {len(bad)} tensors differ ({bad[:5]}), {len(got)} vs {len(want)} tensors, "
              f"config differs: {differ}")
        sys.exit(1)
    what = "the dequantized BF16 tensors" if nq else "the serving tensors"
    fields = "the shape fields" if a.muse else f"config identical (ignoring {', '.join(sorted(IGNORED))})"
    print(f"check   exported back to SGLang's layout: all {len(want)} tensors bit-identical to {what}; {fields} match")


if __name__ == "__main__":
    main()
