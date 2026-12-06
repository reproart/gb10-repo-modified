#!/usr/bin/env python3
"""RadixArk's DFlash2 draft for Qwen4-35B-A3B, from SGLang's serving layout into
a SpecForge canonical checkpoint we can fine-tune, checked by exporting it back.

    python convert_draft.py --target /models/Qwen/Qwen4-35B-A3B-FP8 --out DIR
    python convert_draft.py --target ... --draft /path/to/local/copy --out DIR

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
import json
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"
REVISION = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
IGNORED = {"specforge_artifact", "quantization_config", "torch_dtype", "dtype"}


def fetch(source, revision):
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(source, revision=revision, allow_patterns=["*.json", "*.safetensors"]))


def serving_tensors(directory):
    out = {}
    for f in sorted(Path(directory).glob("*.safetensors")):
        out.update(load_file(f))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, help="the Qwen4-35B-A3B checkpoint (its config.json is read)")
    ap.add_argument("--draft", default=DRAFT, help=f"SGLang-layout draft: a directory or a Hub repo (default {DRAFT})")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--preset", default=str(HERE / "qwen4-35b-a3b-dflash2.yaml"))
    ap.add_argument("--out", required=True, help="new or empty directory for the canonical checkpoint")
    a = ap.parse_args()

    from specforge.checkpoint import save_draft
    from specforge.checkpoint.formats.sglang import convert_config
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
    print(f"draft   {src}: {len(tensors)} tensors, {sum(t.numel() for t in tensors.values()) / 1e6:.0f}M parameters")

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
    model = build_draft_model(config, device="cpu", dtype=dtypes.pop())
    missing, unexpected = model.load_state_dict({back[k]: v for k, v in tensors.items()}, strict=False)
    if missing or unexpected:
        raise SystemExit(f"load: missing {missing[:5]}, unexpected {unexpected[:5]}")
    save_draft(model, a.out)
    print(f"saved   {a.out} (canonical)")

    # the round trip: SpecForge's exporter must give RadixArk's file back
    with tempfile.TemporaryDirectory() as tmp:
        exported = Path(tmp) / "sglang"
        export_to_sglang(a.out, str(exported))
        again = serving_tensors(exported)
        bad = [k for k in tensors if k not in again or again[k].dtype != tensors[k].dtype
               or not torch.equal(again[k], tensors[k])]
        new_config = json.loads((exported / "config.json").read_text())
    keys = (set(src_config) | set(new_config)) - IGNORED
    differ = {k: (src_config.get(k), new_config.get(k)) for k in keys if src_config.get(k) != new_config.get(k)}
    if bad or len(again) != len(tensors) or differ:
        print(f"ROUND TRIP FAILED: {len(bad)} tensors differ ({bad[:5]}), {len(again)} vs {len(tensors)} tensors, "
              f"config differs: {differ}")
        sys.exit(1)
    print(f"check   exported back to SGLang's layout: all {len(tensors)} tensors bit-identical, config identical "
          f"(ignoring {', '.join(sorted(IGNORED))})")


if __name__ == "__main__":
    main()
