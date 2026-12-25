#!/usr/bin/env python3
"""A SpecForge checkpoint of Muse Glimmer's draft -> the serving layout, with Meta's layer
numbering: what ../../../vllm-muse-glimmer/ (vLLM) and SGLang serve as DRAFT_DIR.

    python muse_export.py CHECKPOINT OUT [--meta-config /path/to/Meta's/draft/config.json]

SpecForge's exporter writes the preset's target_layer_ids, SGLang's capture ids
[2, 14, 26, 38, 50] (muse-glimmer-dflash2.yaml explains). Served as they are, SGLang
would add 1 again and vLLM would read other layers. This writes the HF layer-output
ids back ([1, 13, 25, 37, 49], as in Meta's config.json) and, with --meta-config,
checks that the shape fields and dflash_config equal Meta's. The weights stay BF16.
Runs in the SpecForge environment; CPU, one copy of the weights at a time.
"""

import argparse
import json
import sys
from pathlib import Path

SHIFT = 1
MUST_MATCH = ["architectures", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "head_dim", "rms_norm_eps", "vocab_size", "hidden_act", "attention_bias",
              "is_causal", "sliding_window"]


def to_meta_numbering(cfg):
    dc = dict(cfg.get("dflash_config") or {})
    ids = dc.get("target_layer_ids")
    if not ids or min(ids) < SHIFT:
        raise SystemExit(f"unexpected target_layer_ids {ids}: not SGLang capture ids")
    dc["target_layer_ids"] = [i - SHIFT for i in ids]
    return dict(cfg, dflash_config=dc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--meta-config", help="Meta's draft config.json, to compare against")
    a = ap.parse_args()
    from specforge.export.to_sglang import export_to_sglang
    export_to_sglang(a.checkpoint, a.out)
    path = Path(a.out) / "config.json"
    cfg = to_meta_numbering(json.loads(path.read_text()))
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"export  {a.out}: target_layer_ids {cfg['dflash_config']['target_layer_ids']} (Meta's numbering)")
    if a.meta_config:
        meta = json.loads(Path(a.meta_config).read_text())
        bad = {k: (meta.get(k), cfg.get(k)) for k in MUST_MATCH if meta.get(k) != cfg.get(k)}
        mdc, cdc = meta.get("dflash_config") or {}, cfg.get("dflash_config") or {}
        bad.update({f"dflash_config.{k}": (v, cdc.get(k)) for k, v in mdc.items() if cdc.get(k) != v})
        if bad:
            print(f"DIFFERS from Meta's config: {bad}")
            sys.exit(1)
        print("check   shape fields and dflash_config equal Meta's")


if __name__ == "__main__":
    main()
