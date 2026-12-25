#!/usr/bin/env python3
"""A view of a target checkpoint for SpecForge: the same files (symlinks), a config.json
without the logit settings SpecForge refuses for a draft that binds the target's head.

    python3 target_view.py /models/gb10/Muse-Glimmer-1.5-30B-NVFP4-as-BF16 ~/.cache/gb10-train/dflash2/muse-target

Why this is safe for Muse Glimmer 1.5 (final_logit_softcapping 20 in its text config, also
written as output_soft_cap_temp): SpecForge accepts a target head only when its logit
settings are neutral (config/draft/codec/target.py), because a draft bound to that head
would otherwise compute different logits than the target. Here:
- the served draft does not cap its logits either: SGLang's DFlash draft reads
  final_logit_softcapping from the draft's own config.json, and Meta's has none;
- the DFlash training loss is cross-entropy on the data's tokens (the target's own
  answers), so the target's cap does not enter it;
- the teacher head is used for metrics only (algorithms/metrics/dflash.py): its argmax is
  unchanged by a cap (tanh is monotone), its probabilities move slightly where logits
  exceed ~10.

Nothing is copied: every file but config.json is a symlink to the source. Reads JSON only.
"""

import argparse
import json
import os
import sys
from pathlib import Path

DROPPED = ("final_logit_softcapping", "output_soft_cap_temp")


def strip(cfg):
    """Remove DROPPED from the config and its text_config; returns the removed values."""
    removed = {}
    for section, where in ((cfg, ""), (cfg.get("text_config"), "text_config.")):
        if isinstance(section, dict):
            for k in DROPPED:
                if k in section:
                    removed[where + k] = section.pop(k)
    return removed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", help="the target checkpoint directory")
    ap.add_argument("out", help="a new or empty directory for the view")
    a = ap.parse_args()
    src, out = Path(a.source).resolve(), Path(a.out)
    if not (src / "config.json").is_file():
        sys.exit(f"no config.json in {src}")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    removed = strip(cfg)
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    n = 0
    for f in sorted(src.iterdir()):
        if f.name != "config.json":
            os.symlink(f, out / f.name)
            n += 1
    print(f"{out}: config.json without {removed or 'nothing (already neutral)'}, {n} files linked from {src}")


if __name__ == "__main__":
    main()
