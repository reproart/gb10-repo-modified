#!/usr/bin/env python3
"""The training metrics of a SpecForge run as text (SpecForge writes them only
to its tracker; qwen4-dflash2-ru.yaml uses TensorBoard, in RUN_DIR/runs).

    ./sf.sh metrics [RUN]            the table (RUN: default the newest run)
    ./sf.sh metrics RUN --all        every metric at the last step
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

D = Path(os.environ.get("D", Path.home() / ".cache/gb10-train/dflash2"))
# the columns: the first metric matching each pattern
COLUMNS = [("loss", r"(^|/)loss$|train/loss|loss/total"), ("acc", r"acc"), ("accept", r"accept|tau|acceptance"),
           ("lr", r"(^|/)lr$"), ("grad", r"grad_norm"), ("step s", r"perf/.*step.*time|perf/.*step_s"),
           ("wait s", r"perf/.*(wait|stream|data).*time|perf/.*wait"), ("seq/s", r"samples_per_s|seq.*per_s")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", help="a run name under TRAIN_CACHE/dflash2/runs, or a directory")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--last", type=int, default=40, help="rows to show")
    a = ap.parse_args()
    runs = D / "runs"
    if a.run:
        run = Path(a.run) if Path(a.run).is_dir() else runs / a.run
    else:
        cands = [p for p in runs.iterdir() if p.is_dir() and p.name != "logs"]
        run = max(cands, key=lambda p: p.stat().st_mtime) if cands else None
    if not run or not run.is_dir():
        sys.exit(f"no run {a.run or ''} in {runs}")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = sorted(run.rglob("events.out.tfevents.*"))
    if not events:
        sys.exit(f"{run}: no TensorBoard events (tracking.report_to must be tensorboard)")
    series = {}
    for e in events:
        acc = EventAccumulator(str(e), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            for ev in acc.Scalars(tag):
                series.setdefault(tag, {})[ev.step] = ev.value
    tags = sorted(series)
    print(f"{run}: {len(tags)} metrics, {len(events)} event file(s)")
    if a.all:
        for t in tags:
            step = max(series[t])
            print(f"   {t:60s} {series[t][step]:.6g}  (step {step})")
        return
    cols = []
    for name, pat in COLUMNS:
        tag = next((t for t in tags if re.search(pat, t)), None)
        if tag:
            cols.append((name, tag))
    steps = sorted({s for _, t in cols for s in series[t]})[-a.last:]
    print("columns: " + ", ".join(f"{n} = {t}" for n, t in cols))
    print(f"{'step':>6} " + " ".join(f"{n:>10}" for n, _ in cols))
    for s in steps:
        vals = []
        for _, t in cols:
            v = series[t].get(s)
            vals.append(f"{v:>10.4g}" if v is not None and not math.isnan(v) else f"{'':>10}")
        print(f"{s:>6} " + " ".join(vals))


if __name__ == "__main__":
    main()
