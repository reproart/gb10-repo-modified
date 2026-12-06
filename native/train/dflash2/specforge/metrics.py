#!/usr/bin/env python3
"""The training metrics of a SpecForge run as text (SpecForge writes them only
to its tracker; qwen4-dflash2-ru.yaml uses TensorBoard, in RUN_DIR/runs).

    ./sf.sh metrics [RUN]            the table (RUN: default the newest run)
    ./sf.sh metrics RUN --avg 20     means over blocks of 20 steps (one step is noisy)
    ./sf.sh metrics RUN --all        every metric at the last step

accept: the mean accepted length of a block of 8 with the selector, greedy,
teacher-forced on the training data (what serving's acceptance follows);
walk: the same along the draft's own chain.
"""

import argparse
import math
import os
import sys
from pathlib import Path

D = Path(os.environ.get("D", Path.home() / ".cache/gb10-train/dflash2"))
# the columns: the first of each list of tags that the run has (SpecForge daeb05c5's DFlash2 names)
COLUMNS = [
    ("loss", ["train/loss"]),
    ("acc", ["train/acc", "train/dflash/hard_label/unary_top1_accuracy"]),
    ("accept", ["train/dflash2/selector/greedy_accepted_length", "train/accepted_draft_tokens"]),
    ("walk", ["train/dflash2/selector/walk_accepted_length"]),
    ("lr", ["train/lr", "lr"]),
    ("grad", ["train/grad_norm"]),
    ("step s", ["perf/optimizer_step_time_s"]),
    ("wait s", ["perf/data_wait_time_s"]),
    ("seq/s", ["perf/global_samples_per_second"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", nargs="?", help="a run name under TRAIN_CACHE/dflash2/runs, or a directory")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--last", type=int, default=40, help="rows to show")
    ap.add_argument("--avg", type=int, default=1, help="average over blocks of this many steps (e.g. 20)")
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
    for name, wanted in COLUMNS:
        tag = next((t for t in wanted if t in series), None)
        if tag:
            cols.append((name, tag))
    steps = sorted({s for _, t in cols for s in series[t]})
    print("columns: " + ", ".join(f"{n} = {t}" for n, t in cols))
    if a.avg > 1:  # means over blocks of --avg steps: one batch of 32 is noisy (code vs prose)
        rows = [(f"{b[0]}-{b[-1]}", b) for b in (steps[i:i + a.avg] for i in range(0, len(steps), a.avg))]
    else:
        rows = [(str(s), [s]) for s in steps]
    rows = rows[-a.last:]
    print(f"{'steps' if a.avg > 1 else 'step':>9} " + " ".join(f"{n:>10}" for n, _ in cols))
    for label, block in rows:
        vals = []
        for _, t in cols:
            xs = [series[t][s] for s in block if s in series[t] and not math.isnan(series[t][s])]
            vals.append(f"{sum(xs) / len(xs):>10.4g}" if xs else f"{'':>10}")
        print(f"{label:>9} " + " ".join(vals))
    if cols and steps:
        total = sum(series[t].get(s, 0) for s in steps for n, t in cols if n == "step s")
        if total:
            print(f"{len(steps)} steps in {total / 3600:.2f} h of steps, {total / len(steps):.1f} s a step")

if __name__ == "__main__":
    main()
