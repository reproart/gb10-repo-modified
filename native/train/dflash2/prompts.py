#!/usr/bin/env python3
"""Prompts for regenerating the DFlash2 training data: Russian-heavy, with
English chat, code and math kept in.

    ~/.venvs/gb10-data/bin/python prompts.py         # a venv with pyarrow and huggingface_hub
    ~/.venvs/gb10-data/bin/python prompts.py --ru 2000 --en 500 --code 500 --math 200     # smaller

Sources (Hugging Face datasets, read from the parquet files the Hub builds for
every dataset, `refs/convert/parquet`):
  ru    Vikhrmodels/GrandMaster-PRO-MAX (Apache-2.0): the first user turn of
        conversations whose prompt_lang is ru, taken round-robin over the
        dataset's topic clusters so no topic dominates
  en    HuggingFaceH4/ultrachat_200k (train_sft): the prompt
  code  ise-uiuc/Magicoder-Evol-Instruct-110K: the instruction
  math  openai/gsm8k (main): the question
  eval  GrandMaster-PRO-MAX's test split, Russian: --eval prompts held out for
        measuring the draft, never trained on
Prompts of 20 to 4,000 characters, deduplicated. Out (TRAIN_CACHE/dflash2,
TRAIN_CACHE defaulting to ~/.cache/gb10-train as for regenerate.py):
prompts.jsonl and eval-ru.jsonl, one {"id", "source", "lang", "prompt"} a line.
"""

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

SOURCES = {
    "ru": ("Vikhrmodels/GrandMaster-PRO-MAX", "default", "train"),
    "en": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
    "code": ("ise-uiuc/Magicoder-Evol-Instruct-110K", "default", "train"),
    "math": ("openai/gsm8k", "main", "train"),
    "eval": ("Vikhrmodels/GrandMaster-PRO-MAX", "default", "test"),
}


def read_parquet(repo, config, split, columns):
    """Rows of a dataset split, from the Hub's parquet conversion."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    rev = "refs/convert/parquet"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
             if f.endswith(".parquet") and f.startswith(f"{config}/")
             and (f"/{split}/" in f or f.endswith(f"-{split}.parquet") or f"-{split}-" in f)]
    if not files:
        raise SystemExit(f"{repo}: no parquet files for {config}/{split} in {rev}")
    rows = []
    for f in sorted(files):
        path = hf_hub_download(repo, f, repo_type="dataset", revision=rev)
        table = pq.read_table(path, columns=[c for c in columns if c in pq.read_schema(path).names])
        rows += table.to_pylist()
    print(f"   {repo} {config}/{split}: {len(rows):,} rows from {len(files)} file(s)", flush=True)
    return rows


def first_user(conv):
    for m in conv or []:
        if m.get("role") == "user":
            return m.get("content") or ""
    return ""


def ok(text):
    return isinstance(text, str) and 20 <= len(text.strip()) <= 4000


def take_ru(rows, n, rng):
    by = defaultdict(list)
    for r in rows:
        if r.get("prompt_lang") == "ru":
            p = first_user(r.get("conversation"))
            if ok(p):
                by[r.get("cluster")].append(p)
    for v in by.values():
        rng.shuffle(v)
    out, keys = [], sorted(by, key=str)
    while len(out) < n and any(by.values()):
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    print(f"   ru: {len(out):,} prompts over {len(keys)} clusters", flush=True)
    return out


def take(rows, key, n, rng):
    vals = [r[key] for r in rows if ok(r.get(key))]
    rng.shuffle(vals)
    return vals[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ru", type=int, default=12000)
    ap.add_argument("--en", type=int, default=3000)
    ap.add_argument("--code", type=int, default=3000)
    ap.add_argument("--math", type=int, default=1000)
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--out", default=str(Path(os.environ.get("TRAIN_CACHE", Path.home() / ".cache/gb10-train")) / "dflash2"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    picked = {}
    if a.ru or a.eval:
        gm = read_parquet(*SOURCES["ru"], ["conversation", "prompt_lang", "cluster"])
        picked["ru"] = take_ru(gm, a.ru, rng)
    if a.en:
        picked["en"] = take(read_parquet(*SOURCES["en"], ["prompt"]), "prompt", a.en, rng)
    if a.code:
        picked["code"] = take(read_parquet(*SOURCES["code"], ["instruction"]), "instruction", a.code, rng)
    if a.math:
        picked["math"] = take(read_parquet(*SOURCES["math"], ["question"]), "question", a.math, rng)
    evalp = take_ru(read_parquet(*SOURCES["eval"], ["conversation", "prompt_lang", "cluster"]), a.eval, rng) \
        if a.eval else []

    seen, rows = set(evalp), []
    for src, prompts in picked.items():
        for n, p in enumerate(prompts):
            if p in seen:
                continue
            seen.add(p)
            rows.append({"id": f"{src}-{n:05d}", "source": SOURCES[src][0], "lang": "ru" if src == "ru" else "en",
                         "kind": src, "prompt": p})
    rng.shuffle(rows)
    with (out / "prompts.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "eval-ru.jsonl").open("w") as f:
        for n, p in enumerate(evalp):
            f.write(json.dumps({"id": f"eval-ru-{n:04d}", "source": SOURCES["eval"][0], "lang": "ru", "kind": "eval",
                                "prompt": p}, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for r in rows:
        counts[r["kind"]] += 1
    print(f"{len(rows):,} prompts ({dict(counts)}) -> {out / 'prompts.jsonl'}; {len(evalp)} held out -> "
          f"{out / 'eval-ru.jsonl'}")


if __name__ == "__main__":
    main()
