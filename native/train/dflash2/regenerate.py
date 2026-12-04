#!/usr/bin/env python3
"""The target writes the answers the draft learns from: every prompt of
prompts.jsonl through the served Qwen4, saved as SpecForge's conversations.

    python3 regenerate.py --limit 50          # a trial: speed, and a look at the answers
    python3 regenerate.py                     # all of it; rerun to continue after a stop

A draft has to predict what this target writes, so the training answers come
from the target itself (SpecForge's regeneration). Per prompt (fixed by a hash
of its id): --thinking-share of them with thinking on at low effort (the
reasoning kept as reasoning_content), the rest with thinking off; temperature
0.7, up to --max-tokens. Out: TRAIN_CACHE/dflash2/regen.jsonl, one
{"id", "conversations": [{"role": "user", ...}, {"role": "assistant", "content",
"reasoning_content"?}], "meta": {...}} a line; answers cut at --max-tokens are
kept (still the target's text) and marked. Errors are logged and retried on
the next run.

Endpoint: GB10_BASE_URL / GB10_API_KEY / GB10_MODEL as for ../../bench/.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import common

CACHE = Path(os.environ.get("TRAIN_CACHE", Path.home() / ".cache/gb10-train")) / "dflash2"


def ask(prompt, thinking, a):
    kwargs = {"reasoning_effort": "low"} if thinking else {"enable_thinking": False}
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "temperature": a.temperature,
            "top_p": 0.95, "max_tokens": a.max_tokens, "chat_template_kwargs": kwargs}
    req = urllib.request.Request(f"{common.BASE_URL}/chat/completions", json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    c = d["choices"][0]
    return c["message"], c.get("finish_reason"), (d.get("usage") or {}).get("completion_tokens", 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", default=str(CACHE / "prompts.jsonl"))
    ap.add_argument("--out", default=str(CACHE / "regen.jsonl"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--thinking-share", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--parallel", type=int, default=32)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    a.model = a.model or common.MODEL

    with open(a.prompts) as f:
        prompts = [json.loads(line) for line in f if line.strip()]
    if a.limit:
        prompts = prompts[: a.limit]
    out = Path(a.out)
    done = set()
    if out.exists():
        with out.open() as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"{len(prompts):,} prompts, {len(done):,} already done, {len(todo):,} to go; {a.model} at "
          f"{common.BASE_URL}, {a.parallel} at a time, thinking on for {a.thinking_share:.0%}", flush=True)
    lock = threading.Lock()
    stats = {"done": 0, "tokens": 0, "cut": 0, "errors": 0}
    t0 = time.time()

    def one(p):
        thinking = int(hashlib.sha1(p["id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < a.thinking_share
        msg, finish, ntok = ask(p["prompt"], thinking, a)
        turn = {"role": "assistant", "content": msg.get("content") or ""}
        if thinking and msg.get("reasoning_content"):
            turn["reasoning_content"] = msg["reasoning_content"]
        return {"id": p["id"], "conversations": [{"role": "user", "content": p["prompt"]}, turn],
                "meta": {"kind": p.get("kind"), "lang": p.get("lang"), "thinking": thinking, "finish": finish,
                         "tokens": ntok}}

    with out.open("a") as f, ThreadPoolExecutor(a.parallel) as pool:
        futs = {pool.submit(one, p): p for p in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as e:
                with lock:
                    stats["errors"] += 1
                print(f"   {futs[fut]['id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                stats["done"] += 1
                stats["tokens"] += rec["meta"]["tokens"]
                stats["cut"] += rec["meta"]["finish"] == "length"
            if n % 50 == 0 or n == len(todo):
                el = time.time() - t0
                rate = stats["tokens"] / el if el else 0
                left = (len(todo) - n) * (stats["tokens"] / max(stats["done"], 1)) / rate / 3600 if rate else 0
                print(f"   {n:,}/{len(todo):,}  {stats['tokens']:,} tokens, {rate:,.0f} tok/s, {stats['cut']} cut at "
                      f"{a.max_tokens}, {stats['errors']} errors, ~{left:.1f} h left", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
