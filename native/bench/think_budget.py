#!/usr/bin/env python3
"""Per-request thinking budgets: does the server cut the reasoning where asked?

    python3 bench/think_budget.py
    python3 bench/think_budget.py --budgets none 4096 1024 256 0 --effort medium

Each budget goes as SGLang's "custom_params": {"thinking_budget": N} (enforced
only with --enable-strict-thinking: STRICT_THINKING=1 in ../sglang-qwen4/ and
../models/qwen4-35b.sh, the default). For every budget and problem it prints
the reasoning tokens (usage), whether they stayed within the budget, whether an
answer still came after the cut, and whether it is right. "none" sends no
budget: the model's own length, the reference.

Problems with one checkable answer, small enough to solve without thinking
sometimes, worth thinking for: what a budget costs shows in the right column.

Env: GB10_BASE_URL / GB10_MODEL / GB10_API_KEY, see bench/common.py.
"""
import argparse
import json
import re
import sys
import time
import urllib.request

import common

PROBLEMS = [
    ("count", ("How many integers from 1 to 1000 are divisible by 3 or by 5 but not by 15? "
               "End with a line \"ANSWER: <number>\"."), "401"),
    ("train", ("A train leaves at 9:40, covers 255 km at 85 km/h, stops for 25 minutes, then "
               "covers 120 km at 80 km/h. When does it arrive? End with a line \"ANSWER: HH:MM\"."), "14:35"),
    ("factorial", ("Найди наименьшее натуральное n, при котором n! делится на 2^20. "
                   "В конце напиши строку \"ANSWER: <число>\"."), "24"),
]
SLACK = 16   # the closing think tag and a few tokens of the cut itself


def reasoning_tokens(usage):
    det = usage.get("completion_tokens_details") or {}
    for v in (det.get("reasoning_tokens"), usage.get("reasoning_tokens")):
        if isinstance(v, int):
            return v
    return None


def ask(prompt, budget, max_tokens, effort):
    kwargs = {"enable_thinking": True}
    if effort:
        kwargs["reasoning_effort"] = effort
    kwargs.update(common.TEMPLATE_KWARGS)
    body = {"model": common.MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": kwargs}
    if budget is not None:
        body["custom_params"] = {"thinking_budget": budget}
    t0 = time.perf_counter()
    req = urllib.request.Request(common.CHAT_URL, json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=3600) as resp:
        d = json.loads(resp.read())
    ch = d["choices"][0]
    msg = ch["message"]
    return {"secs": time.perf_counter() - t0, "usage": d.get("usage") or {},
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish": ch.get("finish_reason")}


def answer_of(text):
    m = re.findall(r"ANSWER:\s*\**\s*([0-9]{1,2}:[0-9]{2}|[0-9]+)", text)
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budgets", nargs="+", default=["none", "2048", "512", "128", "0"])
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--effort", default=None, help="the template's reasoning_effort (default: its own)")
    a = ap.parse_args()
    try:
        budgets = [None if b == "none" else int(b) for b in a.budgets]
    except ValueError:
        sys.exit("--budgets: integers or 'none'")
    print(f"think_budget: {common.MODEL} at {common.BASE_URL}, effort {a.effort or 'template default'}", flush=True)
    print(f"{'budget':>7} {'problem':<10} {'think':>6} {'answer':>6} {'within':>7} {'answered':>9} {'right':>6} {'s':>6}")
    over = unanswered = 0
    unknown = False
    for b in budgets:
        for name, prompt, expect in PROBLEMS:
            r = ask(prompt, b, a.max_tokens, a.effort)
            think = reasoning_tokens(r["usage"])
            total = r["usage"].get("completion_tokens", 0)
            got = answer_of(r["content"])
            if think is None:
                unknown = True
                within = "?"
            elif b is None:
                within = "-"
            else:
                within = "yes" if think <= b + SLACK else "OVER"
                over += within == "OVER"
            answered = "yes" if r["content"].strip() else ("cut" if r["finish"] == "length" else "NO")
            unanswered += answered != "yes"
            right = "-" if got is None else ("yes" if got == expect else f"{got}")
            print(f"{'none' if b is None else b:>7} {name:<10} {think if think is not None else '?':>6} "
                  f"{total - (think or 0):>6} {within:>7} {answered:>9} {right:>6} {r['secs']:6.1f}", flush=True)
    if unknown:
        print("the server's usage carries no reasoning_tokens: \"think\" unknown; "
              "compare the reasoning lengths by hand", file=sys.stderr)
    print(f"over budget: {over}, without an answer: {unanswered}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
