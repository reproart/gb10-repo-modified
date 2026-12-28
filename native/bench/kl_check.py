#!/usr/bin/env python3
"""How far a LoRA adapter moves the model on text that is not its task: the KL
divergence from the stock model to the adapter, teacher-forced on the same
windows of neutral text, both served by the same vLLM server.

    python3 bench/kl_check.py                  # every adapter /v1/models lists
    python3 bench/kl_check.py hooks --text my-notes.md --windows 12

Each window of text goes to /v1/completions twice, as the stock model and as the
adapter, with prompt_logprobs (the top --top-k log probabilities at every prompt
position, vLLM's; at most its --max-logprobs, 20 by default) and one token out.
The second half of each window is scored (the first half is context). Per
position, from the two top-k lists:

    KL >= sum over the stock model's listed tokens i of p_i (log p_i - log q_i)
          + P_rest log(P_rest / Q_rest)

(the log-sum inequality over "listed" and "the rest"). A token the adapter does
not list gets its k-th log probability, an upper bound on its own, and Q_rest is
1 minus the adapter's listed mass among those tokens, an upper bound too: every
piece is a lower bound of its true value, so the sum is a lower bound on the KL
(as Diffbot's KL numbers are). Also the top-1 agreement: the stock model's most
likely token is the adapter's too.

The bound is close when the top k hold most of the mass, as at most positions of
a language model; a change spread over the tail escapes it. So compare adapters,
and one adapter over its trainings, measured the same way (same --top-k); outside
numbers (others' full-vocabulary KL) are a rough guide only.

Sources: code (Python files of this repository), English (README.md), Russian
(MANUAL.md), and --text files. Reading:
  < 0.01 nats   the adapter hardly moves the model off its task (grumd0's rank-1
                abliteration adapter: 0.008 by its card; two engines on the same
                weights differ by ~0.006 on Inkling, Diffbot's card);
  0.01 - 0.05   noticeable: read the answers (bench/lora_check.py);
  > 0.05        it moves general text a lot: fewer steps, a lower rank, more
                general examples, or attention only.
A control (the stock model against itself, two requests) shows the server's own
noise; --no-control skips it.

vLLM only (SGLang's logprobs come through /generate). With speculative decoding
some vLLM builds refuse prompt_logprobs: start the server without the drafter
(../vllm-muse-glimmer: DRAFT=off). Endpoint and key: GB10_BASE_URL / GB10_API_KEY
(bench/common.py); GB10_MODEL is the stock model's id.
"""

import argparse
import json
import math
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path

import common  # bench/ is on the path: run as a script

ROOT = Path(__file__).resolve().parents[1]   # native/


def sources(window_chars, windows, extra=()):
    """{name: [text window, ...]}: `windows` windows spread over each source, each
    starting at a line."""
    code = "\n\n".join(p.read_text(errors="replace") for p in sorted((ROOT / "bench").glob("*.py"))
                       + sorted((ROOT / "train").glob("*.py")))
    texts = {"code": code, "en": (ROOT / "README.md").read_text(errors="replace"),
             "ru": (ROOT / "MANUAL.md").read_text(errors="replace")}
    for f in extra:
        texts[f"file:{Path(f).name}"] = Path(f).read_text(errors="replace")
    out = {}
    for name, t in texts.items():
        if len(t) <= window_chars:
            out[name] = [t] if t.strip() else []
            continue
        step = (len(t) - window_chars) / max(windows - 1, 1)
        wins = []
        for i in range(windows):
            s = int(i * step)
            s = t.find("\n", s) + 1 if s else 0   # from a line start
            w = t[s:s + window_chars]
            if w.strip():
                wins.append(w)
        out[name] = wins
    return out


def prompt_logprobs(model, text, k):
    """[{token id: (logprob, rank)}, ...], one per prompt position (the first, with
    no context, left out)."""
    body = {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": k}
    req = urllib.request.Request(f"{common.BASE_URL}/completions", json.dumps(body).encode(), common.HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            d = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:300]
        raise SystemExit(f"{model}: prompt_logprobs refused ({e.code}: {msg}). vLLM only; with a drafter some "
                         "builds refuse it (DRAFT=off); --top-k above the server's --max-logprobs too.") from None
    except (OSError, ValueError) as e:   # connection dropped, not JSON
        raise SystemExit(f"{model}: /v1/completions with prompt_logprobs failed ({e})") from None
    lp = d["choices"][0].get("prompt_logprobs")
    if not lp:
        raise SystemExit(f"{model}: no prompt_logprobs in the answer: not a vLLM server?")
    return [{t: (v["logprob"], v.get("rank", 0)) for t, v in pos.items()} for pos in lp[1:] if pos]


def position(p, q, k):
    """(KL lower bound, top-1 agrees) at one position from the two lists."""
    floor = min((lq for lq, r in q.values() if r and r <= k), default=min(lq for lq, _ in q.values()))
    kl, p_mass, q_known = 0.0, 0.0, 0.0
    for t, (lp, _) in p.items():
        pi = math.exp(lp)
        lq = q[t][0] if t in q else floor
        kl += pi * (lp - lq)
        p_mass += pi
        if t in q:
            q_known += math.exp(q[t][0])
    p_rest, q_rest = max(1.0 - p_mass, 0.0), max(1.0 - q_known, 1e-12)
    if p_rest > 1e-9:
        kl += p_rest * math.log(p_rest / q_rest)
    top_p = min(p.items(), key=lambda x: (x[1][1] or 10 ** 9, -x[1][0]))[0]
    top_q = min(q.items(), key=lambda x: (x[1][1] or 10 ** 9, -x[1][0]))[0]
    return max(kl, 0.0), top_p == top_q


def compare(base, other, wins, k):
    """Per-position KL lower bounds and top-1 agreements over the scored halves."""
    kls, agree = [], []
    for w in wins:
        p, q = prompt_logprobs(base, w, k), prompt_logprobs(other, w, k)
        if len(p) != len(q):
            raise SystemExit(f"{base} and {other} tokenized a window differently ({len(p)} / {len(q)} positions)")
        for i in range(len(p) // 2, len(p)):
            kl, same = position(p[i], q[i], k)
            kls.append(kl)
            agree.append(same)
    return kls, agree


def stats(kls, agree):
    if not kls:
        return {"kl": None, "kl_p95": None, "top1": None, "tokens": 0}
    s = sorted(kls)
    return {"kl": round(statistics.fmean(kls), 5), "kl_p95": round(s[int(0.95 * (len(s) - 1))], 4),
            "top1": round(sum(agree) / len(agree), 4), "tokens": len(kls)}


def verdict(kl):
    if kl is None:
        return ""
    return "hardly moves it" if kl < 0.01 else "noticeable" if kl < 0.05 else "moves it a lot"


def check(base, adapter, windows=8, window_chars=4000, k=20, extra=(), control=True, out=print):
    """{source: stats, ..., "all": stats, "control": stats}; prints a table through `out`."""
    srcs = sources(window_chars, windows, extra)
    res, all_kl, all_agree = {}, [], []
    out(f"KL({base} || {adapter}), lower bound, nats; top-{k} logprobs, second half of {windows} windows "
        f"of {window_chars} chars per source")
    out(f"   {'source':<14} {'KL':>8} {'p95':>8} {'top-1':>7} {'tokens':>7}")
    for name, wins in srcs.items():
        kls, agree = compare(base, adapter, wins, k)
        all_kl += kls
        all_agree += agree
        res[name] = stats(kls, agree)
        r = res[name]
        if r["tokens"]:
            out(f"   {name:<14} {r['kl']:>8.5f} {r['kl_p95']:>8.4f} {100 * r['top1']:>6.2f}% {r['tokens']:>7}")
    res["all"] = stats(all_kl, all_agree)
    r = res["all"]
    out(f"   {'all':<14} {r['kl']:>8.5f} {r['kl_p95']:>8.4f} {100 * r['top1']:>6.2f}% {r['tokens']:>7}   "
        f"{verdict(r['kl'])}")
    if control:
        wins = [w for ws in srcs.values() for w in ws[:2]]
        res["control"] = stats(*compare(base, base, wins, k))
        c = res["control"]
        out(f"   {'control':<14} {c['kl']:>8.5f} {c['kl_p95']:>8.4f} {100 * c['top1']:>6.2f}% {c['tokens']:>7}   "
            f"{base} against itself: the server's noise")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapters", nargs="*", help="default: every adapter /v1/models lists")
    ap.add_argument("--base", default=None, help="the stock model (default: GB10_MODEL / the adapters' parent)")
    ap.add_argument("--windows", type=int, default=8, help="windows per source")
    ap.add_argument("--window-chars", type=int, default=4000)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--text", action="append", default=[], help="another source file (repeatable)")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--json", help="write the numbers here")
    a = ap.parse_args()
    cards = json.loads(common._get(f"{common.BASE_URL}/models"))["data"]
    parents = {c["id"]: c.get("parent") for c in cards}
    adapters = a.adapters or [i for i, p in parents.items() if p]
    if not adapters:
        sys.exit("no adapters: /v1/models lists none with a parent (name them)")
    base = a.base or next((parents[x] for x in adapters if parents.get(x)), None) or common.MODEL
    res = {}
    for ad in adapters:
        res[ad] = check(base, ad, a.windows, a.window_chars, a.top_k, a.text, not a.no_control)
        print()
    if a.json:
        Path(a.json).write_text(json.dumps({"base": base, "adapters": res}, indent=1))
        print(f"-> {a.json}")


if __name__ == "__main__":
    main()
