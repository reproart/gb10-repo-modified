#!/usr/bin/env python3
"""kl_check.py's arithmetic, no server: on random distributions (a vocabulary
of 400), the per-position KL from two top-k lists equals the true KL when the
lists hold every token, and is never above it when they hold only the top k;
top-1 agreement; the windows of the sources.

    python3 bench/test_kl_check.py
"""
import math
import os
import random
import sys

os.environ.setdefault("GB10_BASE_URL", "http://127.0.0.1:9/v1")   # nothing is asked of a server
os.environ.setdefault("GB10_MODEL", "stub")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kl_check  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {detail}"))
    if not ok:
        FAILED.append(name)


def dist(rng, n, temp):
    w = [math.exp(rng.gauss(0, temp)) for _ in range(n)]
    s = sum(w)
    return [x / s for x in w]


def listed(p, k, actual):
    """vLLM's shape: the top k as {token: (logprob, rank)}, plus the prompt's own token with its rank."""
    order = sorted(range(len(p)), key=lambda i: -p[i])
    rank = {t: r + 1 for r, t in enumerate(order)}
    keep = set(order[:k]) | {actual}
    return {str(t): (math.log(p[t]), rank[t]) for t in keep}


rng = random.Random(7)
worst, exact_err, n = 0.0, 0.0, 0
for trial in range(300):
    V = 400
    p = dist(rng, V, rng.choice([0.5, 1.5, 3.0]))
    q = p if trial % 10 == 0 else dist(rng, V, rng.choice([0.5, 1.5, 3.0]))
    if trial % 3 == 0:   # an adapter close to the base
        q = [0.9 * a + 0.1 * b for a, b in zip(p, dist(rng, V, 2.0))]
    true = sum(a * math.log(a / b) for a, b in zip(p, q))
    actual = rng.randrange(V)
    full, _ = kl_check.position(listed(p, V, actual), listed(q, V, actual), V)
    exact_err = max(exact_err, abs(full - true))
    for k in (1, 5, 20):
        lb, _ = kl_check.position(listed(p, k, actual), listed(q, k, actual), k)
        worst = max(worst, lb - true)
        n += 1
check("every token listed: the true KL", exact_err < 1e-9, exact_err)
check(f"top 1 / 5 / 20 listed ({n} cases): never above the true KL", worst < 1e-9, worst)
same = {"1": (math.log(0.6), 1), "2": (math.log(0.3), 2)}
other = {"1": (math.log(0.3), 2), "2": (math.log(0.6), 1)}
check("top-1: the same token agrees, a swapped pair does not",
      kl_check.position(same, same, 2) == (0.0, True) and kl_check.position(same, other, 2)[1] is False)
src = kl_check.sources(4000, 8)
check("sources: code, English and Russian windows from this repository, each from a line start",
      set(src) == {"code", "en", "ru"} and all(len(w) == 8 for w in src.values())
      and any("\u0430" <= c <= "\u044f" for c in src["ru"][3]), {k: len(v) for k, v in src.items()})
s = kl_check.stats([0.0, 0.02, 0.04, 0.1], [True, True, False, True])
check("stats: mean, p95, top-1 share", s == {"kl": 0.04, "kl_p95": 0.04, "top1": 0.75, "tokens": 4}, s)
print("FAILED: " + ", ".join(FAILED) if FAILED else "all ok")
sys.exit(1 if FAILED else 0)
