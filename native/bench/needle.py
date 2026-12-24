#!/usr/bin/env python3
"""Long-context retrieval: facts hidden at known depths of one long prompt.

    python3 bench/needle.py                      # ~250K tokens, 8 facts, thinking off
    python3 bench/needle.py --ctx 120000 --needles 12

The point is the KV cache's precision at length (KV_DTYPE=bf16 against fp8_e4m3,
the same seed on both): a cache that rounds too hard loses facts deep in the
prompt first. longctx.py measures prefill and capacity; its prompts only ask
for "OK", so they say nothing about what the model still sees.

The haystack is Zipf-drawn pseudo-words (common._VOCAB): nothing in it resembles
a fact, so a hit is retrieval, not a guess. Each fact is a line "warehouse
<name>: access code <5 digits>" at an even depth from 5% to 95%; the question
at the end asks for every code. A fact counts when its code appears on the same
line as its name. The seed (printed; --seed repeats it) is the prompt's first
text, so the prefix cache cannot serve a second run with another seed.

Env: GB10_BASE_URL / GB10_MODEL / GB10_API_KEY, see bench/common.py.
"""
import argparse
import json
import random
import sys
import time
import urllib.request

import common

NAMES = ["Amber", "Basalt", "Cedar", "Delta", "Ember", "Falcon", "Granite", "Harbor", "Iris",
         "Juniper", "Kestrel", "Lantern", "Meadow", "Nimbus", "Orchid", "Pioneer", "Quartz",
         "Raven", "Summit", "Tundra", "Umber", "Vertex", "Willow", "Zephyr"]


def build(seed, ctx, needles):
    rng = random.Random(seed)
    words = int(ctx / common.calibrate())
    body = rng.choices(common._VOCAB, cum_weights=common._ZIPF_CUM, k=words)
    facts = []
    for i, name in enumerate(rng.sample(NAMES, needles)):
        depth = 0.05 + 0.9 * i / max(1, needles - 1)
        code = str(rng.randrange(10000, 100000))
        facts.append((depth, name, code))
    # Insert from the end so earlier positions stay valid.
    for depth, name, code in sorted(facts, reverse=True):
        body.insert(int(depth * len(body)), f"\n\nWarehouse {name}: access code {code}.\n\n")
    question = ("The text above contains several lines of the form \"Warehouse NAME: access code "
                "NUMBER\". List every one of them, one per line, as \"NAME: NUMBER\", in the order "
                "they appear. Nothing else.")
    prompt = f"Archive {seed}. Below is a log excerpt.\n\n{' '.join(body)}\n\n{question}"
    return prompt, facts


def ask(prompt, max_tokens, thinking):
    kwargs = {"enable_thinking": thinking}
    kwargs.update(common.TEMPLATE_KWARGS)
    body = {"model": common.MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": kwargs}
    t0 = time.perf_counter()
    req = urllib.request.Request(common.CHAT_URL, json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=7200) as resp:
        d = json.loads(resp.read())
    msg = d["choices"][0]["message"]
    return time.perf_counter() - t0, d.get("usage") or {}, msg.get("content") or "", d["choices"][0].get("finish_reason")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx", type=int, default=250000, help="approximate prompt tokens (default 250000)")
    ap.add_argument("--needles", type=int, default=8, help=f"facts to hide, 1-{len(NAMES)} (default 8)")
    ap.add_argument("--seed", type=int, default=None, help="default: from the clock (printed)")
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--thinking", action="store_true", help="thinking on (default off)")
    a = ap.parse_args()
    if not 1 <= a.needles <= len(NAMES):
        sys.exit(f"--needles must be 1-{len(NAMES)}")
    seed = a.seed if a.seed is not None else int(time.time()) % 1000000
    prompt, facts = build(seed, a.ctx, a.needles)
    print(f"needle: {common.MODEL} at {common.BASE_URL}, seed {seed}, ~{a.ctx} tokens asked, "
          f"{a.needles} facts, thinking {'on' if a.thinking else 'off'}", flush=True)
    secs, usage, answer, finish = ask(prompt, a.max_tokens, a.thinking)
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    hits = 0
    print(f"prompt {usage.get('prompt_tokens', '?')} tokens, {secs:.1f} s end to end, finish {finish}")
    for depth, name, code in facts:
        ok = any(name.lower() in ln.lower() and code in ln for ln in lines)
        wrong = [ln for ln in lines if name.lower() in ln.lower() and code not in ln]
        hits += ok
        note = "" if ok else (f"  answered {wrong[0][:60]!r}" if wrong else "  missing")
        print(f"  {depth:5.0%}  {name:<9} {code}  {'ok' if ok else 'LOST'}{note}")
    print(f"recalled {hits}/{len(facts)}")
    if hits < len(facts):
        print("answer:\n" + answer[:2000])
    return 0 if hits == len(facts) else 1


if __name__ == "__main__":
    sys.exit(main())
