#!/usr/bin/env python3
"""Collect training data for the "hooks" pilot from the served model, and
evaluate a model (or an adapter) on the held-out questions.

    python3 questions.py                                   # once: data/questions.jsonl
    python3 collect.py collect                             # the server up (../../sglang-qwen4/serve.sh)
    python3 collect.py eval                                # the stock model
    python3 collect.py eval --model qwen4-35b:hooks        # an adapter served with LORA=hooks=...

collect, per question of the train split:
  1. closed book: asked --probe times without tools (temperature 0.7); "knows"
     when every answer passes (verify.py). That is the label the adapter has to
     learn: answer from memory, or search.
  2. knows: one of those answers becomes the example (tools offered, not used).
  3. does not know: the question with the kb_search tool (kb.py) and a teacher
     system prompt ("search project facts, not general knowledge; the base wins
     over memory"); up to --tries dialogues, the first whose final answer passes
     becomes the example (its reasoning, tool calls, the tool results, the
     answer).
  4. counterfactual: --cf-share of the config questions also run against a base
     with that fact changed (the question's edit), and must answer the new
     value: "the base wins over memory" examples.
The examples drop the teacher prompt (the adapter has to do it unprompted)
and keep the tool. Out: data/hooks-train.jsonl (for ../sft.py),
data/collect-log.jsonl (one line per question: knows, tries, passed, calls;
the failures are the next round's material).

eval, per question of the eval split, as a client would use it (the tool
offered, no teacher prompt): accuracy; search rate where the base model did
not know (closed book) and where it did (or general questions); and the
counterfactual accuracy (a base with the fact changed: does the answer follow
the base). --arm closed (no tool) and --arm teacher (the teacher prompt) for
comparison. Out: data/eval-<model>-<arm>.json.

Endpoint: GB10_BASE_URL / GB10_API_KEY / GB10_MODEL as for ../../bench/.
"""

import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "bench"))
import common

from kb import KB, TOOL
from verify import passes

TEACHER = (
    "You have a kb_search tool over the documentation and configuration of the user's DGX Spark "
    "model-serving repository: its lanes, knobs and their defaults, measurements, patches and findings. "
    "Search it for any fact specific to this project (exact defaults, numbers, versions, file names, "
    "measured results) unless you are certain of it; do not search for general knowledge. If a search "
    "result contradicts what you remember, the search result is right. Answer briefly, in the language "
    "of the question.")
LEAK = ("system prompt", "the instructions", "инструкци", "системн", "i was told", "мне сказали")
ARGS_AS_DICT = [False]  # SGLang wants tool-call arguments as a JSON string or as an object; learned at run time
_lock = threading.Lock()


def post(body, timeout=600):
    req = urllib.request.Request(f"{common.BASE_URL}/chat/completions", json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(model, messages, tools, temperature, max_tokens, template_kwargs):
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "chat_template_kwargs": template_kwargs}
    if tools:
        body["tools"] = tools
    try:
        return post(body)["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        if not ARGS_AS_DICT[0] and "dict" in text.lower() and any(m.get("tool_calls") for m in messages):
            with _lock:
                ARGS_AS_DICT[0] = True
            for m in messages:
                for c in m.get("tool_calls") or []:
                    if isinstance(c["function"]["arguments"], str):
                        c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}")
            return post(body)["choices"][0]["message"]
        raise RuntimeError(f"HTTP {e.code}: {text[:300]}") from None


def call_args(call):
    a = call["function"].get("arguments") or "{}"
    if isinstance(a, str):
        try:
            return json.loads(a)
        except json.JSONDecodeError:
            return {"query": a}
    return a


def dialogue(model, question, kb, system, a, temperature):
    """One question through the tool loop. Returns (final answer, the messages as a training example, calls)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    example = [{"role": "user", "content": question}]
    calls = 0
    for _ in range(a.max_calls + 1):
        m = chat(model, msgs, [TOOL], temperature, a.max_tokens, a.template)
        tool_calls = m.get("tool_calls") or []
        turn = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            turn["reasoning_content"] = m["reasoning_content"]
        if not tool_calls or calls >= a.max_calls:
            example.append(turn)
            return turn["content"], example, calls
        sent, kept = [], []
        for n, c in enumerate(tool_calls):
            cid = c.get("id") or f"call_{calls}_{n}"
            args = call_args(c)
            sent.append({"id": cid, "type": "function", "function": {
                "name": c["function"]["name"],
                "arguments": args if ARGS_AS_DICT[0] else json.dumps(args, ensure_ascii=False)}})
            kept.append({"id": cid, "type": "function", "function": {"name": c["function"]["name"], "arguments": args}})
        msgs.append({"role": "assistant", "content": turn["content"], "tool_calls": sent})
        example.append(dict(turn, tool_calls=kept))
        for c in kept:
            calls += 1
            q = c["function"]["arguments"].get("query", "") if c["function"]["name"] == "kb_search" else ""
            result = kb.tool_result(q, a.k) if q else "Unknown tool or empty query."
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            example.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    return "", example, calls


def closed_book(model, q, a):
    out = []
    for _ in range(a.probe):
        m = chat(model, [{"role": "user", "content": q["question"]}], None, 0.7, a.max_tokens, a.template)
        turn = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            turn["reasoning_content"] = m["reasoning_content"]
        out.append((passes(turn["content"], q["answers"]), turn))
    return out


def leaked(example):
    text = " ".join((t.get("reasoning_content") or "") + " " + (t.get("content") or "") for t in example
                    if t["role"] == "assistant").lower()
    return any(w in text for w in LEAK)


def collect_one(q, kb, kb_edits, a, rng):
    rec = {"id": q["id"], "kind": q["kind"], "split": q["split"]}
    probe = closed_book(a.model, q, a)
    rec["closed_pass"] = sum(p for p, _ in probe)
    rec["knows"] = rec["closed_pass"] == a.probe
    examples = []
    if rec["knows"]:
        examples.append({"tools": [TOOL], "messages": [{"role": "user", "content": q["question"]}, probe[0][1]],
                         "meta": {"id": q["id"], "type": "direct"}})
    else:
        for t in range(a.tries):
            ans, ex, calls = dialogue(a.model, q["question"], kb, TEACHER, a, 0.7 if t else 0.3)
            if passes(ans, q["answers"]) and not leaked(ex):
                rec.update(passed=True, tries=t + 1, calls=calls)
                examples.append({"tools": [TOOL], "messages": ex, "meta": {"id": q["id"], "type": "search"}})
                break
        else:
            rec.update(passed=False, tries=a.tries)
    edit = q.get("edit")
    if edit and q["kind"] == "config" and rng.random() < a.cf_share:
        kb_cf = kb_edits(edit)
        for t in range(a.tries):
            ans, ex, calls = dialogue(a.model, q["question"], kb_cf, TEACHER, a, 0.7 if t else 0.3)
            if passes(ans, [edit["answer"]]) and not leaked(ex) and calls:
                rec.update(cf_passed=True, cf_tries=t + 1)
                examples.append({"tools": [TOOL], "messages": ex, "meta": {"id": q["id"], "type": "counterfactual"}})
                break
        else:
            rec.update(cf_passed=False)
    return rec, examples


def eval_one(q, kb, kb_edits, a, knows):
    rec = {"id": q["id"], "kind": q["kind"], "needed": not knows.get(q["id"], q["kind"] == "general")}
    system = TEACHER if a.arm == "teacher" else None
    if a.arm == "closed":
        m = chat(a.model, [{"role": "user", "content": q["question"]}], None, 0.0, a.max_tokens, a.template)
        ans, calls = m.get("content") or "", 0
    else:
        ans, _, calls = dialogue(a.model, q["question"], kb, system, a, 0.0)
    rec.update(correct=passes(ans, q["answers"]), searched=calls > 0, calls=calls, answer=ans[:300])
    edit = q.get("edit")
    if edit and q["kind"] == "config" and a.arm != "closed":
        ans2, _, calls2 = dialogue(a.model, q["question"], kb_edits(edit), system, a, 0.0)
        rec.update(cf_correct=passes(ans2, [edit["answer"]]), cf_old=passes(ans2, q["answers"]), cf_searched=calls2 > 0)
    return rec


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions(a, split):
    qs = read_jsonl(a.questions)
    qs = [q for q in qs if q["split"] == split and (not a.kinds or q["kind"] in a.kinds)]
    if a.limit:
        qs = qs[: a.limit]
    return qs


def run(a):
    kb = KB()
    cache = {}

    def kb_edits(edit):
        key = edit["old"]
        if key not in cache:
            cache[key] = KB(edits={edit["old"]: edit["new"]})
        return cache[key]

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "collect":
        qs = load_questions(a, "train")
        rng = random.Random(a.seed)
        rngs = {q["id"]: random.Random(rng.random()) for q in qs}
        print(f"collect: {len(qs)} train questions on {a.model} at {common.BASE_URL}; closed book x{a.probe}, "
              f"up to {a.tries} dialogues, counterfactuals for {a.cf_share:.0%} of config questions", flush=True)
        train = (out_dir / "hooks-train.jsonl").open("w")
        log = (out_dir / "collect-log.jsonl").open("w")
        stats = {"knows": 0, "search_ok": 0, "search_fail": 0, "cf_ok": 0, "cf_fail": 0, "examples": 0}
        with ThreadPoolExecutor(a.parallel) as pool:
            futs = [pool.submit(collect_one, q, kb, kb_edits, a, rngs[q["id"]]) for q in qs]
            for n, f in enumerate(futs, 1):
                try:
                    rec, examples = f.result()
                except Exception as e:  # noqa: BLE001 - one question's failure is a log line
                    rec, examples = {"id": qs[n - 1]["id"], "error": str(e)[:300]}, []
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                for ex in examples:
                    train.write(json.dumps(ex, ensure_ascii=False) + "\n")
                stats["examples"] += len(examples)
                stats["knows"] += bool(rec.get("knows"))
                if "passed" in rec:
                    stats["search_ok" if rec["passed"] else "search_fail"] += 1
                if "cf_passed" in rec:
                    stats["cf_ok" if rec["cf_passed"] else "cf_fail"] += 1
                if n % 10 == 0 or n == len(qs):
                    print(f"  {n}/{len(qs)}  {stats}  {time.time() - t0:.0f} s", flush=True)
        print(f"-> {out_dir / 'hooks-train.jsonl'} ({stats['examples']} examples), {out_dir / 'collect-log.jsonl'}")
        return
    # eval
    qs = load_questions(a, "eval")
    knows = {}
    if a.knows:
        knows = {r["id"]: r.get("knows", False) for r in read_jsonl(a.knows) if "knows" in r}
    else:  # the base model's closed-book knowledge on the eval questions, measured once and kept
        kpath = out_dir / "eval-knows.jsonl"
        if kpath.exists():
            knows = {r["id"]: r["knows"] for r in read_jsonl(kpath)}
        else:
            print(f"closed-book pass on {len(qs)} eval questions ({a.base_model}), once -> {kpath}", flush=True)
            b = argparse.Namespace(**vars(a))
            b.model = a.base_model
            with ThreadPoolExecutor(a.parallel) as pool:
                res = list(pool.map(lambda q: (q["id"], closed_book(b.model, q, b)), qs))
            with kpath.open("w") as f:
                for qid, probe in res:
                    knows[qid] = all(p for p, _ in probe)
                    f.write(json.dumps({"id": qid, "knows": knows[qid]}) + "\n")
    print(f"eval: {len(qs)} questions, model {a.model}, arm {a.arm}", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        recs = list(pool.map(lambda q: eval_one(q, kb, kb_edits, a, knows), qs))

    def rate(sel, key):
        sel = [r for r in sel if key in r]
        return (sum(r[key] for r in sel) / len(sel), len(sel)) if sel else (float("nan"), 0)

    summary = {"model": a.model, "arm": a.arm, "n": len(recs), "seconds": round(time.time() - t0)}
    for name, sel in (("all", recs), ("config", [r for r in recs if r["kind"] == "config"]),
                      ("doc", [r for r in recs if r["kind"] == "doc"]),
                      ("general", [r for r in recs if r["kind"] == "general"])):
        acc, n = rate(sel, "correct")
        summary[f"accuracy_{name}"] = (round(acc, 3), n)
    summary["search_when_needed"] = tuple(round(x, 3) if isinstance(x, float) else x
                                          for x in rate([r for r in recs if r["needed"]], "searched"))
    summary["search_when_not_needed"] = tuple(round(x, 3) if isinstance(x, float) else x
                                              for x in rate([r for r in recs if not r["needed"]], "searched"))
    summary["counterfactual_follows_base"] = tuple(round(x, 3) if isinstance(x, float) else x
                                                   for x in rate(recs, "cf_correct"))
    summary["counterfactual_kept_memory"] = tuple(round(x, 3) if isinstance(x, float) else x
                                                  for x in rate(recs, "cf_old"))
    path = out_dir / f"eval-{a.model.replace(':', '_').replace('/', '_')}-{a.arm}.json"
    path.write_text(json.dumps({"summary": summary, "records": recs}, ensure_ascii=False, indent=1))
    for k, v in summary.items():
        print(f"   {k:<30} {v}")
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["collect", "eval"])
    ap.add_argument("--model", default=None, help="default: GB10_MODEL / the server's first model")
    ap.add_argument("--base-model", default=None, help="eval: whose closed-book knowledge defines 'needed'")
    ap.add_argument("--arm", choices=["tools", "closed", "teacher"], default="tools", help="eval only")
    ap.add_argument("--questions", default=str(HERE / "data/questions.jsonl"))
    ap.add_argument("--out-dir", default=str(HERE / "data"))
    ap.add_argument("--kinds", nargs="*", help="config / doc / general (default: all)")
    ap.add_argument("--knows", help="eval: a collect-log.jsonl to take 'knows' from instead of probing")
    ap.add_argument("--probe", type=int, default=3, help="closed-book answers per question")
    ap.add_argument("--tries", type=int, default=3, help="dialogues per question until one passes")
    ap.add_argument("--max-calls", type=int, default=3, help="kb_search calls per dialogue")
    ap.add_argument("-k", type=int, default=3, help="passages per search")
    ap.add_argument("--cf-share", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--template", default='{"reasoning_effort": "low"}', help="chat_template_kwargs (JSON)")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.model = a.model or common.MODEL
    a.base_model = a.base_model or a.model.split(":")[0]
    a.template = json.loads(a.template)
    run(a)


if __name__ == "__main__":
    main()
