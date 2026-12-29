#!/usr/bin/env python3
"""Collect training data for the "hooks" pilot from the served model, and
evaluate a model (or an adapter) on the held-out questions.

    python3 questions.py                                   # once: data/questions.jsonl
    python3 collect.py collect                             # the server up (../../sglang-qwen4/serve.sh,
                                                           #   or ../../vllm-muse-glimmer/serve.sh)
    python3 collect.py eval                                # the stock model
    python3 collect.py eval --model qwen4-35b:hooks        # an adapter served with LORA=hooks=... (SGLang)
    python3 collect.py eval --model hooks                  # an adapter served with LORAS=hooks=... (vLLM)

collect, per question of the train split:
  1. closed book: asked --probe times without tools (temperature 0.7); "knows"
     when every answer passes (verify.py). That is the label the adapter has to
     learn: answer from memory, or search.
  2. knows, and a general question: one of those answers becomes the example
     (tools offered, not used). A project fact goes on to 3 whether known or
     not (--direct general, the default): a remembered value is a guess the
     base may have moved on from (the repository's defaults change; the trap
     answers did twice in a month), so the adapter learns to check every
     project fact and to skip only general knowledge. --direct all: any known
     question becomes a direct example (the first pilot's rule).
  3. does not know, or a project fact: the question with the kb_search tool (kb.py) and a teacher
     system prompt ("search project facts, not general knowledge; the base wins
     over memory"); up to --tries dialogues, the first whose final answer passes
     becomes the example (its reasoning, tool calls, the tool results, the
     answer).
  4. counterfactual: --cf-share of the config questions also run against a base
     with that fact changed (the question's edit), and must answer the new
     value: "the base wins over memory" examples.
The examples drop the teacher prompt (the adapter has to do it unprompted)
and keep the tool and the chat_template_kwargs they were made with (--template).
Every assistant turn keeps its reasoning, and the dialogue sends it back with
each tool call, so the model works in the context it is trained in. Out:
data/hooks-train-<model>.jsonl (for ../sft.py), data/collect-log-<model>.jsonl
(one line per question: knows, tries, passed, calls; the failures are the next
round's material).

eval, per question of the eval split, as a client would use it (the tool
offered, no teacher prompt): accuracy; search rate where the base model did
not know (closed book) and where it did (or general questions); and the
counterfactual accuracy (a base with the fact changed: does the answer follow
the base). --arm closed (no tool) and --arm teacher (the teacher prompt) for
comparison. "Did not know" is the stock model's closed book (the adapter's
parent on vLLM, the part before ":" on SGLang, or --base-model), probed once
and kept in data/eval-knows-<stock model>.jsonl. Then, for an adapter, the KL check of
../../bench/kl_check.py (vLLM; --no-kl skips it): KL from the stock model to the adapter on neutral
text (code, English, Russian), top-1 agreement and the server's own noise, as kl_to_base, top1_with_base
and kl_noise in the summary. Out: data/eval-<model>-<arm>.json.

--kb notes: the same over the user's notes library (../notes/: the shared-notes tools search_notes and
read_note, the library copy at NOTES_DIR, questions from ../notes/questions.py). Every example and every eval
dialogue carries the protocol's system block, as the clients send it; the teacher adds its hints to it. Kinds:
note (always searched; a number's counterfactual: the note changed) and general. Files go to NOTES_DATA
(~/.cache/gb10-train/notes/data) as notes-train-<model>.jsonl and the rest, not into the repository.

Endpoint: GB10_BASE_URL / GB10_API_KEY / GB10_MODEL as for ../../bench/.
"""

import argparse
import json
import os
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
FINAL = ("No more searches: answer now from what you found; if it is not there, say what you found "
         "and that the exact value is not in the knowledge base.")
NOTES_TEACHER = (
    "Answer every question about the user, their projects, devices, people, plans or decisions from the notes: "
    "search before answering, even when you think you know, and read the note when the found part is not enough. "
    "Do not search for general knowledge. If the notes contradict what you remember, the notes are right. Answer "
    "briefly, in the language of the question, and say which note the answer comes from.")
NOTES_FINAL = ("No more searches: answer now from what you found; if the notes do not have it, say so.")
LEAK = ("system prompt", "the instructions", "инструкци", "системн", "i was told", "мне сказали")
ARGS_AS_DICT = [False]  # SGLang wants tool-call arguments as a JSON string or as an object; learned at run time
# Set once the server refuses chat_template_kwargs (vLLM's Mistral tokenizer path, ../../vllm-nemochonk*/): from then on
# every request goes without them, their reasoning_effort at the top level (plain()).
NO_TEMPLATE_KWARGS = [False]
# --system-extra: text added after the protocol's system block (an eval of a candidate wording, not the protocol)
SYSTEM_EXTRA = [""]
# --system: a whole system block instead of the protocol's (a wording to compare with it, eval only)
SYSTEM_OVERRIDE = [""]
# What vLLM's Mistral path takes (low / high / max: thinking cannot be switched off there), for each effort name
MISTRAL_EFFORT = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max",
                  "max": "max"}
_lock = threading.Lock()


class HooksBackend:
    """kb_search over this repository (kb.py): the hooks pilot."""

    name = "hooks"
    system = None  # the client sends no system prompt
    teacher = TEACHER
    final = FINAL
    cf_kinds = ("config",)

    def __init__(self, k=3, kb=None):
        self.k = k
        self.kb = kb or KB()
        self.tools = [TOOL]
        self._edited = {}

    def call(self, name, args):
        q = args.get("query", "") if name == "kb_search" else ""
        return self.kb.tool_result(q, self.k) if q else "Unknown tool or empty query."

    def edited(self, edit):
        if edit["old"] not in self._edited:
            self._edited[edit["old"]] = HooksBackend(self.k, KB(edits={edit["old"]: edit["new"]}))
        return self._edited[edit["old"]]


class NotesBackend:
    """search_notes / read_note over the user's notes library (../notes/)."""

    name = "notes"
    final = NOTES_FINAL
    cf_kinds = ("note",)

    def __init__(self, lib=None):
        sys.path.insert(0, str(HERE.parent / "notes"))
        import library
        import potion
        import protocol

        self.lib = lib if lib is not None else library.Library(model=potion.load())
        self.tools = protocol.TOOLS
        self.system = (SYSTEM_OVERRIDE[0] or protocol.SYSTEM) + (f"\n\n{SYSTEM_EXTRA[0]}" if SYSTEM_EXTRA[0] else "")
        self.teacher = self.system + "\n\n" + NOTES_TEACHER
        self._edited = {}

    def call(self, name, args):
        return self.lib.call(name, args)

    def edited(self, edit):
        key = (edit["note"], edit["old"], edit["new"])
        if key not in self._edited:
            self._edited[key] = NotesBackend(self.lib.edited(edit["note"], edit["old"], edit["new"]))
        return self._edited[key]


def post(body, timeout=600):
    req = urllib.request.Request(f"{common.BASE_URL}/chat/completions", json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def plain(body):
    """body for a server whose chat path takes no chat_template_kwargs: their reasoning_effort at the top level, as
    the Mistral path names it (enable_thinking false or no effort: low, the shortest it has)."""
    kw = body.get("chat_template_kwargs") or {}
    b = {k: v for k, v in body.items() if k != "chat_template_kwargs"}
    b["reasoning_effort"] = MISTRAL_EFFORT.get(str(kw.get("reasoning_effort") or "low"), "low")
    return b


def chat(model, messages, tools, temperature, max_tokens, template_kwargs, tool_choice=None):
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "chat_template_kwargs": template_kwargs}
    if tools:
        body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    if NO_TEMPLATE_KWARGS[0]:
        body = plain(body)
    try:
        return post(body)["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        # (another thread may have learned it while this request was out: it went with them, and goes again without)
        if "chat_template_kwargs" in body and "chat_template" in text and "not supported" in text:
            with _lock:
                if not NO_TEMPLATE_KWARGS[0]:
                    print("note: the server refuses chat_template_kwargs (" + text[:120].replace("\n", " ") + "); "
                          "every request goes without them, reasoning_effort at the top level "
                          f"({plain(body)['reasoning_effort']})", file=sys.stderr, flush=True)
                NO_TEMPLATE_KWARGS[0] = True
            return chat(model, messages, tools, temperature, max_tokens, template_kwargs, tool_choice)
        if not ARGS_AS_DICT[0] and "dict" in text.lower() and any(m.get("tool_calls") for m in messages):
            with _lock:
                ARGS_AS_DICT[0] = True
            for m in messages:
                for c in m.get("tool_calls") or []:
                    if isinstance(c["function"]["arguments"], str):
                        c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}")
            return post(body)["choices"][0]["message"]
        raise RuntimeError(f"HTTP {e.code}: {text[:300]}") from None


def reasoning_of(m):
    """The reply's reasoning: SGLang's reasoning_content, vLLM's reasoning."""
    return m.get("reasoning_content") or m.get("reasoning") or ""


def base_of(model):
    """The stock model under an adapter id: "<base>:<adapter>" (SGLang), or the parent /v1/models names for it
    (vLLM serves an adapter under its own name); the id itself for a stock model."""
    if ":" in model:
        return model.split(":")[0]
    try:
        cards = json.loads(common._get(f"{common.BASE_URL}/models"))["data"]
    except Exception:  # noqa: BLE001 - no listing: take the id as it is
        return model
    for c in cards:
        if c.get("id") == model and c.get("parent"):
            return c["parent"]
    return model


def slug(model):
    return model.replace(":", "_").replace("/", "_")


def call_args(call):
    a = call["function"].get("arguments") or "{}"
    if isinstance(a, str):
        try:
            return json.loads(a)
        except json.JSONDecodeError:
            return {"query": a}
    return a


def dialogue(model, question, kb, system, a, temperature):
    """One question through the tool loop (kb: a backend). Returns (final answer, the messages as a training example,
    calls). The example starts with the backend's own system block (the client's), never the teacher's."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    example = ([{"role": "system", "content": kb.system}] if kb.system else []) + [{"role": "user", "content": question}]
    calls = 0
    for _ in range(a.max_calls + 1):
        # past the call budget: no tool, and a user turn asking for the answer from what was found (with
        # tool_choice none Qwen4 still wrote the call, as text)
        last = calls >= a.max_calls
        if last:
            msgs.append({"role": "user", "content": kb.final})
            example.append({"role": "user", "content": kb.final})
        m = chat(model, msgs, None if last else kb.tools, temperature, a.max_tokens, a.template)
        tool_calls = [] if last else (m.get("tool_calls") or [])
        turn = {"role": "assistant", "content": m.get("content") or ""}
        if reasoning_of(m):
            turn["reasoning_content"] = reasoning_of(m)
        if not tool_calls:
            example.append(turn)
            return turn["content"], example, calls
        sent, kept = [], []
        for n, c in enumerate(tool_calls):
            cid = c.get("id") or f"call{calls % 100:02d}{n % 1000:03d}"   # 9 letters and digits, as Mistral's tokenizer wants
            args = call_args(c)
            sent.append({"id": cid, "type": "function", "function": {
                "name": c["function"]["name"],
                "arguments": args if ARGS_AS_DICT[0] else json.dumps(args, ensure_ascii=False)}})
            kept.append({"id": cid, "type": "function", "function": {"name": c["function"]["name"], "arguments": args}})
        # the reasoning goes back with the call: the training example keeps it, and so do the templates (Muse
        # renders every assistant turn's reasoning, Qwen4 those after the last user turn), so the next step
        # sees the context it will be trained in
        back = {"role": "assistant", "content": turn["content"], "tool_calls": sent}
        if turn.get("reasoning_content"):
            back["reasoning_content"] = turn["reasoning_content"]
        msgs.append(back)
        example.append(dict(turn, tool_calls=kept))
        for c in kept:
            calls += 1
            result = kb.call(c["function"]["name"], c["function"]["arguments"])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result})
            example.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    return "", example, calls


def closed_book(model, q, a):
    out = []
    for _ in range(a.probe):
        m = chat(model, [{"role": "user", "content": q["question"]}], None, 0.7, a.max_tokens, a.template)
        turn = {"role": "assistant", "content": m.get("content") or ""}
        if reasoning_of(m):
            turn["reasoning_content"] = reasoning_of(m)
        out.append((passes(turn["content"], q["answers"]), turn))
    return out


def leaked(example):
    text = " ".join((t.get("reasoning_content") or "") + " " + (t.get("content") or "") for t in example
                    if t["role"] == "assistant").lower()
    return any(w in text for w in LEAK)


def collect_one(q, kb, a, rng):
    rec = {"id": q["id"], "kind": q["kind"], "split": q["split"]}
    probe = closed_book(a.model, q, a)
    rec["closed_pass"] = sum(p for p, _ in probe)
    rec["knows"] = rec["closed_pass"] == a.probe
    examples = []
    if rec["knows"] and (a.direct == "all" or q["kind"] == "general"):
        head = [{"role": "system", "content": kb.system}] if kb.system else []
        examples.append({"tools": kb.tools, "messages": head + [{"role": "user", "content": q["question"]}, probe[0][1]],
                         "chat_template_kwargs": a.template, "meta": {"id": q["id"], "type": "direct"}})
    else:
        for t in range(a.tries):
            ans, ex, calls = dialogue(a.model, q["question"], kb, kb.teacher, a, 0.7 if t else 0.3)
            if passes(ans, q["answers"]) and not leaked(ex) and calls <= a.max_calls - 1:
                rec.update(passed=True, tries=t + 1, calls=calls)
                examples.append({"tools": kb.tools, "messages": ex, "chat_template_kwargs": a.template,
                                 "meta": {"id": q["id"], "type": "search"}})
                break
        else:
            rec.update(passed=False, tries=a.tries)
    edit = q.get("edit")
    if edit and q["kind"] in kb.cf_kinds and rng.random() < a.cf_share:
        kb_cf = kb.edited(edit)
        for t in range(a.tries):
            ans, ex, calls = dialogue(a.model, q["question"], kb_cf, kb.teacher, a, 0.7 if t else 0.3)
            if passes(ans, [edit["answer"]]) and not leaked(ex) and 0 < calls <= a.max_calls - 1:
                rec.update(cf_passed=True, cf_tries=t + 1)
                examples.append({"tools": kb.tools, "messages": ex, "chat_template_kwargs": a.template,
                                 "meta": {"id": q["id"], "type": "counterfactual"}})
                break
        else:
            rec.update(cf_passed=False)
    return rec, examples


def eval_one(q, kb, a, knows):
    rec = {"id": q["id"], "kind": q["kind"], "style": q.get("style"),
           "needed": not knows.get(q["id"], q["kind"] == "general")}
    if q.get("unseen_note"):
        rec["unseen"] = True
    system = kb.teacher if a.arm == "teacher" else kb.system
    if a.arm == "closed":
        m = chat(a.model, [{"role": "user", "content": q["question"]}], None, 0.0, a.max_tokens, a.template)
        ans, calls = m.get("content") or "", 0
    else:
        ans, _, calls = dialogue(a.model, q["question"], kb, system, a, 0.0)
    rec.update(correct=passes(ans, q["answers"]), searched=calls > 0, calls=calls, answer=ans[:300])
    edit = q.get("edit")
    if edit and q["kind"] in kb.cf_kinds and a.arm != "closed":
        kb_cf = kb.edited(edit)
        ans2, _, calls2 = dialogue(a.model, q["question"], kb_cf, kb_cf.teacher if a.arm == "teacher" else kb_cf.system, a, 0.0)
        rec.update(cf_correct=passes(ans2, [edit["answer"]]), cf_old=passes(ans2, q["answers"]), cf_searched=calls2 > 0,
                   cf_answer=ans2[:300], cf_new=edit["answer"], cf_clean=bool(edit.get("clean")))
    return rec


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(recs, summary):
    """Accuracy per kind and style; search rate on general questions and on project questions the base model
    did and did not know; the counterfactual answers split into new value only / both / old only / neither."""
    def rate(sel, key):
        sel = [r for r in sel if key in r]
        return (round(sum(r[key] for r in sel) / len(sel), 3), len(sel)) if sel else (None, 0)

    project = [r for r in recs if r["kind"] != "general"]
    kinds = [k for k in ("config", "doc", "trap", "note", "general") if any(r["kind"] == k for r in recs)]
    groups = [("all", recs)] + [(k, [r for r in recs if r["kind"] == k]) for k in kinds]
    groups += [(f"{k}_{s}", [r for r in recs if r["kind"] == k and r.get("style") == s])
               for k in ("config", "note") if k in kinds for s in ("explicit", "implicit")]
    if any(r.get("unseen") for r in recs):
        groups += [("note_seen", [r for r in recs if r["kind"] == "note" and not r.get("unseen")]),
                   ("note_unseen", [r for r in recs if r.get("unseen")])]
    for name, sel in groups:
        summary[f"accuracy_{name}"] = rate(sel, "correct")
    summary["search_general"] = rate([r for r in recs if r["kind"] == "general"], "searched")
    summary["search_project_known"] = rate([r for r in project if not r["needed"]], "searched")
    summary["search_project_unknown"] = rate([r for r in project if r["needed"]], "searched")
    searched = [r["calls"] for r in recs if r.get("searched")]
    if searched:
        summary["calls_per_search"] = (round(sum(searched) / len(searched), 2), len(searched))
    # clean: the changed value appears nowhere else in the base, so the base is consistent; the rest change one
    # line that other passages contradict (the model's handling of conflicting sources, not of its memory)
    for tag, cf in (("", [r for r in recs if "cf_correct" in r]),
                    ("_clean", [r for r in recs if r.get("cf_clean")])):
        if cf:
            n = len(cf)
            both = sum(r["cf_correct"] and r["cf_old"] for r in cf)
            new = sum(r["cf_correct"] and not r["cf_old"] for r in cf)
            old = sum(r["cf_old"] and not r["cf_correct"] for r in cf)
            summary[f"counterfactual{tag}_new_only"] = (round(new / n, 3), n)
            summary[f"counterfactual{tag}_both"] = (round(both / n, 3), n)
            summary[f"counterfactual{tag}_old_only"] = (round(old / n, 3), n)
            summary[f"counterfactual{tag}_neither"] = (round((n - new - both - old) / n, 3), n)
    return summary


def print_summary(summary):
    for k, v in summary.items():
        if isinstance(v, tuple) and v[0] is None:
            continue
        print(f"   {k:<30} {v}")


def report(path, top, questions):
    data = json.loads(Path(path).read_text())
    recs = data["records"]
    qs = {q["id"]: q for q in read_jsonl(questions)}
    # a miss the current verify.py accepts (it learned more ways to write an answer since the eval ran)
    rescored = 0
    for r in recs:
        q = qs.get(r["id"])
        if not r["correct"] and q and r.get("answer") and passes(r["answer"], q["answers"]):
            r["correct"], r["rescored"] = True, True
            rescored += 1
    if rescored:
        print(f"   ({rescored} misses pass the current verify.py: counted right below)")
    kept = ("model", "arm", "n", "system", "system_extra", "kl_to_base", "top1_with_base", "kl_noise")
    print_summary(summarize(recs, {k: tuple(v) if isinstance(v, list) else v
                                   for k, v in data["summary"].items() if k in kept}))

    def show(title, sel):
        print(f"\n{title}: {len(sel)}")
        for r in sel[:top]:
            q = qs.get(r["id"], {})
            print(f"  [{r['id']}] {q.get('question', '')}")
            print(f"      want {q.get('answers')}  searched {r.get('searched')} ({r.get('calls', 0)} calls)")
            print(f"      got  {r.get('answer', '')[:220]!r}")
            if "cf_answer" in r and title.startswith("counterfactual"):
                print(f"      base said {r.get('cf_new')!r}; cf answer {r['cf_answer'][:220]!r}")

    show("wrong answers", [r for r in recs if not r["correct"]])
    show("searched for general knowledge", [r for r in recs if r["kind"] == "general" and r["searched"]])
    show("counterfactual: kept the remembered value only", [r for r in recs if r.get("cf_old") and not r.get("cf_correct")])
    show("counterfactual: both values in the answer", [r for r in recs if r.get("cf_old") and r.get("cf_correct")])


def load_questions(a, split):
    qs = read_jsonl(a.questions)
    qs = [q for q in qs if q["split"] == split and (not a.kinds or q["kind"] in a.kinds)]
    if a.limit:
        qs = qs[: a.limit]
    return qs


def run(a):
    if a.system:
        if a.kb != "notes" or a.cmd != "eval":
            sys.exit("--system is for eval --kb notes (examples carry the protocol's own block, as clients send it)")
        SYSTEM_OVERRIDE[0] = Path(a.system).read_text().strip()
    if a.system_extra:
        if a.kb != "notes" or a.cmd != "eval":
            sys.exit("--system-extra is for eval --kb notes (examples carry the protocol's own block, as clients send it)")
        SYSTEM_EXTRA[0] = Path(a.system_extra).read_text().strip()
    kb = NotesBackend() if a.kb == "notes" else HooksBackend(a.k)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.cmd == "collect":
        qs = load_questions(a, "train")
        rng = random.Random(a.seed)
        rngs = {q["id"]: random.Random(rng.random()) for q in qs}
        train_path = out_dir / f"{kb.name}-train-{slug(a.model)}.jsonl"
        log_path = out_dir / f"collect-log-{slug(a.model)}.jsonl"
        if a.resume and log_path.exists():   # only the questions not done yet (new ones, or failed with an error)
            done = {r["id"] for r in read_jsonl(log_path) if "error" not in r}
            qs = [q for q in qs if q["id"] not in done]
            print(f"--resume: {len(done)} questions done in {log_path.name}, {len(qs)} to go", flush=True)
        print(f"collect: {len(qs)} train questions on {a.model} at {common.BASE_URL}; closed book x{a.probe}, "
              f"up to {a.tries} dialogues, counterfactuals for {a.cf_share:.0%} of {'/'.join(kb.cf_kinds)} questions", flush=True)
        mode = "a" if a.resume else "w"
        train, log = train_path.open(mode), log_path.open(mode)
        stats = {"knows": 0, "search_ok": 0, "search_fail": 0, "cf_ok": 0, "cf_fail": 0, "examples": 0}
        with ThreadPoolExecutor(a.parallel) as pool:
            futs = [pool.submit(collect_one, q, kb, a, rngs[q["id"]]) for q in qs]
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
        print(f"-> {train_path} ({stats['examples']} examples), {log_path}")
        return
    # eval
    qs = load_questions(a, "eval")
    knows = {}
    if a.knows:
        knows = {r["id"]: r.get("knows", False) for r in read_jsonl(a.knows) if "knows" in r}
    else:  # the base model's closed-book knowledge on the eval questions, measured once and kept
        kpath = out_dir / f"eval-knows-{slug(a.base_model)}.jsonl"   # per stock model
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
    print(f"eval: {len(qs)} questions, model {a.model}, arm {a.arm}, kb {kb.name}", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        recs = list(pool.map(lambda q: eval_one(q, kb, a, knows), qs))

    summary = summarize(recs, {"model": a.model, "arm": a.arm, "n": len(recs), "seconds": round(time.time() - t0)})
    if a.kl and a.model != a.base_model:   # what the adapter costs the model off its task (../../bench/kl_check.py)
        import kl_check
        try:
            print()
            kl = kl_check.check(a.base_model, a.model, windows=a.kl_windows, out=lambda s: print(s, flush=True))
            summary["kl_to_base"] = (kl["all"]["kl"], kl["all"]["tokens"])
            summary["top1_with_base"] = (kl["all"]["top1"], kl["all"]["tokens"])
            summary["kl_noise"] = (kl["control"]["kl"], kl["control"]["tokens"])
        except SystemExit as e:   # e.g. a server that refuses prompt_logprobs: the eval stands without it
            print(f"   (no KL check: {e})")
        print()
    path = out_dir / f"eval-{slug(a.model)}-{a.arm}{'-' + a.name if a.name else ''}.json"
    if a.system:
        summary["system"] = Path(a.system).name
    if a.system_extra:
        summary["system_extra"] = Path(a.system_extra).name
    path.write_text(json.dumps({"summary": summary, "records": recs}, ensure_ascii=False, indent=1))
    print_summary(summary)
    print(f"-> {path}   (python3 collect.py report {path} lists the misses)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["collect", "eval", "report"])
    ap.add_argument("file", nargs="?", help="report: an eval-*.json")
    ap.add_argument("--top", type=int, default=15, help="report: misses listed per group")
    ap.add_argument("--model", default=None, help="default: GB10_MODEL / the server's first model")
    ap.add_argument("--base-model", default=None, help="eval: whose closed-book knowledge defines 'needed'")
    ap.add_argument("--arm", choices=["tools", "closed", "teacher"], default="tools", help="eval only")
    ap.add_argument("--kb", choices=["hooks", "notes"], default="hooks",
                    help="hooks: this repository (kb_search); notes: the user's notes (search_notes, read_note)")
    ap.add_argument("--questions", default=None, help="default: data/questions.jsonl here, or NOTES_DATA's for --kb notes")
    ap.add_argument("--out-dir", default=None, help="default: data/ here, or NOTES_DATA for --kb notes")
    ap.add_argument("--kinds", nargs="*", help="config / doc / general (default: all)")
    ap.add_argument("--knows", help="eval: a collect-log.jsonl to take 'knows' from instead of probing")
    ap.add_argument("--probe", type=int, default=3, help="closed-book answers per question")
    ap.add_argument("--tries", type=int, default=3, help="dialogues per question until one passes")
    ap.add_argument("--max-calls", type=int, default=4, help="kb_search calls per dialogue (then an answer is asked for)")
    ap.add_argument("-k", type=int, default=3, help="passages per search")
    ap.add_argument("--resume", action="store_true",
                    help="collect: append to this model's files, skipping questions its log has done")
    ap.add_argument("--direct", choices=["general", "all"], default="general",
                    help="collect: which known questions become no-search examples (default: general ones only)")
    ap.add_argument("--cf-share", type=float, default=0.3)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="per reply; default 1536, 3072 for --kb notes (a long reasoning left answers empty at 1536)")
    ap.add_argument("--system", help="--kb notes: a file whose text replaces the protocol's system block (eval only)")
    ap.add_argument("--system-extra", help="--kb notes: a file whose text goes after the protocol's system block "
                    "(trying a wording before it goes into the protocol)")
    ap.add_argument("--name", help="eval: added to the output's name (eval-<model>-<arm>-NAME.json), so a trial keeps "
                    "the baseline")
    ap.add_argument("--no-kl", dest="kl", action="store_false",
                    help="eval: skip the KL check against the base model on neutral text (bench/kl_check.py)")
    ap.add_argument("--kl-windows", type=int, default=8, help="eval: text windows per source for the KL check")
    ap.add_argument("--template", default='{"reasoning_effort": "low"}', help="chat_template_kwargs (JSON)")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_intermixed_args()  # `report --kb notes FILE`: the file may come after the options
    if a.max_tokens is None:
        a.max_tokens = 3072 if a.kb == "notes" else 1536
    data = HERE / "data"
    if a.kb == "notes":
        data = Path(os.environ.get("NOTES_DATA", Path.home() / ".cache/gb10-train/notes/data"))
    a.questions = a.questions or str(data / "questions.jsonl")
    a.out_dir = a.out_dir or str(data)
    if a.cmd == "report":
        report(a.file, a.top, a.questions)
        return
    a.model = a.model or common.MODEL
    a.base_model = a.base_model or base_of(a.model)
    a.template = json.loads(a.template)
    run(a)


if __name__ == "__main__":
    main()
