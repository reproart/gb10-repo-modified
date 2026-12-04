#!/usr/bin/env python3
"""Build a draft-vocabulary shortlist from the served model's own answers.

    python3 bench/draft_vocab.py --tokenizer /models/ai-sage/GigaChat4-37B-A4B/tokenizer.json \\
        --out sglang-gigachat4/draft-vocab-32768.json
    python3 bench/draft_vocab.py ... --n 16384 32768 65536 --prompts my-questions.jsonl

A speculative draft whose head scores every vocabulary row reads the whole head on
every draft step (GigaChat 4's MTP: 128K rows x 2560 in BF16, ~0.65 GB a step).
SGLang's --speculative-token-map limits the draft to a list of ids; the target
still verifies against the full vocabulary, so answers do not change: a token
outside the list only cannot be drafted (a rejection where the target wants it).

What goes in, in this order, up to --n ids:
  1. every added / special token of the tokenizer (chat and tool markers, EOS);
  2. the lowest 512 ids (the byte-level alphabet and the first merges);
  3. every token the model produced, by count: the server answers the prompts
     (built-in Russian / English prose on varied topics and code tasks, plus
     --prompts files in bench/answers.py's shapes), alternately with thinking off
     and on, and its answers and reasoning are tokenized by the server (/tokenize);
  4. the remaining slots, the lowest ids not yet in (BPE merge order is roughly
     frequency order).
Every --holdout-every'th prompt is not counted; its tokens give the coverage
(the share of produced tokens the list holds: the share of positions the draft
can propose at all). --rounds answers each counted prompt several times
(different answers at --temperature 0.7) to gather more text from the same set. Output: JSON {"ids": [sorted], "n", "coverage", ...}; with
several --n, one file each (the name gets the size when --out has no '{n}').

--counts FILE keeps the token counts: written after a run, read instead of
asking the server when it exists, so other sizes are built in seconds (with
GB10_MODEL set, no server is needed).
--compare FILE ... prints the held-out coverage of existing lists (.json from
here, .npy, .pt) next to the new ones, e.g. a list made for another model with
the same tokenizer.

Endpoint and key: GB10_BASE_URL / GB10_API_KEY / GB10_MODEL (bench/common.py).
"""

import argparse
import collections
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common
from answers import load_questions

TOPICS_RU = [
    "как работает иммунная система", "история Санкт-Петербурга", "как выбрать ноутбук",
    "почему меняются времена года", "как устроен двигатель внутреннего сгорания",
    "что такое инфляция и откуда она берётся", "как правильно спать", "основы фотографии",
    "как готовить борщ", "что такое блокчейн", "как учить иностранный язык",
    "почему небо голубое", "как работает GPS", "история шахмат", "как вести личный бюджет",
    "что такое квантовый компьютер", "как устроена Солнечная система", "как ухаживать за кошкой",
    "что такое машинное обучение", "как написать резюме", "как работает электрическая сеть дома",
    "что такое ипотека", "как устроен интернет", "как вырастить помидоры на даче",
    "что такое демократия", "как работает вакцина", "чем полезен бег", "как читать договор аренды",
    "что такое чёрная дыра", "как устроено метро",
]
TOPICS_EN = [
    "how the immune system works", "the history of Rome", "how to choose a laptop",
    "why seasons change", "how a jet engine works", "what inflation is", "how to sleep better",
    "basics of photography", "how to bake bread", "what a blockchain is",
    "how to learn a language", "why the sky is blue", "how GPS works", "how to budget",
    "what a quantum computer is", "how vaccines work", "how the internet works",
    "what machine learning is", "how to write a cover letter", "what a black hole is",
]
FORMS_RU = [
    "Расскажи подробно: {t}.", "Объясни простыми словами школьнику: {t}.",
    "Напиши небольшую статью для блога на тему «{t}».",
]
FORMS_EN = ["Explain in detail: {t}.", "Write a short blog post about {t}."]
CODE = [
    ("Напиши на Python функцию, которая читает CSV-файл и считает среднее по каждому столбцу. "
     "Добавь комментарии на русском."),
    "Write a Python class for an LRU cache with get and put in O(1), with docstrings.",
    "Напиши SQL-запрос: топ-5 клиентов по сумме заказов за последний месяц, объясни его по-русски.",
    "Write a bash script that backs up a directory to a dated tar.gz and keeps the last 7 backups.",
    "Напиши на JavaScript функцию debounce и объясни, где она нужна.",
    "Write a FastAPI endpoint that accepts a JSON body, validates it with pydantic and stores it in SQLite.",
    ("Найди ошибку в коде и исправь: def avg(xs): return sum(xs) / len(xs) if xs else 0 / 1. "
     "Затем напиши тесты на pytest."),
    "Write a Rust function that parses a line of key=value pairs into a HashMap, with tests.",
    "Напиши на Go HTTP-сервер с одним обработчиком /health, который возвращает JSON.",
    "Write a TypeScript React component for a searchable list with debounced input.",
    "Напиши регулярное выражение для проверки российского номера телефона и объясни его.",
    "Write a Dockerfile for a Python web app with a non-root user and a healthcheck.",
]


def builtin_prompts():
    out = []
    for i, t in enumerate(TOPICS_RU):
        out.append(FORMS_RU[i % len(FORMS_RU)].format(t=t))
    for i, t in enumerate(TOPICS_EN):
        out.append(FORMS_EN[i % len(FORMS_EN)].format(t=t))
    out += CODE
    return out


def post(path, body, timeout=1800):
    req = urllib.request.Request(common.SERVER_ROOT + path, json.dumps(body).encode(), common.HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def answer(messages, thinking, max_tokens, temperature):
    kwargs = {"enable_thinking": thinking}
    kwargs.update(common.TEMPLATE_KWARGS)
    d = post("/v1/chat/completions", {"model": common.MODEL, "messages": messages, "max_tokens": max_tokens,
                                      "temperature": temperature, "chat_template_kwargs": kwargs})
    m = d["choices"][0]["message"]
    return [t for t in (m.get("reasoning_content"), m.get("content")) if t]


def tokenize(texts):
    try:
        d = post("/tokenize", {"model": common.MODEL, "prompt": texts, "add_special_tokens": False})
        toks = d["tokens"]
        if texts and toks and isinstance(toks[0], int):
            toks = [toks]
        if len(toks) == len(texts):
            return toks
    except Exception:  # noqa: BLE001, S110 - a server without batch tokenize: one text at a time below
        pass
    return [post("/tokenize", {"model": common.MODEL, "prompt": t, "add_special_tokens": False})["tokens"]
            for t in texts]


def special_ids(tokenizer_json):
    t = json.loads(Path(tokenizer_json).read_text())
    ids = {a["id"] for a in t.get("added_tokens", [])}
    vocab_size = max(len(t["model"]["vocab"]), max(ids, default=0) + 1)
    return ids, vocab_size


def build(n, specials, counts, vocab_size, low=512):
    chosen = list(dict.fromkeys(sorted(specials)))
    chosen += [i for i in range(min(low, vocab_size)) if i not in set(chosen)]
    have = set(chosen)
    for tid, _ in counts.most_common():
        if len(chosen) >= n:
            break
        if tid not in have:
            chosen.append(tid)
            have.add(tid)
    i = 0
    while len(chosen) < n and i < vocab_size:
        if i not in have:
            chosen.append(i)
            have.add(i)
        i += 1
    return sorted(chosen[:n])


def coverage(ids, counts):
    total = sum(counts.values())
    s = set(ids)
    return sum(c for t, c in counts.items() if t in s) / total if total else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", required=True, help="the model's tokenizer.json (special tokens, vocab size)")
    ap.add_argument("--out", required=True, help="output .json ('{n}' in the name is replaced by the size)")
    ap.add_argument("--n", type=int, nargs="+", default=[32768])
    ap.add_argument("--prompts", nargs="*", default=[], help="more prompt files (bench/answers.py shapes)")
    ap.add_argument("--no-builtin", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--holdout-every", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3,
                    help="answers per prompt (different at temperature > 0; held-out prompts once)")
    ap.add_argument("--counts", help="token counts file: read if it exists (no server needed), else written")
    ap.add_argument("--compare", nargs="*", default=[], help="existing lists (.json / .npy / .pt) to score too")
    a = ap.parse_args()

    msgs = [] if a.no_builtin else [[{"role": "user", "content": p}] for p in builtin_prompts()]
    for path in a.prompts:
        msgs += [q["messages"] for q in load_questions(path)]
    if not msgs:
        sys.exit("no prompts")
    held_out = {i for i in range(len(msgs)) if a.holdout_every and i % a.holdout_every == a.holdout_every - 1}
    jobs = [(i, m, (i + r) % 2 == 1) for r in range(a.rounds) for i, m in enumerate(msgs)
            if r == 0 or i not in held_out]
    specials, vocab_size = special_ids(a.tokenizer)
    if a.counts and Path(a.counts).exists():
        c = json.loads(Path(a.counts).read_text())
        counts = collections.Counter({int(k): v for k, v in c["counts"].items()})
        held = collections.Counter({int(k): v for k, v in c["held"].items()})
        print(f"counts from {a.counts} ({c.get('model')}, {c.get('answers')} answers): "
              f"{sum(counts.values())} tokens counted ({len(counts)} distinct), {sum(held.values())} held out")
        write_lists(a, specials, vocab_size, counts, held, c.get("prompts"), c.get("answers"), c.get("model"))
        return
    print(f"server {common.BASE_URL}, model {common.MODEL}; {len(msgs)} prompts x {a.rounds} rounds = "
          f"{len(jobs)} answers ({len(held_out)} prompts held out, once), thinking off/on alternately, "
          f"{a.max_tokens} tokens at temperature {a.temperature}; "
          f"tokenizer {vocab_size} ids, {len(specials)} special")

    t0 = time.time()
    counts, held = collections.Counter(), collections.Counter()

    def one(job):
        i, m, thinking = job
        texts = answer(m, thinking, a.max_tokens, a.temperature)
        return i, [tid for toks in tokenize(texts) for tid in toks]

    done = 0
    with ThreadPoolExecutor(a.parallel) as pool:
        for i, toks in pool.map(one, jobs):
            (held if i in held_out else counts).update(toks)
            done += 1
            if done % 20 == 0:
                print(f"  {done}/{len(jobs)} answers, {sum(counts.values()) + sum(held.values())} tokens, "
                      f"{time.time() - t0:.0f} s", flush=True)
    # the prompts themselves count too (user text the draft continues after)
    counts.update(tid for toks in tokenize([m[-1]["content"] for i, m in enumerate(msgs) if i not in held_out])
                  for tid in toks)
    print(f"{sum(counts.values())} tokens counted ({len(counts)} distinct), {sum(held.values())} held out, "
          f"{time.time() - t0:.0f} s")
    if a.counts:
        Path(a.counts).write_text(json.dumps({
            "model": common.MODEL, "prompts": len(msgs), "answers": len(jobs),
            "counts": {str(k): v for k, v in counts.items()}, "held": {str(k): v for k, v in held.items()}}))
        print(f"counts -> {a.counts}")
    write_lists(a, specials, vocab_size, counts, held, len(msgs), len(jobs), common.MODEL)


def load_list(path):
    """Ids of an existing list: bench/draft_vocab.py JSON, a NumPy array or a torch-saved list / tensor."""
    if path.endswith(".json"):
        return [int(i) for i in json.loads(Path(path).read_text())["ids"]]
    if path.endswith(".npy"):
        import numpy as np
        return [int(i) for i in np.load(path).reshape(-1)]
    if path.endswith(".pt"):
        import torch
        x = torch.load(path, weights_only=True)
        return [int(i) for i in (x.tolist() if hasattr(x, "tolist") else x)]
    raise ValueError(f"{path}: not a .json, .npy or .pt list")


def write_lists(a, specials, vocab_size, counts, held, prompts, answers, model):
    for path in a.compare:
        try:
            ids = load_list(path)
        except (ImportError, ValueError, OSError) as e:
            print(f"  compare {path}: {e}")
            continue
        print(f"  compare n={len(ids)}: holdout coverage {100 * coverage(ids, held):.2f}% <- {path}")
    for n in a.n:
        ids = build(n, specials, counts, vocab_size)
        out = a.out.replace("{n}", str(n)) if "{n}" in a.out else (
            a.out if len(a.n) == 1 else a.out.replace(".json", f"-{n}.json"))
        cov = coverage(ids, held)
        Path(out).write_text(json.dumps({
            "ids": ids, "n": n, "vocab_size": vocab_size, "model": model,
            "coverage_holdout": round(cov, 5), "tokens_counted": sum(counts.values()),
            "distinct_seen": len(counts), "prompts": prompts, "answers": answers,
            "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }))
        print(f"  n={n}: holdout coverage {100 * cov:.2f}% -> {out}")


if __name__ == "__main__":
    main()
