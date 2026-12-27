#!/usr/bin/env python3
"""Questions for the notes hooks: the served model reads sections of the user's notes and writes the questions the
user might ask about them; a question is kept only when its answer is words of its note.

    python3 questions.py make                       # the server up (either Muse server); notes tagged #learn
    python3 questions.py make --select all          # every note
    python3 questions.py make --select "tags:#ai,#solar" --select "folders:Work"
    python3 questions.py stats                      # what questions.jsonl holds

make, for every selected note (--select: learn = the NOTES_LEARN_TAG tag, all, tags:#a,#b, folders:A,B;
several --select add up):
  1. up to --per-note windows of it, spread over the note: a section, or neighbouring short ones joined, of at
     least 200 letters and at most 2,500 characters;
  2. the model gets the note's title, folder and the section and writes up to two questions: one explicit
     ("what did I note about ...", "что у меня записано про ...") and one implicit (a natural question about the
     user's affairs that does not mention notes), in the note's language, or for a quarter of the sections in the
     other one (ru <-> en), each with its answer copied from the text: the key;
  3. kept when the key occurs in the note (case, ё/е and Unicode form ignored), is at most 8 words and 80
     characters, and is not in the question; a question already asked is dropped;
  4. a key that is a number gets a counterfactual edit: the note with that number changed (all of its
     occurrences in the note), and the new number as the answer (collect.py: "the note wins over memory");
  5. split: the notes of --eval-notes (default 20%) give eval questions only ("unseen_note": an adapter has to
     look up notes on subjects it never saw), and --eval-share (default 15%) of the other notes' questions go to
     eval as well.
A note with questions the user approved (.learn/<note path>.json in the library, written by the clients' "learn"
button: PROTOCOL.md) gives those instead of the model's, through the same checks.
The general questions of ../hooks/general.jsonl (the "do not search" side) come along, 3 in 4 for training.

Out: NOTES_DATA/questions.jsonl (default ~/.cache/gb10-train/notes/data), in ../hooks/collect.py's format:
{"id", "kind": "note" | "general", "style", "lang", "question", "answers", "source", "section", "edit",
"split", "unseen_note"}. Nothing of it belongs in the repository: it is made of the user's notes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "hooks"))
sys.path.insert(0, str(HERE.parents[1] / "bench"))

import collect
import common
import library

DATA = Path(
    library.os.environ.get("NOTES_DATA", Path.home() / ".cache/gb10-train/notes/data")
)
MIN_LETTERS = 200
SECTION_CHARS = 2500
KEY_WORDS = 8
KEY_CHARS = 80

WRITER = (
    "You write test questions for a personal assistant that answers from the user's own notes. You get one part of "
    "one note. Write at most two questions the user might ask the assistant whose answer is a specific fact stated "
    "in this text: a number, a date, a name, a model, a price, a place, a setting, a decision.\n"
    "Rules:\n"
    "- The question must not contain its answer.\n"
    "- It must make sense on its own, asked out of the blue by someone who does not see the note: name the subject "
    '(say "the Zigbee gateway in the kitchen", not "this device"; "the solar inverter", not "it").\n'
    '- One question "explicit": it mentions the notes ("what did I note about ...", "что у меня записано про ...", '
    '"в заметках про ..."). One "implicit": a natural question about the user\'s affairs that does not mention notes '
    '("какой ... у нас ...", "when do I ...", "what did we decide about ...").\n'
    "- key: the answer copied character for character from the text, as short as it can be (one to six words).\n"
    "- Write the questions in {lang}. The key stays as the text has it.\n"
    "- When the text holds no such fact (it is general knowledge, a pasted article with nothing of the user's, or "
    "too vague), return [].\n"
    'Reply with JSON only: [{{"question": "...", "key": "...", "style": "explicit"}}, '
    '{{"question": "...", "key": "...", "style": "implicit"}}]'
)
LANG_NAMES = {"ru": "Russian", "en": "English"}


def fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower().replace("ё", "е")


def lang_of(text: str) -> str:
    cyr = len(re.findall(r"[а-яёА-ЯЁ]", text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    return "ru" if cyr >= lat else "en"


def select(lib, specs: list) -> list:
    """Note ids chosen by --select."""
    chosen: dict = {}
    for spec in specs or ["learn"]:
        if spec == "all":
            ids = list(lib.notes)
        elif spec == "learn":
            ids = [n.id for n in lib.learn()]
        elif spec.startswith("tags:"):
            want = {
                t.strip().lstrip("#").lower() for t in spec[5:].split(",") if t.strip()
            }
            ids = [n.id for n in lib.notes.values() if n.tags & want]
        elif spec.startswith("folders:"):
            want = [f.strip().strip("/") for f in spec[8:].split(",") if f.strip()]
            ids = [
                n.id
                for n in lib.notes.values()
                if any(n.folder == f or n.folder.startswith(f + "/") for f in want)
            ]
        else:
            sys.exit(f"--select {spec!r}: learn, all, tags:#a,#b or folders:A,B")
        chosen.update(dict.fromkeys(ids))
    return list(chosen)


def sections(lib, note_id: str, per_note: int, rng: random.Random) -> list:
    """Up to per_note (heading path, text) windows of a note, spread over it. A window is a section, or neighbouring
    short sections joined (their headings kept) until it has MIN_LETTERS letters; at most SECTION_CHARS characters."""
    start, count = lib.spans[note_id]
    groups: dict = {}
    for c in lib.chunks[start : start + count]:
        groups.setdefault(c["section_index"], [c["section"], []])[1].append(c["text"])
    letters = lambda t: len(re.findall(r"\w", t))
    windows, path, buf = [], "", []
    for _i, (sec, texts) in sorted(groups.items()):
        text = "\n\n".join(texts)
        if buf and len("\n\n".join(buf)) + len(text) > SECTION_CHARS:
            windows.append((path, "\n\n".join(buf)))
            path, buf = "", []
        path = path or sec
        buf.append((f"## {sec.split(' › ')[-1]}\n\n" if sec and buf else "") + text)
        if letters("\n\n".join(buf)) >= MIN_LETTERS:
            windows.append((path, "\n\n".join(buf)))
            path, buf = "", []
    if buf:
        rest = "\n\n".join(buf)
        if (
            windows
            and letters(rest) < MIN_LETTERS
            and len(windows[-1][1]) + len(rest) <= SECTION_CHARS
        ):
            windows[-1] = (windows[-1][0], windows[-1][1] + "\n\n" + rest)
        elif letters(rest) >= 60 or not windows:
            windows.append((path, rest))
    found = [(p, t[:SECTION_CHARS]) for p, t in windows if letters(t) >= 60]
    if len(found) <= per_note:
        return found
    step = (
        len(found) / per_note
    )  # one from each of per_note equal stretches of the note
    return [
        found[min(len(found) - 1, int(i * step + rng.random() * step))]
        for i in range(per_note)
    ]


def parse(content: str) -> list:
    m = re.search(r"\[.*\]", content or "", re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict)]


def is_number(key: str) -> bool:
    return bool(re.fullmatch(r"[-+]?\d[\d\s.,]*", key.strip())) and any(
        ch.isdigit() for ch in key
    )


def number_edit(note, key: str, rng: random.Random) -> dict | None:
    """The note with the number changed: another number of the same shape (a digit or two changed)."""
    k = key.strip()
    digits = [i for i, ch in enumerate(k) if ch.isdigit()]
    if not digits or k not in note.text:
        return None
    for _ in range(20):
        new = list(k)
        for i in rng.sample(digits, min(len(digits), 1 if len(digits) < 3 else 2)):
            new[i] = rng.choice(
                [
                    d
                    for d in "0123456789"
                    if d != k[i]
                    and not (i == digits[0] and d == "0" and len(digits) > 1)
                ]
            )
        new = "".join(new)
        if new != k and new not in note.text:
            return {
                "note": note.id,
                "old": k,
                "new": new,
                "answer": new,
                "clean": note.text.count(k) == 1,
            }
    return None


def check(item: dict, note, section_text: str) -> str | None:
    """Why an item is dropped, or None when it is kept."""
    q, key = (
        str(item.get("question") or "").strip(),
        str(item.get("key") or "").strip().strip("«»\"'`"),
    )
    if not q or not key:
        return "empty"
    if len(key) > KEY_CHARS or len(key.split()) > KEY_WORDS:
        return "key too long"
    if fold(key) not in fold(note.text):
        return "key not in the note"
    if fold(key) in fold(q):
        return "the question holds its answer"
    if len(re.findall(r"\w", key)) == 0:
        return "key without letters or digits"
    return None


def make_one(lib, note_id, path, text, lang, a, rng):
    note = lib.notes[note_id]
    prompt = (
        f"Note: {note.title}\nFolder: {note.folder or '(top)'}\n"
        + (f"Section: {path}\n" if path else "")
        + f"\n<<<\n{text}\n>>>"
    )
    m = collect.chat(
        a.model,
        [
            {"role": "system", "content": WRITER.format(lang=LANG_NAMES[lang])},
            {"role": "user", "content": prompt},
        ],
        None,
        0.7,
        a.max_tokens,
        a.template,
    )
    return build(parse(m.get("content") or "")[:3], note, path, text, rng)


def build(items, note, path, text, rng, approved=False):
    """The kept questions of the items, and the reasons the others were dropped."""
    out, dropped = [], {}
    for item in items:
        why = check(item, note, text)
        if why:
            why = ("approved, but " if approved else "") + why
            dropped[why] = dropped.get(why, 0) + 1
            continue
        key = str(item["key"]).strip().strip("«»\"'`")
        style = (
            item.get("style")
            if item.get("style") in ("explicit", "implicit")
            else "implicit"
        )
        q = {
            "kind": "note",
            "style": style,
            "lang": lang_of(item["question"]),
            "question": item["question"].strip(),
            "answers": [key],
            "source": note.id,
            "section": path,
            "edit": number_edit(note, key, rng) if is_number(key) else None,
        }
        if approved:
            q["approved"] = True
        q["id"] = (
            "note:"
            + hashlib.sha1(f"{note.id}\n{q['question']}".encode()).hexdigest()[:10]
        )
        out.append(q)
    return out, dropped


def make(a):
    lib = library.Library(a.dir, model=None)
    ids = select(lib, a.select)
    if not ids:
        sys.exit(
            f"no notes selected ({' '.join(a.select or ['learn'])}): tag notes #{library.LEARN_TAG}, or --select all / tags: / folders:"
        )
    rng = random.Random(a.seed)
    a.model = a.model or common.MODEL
    jobs, ready = [], []
    for nid in ids:
        mine = lib.approved(nid)
        if (
            mine is not None
        ):  # the user's own questions for this note: no model questions for it
            ready.append(
                build(
                    mine,
                    lib.notes[nid],
                    "",
                    lib.notes[nid].text,
                    random.Random(rng.random()),
                    approved=True,
                )
            )
            continue
        native = lang_of(lib.notes[nid].text)
        for path, text in sections(lib, nid, a.per_note, rng):
            lang = (
                native
                if rng.random() >= a.cross_lang
                else ("en" if native == "ru" else "ru")
            )
            jobs.append((nid, path, text, lang, random.Random(rng.random())))
    rng.shuffle(jobs)  # a --limit trial samples the whole library, not the first notes by name
    if a.limit:
        jobs = jobs[: a.limit]
    print(
        f"make: {len(ids)} notes ({len(ready)} with approved questions), {len(jobs)} sections for the model {a.model} at {common.BASE_URL}",
        flush=True,
    )
    t0 = time.time()
    questions, dropped, seen, failed = [], {}, set(), 0
    for got, why in ready:
        for k, v in why.items():
            dropped[k] = dropped.get(k, 0) + v
        for q in got:
            if fold(q["question"]) not in seen:
                seen.add(fold(q["question"]))
                questions.append(q)
    if ready:
        print(
            f"  approved by the user: {len(questions)} questions of {len(ready)} notes",
            flush=True,
        )
    with ThreadPoolExecutor(a.parallel) as pool:
        futs = [
            pool.submit(make_one, lib, nid, path, text, lang, a, r)
            for nid, path, text, lang, r in jobs
        ]
        for n, f in enumerate(futs, 1):
            try:
                got, why = f.result()
            except Exception as e:  # noqa: BLE001 - one section's failure is a count
                failed += 1
                print(f"  ! {str(e)[:200]}", flush=True)
                got, why = [], {}
            for k, v in why.items():
                dropped[k] = dropped.get(k, 0) + v
            for q in got:
                if fold(q["question"]) not in seen:
                    seen.add(fold(q["question"]))
                    questions.append(q)
            if n % 20 == 0 or n == len(futs):
                print(
                    f"  {n}/{len(futs)}  kept {len(questions)}  dropped {dropped}  {time.time() - t0:.0f} s",
                    flush=True,
                )

    # split: whole notes held out, then a share of the rest
    split_rng = random.Random(a.seed + 1)
    sources = sorted({q["source"] for q in questions})
    held = (
        set(split_rng.sample(sources, round(len(sources) * a.eval_notes)))
        if sources
        else set()
    )
    for q in sorted(questions, key=lambda q: q["id"]):
        q["unseen_note"] = q["source"] in held
        q["split"] = (
            "eval" if q["unseen_note"] or split_rng.random() < a.eval_share else "train"
        )
    general = []
    for line in (HERE.parent / "hooks" / "general.jsonl").read_text().splitlines():
        if line.strip() and not line.startswith("//"):
            g = json.loads(line)
            g.update(
                kind="general", split="eval" if split_rng.random() < 0.25 else "train"
            )
            general.append(g)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for q in questions + general:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(
        f"-> {out}: {len(questions)} note questions from {len(sources)} notes ({len(held)} held out), "
        f"{len(general)} general; {failed} sections failed"
    )
    stats(a)


def stats(a):
    qs = [
        json.loads(line)
        for line in Path(a.out).read_text().splitlines()
        if line.strip()
    ]
    rows: dict = {}
    for q in qs:
        k = (q["kind"], q["split"])
        rows.setdefault(
            k,
            {
                "n": 0,
                "explicit": 0,
                "implicit": 0,
                "ru": 0,
                "en": 0,
                "edit": 0,
                "unseen": 0,
                "approved": 0,
            },
        )
        r = rows[k]
        r["n"] += 1
        r[q.get("style") or "implicit"] = r.get(q.get("style") or "implicit", 0) + 1
        r[q.get("lang", "en")] = r.get(q.get("lang", "en"), 0) + 1
        r["edit"] += bool(q.get("edit"))
        r["unseen"] += bool(q.get("unseen_note"))
        r["approved"] += bool(q.get("approved"))
    for (kind, split), r in sorted(rows.items()):
        print(f"  {kind:8} {split:5} {r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["make", "stats"])
    ap.add_argument(
        "--dir",
        type=Path,
        default=library.DEFAULT_DIR,
        help="the notes library (NOTES_DIR)",
    )
    ap.add_argument(
        "--select",
        action="append",
        help="learn (default), all, tags:#a,#b, folders:A,B; repeatable",
    )
    ap.add_argument("--per-note", type=int, default=3)
    ap.add_argument(
        "--cross-lang",
        type=float,
        default=0.25,
        help="share of sections asked about in the other language",
    )
    ap.add_argument("--eval-notes", type=float, default=0.2)
    ap.add_argument("--eval-share", type=float, default=0.15)
    ap.add_argument(
        "--model", default=None, help="default: GB10_MODEL / the server's first model"
    )
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument(
        "--template",
        default='{"reasoning_effort": "low"}',
        help="chat_template_kwargs (JSON)",
    )
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument(
        "--limit", type=int, help="at most this many sections (a trial run)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(DATA / "questions.jsonl"))
    a = ap.parse_args()
    a.template = json.loads(a.template) if isinstance(a.template, str) else a.template
    if a.cmd == "make":
        make(a)
    else:
        stats(a)


if __name__ == "__main__":
    main()
