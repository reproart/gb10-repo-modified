#!/usr/bin/env python3
"""library.py on a made-up notes library (no network, no real model):

* the scan: notes in sub-folders, Russian and English; hidden folders, .backup files and other extensions
  skipped; an iCloud placeholder counted; ids, titles, folders, dates, tags;
* authorship: a Markdown Annotations block (iA Writer's, Hermes marks its text there) is cut from the text and
  written_by names who wrote a returned piece; a block whose hash does not match counts as the user's;
* search_notes: words only (no model) finds a note by its words, in either language form (ё/е, endings);
  exact finds a code anywhere in a note, case ignored, with the text around it; tags filter (with -#tag) and,
  alone, list the newest; nothing found says what to try; read_note by id and by title; unknown ids and tools;
* with a stand-in embedding model (a tiny Unigram vocabulary and matrix in model.safetensors): encode is unit
  length, a search by meaning reaches a note that shares no word with the query, and the vectors are cached
  and reused by size and mtime;
* stats: counts, the notes marked #learn, the placeholders;
* protocol.py: the two tools, their names in the system block.

    python3 test_library.py
"""

import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hermes_search as hs
import potion
import protocol
from library import Library

FAILED = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILED.append(name)


def annotated(text, spans):
    """text with an authorship block: spans = [(who, start, count)] in characters."""
    digest = hashlib.sha256(text.encode()).hexdigest()[:32]
    lines = [f"Annotations: 0,{len(text)} SHA-256 {digest}"] + [
        f"{who}: {s},{c}" for who, s, c in spans
    ]
    return text + "\n---\n" + "\n".join(lines) + "\n...\n"


def write(root, rel, text, mtime):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    os.utime(p, (mtime, mtime))


def library(root):
    t0 = 1_800_000_000
    write(
        root,
        "Дом/Страховка квартиры.md",
        "# Страховка квартиры\n\nПолис №AB-1234 в «Ингосстрахе», продлевать каждый год до 15 марта.\n"
        "Стоимость в 2026 году — 8 400 ₽. #дом #learn\n",
        t0,
    )
    write(
        root,
        "Путешествия/Грузия 2027.md",
        "# Грузия 2027\n\n## Маршрут\n\nТбилиси → Казбеги → Кутаиси, 9 дней.\n\n## Жильё\n\n"
        "В Казбеги ёлочный гостевой дом «Мта», бронь до 1 июня. #trip #learn\n",
        t0 + 100,
    )
    write(
        root,
        "Путешествия/Армения 2025.md",
        "# Армения 2025\n\nЕреван и Севан, всё прошло. #trip #done\n",
        t0 - 100,
    )
    text = "# Router setup\n\nThe home router is a Keenetic Giga.\nThe guest network password rotates monthly.\n"
    start = text.index("The guest")
    write(
        root,
        "Tech/Router setup.md",
        annotated(text, [("&Hermes", start, len(text) - start - 1)]),
        t0 + 200,
    )
    bad = "# Broken block\n\nSome text the hash does not cover.\n"
    write(
        root,
        "Tech/Broken block.txt",
        "# Broken block\n\nSome text.\n\n---\nAnnotations: 0,10 SHA-256 0123456789abcdef0123456789abcdef\n&Hermes: 0,5\n...\n",
        t0 + 300,
    )
    del bad
    write(root, ".obsidian/workspace.md", "hidden folder", t0)
    write(root, "Tech/Router setup.md.backup", "old copy", t0)
    write(root, "Tech/picture.png", "not a note", t0)
    write(root, "Дом/.Счётчики.md.icloud", "placeholder", t0)
    nfd = unicodedata.normalize("NFD", "Дом/Счётчики и йогурт.md")
    write(
        root,
        nfd,
        unicodedata.normalize(
            "NFD", "# Счётчики\n\nВода: йодированная, показания до 25-го.\n"
        ),
        t0 + 50,
    )


def fake_model(directory, words):
    """A Unigram tokenizer over whole words and a matrix where synonyms share a direction."""
    vocab = (
        [["<unk>", 0.0]]
        + [["▁" + w, -1.0] for w in words]
        + [[c, -5.0] for c in "abcdefghijklmnopqrstuvwxyz"]
    )
    (directory / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "Unigram", "unk_id": 0, "vocab": vocab}})
    )
    dim = 8
    rng = np.random.default_rng(0)
    m = rng.normal(size=(len(vocab), dim)).astype(np.float32) * 0.05
    axis = {
        "insurance": 0,
        "policy": 0,
        "renew": 0,
        "travel": 1,
        "trip": 1,
        "journey": 1,
        "router": 2,
        "wifi": 2,
    }
    for i, (tok, _s) in enumerate(vocab):
        w = tok.lstrip("▁")
        if w in axis:
            m[i, axis[w]] += 1.0
    data = m.tobytes()
    header = json.dumps(
        {
            "embeddings": {
                "dtype": "F32",
                "shape": list(m.shape),
                "data_offsets": [0, len(data)],
            }
        }
    ).encode()
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + data
    )


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        root = tmp / "lib"
        library(root)
        lib = Library(root, model=None, cache=None)
        ids = sorted(lib.notes)
        check(
            "scan: six notes, hidden / backup / other files skipped, one placeholder",
            ids
            == [
                "Tech/Broken block.txt",
                "Tech/Router setup.md",
                "Дом/Страховка квартиры.md",
                "Дом/Счётчики и йогурт.md",
                "Путешествия/Армения 2025.md",
                "Путешествия/Грузия 2027.md",
            ]
            and lib.placeholders == 1,
        )
        n = lib.notes["Дом/Счётчики и йогурт.md"]
        check(
            "a decomposed (NFD, macOS) name and text: id, title and text in NFC, read from the file's own path",
            n.title == "Счётчики и йогурт"
            and "йодированная" in n.text
            and n.path != n.id
            and json.loads(lib.call("read_note", {"id": "счётчики и йогурт"})).get("id")
            == n.id
            and json.loads(lib.call("search_notes", {"exact": "йодированная"}))[
                "results"
            ][0]["id"]
            == n.id,
        )
        g = lib.notes["Путешествия/Грузия 2027.md"]
        check(
            "a note: title, folder, tags, date",
            g.title == "Грузия 2027"
            and g.folder == "Путешествия"
            and g.tags == {"trip", "learn"}
            and len(g.date) == 10,
        )

        router = lib.notes["Tech/Router setup.md"]
        check(
            "authorship: the block is cut from the text",
            "Annotations" not in router.text and router.text.endswith("monthly.\n"),
        )
        r = json.loads(lib.call("read_note", {"id": "Tech/Router setup.md"}))
        check(
            "read_note: written_by names the user and Hermes",
            r["written_by"] == ["the user", "Hermes"],
        )
        found = json.loads(lib.call("search_notes", {"exact": "guest network"}))[
            "results"
        ]
        check(
            "a piece Hermes wrote: written_by Hermes only; around it, both",
            router.writers("The guest network password rotates monthly.") == ["Hermes"]
            and router.writers("The home router is a Keenetic Giga.") == ["the user"]
            and found
            and found[0]["written_by"] == ["the user", "Hermes"],
        )
        broken = lib.notes["Tech/Broken block.txt"]
        check(
            "a block whose hash does not match: cut, the note counts as the user's",
            "Annotations" not in broken.text and broken.others == [],
        )

        res = json.loads(
            lib.call("search_notes", {"query": "когда продлевать страховку"})
        )
        check(
            "words: a Russian query finds the note (endings)",
            res["results"]
            and res["results"][0]["id"] == "Дом/Страховка квартиры.md"
            and "words only" in res.get("note", ""),
        )
        res = json.loads(lib.call("search_notes", {"query": "елочный гостевой дом"}))[
            "results"
        ]
        check(
            "words: ё and е are the same letter",
            res
            and res[0]["id"] == "Путешествия/Грузия 2027.md"
            and res[0]["section"] == "Грузия 2027 › Жильё",
        )
        res = json.loads(lib.call("search_notes", {"exact": "ab-1234"}))["results"]
        check(
            "exact: a code, case ignored, the text around it, matches counted",
            len(res) == 1
            and "AB-1234" in res[0]["text"]
            and res[0]["matched_by"] == "exact"
            and res[0]["matches"] == 1,
        )
        res = json.loads(lib.call("search_notes", {"tags": ["#trip", "-#done"]}))[
            "results"
        ]
        check(
            "tags alone: notes with #trip and without #done",
            [x["id"] for x in res] == ["Путешествия/Грузия 2027.md"],
        )
        res = json.loads(lib.call("search_notes", {"tags": ["#trip"]}))["results"]
        check(
            "tags alone: newest first",
            [x["id"] for x in res]
            == ["Путешествия/Грузия 2027.md", "Путешествия/Армения 2025.md"],
        )
        res = json.loads(
            lib.call("search_notes", {"query": "маршрут", "tags": "#done"})
        )
        check(
            "a tag filters a search; nothing found says what to try",
            res["results"] == [] and "other words" in res["note"],
        )
        res = json.loads(
            lib.call("search_notes", {"query": "дней", "exact": "Казбеги"})
        )["results"]
        check(
            "exact and query together: the search inside the notes with the text",
            res and res[0]["id"] == "Путешествия/Грузия 2027.md",
        )
        check(
            "no arguments: an error",
            "error" in json.loads(lib.call("search_notes", {})),
        )
        r = json.loads(lib.call("read_note", {"id": "грузия 2027"}))
        check(
            "read_note by title, case ignored",
            r.get("id") == "Путешествия/Грузия 2027.md" and "Мта" in r["text"],
        )
        check(
            "read_note: an unknown id says to search",
            "search_notes"
            in json.loads(lib.call("read_note", {"id": "nope"}))["error"],
        )
        check(
            "an unknown tool",
            "Unknown tool" in json.loads(lib.call("delete_note", {}))["error"],
        )
        res = json.loads(lib.call("search_notes", {"query": "страховка", "limit": 99}))[
            "results"
        ]
        check(
            "limit clamped, a result's text within RESULT_CHARS",
            all(len(x["text"]) <= protocol.RESULT_CHARS + 2 for x in res),
        )

        st = lib.stats()
        check(
            "stats: notes, the #learn ones, placeholders, words only",
            st["notes"] == 6
            and st["to_learn"] == 2
            and st["not_downloaded"] == 1
            and st["search"].startswith("words only"),
        )

        mdir = tmp / "model"
        mdir.mkdir()
        fake_model(
            mdir,
            [
                "insurance",
                "policy",
                "renew",
                "travel",
                "trip",
                "journey",
                "router",
                "wifi",
                "the",
                "home",
                "is",
                "a",
                "keenetic",
                "giga",
                "my",
            ],
        )
        model = potion.Potion.load(mdir)
        v = model.encode("insurance policy")
        check(
            "stand-in model: encode is unit length, unknown text is zeros",
            abs(float(np.linalg.norm(v)) - 1) < 1e-5 and not model.encode("ЖЖЖ").any(),
        )
        en = tmp / "en"
        write(en, "Insurance.md", "# Insurance\n\npolicy renew\n", 1_800_000_000)
        write(en, "Journey.md", "# Journey\n\ntrip travel\n", 1_800_000_100)
        write(
            en,
            "Router.md",
            "# Router\n\nthe home router is a keenetic giga\n",
            1_800_000_200,
        )
        cache = tmp / "cache.npz"
        lib2 = Library(en, model=model, cache=cache)
        res = json.loads(lib2.call("search_notes", {"query": "wifi"}))["results"]
        check(
            "by meaning: 'wifi' reaches the router note (no shared word)",
            res
            and res[0]["id"] == "Router.md"
            and res[0]["matched_by"] == "meaning"
            and res[0]["relevance"] >= 0.35,
        )
        res = json.loads(lib2.call("search_notes", {"query": "travel"}))["results"]
        check(
            "by meaning: a word of the note ranks it first",
            res and res[0]["id"] == "Journey.md",
        )
        check("vectors cached", cache.is_file())

        calls = []
        orig = model.encode
        model.encode = lambda t: (calls.append(t), orig(t))[1]
        Library(en, model=model, cache=cache)
        check("cache reused: nothing re-encoded", calls == [])
        write(en, "Journey.md", "# Journey\n\ntrip travel, nine days\n", 1_800_000_900)
        calls.clear()
        lib3 = Library(en, model=model, cache=cache)
        check(
            "one note changed: only its chunks re-encoded",
            len(calls) == 1
            and "nine days" in calls[0]
            and lib3.vectors.shape == (3, 8),
        )

        names = [t["function"]["name"] for t in protocol.TOOLS]
        check(
            "protocol: search_notes and read_note, both named in the system block",
            names == ["search_notes", "read_note"]
            and all(n in protocol.SYSTEM for n in names),
        )
        check(
            "tags parse as in Hermes",
            hs.tags_of("#a b #c-d `#code` #12 (#e)") == {"a", "c-d", "e"},
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_library: " + ("all ok" if not FAILED else f"{len(FAILED)} failed"))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
