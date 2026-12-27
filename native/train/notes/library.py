#!/usr/bin/env python3
"""The user's notes library (a snapshot of the iA Writer folder) as the backend of the shared-notes tools
(protocol.py): what search_notes and read_note return while training data is collected and an adapter is
evaluated.

    python3 library.py stats                          # notes, chunks, tags, notes marked to learn from
    python3 library.py search "когда продлевать страховку"
    python3 library.py search --exact "AB-1234"
    python3 library.py search --tags "#trip" "-#done"
    python3 library.py read "Путешествия/Грузия 2027.md"
    python3 library.py call search_notes '{"query": "...", "limit": 3}'   # the tool's answer, as the model sees it

The library is a folder of .md / .markdown / .mdx / .txt / .text files in sub-folders (NOTES_DIR, default
~/.cache/gb10-train/notes/library): a copy of the iA Writer library made by Rebox or Hermes, read here and
never written. Hidden folders and files, iA Writer's .backup files and files over 2 MB are skipped; iCloud
placeholders (".Name.md.icloud": not downloaded on the Mac) are counted, so stats can say a copy is incomplete.

A note's id is its path inside the library with "/", its title its file name without the extension (iA Writer
names files after their title), its date the file's modification date (the copy keeps it). Authorship comes
from the Markdown Annotations block at the end of a file (iA Writer's; Hermes marks its own text there):
written_by names who wrote the returned text ("the user" for the user).

Search, as Hermes and Rebox search (hermes_search.py): query = chunks by meaning (potion.py) and BM25 words,
fused, gated for relevance, a hit expanded to its section when that fits; without the model, words only
(stats says which). exact = notes that contain the text (case and ё/е ignored), newest first, the text around
the first match. tags = a filter on either, or alone the newest notes with them.
Vectors are kept in NOTES_CACHE (default ~/.cache/gb10-train/notes/index.npz) per file, by size and mtime.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime
import json
import os
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import hermes_search as hs
import numpy as np
import potion
import protocol

SUFFIXES = (".md", ".markdown", ".mdx", ".txt", ".text")
MAX_FILE_BYTES = 2 * 1024 * 1024
DEFAULT_DIR = Path(
    os.environ.get("NOTES_DIR", Path.home() / ".cache/gb10-train/notes/library")
)
DEFAULT_CACHE = Path(
    os.environ.get("NOTES_CACHE", Path.home() / ".cache/gb10-train/notes/index.npz")
)
LEARN_TAG = os.environ.get("NOTES_LEARN_TAG", "learn")
#: the folder (hidden, so never a note) where the clients keep the questions the user approved per note
LEARN_DIR = ".learn"
EXACT_AROUND = 300


@dataclass
class Note:
    id: str
    title: str
    folder: str
    mtime_ns: int
    size: int
    text: str
    tags: set
    #: (line with spaces collapsed, who wrote in it) for the lines someone else than the user wrote in
    others: list = field(default_factory=list)
    #: the file's own path inside the library (id is its NFC form)
    path: str = ""

    @property
    def date(self) -> str:
        return datetime.datetime.fromtimestamp(self.mtime_ns / 1e9).strftime("%Y-%m-%d")  # noqa: DTZ006 (the user's day)

    def writers(self, piece: str) -> list:
        """Who wrote the lines of piece: names, "the user" for the user's own."""
        wanted = [" ".join(line.split()) for line in piece.split("\n") if line.strip()]
        found, mine = [], False
        for w in wanted:
            names = next(
                (who for line, who in self.others if line and (line in w or w in line)),
                None,
            )
            if names is None:
                mine = True
            else:
                found.extend(names)
        out = (["the user"] if mine else []) + found
        return list(dict.fromkeys(out)) or ["the user"]


def read_note_file(root: Path, rel: str, st) -> Note:
    raw = (root / rel).read_bytes().decode("utf-8", errors="replace")
    text, authors = hs.split(raw)
    text = text.replace("\r\n", "\n")
    others = []
    if authors is not None and any(authors):
        for line, who in zip(text.splitlines(), hs.line_authors(text, authors)):
            if any(who):
                others.append(
                    (
                        " ".join(line.split()),
                        [hs.name_of(w) if w else "the user" for w in who],
                    )
                )
    # macOS often hands names (and some texts) over decomposed (NFD: "й" as "и" + a mark); the model writes NFC
    rel_nfc, text = _nfc(rel), _nfc(text)
    folder, _, name = rel_nfc.rpartition("/")
    return Note(
        id=rel_nfc,
        title=os.path.splitext(name)[0],
        folder=folder,
        mtime_ns=st.st_mtime_ns,
        size=st.st_size,
        text=text,
        tags=hs.tags_of(text),
        others=[(_nfc(line), who) for line, who in others],
        path=rel,
    )


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _fold(text: str) -> str:
    return text.lower().replace("ё", "е")


class Library:
    def __init__(
        self, root: Path = DEFAULT_DIR, model=None, cache: Path | None = DEFAULT_CACHE
    ):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"no notes library at {self.root} (NOTES_DIR)")
        self.model = model
        self.notes: dict = {}
        self.placeholders = 0
        self.skipped_large = 0
        for current, dirs, files in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(files):
                path = Path(current) / name
                if name.startswith(".") and name.endswith(".icloud"):
                    self.placeholders += 1
                    continue
                if name.startswith(".") or path.suffix.lower() not in SUFFIXES:
                    continue
                st = path.stat()
                if st.st_size > MAX_FILE_BYTES:
                    self.skipped_large += 1
                    continue
                note = read_note_file(
                    self.root, path.relative_to(self.root).as_posix(), st
                )
                self.notes[note.id] = note
        self.chunks: list = []  # dicts: note, section, section_index, text, embed_text
        self.spans: dict = {}  # note id -> (start, count) in chunks
        for rel, note in self.notes.items():
            pieces = hs.chunk_document(note.text, note.title)
            self.spans[rel] = (len(self.chunks), len(pieces))
            self.chunks.extend(
                {
                    "note": rel,
                    "section": p.section,
                    "section_index": p.section_index,
                    "text": p.text,
                    "embed_text": p.embed_text,
                }
                for p in pieces
            )
        self.bm25 = hs.Bm25(
            [f"{c['note']} {c['section']} {c['text']}" for c in self.chunks]
        )
        self.vectors = self._vectors(cache) if model is not None else None

    # -- vectors ------------------------------------------------------------------------------------------------
    def _vectors(self, cache: Path | None) -> np.ndarray:
        kept: dict = {}
        if cache is not None and cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"]))
                    if meta.get("revision") == potion.HF_REVISION:
                        allv = z["vectors"]
                        for rel, (mtime, size, start, count) in meta["files"].items():
                            kept[rel] = (mtime, size, allv[start : start + count])
            except (OSError, ValueError, KeyError):
                kept = {}
        parts, files, changed = [], {}, False
        for rel, (start, count) in self.spans.items():
            note = self.notes[rel]
            old = kept.get(rel)
            if (
                old
                and old[0] == note.mtime_ns
                and old[1] == note.size
                and len(old[2]) == count
            ):
                v = old[2]
            else:
                changed = True
                v = (
                    np.stack(
                        [
                            self.model.encode(c["embed_text"])
                            for c in self.chunks[start : start + count]
                        ]
                    )
                    if count
                    else np.zeros((0, self.model.dim), dtype=np.float32)
                )
            files[rel] = (note.mtime_ns, note.size, sum(len(p) for p in parts), count)
            parts.append(v.astype(np.float32))
        vectors = (
            np.concatenate(parts)
            if parts
            else np.zeros((0, self.model.dim), dtype=np.float32)
        )
        if cache is not None and (changed or set(kept) != set(files)):
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.stem + ".part.npz")
            np.savez(
                tmp,
                vectors=vectors,
                meta=json.dumps({"revision": potion.HF_REVISION, "files": files}),
            )
            tmp.replace(cache)
        return vectors

    # -- search -------------------------------------------------------------------------------------------------
    def _allowed(self, tags) -> set | None:
        have, lack = hs.parse_filter(tags)
        if not have and not lack:
            return None
        return {rel for rel, n in self.notes.items() if hs.passes(n.tags, have, lack)}

    def _result(
        self, note: Note, section: str, text: str, matched_by: str, relevance=None
    ) -> dict:
        if len(text) > protocol.RESULT_CHARS:
            text = text[: protocol.RESULT_CHARS].rstrip() + " …"
        out = {
            "id": note.id,
            "title": note.title,
            "folder": note.folder,
            "date": note.date,
            "tags": sorted(note.tags),
            "section": section,
            "text": text,
            "written_by": note.writers(text),
            "matched_by": matched_by,
        }
        if relevance is not None:
            out["relevance"] = round(relevance, 3)
        return out

    def _section_text(self, doc: int) -> str:
        c = self.chunks[doc]
        start, count = self.spans[c["note"]]
        whole = "\n\n".join(
            s["text"]
            for s in self.chunks[start : start + count]
            if s["section_index"] == c["section_index"]
        )
        return whole if len(whole) <= protocol.RESULT_CHARS else c["text"]

    def search(
        self,
        query: str,
        tags=None,
        limit: int = protocol.DEFAULT_LIMIT,
        only: set | None = None,
    ) -> list:
        limit = max(1, min(int(limit or protocol.DEFAULT_LIMIT), protocol.MAX_LIMIT))
        if not self.chunks or not query.strip():
            return []
        allowed = self._allowed(tags)
        if only is not None:
            allowed = only if allowed is None else allowed & only
        if self.vectors is not None:
            wanted = (
                len(self.chunks) if allowed is not None else limit * hs.CANDIDATE_FACTOR
            )
            vec = hs.vector_hits(self.vectors, self.model.encode(query), wanted)
            threshold = hs.DEFAULT_COSINE_THRESHOLD
        else:
            vec, threshold = (
                [],
                1.01,
            )  # words only: the gate passes BM25 hits that hold every informative word
        candidates = hs.fuse(self.bm25, query, vec)
        if allowed is not None:
            candidates = [
                c for c in candidates if self.chunks[c.doc]["note"] in allowed
            ]
        results, seen = [], set()
        for hit in hs.gate(candidates, threshold, limit * 2):
            c = self.chunks[hit.doc]
            key = (c["note"], c["section_index"])
            if key in seen:
                continue
            seen.add(key)
            results.append(
                self._result(
                    self.notes[c["note"]],
                    c["section"],
                    self._section_text(hit.doc),
                    hit.matched_by,
                    hit.relevance,
                )
            )
            if len(results) >= limit:
                break
        return results

    def exact(self, text: str, tags=None, limit: int = protocol.DEFAULT_LIMIT) -> list:
        limit = max(1, min(int(limit or protocol.DEFAULT_LIMIT), protocol.MAX_LIMIT))
        needle = _fold(text.strip())
        if not needle:
            return []
        allowed = self._allowed(tags)
        found = []
        for rel, note in self.notes.items():
            if allowed is not None and rel not in allowed:
                continue
            hay = _fold(note.text)
            at = hay.find(needle)
            in_title = needle in _fold(note.title)
            if at < 0 and not in_title:
                continue
            found.append((note, max(at, 0), hay.count(needle)))
        found.sort(key=lambda f: -f[0].mtime_ns)
        out = []
        for note, at, count in found[:limit]:
            lo = max(0, at - EXACT_AROUND)
            hi = min(len(note.text), at + len(needle) + EXACT_AROUND)
            piece = (
                ("… " if lo else "")
                + note.text[lo:hi].strip()
                + (" …" if hi < len(note.text) else "")
            )
            r = self._result(note, self._section_at(note, at), piece, "exact")
            r["matches"] = count
            out.append(r)
        return out

    def _section_at(self, note: Note, at: int) -> str:
        path = ""
        for line in note.text[:at].split("\n"):
            m = hs._HEADING.match(line)
            if m:
                path = m.group(
                    2
                ).strip()  # the nearest heading (enough to point at the place)
        return path

    def by_tags(self, tags, limit: int = protocol.DEFAULT_LIMIT) -> list:
        limit = max(1, min(int(limit or protocol.DEFAULT_LIMIT), protocol.MAX_LIMIT))
        allowed = self._allowed(tags) or set()
        notes = sorted((self.notes[r] for r in allowed), key=lambda n: -n.mtime_ns)[
            :limit
        ]
        return [self._result(n, "", n.text, "tags") for n in notes]

    def find(self, ref: str) -> Note | None:
        """A note by id, or by title / file name when that names exactly one."""
        ref = _nfc(ref.strip().strip("/"))
        if ref in self.notes:
            return self.notes[ref]
        same = [
            n
            for n in self.notes.values()
            if _fold(n.title) == _fold(ref)
            or _fold(n.id.rsplit("/", 1)[-1]) == _fold(ref)
        ]
        return same[0] if len(same) == 1 else None

    def edited(self, note_id: str, old: str, new: str) -> Library:
        """The library with old replaced by new in one note: the base of a counterfactual question (the note
        says something else than the model saw before, and the answer has to follow the note)."""
        note = self.notes[note_id]
        changed = dataclasses.replace(note, text=note.text.replace(old, new))
        lib = copy.copy(self)
        lib.notes = dict(self.notes)
        lib.notes[note_id] = changed
        start, count = self.spans[note_id]
        pieces = hs.chunk_document(changed.text, changed.title)
        fresh = [
            {
                "note": note_id,
                "section": p.section,
                "section_index": p.section_index,
                "text": p.text,
                "embed_text": p.embed_text,
            }
            for p in pieces
        ]
        lib.chunks = self.chunks[:start] + fresh + self.chunks[start + count :]
        shift = len(fresh) - count
        lib.spans = {
            r: ((s + shift) if s > start else s, c) for r, (s, c) in self.spans.items()
        }
        lib.spans[note_id] = (start, len(fresh))
        lib.bm25 = hs.Bm25(
            [f"{c['note']} {c['section']} {c['text']}" for c in lib.chunks]
        )
        if self.vectors is not None:
            v = (
                np.stack([self.model.encode(c["embed_text"]) for c in fresh]).astype(
                    np.float32
                )
                if fresh
                else np.zeros((0, self.model.dim), dtype=np.float32)
            )
            lib.vectors = np.concatenate(
                [self.vectors[:start], v, self.vectors[start + count :]]
            )
        return lib

    def approved(self, note_id: str) -> list | None:
        """The questions the user approved for a note (PROTOCOL.md, "Marking notes to learn from"): the items of
        <note folder>/.learn/<file name>.json, or None when there is no such file."""
        note = self.notes[note_id]
        for rel in dict.fromkeys((note.path or note.id, note.id)):
            folder, _, name = rel.rpartition("/")
            f = self.root / folder / LEARN_DIR / (name + ".json")
            if f.is_file():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return []
                items = data.get("questions") if isinstance(data, dict) else None
                return (
                    [i for i in items if isinstance(i, dict)]
                    if isinstance(items, list)
                    else []
                )
        return None

    def learn(self, tag: str = LEARN_TAG) -> list:
        return [n for n in self.notes.values() if tag.lower() in n.tags]

    # -- the tools ----------------------------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> str:
        """The answer of a tool of protocol.py, as the model sees it (JSON text)."""
        args = args if isinstance(args, dict) else {}
        if name == protocol.SEARCH:
            query, exact = str(args.get("query") or ""), str(args.get("exact") or "")
            tags, limit = args.get("tags"), args.get("limit") or protocol.DEFAULT_LIMIT
            if isinstance(tags, str):
                tags = tags.split()
            if exact and query:
                only = {r["id"] for r in self.exact(exact, tags, protocol.MAX_LIMIT)}
                results = self.search(query, tags, limit, only=only)
            elif exact:
                results = self.exact(exact, tags, limit)
            elif query:
                results = self.search(query, tags, limit)
            elif tags:
                results = self.by_tags(tags, limit)
            else:
                return json.dumps(
                    {"error": "Give query, exact or tags."}, ensure_ascii=False
                )
            out: dict = {"results": results}
            if not results:
                out["note"] = (
                    "Nothing found. Try other words, the other language, exact text or a tag."
                )
            elif query and self.vectors is None:
                out["note"] = (
                    "Searched by words only (the embedding model is not installed)."
                )
            return json.dumps(out, ensure_ascii=False)
        if name == protocol.READ:
            note = self.find(str(args.get("id") or ""))
            if note is None:
                return json.dumps(
                    {
                        "error": f"No note {args.get('id')!r}: use an id from {protocol.SEARCH}."
                    },
                    ensure_ascii=False,
                )
            text = note.text
            cut = len(text) > protocol.READ_CHARS
            out = {
                "id": note.id,
                "title": note.title,
                "folder": note.folder,
                "date": note.date,
                "tags": sorted(note.tags),
                "written_by": note.writers(text),
                "text": text[: protocol.READ_CHARS],
            }
            if cut:
                out["note"] = "Cut: the note is longer."
            return json.dumps(out, ensure_ascii=False)
        return json.dumps({"error": f"Unknown tool {name!r}."}, ensure_ascii=False)

    def stats(self) -> dict:
        tags: dict = {}
        for n in self.notes.values():
            for t in n.tags:
                tags[t] = tags.get(t, 0) + 1
        return {
            "root": str(self.root),
            "notes": len(self.notes),
            "chunks": len(self.chunks),
            "folders": len({n.folder for n in self.notes.values()}),
            "with_authorship": sum(1 for n in self.notes.values() if n.others),
            "learn_tag": LEARN_TAG,
            "to_learn": len(self.learn()),
            "search": "meaning + words"
            if self.vectors is not None
            else "words only (python3 potion.py fetch)",
            "not_downloaded": self.placeholders,
            "skipped_large": self.skipped_large,
            "top_tags": sorted(tags.items(), key=lambda kv: -kv[1])[:20],
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument(
        "--words-only", action="store_true", help="do not load the embedding model"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    s = sub.add_parser("search")
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--exact", default="")
    s.add_argument("--tags", nargs="*", default=None)
    s.add_argument("--limit", type=int, default=protocol.DEFAULT_LIMIT)
    r = sub.add_parser("read")
    r.add_argument("id")
    c = sub.add_parser("call")
    c.add_argument("tool")
    c.add_argument("args", help="JSON")
    a = ap.parse_args()
    try:
        lib = Library(a.dir, model=None if a.words_only else potion.load())
    except FileNotFoundError as e:
        sys.exit(
            f"{e}.\nCopy the iA Writer library here first, from the Mac (or let Rebox / Hermes do it), e.g.:\n"
            f"  ssh <spark> mkdir -p {a.dir}\n"
            f"  rsync -a --delete --include '.learn/***' --exclude '.*/' --exclude '*.backup' \\\n"
            f'    "$HOME/Library/Mobile Documents/27N4MQEA55~pro~writer/Documents/" <spark>:{a.dir}/'
        )
    if a.cmd == "stats":
        print(json.dumps(lib.stats(), ensure_ascii=False, indent=1))
        if lib.placeholders:
            print(
                f"!! {lib.placeholders} notes are iCloud placeholders (not downloaded on the Mac): the copy is incomplete",
                file=sys.stderr,
            )
        return
    if a.cmd == "search":
        args = {"query": a.query, "exact": a.exact, "tags": a.tags, "limit": a.limit}
        out = json.loads(lib.call(protocol.SEARCH, args))
    elif a.cmd == "read":
        out = json.loads(lib.call(protocol.READ, {"id": a.id}))
    else:
        out = json.loads(lib.call(a.tool, json.loads(a.args)))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
