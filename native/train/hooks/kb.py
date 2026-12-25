#!/usr/bin/env python3
"""The knowledge base for the "hooks" pilot: this repository's docs and lane
configs as searchable chunks, the backend of the model's kb_search(query) tool.

    python3 kb.py search "sglang-qwen4 default port"
    python3 kb.py search "доля памяти по умолчанию для nvfp4" -k 5
    python3 kb.py stats

Chunks: markdown split at headings (## and deeper; long sections again at
paragraphs, ~1,500 characters at most), shell configs split at blank lines
(a knob's comment block with its VAR="${VAR:-default}" line stays together).
Every chunk carries its path and heading trail, so a hit says where it is.

Search: BM25 over lowercased words, identifier parts (MEM_FRACTION -> mem,
fraction) and a crude stem (the first 6 letters of longer words, enough for
Russian endings), common Russian words bridged to the English of the configs
(порт -> port, доля памяти -> memory fraction); path and heading words weigh
more than body words; a chunk that defines a knob the query names
(KNOB="${KNOB:-...}") and a chunk in the lane or profile the query names rank
higher. Pure Python, no index on disk (the corpus builds in ~0.2 s). On the
237 config questions the defining chunk comes first for all of them (plain
BM25: 39%, in the top 3: 60%); the top 3 passages hold the answer for 42 of the
48 doc and trap questions (plain: 37).

Any folder: KB(roots=[...]) indexes its markdown, text and shell files;
kb_mcp.py serves it to MCP clients.

Edits: KB(..., edits={"old": "new", ...}) rewrites those strings in every chunk
before indexing: the counterfactual base for the "the base wins over memory"
examples and for the 10%-of-facts-changed test.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[2]
MAX_CHARS = 1500
WORD = re.compile(r"[0-9A-Za-zА-Яа-яЁё_.\-]+")


# Russian words of a question -> the English the configs and most docs use
# (matched by prefix, so endings do not matter): "порт" finds PORT.
RU_EN = {
    "порт": "port", "памят": "memory mem", "доля": "fraction", "доли": "fraction", "контекст": "context",
    "кэш": "cache", "кеш": "cache", "модел": "model", "адаптер": "adapter lora", "черновик": "draft",
    "драфт": "draft", "шаг": "steps", "токен": "tokens token", "словар": "vocab", "вес": "weights",
    "стратег": "strategy", "образ": "image", "репозитор": "repo", "коммит": "commit", "ревизи": "revision",
    "каталог": "dir", "папк": "dir", "путь": "path dir", "пут": "path", "имя": "name", "имен": "name",
    "размер": "size", "длин": "length", "запрос": "requests", "поток": "threads", "пакет": "batch",
    "батч": "batch", "квант": "quant", "точност": "dtype precision", "тип": "dtype type", "ранг": "rank",
    "скорост": "speed", "замер": "measurements", "профил": "profile", "лини": "lane", "ядр": "kernel",
    "бэкенд": "backend", "сервер": "server serve", "хост": "host", "ключ": "key", "патч": "patch",
}
RU_STEMS = sorted(RU_EN, key=len, reverse=True)


def words(text):
    out = []
    for w in WORD.findall(text.lower()):
        w = w.strip(".-_")
        if not w:
            continue
        out.append(w)
        if "а" <= w[0] <= "я" or w[0] == "ё":
            stem = next((s for s in RU_STEMS if w.startswith(s) and len(w) - len(s) <= 5), None)
            if stem:
                out += RU_EN[stem].split()
        parts = [p for p in re.split(r"[_.\-]", w) if p]
        if len(parts) > 1:
            out += parts
        for p in parts:
            if len(p) > 7 and not p.isdigit():
                out.append(p[:6] + "~")
    return out


SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "results", "data", "dist", "build"}


def default_files(root=NATIVE):
    """This repository: its markdown and the lanes' configs; any other root: its
    markdown, text and shell files (dot-directories, results, data, builds skipped)."""
    root = Path(root)
    if root.resolve() == NATIVE:
        files = [p for p in root.rglob("*.md") if "results" not in p.relative_to(root).parts]
        files += sorted(root.glob("*/config.sh")) + sorted(root.glob("models/*.sh"))
        return sorted(set(files))
    out = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).parts
        if p.suffix in (".md", ".txt", ".sh") and p.is_file() \
                and not any(d in SKIP_DIRS or d.startswith(".") for d in rel[:-1]):
            out.append(p)
    return sorted(out)


def chunk_markdown(path, text):
    out, trail, buf = [], [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for piece in split_long(body):
                out.append((" > ".join(trail), piece))
        buf.clear()

    fence = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        m = None if fence else re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            trail[:] = trail[: level - 1] + [m.group(2).strip()]
            continue
        buf.append(line)
    flush()
    return out


def split_long(body):
    if len(body) <= MAX_CHARS:
        return [body]
    pieces, cur = [], ""
    for para in re.split(r"\n\s*\n", body):
        if cur and len(cur) + len(para) > MAX_CHARS:
            pieces.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
        while len(cur) > MAX_CHARS * 2:  # one huge paragraph (a table): cut at lines
            cut = cur.rfind("\n", 0, MAX_CHARS) or MAX_CHARS
            pieces.append(cur[:cut])
            cur = cur[cut:].lstrip("\n")
    if cur:
        pieces.append(cur)
    return pieces


DEFINES = re.compile(r"^\s*(?:export\s+|local\s+|readonly\s+)?([A-Za-z_][A-Za-z0-9_]*)=", re.MULTILINE)


def chunk_shell(path, text):
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith("#!"):
            continue
        for piece in split_long(block):
            names = [n for n in DEFINES.findall(piece) if n.isupper() or "_" in n]
            out.append((" ".join(dict.fromkeys(names)), piece))
    return out


def shown(text, max_chars, shell=False):
    """A chunk cut to max_chars at a line end. In a shell file the assignments of the cut part
    follow the cut: a knob's KNOB="${KNOB:-default}" line comes after its comment, so a long
    comment would otherwise hide the default the passage is about (39 of 367 shell chunks
    of this repository did)."""
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    nl = head.rfind("\n")
    head = head[:nl] if nl > max_chars // 2 else head
    defs = [ln for ln in text[len(head):].splitlines() if DEFINES.match(ln)] if shell else []
    return head + "\n…\n" + "\n".join(defs) if defs else head + " …"


class KB:
    """Chunks and a BM25 index over them. Knob names and places get help plain
    BM25 lacks: a chunk that defines a knob the query names (KNOB=... in a
    shell file) and a chunk whose path names a lane or profile the query names
    (sglang-qwen4, gemma4-31b) are ranked up; path and heading words count
    FIELD times."""

    DEFINE_BOOST = 1.0  # x(1 + this) for a chunk defining a knob of the query
    PLACE_BOOST = 0.3  # x(1 + this) for a chunk whose path names a place of the query
    FIELD = 4  # weight of path and heading words against body words

    def __init__(self, files=None, root=NATIVE, edits=None, roots=None):
        self.roots = [Path(r).resolve() for r in roots or [root]]
        self.root = self.roots[0]
        self.chunks = []
        self.files = {}  # shown path -> file on disk
        for path in files or [f for r in self.roots for f in default_files(r)]:
            text = Path(path).read_text(errors="replace")
            rel = self.shown(path)
            self.files[rel] = Path(path)
            shell = str(path).endswith(".sh")
            parts = chunk_shell(path, text) if shell else chunk_markdown(path, text)
            for n, (title, body) in enumerate(parts):
                for old, new in (edits or {}).items():
                    body = body.replace(old, new)
                self.chunks.append({"id": f"{rel}#{n}", "path": rel, "title": title, "text": body,
                                    "defines": title.split() if shell else []})
        self.tf, self.knobs, self.places = [], {}, {}
        for i, c in enumerate(self.chunks):
            tf = Counter(words(c["text"]))
            for w in words(f"{c['path']} {c['title']}"):
                tf[w] += self.FIELD
            self.tf.append(tf)
            for name in c["defines"]:
                self.knobs.setdefault(name.lower(), set()).add(i)
            for part in Path(c["path"]).with_suffix("").parts:
                self.places.setdefault(part.lower(), set()).add(i)
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        # a place in nearly every path (native, config) says nothing
        self.places = {p: ids for p, ids in self.places.items() if len(ids) < n / 4}

    def shown(self, path):
        """A file's path as hits show it: from its root's name (native/sglang-qwen4/config.sh)."""
        p = Path(path)
        if not p.is_absolute():
            return str(p)
        for r in self.roots:
            if p.resolve().is_relative_to(r):
                return str(p.resolve().relative_to(r.parent))
        return str(p)

    def search(self, query, k=3, path=None, k1=1.4, b=0.75):
        """The k best chunks for the query; path: only files whose path contains it."""
        q = Counter(words(query))
        knob_hits = set().union(*(self.knobs[w] for w in q if w in self.knobs))
        place_hits = set().union(*(self.places[w] for w in q if w in self.places))
        scores = []
        for i, tf in enumerate(self.tf):
            if path and path not in self.chunks[i]["path"]:
                continue
            s = 0.0
            for w, qn in q.items():
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.len[i] / self.avg)) * min(qn, 2)
            if s > 0:
                s *= (1 + self.DEFINE_BOOST * (i in knob_hits)) * (1 + self.PLACE_BOOST * (i in place_hits))
                scores.append((s, i))
        scores.sort(reverse=True)
        return [dict(self.chunks[i], score=round(s, 2)) for s, i in scores[:k]]

    def tool_result(self, query, k=3, max_chars=1200):
        """What the model sees for kb_search(query): the top chunks with where they are."""
        hits = self.search(query, k)
        if not hits:
            return "No results."
        out = []
        for h in hits:
            text = shown(h["text"], max_chars, h["path"].endswith(".sh"))
            where = h["path"] + (f" ({h['title']})" if h["title"] else "")
            out.append(f"[{where}]\n{text}")
        return "\n\n---\n\n".join(out)


TOOL = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": ("Search this project's knowledge base: the documentation and configuration of the "
                        "DGX Spark model-serving repository (lanes, knobs and their defaults, measurements, "
                        "patches, findings). Returns the best-matching passages with their file."),
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string", "description": "what to look for"}},
                       "required": ["query"]},
    },
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=3)
    s.add_argument("--json", action="store_true")
    sub.add_parser("stats")
    ap.add_argument("--root", action="append", help="a folder to index instead of this repository (repeatable)")
    a = ap.parse_args()
    kb = KB(roots=a.root) if a.root else KB()
    if a.cmd == "stats":
        by = Counter(c["path"] for c in kb.chunks)
        print(f"{len(kb.chunks)} chunks from {len(by)} files, {len(kb.idf)} distinct terms, "
              f"mean {kb.avg:.0f} terms a chunk")
        for p, n in by.most_common(8):
            print(f"   {n:>4}  {p}")
        return
    hits = kb.search(a.query, a.k)
    if a.json:
        json.dump(hits, sys.stdout, ensure_ascii=False, indent=1)
        return
    for h in hits:
        print(f"{h['score']:7.2f}  {h['id']}  {h['title'][:70]}")
        print("         " + h["text"][:300].replace("\n", "\n         ") + "\n")


if __name__ == "__main__":
    main()
