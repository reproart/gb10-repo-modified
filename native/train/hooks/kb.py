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
Russian endings); pure Python, no index on disk (the corpus builds in well
under a second).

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


def words(text):
    out = []
    for w in WORD.findall(text.lower()):
        w = w.strip(".-_")
        if not w:
            continue
        out.append(w)
        parts = [p for p in re.split(r"[_.\-]", w) if p]
        if len(parts) > 1:
            out += parts
        for p in parts:
            if len(p) > 7 and not p.isdigit():
                out.append(p[:6] + "~")
    return out


def default_files(root=NATIVE):
    files = [p for p in root.rglob("*.md") if "results" not in p.relative_to(root).parts]
    files += sorted(root.glob("*/config.sh")) + sorted(root.glob("models/*.sh"))
    return sorted(set(files))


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


def chunk_shell(path, text):
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith("#!"):
            continue
        var = re.search(r"^([A-Z][A-Z0-9_]+)=", block, re.MULTILINE)
        for piece in split_long(block):
            out.append((var.group(1) if var else "", piece))
    return out


class KB:
    def __init__(self, files=None, root=NATIVE, edits=None):
        self.root = Path(root)
        self.chunks = []
        for path in files or default_files(self.root):
            text = Path(path).read_text(errors="replace")
            rel = str(Path(path).relative_to(self.root.parent)) if Path(path).is_absolute() else str(path)
            parts = chunk_shell(path, text) if str(path).endswith(".sh") else chunk_markdown(path, text)
            for n, (title, body) in enumerate(parts):
                for old, new in (edits or {}).items():
                    body = body.replace(old, new)
                self.chunks.append({"id": f"{rel}#{n}", "path": rel, "title": title, "text": body})
        self.tf = [Counter(words(f"{c['path']} {c['title']} {c['text']}")) for c in self.chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query, k=3, k1=1.4, b=0.75):
        q = Counter(words(query))
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for w, qn in q.items():
                f = tf.get(w)
                if f:
                    s += self.idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * self.len[i] / self.avg)) * min(qn, 2)
            if s > 0:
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
            text = h["text"] if len(h["text"]) <= max_chars else h["text"][:max_chars] + " …"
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
    a = ap.parse_args()
    kb = KB()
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
