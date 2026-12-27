"""The parts of Hermes' notes search that decide what a search returns, so the library here ranks as the clients do:
heading-aware chunks, #tags, the hybrid of vectors and BM25 (RRF for order, a cosine gate for relevance), and who
wrote what (Markdown Annotations, iA Writer's authorship block).

Adapted from reproart/hermes-agent (commit e1745a17), MIT License, Copyright (c) 2025 Nous Research; see
THIRD_PARTY.md:
- chunks:      plugins/semantic_search/chunker.py
- tags:        plugins/note_authorship/tags.py
- hybrid:      plugins/semantic_search/hybrid.py (itself after Rebox's hybrid-search.ts)
- authorship:  plugins/note_authorship/markup.py (split, line_authors, name_of)
Changes: one module, no Hermes imports; graphemes fall back to code points when wcwidth is missing.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

# ---- chunks ---------------------------------------------------------------------------------------------------
CHUNK_TARGET = 800
CHUNK_MAX = 1200
OVERLAP = 150

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE_END = re.compile(r"(?<=[.!?…。！？])\s+|\n+")


@dataclass
class Chunk:
    text: str
    embed_text: str
    section: str
    section_index: int


def split_sections(markdown: str) -> list:
    """(heading path, body) pairs; empty bodies are dropped."""
    sections: list = []
    stack: list = []
    current: list = []
    path = ""
    fence: str | None = None

    def flush() -> None:
        body = "\n".join(current).strip()
        if body:
            sections.append((path, body))
        current.clear()

    for line in markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        marker = _FENCE.match(line)
        if marker:
            if fence is None:
                fence = marker.group(1)
            elif marker.group(1) == fence:
                fence = None
            current.append(line)
            continue
        heading = None if fence else _HEADING.match(line)
        if heading:
            flush()
            level = len(heading.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading.group(2).strip()))
            path = " › ".join(title for _level, title in stack)
            continue
        current.append(line)
    flush()
    return sections


def _split_blocks(body: str) -> list:
    blocks: list = []
    buf: list = []
    fence: str | None = None

    def push(code: bool = False) -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append((text, code))
        buf.clear()

    for line in body.split("\n"):
        marker = _FENCE.match(line)
        if marker and fence is None:
            push()
            fence = marker.group(1)
            buf.append(line)
            continue
        if fence is not None:
            buf.append(line)
            if marker and marker.group(1) == fence:
                fence = None
                push(True)
            continue
        if not line.strip():
            push()
        else:
            buf.append(line)
    push(fence is not None)
    return blocks


def _longest(target: int) -> int:
    return target * CHUNK_MAX // CHUNK_TARGET


def _split_units(text: str, code: bool, target: int) -> list:
    units = (
        text.split("\n")
        if code
        else [u for u in _SENTENCE_END.split(text) if u and u.strip()]
    )
    out: list = []
    for unit in units:
        if len(unit) <= _longest(target):
            out.append(unit)
        else:
            out.extend(unit[i : i + target] for i in range(0, len(unit), target))
    return out


def _split_balanced(text: str, code: bool, target: int) -> list:
    units = _split_units(text, code, target)
    sep = "\n" if code else " "
    total = sum(len(u) + 1 for u in units)
    pieces = max(1, math.ceil(total / target))
    budget = math.ceil(total / pieces)
    out: list = []
    cur = ""
    for unit in units:
        if cur and len(cur) + len(unit) + 1 > budget and len(out) < pieces - 1:
            out.append(cur)
            cur = unit
        else:
            cur = f"{cur}{sep}{unit}" if cur else unit
    if cur:
        out.append(cur)
    return out


def _overlap_tail(text: str) -> str:
    if len(text) <= OVERLAP:
        return text
    tail = text[-OVERLAP:]
    match = re.search(r"\s", tail)
    return (tail[match.end() :] if match else tail).strip()


def chunk_document(
    markdown: str, filename: str = "", target: int = CHUNK_TARGET
) -> list:
    chunks: list = []
    for section_index, (path, body) in enumerate(split_sections(markdown)):
        texts: list = []
        cur = ""
        for text, code in _split_blocks(body):
            oversized = len(text) > (
                _longest(target) * 5 // 4 if code else _longest(target)
            )
            for part in _split_balanced(text, code, target) if oversized else [text]:
                if cur and len(cur) + len(part) + 2 > target:
                    texts.append(cur)
                    cur = part
                else:
                    cur = f"{cur}\n\n{part}" if cur else part
        if cur:
            texts.append(cur)
        label = " › ".join(p for p in (filename, path) if p)
        for i, text in enumerate(texts):
            overlap = f"{_overlap_tail(texts[i - 1])}\n" if i > 0 else ""
            chunks.append(
                Chunk(
                    text=text,
                    embed_text=(f"{label}\n" if label else "") + overlap + text,
                    section=path,
                    section_index=section_index,
                )
            )
    return chunks


# ---- tags -----------------------------------------------------------------------------------------------------
_TAG_FENCE = re.compile(r"^[ \t]*(```|~~~)")
_CODE = re.compile(r"`[^`\n]*`")
_TAG = re.compile(r"(?:^|[\s(\[{\"'«„—-])#(\w[\w\-/]*)")


def tags_of(text: str) -> set[str]:
    """Lowercased, without the #. Code and numbers (#12) are not tags."""
    found: set[str] = set()
    fenced = False
    for line in text.splitlines():
        if _TAG_FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            found.update(
                tag.rstrip("-/").lower() for tag in _TAG.findall(_CODE.sub(" ", line))
            )
    return {tag for tag in found if tag and not tag.isdigit()}


def parse_filter(wanted: object) -> tuple[list[str], list[str]]:
    """["#open", "-#done"] as (["open"], ["done"])."""
    items: Iterable = (
        wanted.split()
        if isinstance(wanted, str)
        else wanted
        if isinstance(wanted, list)
        else []
    )
    have: list[str] = []
    lack: list[str] = []
    for item in items:
        text = str(item).strip().lower()
        name = text.lstrip("-#").strip()
        if name:
            (lack if text.startswith("-") else have).append(name)
    return have, lack


def passes(tags: Iterable[str], have: list[str], lack: list[str]) -> bool:
    own = set(tags)
    return own.issuperset(have) and own.isdisjoint(lack)


# ---- hybrid ---------------------------------------------------------------------------------------------------
RRF_K = 60
RRF_ALPHA = 0.5
DEFAULT_COSINE_THRESHOLD = 0.35
CANDIDATE_FACTOR = 4
SECTION_BUDGET = 4000
BM25_K1 = 1.2
BM25_B = 0.75

_STOPWORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "are",
        "but",
        "not",
        "you",
        "all",
        "any",
        "can",
        "had",
        "her",
        "was",
        "one",
        "our",
        "out",
        "has",
        "his",
        "how",
        "its",
        "may",
        "new",
        "now",
        "see",
        "two",
        "way",
        "who",
        "did",
        "get",
        "let",
        "put",
        "say",
        "she",
        "too",
        "use",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "this",
        "that",
        "from",
        "have",
        "they",
        "will",
        "would",
        "there",
        "their",
        "about",
        "into",
        "than",
        "then",
        "them",
        "these",
        "those",
        "been",
        "being",
        "does",
        "doing",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "also",
        "just",
        "very",
        "should",
        "could",
        "как",
        "что",
        "это",
        "для",
        "или",
        "при",
        "так",
        "все",
        "его",
        "она",
        "они",
        "оно",
        "был",
        "была",
        "было",
        "были",
        "быть",
        "если",
        "чтобы",
        "когда",
        "где",
        "кто",
        "чем",
        "там",
        "тут",
        "уже",
        "ещё",
        "еще",
        "его",
        "её",
        "ее",
        "ним",
        "них",
        "нам",
        "вам",
        "вас",
        "нас",
        "мне",
        "меня",
        "тебя",
        "себя",
        "этот",
        "эта",
        "эти",
        "тот",
        "той",
        "тем",
        "того",
        "этом",
        "этой",
        "который",
        "которая",
        "которое",
        "которые",
        "также",
        "тоже",
        "лишь",
        "даже",
        "очень",
        "можно",
        "нужно",
        "надо",
        "есть",
        "нет",
        "без",
        "под",
        "над",
        "через",
        "после",
        "перед",
        "сколько",
        "какой",
        "какая",
        "какое",
        "какие",
        "каких",
        "каком",
        "какую",
        "почему",
        "зачем",
        "куда",
        "откуда",
        "делать",
        "why",
        "whom",
        "whose",
    ]
)
_WORD = re.compile(r"\w+", re.UNICODE)


def _raw_words(text: str) -> list:
    return _WORD.findall(text.lower().replace("ё", "е"))


def stem(word: str) -> str:
    return word if len(word) <= 4 else word[: max(4, min(len(word) - 1, 5))]


def _informative(word: str) -> bool:
    return (len(word) >= 3 or word.isdigit()) and word not in _STOPWORDS


class Bm25:
    def __init__(self, texts: Sequence[str]):
        self.tf: list = []
        self.length: list = []
        self.df: Counter = Counter()
        for text in texts:
            words = [stem(w) for w in _raw_words(text)]
            tf = Counter(words)
            self.tf.append(tf)
            self.length.append(len(words))
            self.df.update(tf.keys())
        self.avg = (sum(self.length) / len(self.length)) if self.length else 0.0

    def search(self, query: str) -> list:
        terms = list(dict.fromkeys(stem(w) for w in _raw_words(query)))
        n = len(self.tf)
        scored = []
        for doc, tf in enumerate(self.tf):
            score = 0.0
            for term in terms:
                f = tf.get(term)
                if not f:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += (
                    idf
                    * f
                    * (BM25_K1 + 1)
                    / (
                        f
                        + BM25_K1
                        * (1 - BM25_B + BM25_B * self.length[doc] / (self.avg or 1))
                    )
                )
            if score > 0:
                scored.append((doc, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored

    def anchor(self, query: str) -> tuple:
        informative = list(
            dict.fromkeys(stem(w) for w in _raw_words(query) if _informative(w))
        )
        return [t for t in informative if t in self.df], [
            t for t in informative if t not in self.df
        ]

    def has_all(self, doc: int, terms: Sequence[str]) -> bool:
        return all(t in self.tf[doc] for t in terms)


@dataclass
class Candidate:
    doc: int
    score: float
    relevance: float | None
    lexical_rank: int
    covers: bool


@dataclass
class Hit:
    doc: int
    score: float
    relevance: float | None
    matched_by: str  # "meaning" | "words"


def fuse(bm25: Bm25, query: str, vector_hits: Sequence[tuple]) -> list:
    lexical = bm25.search(query)
    lex_rank = {doc: rank for rank, (doc, _s) in enumerate(lexical)}
    vec_rank = {doc: rank for rank, (doc, _c) in enumerate(vector_hits)}
    cosine = dict(vector_hits)
    terms, absent = bm25.anchor(query)
    anchored = bool(terms) and not absent
    out = []
    for doc in set(vec_rank) | set(lex_rank):
        score = 0.0
        if doc in vec_rank:
            score += RRF_ALPHA / (RRF_K + vec_rank[doc])
        if doc in lex_rank:
            score += (1 - RRF_ALPHA) / (RRF_K + lex_rank[doc])
        out.append(
            Candidate(
                doc=doc,
                score=score * RRF_K,
                relevance=cosine.get(doc),
                lexical_rank=lex_rank.get(doc, -1),
                covers=anchored and bm25.has_all(doc, terms),
            )
        )
    out.sort(key=lambda c: -c.score)
    return out


def gate(candidates: Sequence[Candidate], threshold: float | None, top_k: int) -> list:
    """First top_k candidates that pass either half: cosine >= threshold, or a BM25 rank < top_k with every
    informative query word present."""
    kept = []
    for c in candidates:
        if len(kept) >= top_k:
            break
        meaning = threshold is None or (c.relevance or 0.0) >= threshold
        words = c.covers and 0 <= c.lexical_rank < top_k
        if meaning or words:
            kept.append(
                Hit(c.doc, c.score, c.relevance, "meaning" if meaning else "words")
            )
    return kept


def vector_hits(vectors: np.ndarray, query_vec: np.ndarray, limit: int) -> list:
    if vectors.shape[0] == 0 or limit <= 0:
        return []
    sims = vectors @ query_vec
    limit = min(limit, sims.shape[0])
    top = np.argpartition(-sims, limit - 1)[:limit]
    top = top[np.argsort(-sims[top])]
    return [(int(i), float(sims[i])) for i in top]


# ---- authorship -----------------------------------------------------------------------------------------------
_BLOCK = re.compile(
    r"(?:\A|(?<=\n))---[ \t]*\r?\n"
    r"(?P<head>[^\r\n]*?):[ \t]*(?P<covers>\d+(?:,\d+)?)[ \t]+SHA-256[ \t]+(?P<hash>[0-9a-fA-F]{20,64})[ \t]*\r?\n"
    r"(?P<lines>(?:(?!\.\.\.)[^\r\n]*\r?\n)*)\.\.\.\s*\Z"
)
_AUTHOR = re.compile(r"^(?P<key>[@&*](?:\\.|[^:\\])*):(?P<ranges>[ \t\d,]*)$")
_SIMPLE = re.compile(
    "[\t\n\x20-\x7e\xa0-\xac\xae-\u02ff\u0370-\u0482\u048a-\u0590\u2010-\u2027\u2030-\u205e\u20a0-\u20bf\u2116]*\\Z"
)


def characters(text: str) -> Sequence[str]:
    """Characters as people see them (grapheme clusters), which the block's ranges count."""
    if _SIMPLE.match(text):
        return text
    try:
        from wcwidth import iter_graphemes
    except ImportError:
        return text  # code points: a note with emoji may then fail the hash and count as the user's alone
    return list(iter_graphemes(text))


def _range(text: str) -> tuple[int, int]:
    start, _, length = text.partition(",")
    return int(start), int(length or 1)


def split(raw: str) -> tuple:
    """(the text without the block, who wrote each character or None when the block does not match the text)."""
    match = _BLOCK.search(raw)
    if not match:
        return raw, [None] * len(characters(raw))
    text = raw[: match.start()]
    chars = characters(text)
    at, length = _range(match["covers"])
    covered = "".join(chars[at : at + length]).encode("utf-8")
    text = re.sub(r"(\r?\n)(?:[ \t]*\r?\n)+\Z", r"\1", text)
    if at + length > len(chars) or not hashlib.sha256(covered).hexdigest().startswith(
        match["hash"].lower()
    ):
        return text, None
    authors: list = [None] * len(chars)
    for line in match["lines"].splitlines():
        found = _AUTHOR.match(line.strip())
        for part in found["ranges"].split() if found else ():
            start, count = _range(part)
            authors[start : start + count] = [found["key"].strip()] * len(
                authors[start : start + count]
            )
    return text, authors[: len(characters(text))]


def line_authors(text: str, authors: list) -> list:
    """Who wrote in each line, None for the user."""
    out = []
    at = 0
    for line in text.splitlines(keepends=True):
        chars = characters(line)
        out.append(
            list(
                dict.fromkeys(
                    who for char, who in zip(chars, authors[at:]) if not char.isspace()
                )
            )
        )
        at += len(chars)
    return out


def name_of(author: str) -> str:
    return re.sub(r"\\(.)", r"\1", author[1:]).strip()
