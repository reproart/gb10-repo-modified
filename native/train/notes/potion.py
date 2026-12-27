#!/usr/bin/env python3
"""potion-multilingual-128M (model2vec static embeddings) in numpy: the meaning half of the notes search,
the same model and the same pin as Hermes' and Rebox's notes search, so a search here ranks as theirs.

    python3 potion.py fetch [--dir DIR]       # once, ~530 MB, checked against SHA-256
    python3 potion.py encode "text"           # the first values of the vector

encode(text) = NFKC, ASCII punctuation set off with spaces, whitespace collapsed -> "▁" for spaces ->
Viterbi over the Unigram scores per word (unknown characters dropped) -> mean of the token vectors ->
L2 normalize. The float32 matrix is memory-mapped out of model.safetensors: only the rows a text needs
are read.

Adapted from reproart/hermes-agent, plugins/semantic_search/model.py (commit e1745a17), MIT License,
Copyright (c) 2025 Nous Research; see THIRD_PARTY.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np

HF_REPO = "minishlab/potion-multilingual-128M"
HF_REVISION = "73908c3438cf03b6a01bcb9611d62b23d0726f08"
TOKENIZER_FILE = "tokenizer.json"
WEIGHTS_FILE = "model.safetensors"
SHA256 = {
    TOKENIZER_FILE: "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1",
    WEIGHTS_FILE: "14b5eb39cb4ce5666da8ad1f3dc6be4346e9b2d601c073302fa0a31bf7943397",
}
DEFAULT_DIR = Path(
    os.environ.get(
        "GB10_POTION_DIR",
        Path.home() / ".cache/gb10-train/models/potion-multilingual-128M",
    )
)

_PUNCTUATION = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")
_SPACES = re.compile(r"\s+")
_UNK_PENALTY = 10.0
_WORD_CACHE_LIMIT = 100_000


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _PUNCTUATION.sub(lambda m: f" {m.group(0)} ", text)
    return _SPACES.sub(" ", text).strip()


class Potion:
    def __init__(
        self, vocab: dict, scores: np.ndarray, unk_id: int, embeddings: np.ndarray
    ):
        self.vocab, self.scores, self.unk_id, self.embeddings = (
            vocab,
            scores,
            unk_id,
            embeddings,
        )
        self.unk_score = float(scores.min()) - _UNK_PENALTY
        self.dim = int(embeddings.shape[1])
        self._longest: dict = {}
        for token in vocab:
            if token and len(token) > self._longest.get(token[0], 0):
                self._longest[token[0]] = len(token)
        self._cache: dict = {}

    @classmethod
    def load(cls, directory: Path = DEFAULT_DIR) -> Potion:
        tok = json.loads((directory / TOKENIZER_FILE).read_text(encoding="utf-8"))[
            "model"
        ]
        if tok.get("type") != "Unigram":
            raise ValueError(
                f"unsupported tokenizer type {tok.get('type')!r} (expected Unigram)"
            )
        pairs = tok["vocab"]
        vocab = {str(token): i for i, (token, _s) in enumerate(pairs)}
        scores = np.array([s for _t, s in pairs], dtype=np.float64)
        return cls(
            vocab,
            scores,
            int(tok.get("unk_id", 0)),
            map_embeddings(directory / WEIGHTS_FILE, len(pairs)),
        )

    def tokenize(self, text: str) -> list:
        normalized = normalize(text)
        ids: list = []
        if not normalized:
            return ids
        for word in re.split(r"(?=▁)", "▁" + normalized.replace(" ", "▁")):
            if not word:
                continue
            got = self._cache.get(word)
            if got is None:
                got = self._viterbi(word)
                if len(self._cache) >= _WORD_CACHE_LIMIT:
                    self._cache.clear()
                self._cache[word] = got
            ids.extend(i for i in got if i != self.unk_id)
        return ids

    def _viterbi(self, word: str) -> list:
        n = len(word)
        best = [float("-inf")] * (n + 1)
        back: list = [None] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] == float("-inf"):
                continue
            for length in range(1, min(self._longest.get(word[i], 0), n - i) + 1):
                tid = self.vocab.get(word[i : i + length])
                if tid is not None and best[i] + self.scores[tid] > best[i + length]:
                    best[i + length] = best[i] + self.scores[tid]
                    back[i + length] = (i, tid)
            if best[i] + self.unk_score > best[i + 1]:
                best[i + 1] = best[i] + self.unk_score
                back[i + 1] = (i, self.unk_id)
        ids, at = [], n
        while at > 0:
            start, tid = back[at]
            ids.append(tid)
            at = start
        return ids[::-1]

    def encode(self, text: str) -> np.ndarray:
        ids = self.tokenize(text)
        if not ids:
            return np.zeros(self.dim, dtype=np.float32)
        v = self.embeddings[ids].mean(axis=0, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 0 else v


def map_embeddings(path: Path, vocab_size: int) -> np.ndarray:
    """The float32 embeddings tensor of a safetensors file, memory-mapped (no safetensors package)."""
    with path.open("rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_len))
    t = header.get("embeddings") or header.get("embedding") or header.get("weight")
    if t is None:
        raise ValueError(f"no embeddings tensor in {path.name}")
    if t["dtype"] != "F32" or len(t["shape"]) != 2 or t["shape"][0] != vocab_size:
        raise ValueError(
            f"unexpected tensor {t['dtype']} {t['shape']} in {path.name} (vocabulary {vocab_size})"
        )
    return np.memmap(
        path,
        dtype="<f4",
        mode="r",
        offset=8 + header_len + t["data_offsets"][0],
        shape=tuple(t["shape"]),
    )


def installed(directory: Path = DEFAULT_DIR) -> bool:
    return (directory / TOKENIZER_FILE).is_file() and (
        directory / WEIGHTS_FILE
    ).is_file()


def load(directory: Path | None = None) -> Potion | None:
    """The model, or None when it is not fetched (the search then compares words only)."""
    directory = directory or DEFAULT_DIR
    return Potion.load(directory) if installed(directory) else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(directory: Path = DEFAULT_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, want in SHA256.items():
        target = directory / name
        if target.is_file() and _sha256(target) == want:
            print(f"ok   {target}")
            continue
        part = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        print(f"get  {url}")
        with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as out:
            for block in iter(lambda: r.read(1 << 20), b""):
                out.write(block)
        got = _sha256(part)
        if got != want:
            part.unlink()
            sys.exit(f"{name}: SHA-256 {got}, expected {want}")
        part.replace(target)
        print(f"ok   {target}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["fetch", "encode"])
    ap.add_argument("text", nargs="?")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.dir)
        return
    model = load(a.dir)
    if model is None:
        sys.exit(f"no model in {a.dir}: python3 potion.py fetch")
    v = model.encode(a.text or "")
    print(
        len(model.tokenize(a.text or "")),
        "tokens;",
        " ".join(f"{x:.4f}" for x in v[:8]),
        "...",
    )


if __name__ == "__main__":
    main()
