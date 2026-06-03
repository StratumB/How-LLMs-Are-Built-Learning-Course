"""Byte-level BPE tokenizer, built from scratch (Module 2).

The Karpathy "minBPE" algorithm: start from raw UTF-8 bytes and repeatedly merge
the most frequent adjacent pair into a new token. This is *why* the model never
sees letters, only chunks -- the root cause of the "how many r's in strawberry"
failure you re-derive in the Module 2 lab.
"""
from __future__ import annotations
import json
from collections import Counter
from typing import Dict, List, Tuple


def _merge(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every consecutive occurrence of `pair` in `ids` with `new_id`."""
    out: List[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (one token per byte value)")
        ids = list(text.encode("utf-8"))
        merges: Dict[Tuple[int, int], int] = {}
        vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i in range(vocab_size - 256):
            stats = Counter(zip(ids, ids[1:]))
            if not stats:
                break
            pair = max(stats, key=stats.get)
            new_id = 256 + i
            ids = _merge(ids, pair, new_id)
            merges[pair] = new_id
            vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
            if verbose and i % 50 == 0:
                print(f"merge {i}: {pair} -> {new_id} ({vocab[new_id]!r})")
        self.merges = merges
        self.vocab = vocab

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = set(zip(ids, ids[1:]))
            # merge the earliest-learned pair first (lowest merge index)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str) -> None:
        payload = {"merges": [[list(k), v] for k, v in self.merges.items()]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def load(self, path: str) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self.merges = {tuple(k): v for k, v in payload["merges"]}
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        return self
