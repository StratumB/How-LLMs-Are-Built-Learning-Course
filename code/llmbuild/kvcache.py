"""KV cache -- the central object of LLM serving (Module 6).

During decode, each new token attends to all prior tokens. Recomputing their
Keys and Values every step is the ruinous O(n^2)-per-token waste you derive in
the Module 6 make-it-break. The cache stores them instead; its memory growth
(seq_len x layers x heads x head_dim) is what caps concurrency, not the weights.
"""
from __future__ import annotations
import torch


class KVCache:
    causal = True

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def update(self, k: torch.Tensor, v: torch.Tensor):
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=2)   # grow along the time axis
            self.v = torch.cat([self.v, v], dim=2)
        return self.k, self.v

    def length(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    def memory_bytes(self) -> int:
        if self.k is None:
            return 0
        return (self.k.numel() + self.v.numel()) * self.k.element_size()
