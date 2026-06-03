"""Model + run configuration.

Introduced in Module 1 (skeleton) and finalised in Module 2, once you can read a
real model config (`n_layer`, `n_head`, `n_embd`, `vocab_size`). One dataclass is
the single source of truth for the whole build -- every other module reads it.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    # --- architecture (Module 2) ---
    vocab_size: int = 512      # set by the trained BPE tokenizer
    block_size: int = 128      # max context length (the T in O(n^2))
    n_layer: int = 4           # depth: number of transformer blocks
    n_head: int = 4            # parallel attention "views" per block (Module 3)
    n_embd: int = 128          # d_model: width of each token vector
    dropout: float = 0.0
    bias: bool = False         # modern LLMs drop most biases
    tie_weights: bool = True   # share token-embedding and unembedding matrices

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)
