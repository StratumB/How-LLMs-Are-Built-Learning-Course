"""Corpus -> token tensors -> training batches (Modules 2 & 4)."""
from __future__ import annotations
import torch

from .tokenizer import BPETokenizer


def encode_corpus(text: str, tokenizer: BPETokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    """Sample `batch_size` random (x, y) windows; y is x shifted by one token."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)
