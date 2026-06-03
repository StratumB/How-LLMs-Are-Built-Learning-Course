"""Scaled dot-product + multi-head attention, derived from scratch (Module 3).

This is the one module the curriculum goes derivation-deep on. The function below
is the literal translation of:

    Attention(Q, K, V) = softmax( (Q . K^T) / sqrt(d_k) ) . V

`KVCache` (Module 6) lets decode reuse past keys/values instead of recomputing
them every step. The causal mask uses a `diagonal` offset so it is correct both
for full prefill (T == T_k) and single-token decode (T == 1, T_k == cache_len).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> torch.Tensor:
    """q, k, v: [B, n_head, T, head_dim]. Returns [B, n_head, T, head_dim]."""
    d_k = q.size(-1)
    att = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)   # [B, nh, T, T_k] -- the O(n^2) grid
    if causal:
        T, T_k = q.size(-2), k.size(-2)
        # allow query i (absolute pos T_k-T+i) to see key j iff j <= its position
        mask = torch.tril(torch.ones(T, T_k, dtype=torch.bool, device=q.device),
                          diagonal=T_k - T)
        att = att.masked_fill(~mask, float("-inf"))
    att = F.softmax(att, dim=-1)
    return att @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

    def forward(self, x: torch.Tensor, kv_cache=None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # [B, T, C] -> [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k, v = kv_cache.update(k, v)   # append new k/v, return the full history
        y = scaled_dot_product_attention(q, k, v, causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)
