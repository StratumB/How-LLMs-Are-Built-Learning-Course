"""Autoregressive generation, with and without the KV cache (Modules 4 & 6).

`use_kv_cache=False` is the naive O(n^2)-per-token path (recompute everything
each step); `True` is the production path. With greedy decoding the two produce
*identical* tokens -- that equality is the Module 6 acceptance test.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

from .model import GPT
from .kvcache import KVCache


def _sample_next(logits: torch.Tensor, temperature: float, top_k):
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)   # greedy / deterministic
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, max_new_tokens: int,
             temperature: float = 1.0, top_k=None, use_kv_cache: bool = True) -> torch.Tensor:
    model.eval()
    cfg = model.cfg
    if use_kv_cache:
        caches = [KVCache() for _ in range(cfg.n_layer)]
        seq = idx
        cur = idx[:, -cfg.block_size:]
        pos_offset = 0
        for _ in range(max_new_tokens):
            logits, _ = model(cur, kv_caches=caches, pos_offset=pos_offset)
            pos_offset += cur.size(1)
            nxt = _sample_next(logits[:, -1, :], temperature, top_k)
            seq = torch.cat([seq, nxt], dim=1)
            cur = nxt                                     # only feed the new token
            if pos_offset >= cfg.block_size:
                break
        return seq
    else:
        for _ in range(max_new_tokens):
            cond = idx[:, -cfg.block_size:]
            logits, _ = model(cond)
            nxt = _sample_next(logits[:, -1, :], temperature, top_k)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
