"""Distributed-training *concepts*, runnable on one CPU (Module 7).

You cannot rent a GPU cluster for a lab, but you can prove the core identities
that make 4D parallelism correct:

  * gradient accumulation  == a larger batch (the basis of data parallelism)
  * column/row-sharded matmul + all-reduce == the unsharded layer (tensor parallel)

If these identities hold, you understand why the real thing is just these tricks
at scale plus a fight against interconnect bandwidth.
"""
from __future__ import annotations
from typing import List, Tuple

import torch
import torch.nn as nn


def tensor_parallel_linear(x: torch.Tensor, weight: torch.Tensor, n_shards: int) -> torch.Tensor:
    """Emulate tensor parallelism: shard a Linear's output dim across `n_shards`
    'devices', run each shard, then concatenate (the all-gather). Result is bitwise
    the same as the unsharded matmul -- that equality is the whole point."""
    out_features = weight.size(0)
    assert out_features % n_shards == 0
    chunk = out_features // n_shards
    shards = [x @ weight[s * chunk:(s + 1) * chunk].T for s in range(n_shards)]  # per device
    return torch.cat(shards, dim=-1)                                            # all-gather


def grad_accumulation(model: nn.Module, batches: List[Tuple[torch.Tensor, torch.Tensor]]):
    """Accumulate grads over micro-batches; equivalent to one big batch's grad."""
    model.zero_grad(set_to_none=True)
    n = len(batches)
    for x, y in batches:
        _, loss = model(x, targets=y)
        (loss / n).backward()
    return [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]


def pipeline_bubble_fraction(n_stages: int, n_microbatches: int) -> float:
    """GPipe idle ("bubble") fraction = (stages - 1) / (microbatches + stages - 1)."""
    return (n_stages - 1) / (n_microbatches + n_stages - 1)
