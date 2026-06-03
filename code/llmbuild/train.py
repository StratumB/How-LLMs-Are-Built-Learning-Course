"""Pre-training loop: cross-entropy, AdamW, warmup+cosine schedule (Module 4)."""
from __future__ import annotations
import math
from typing import Callable, List, Optional

import torch

from .model import GPT
from .data import get_batch


def cosine_lr(step: int, warmup: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup            # linear warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, (max_steps - warmup))
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, block_size: int, batch_size: int,
                  iters: int = 20, device: str = "cpu") -> float:
    model.eval()
    losses = torch.zeros(iters)
    for i in range(iters):
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, targets=y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def train(
    model: GPT,
    data: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    block_size: int,
    lr: float = 3e-4,
    min_lr_ratio: float = 0.1,
    warmup: int = 10,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    eval_interval: int = 50,
    val_data: Optional[torch.Tensor] = None,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> List[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=weight_decay)
    model.to(device).train()
    history: List[float] = []
    for step in range(steps):
        cur_lr = cosine_lr(step, warmup, steps, lr, lr * min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = get_batch(data, block_size, batch_size, device)
        _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        history.append(loss.item())
        if step % eval_interval == 0 or step == steps - 1:
            ppl = math.exp(min(loss.item(), 20))   # perplexity = exp(loss)
            log(f"step {step:4d} | loss {loss.item():.4f} | ppl {ppl:7.1f} | lr {cur_lr:.2e}")
    return history
