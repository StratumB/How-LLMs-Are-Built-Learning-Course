"""Supervised fine-tuning: text-predictor -> instruction-follower (Module 5).

SFT is still next-token prediction, but on curated (instruction, response) pairs,
with the loss *masked* over the prompt so the model is graded only on its answer.
This single step is what flips the Module 1 base-model failure (continuing the
prompt) into actually answering it.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import torch

from .model import GPT
from .tokenizer import BPETokenizer

PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def build_example(pair: Dict[str, str], tok: BPETokenizer, block_size: int
                  ) -> Tuple[List[int], List[int]]:
    """Return (input_ids, target_ids) with target = -1 (ignored) over the prompt."""
    prompt = PROMPT_TEMPLATE.format(instruction=pair["instruction"])
    full = prompt + pair["response"]
    prompt_ids = tok.encode(prompt)
    full_ids = tok.encode(full)[: block_size + 1]
    x = full_ids[:-1]
    y = full_ids[1:]
    # mask out loss on the prompt positions -- grade only the response
    n_mask = max(0, min(len(prompt_ids) - 1, len(y)))
    y = [-1] * n_mask + y[n_mask:]
    return x, y


def collate(pairs: List[Dict[str, str]], tok: BPETokenizer, block_size: int, device="cpu"):
    xs, ys = [], []
    for p in pairs:
        x, y = build_example(p, tok, block_size)
        pad = block_size - len(x)
        xs.append(x + [0] * pad)
        ys.append(y + [-1] * pad)          # -1 == ignore_index in cross_entropy
    return (torch.tensor(xs, device=device)[:, :block_size],
            torch.tensor(ys, device=device)[:, :block_size])


def finetune(model: GPT, pairs: List[Dict[str, str]], tok: BPETokenizer, *,
             steps: int, lr: float = 1e-4, device: str = "cpu", log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.to(device).train()
    bs = max(1, min(8, len(pairs)))
    for step in range(steps):
        batch = [pairs[(step * bs + i) % len(pairs)] for i in range(bs)]
        x, y = collate(batch, tok, model.cfg.block_size, device)
        _, loss = model(x, targets=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            log(f"sft step {step:4d} | loss {loss.item():.4f}")
    return model
