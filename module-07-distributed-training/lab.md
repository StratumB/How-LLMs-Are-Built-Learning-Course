> **Companion code lab** · Module 7 · [Lesson](module-07-distributed-training.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 7 — Lab: the parallelism identities, on one CPU

**Builds:** `parallel.py` · **Tag:** `git tag module-07` · **Acceptance:** `pytest tests/test_parallel.py`

You can't rent a cluster for a lab, so you prove the *identities* that make 4D parallelism correct — and understand why the real bottleneck is communication, not math.

## Callback (3 min)
From memory: in `6·N·D`, what are N and D? Why does a bigger model cost more per token to serve?

## Objectives — by the end you can…
1. Distinguish data / tensor / pipeline / expert parallelism by *what each splits*.
2. Show that a sharded matmul + all-gather equals the unsharded layer (tensor parallel, correctness).
3. Show that gradient accumulation equals one big batch (the basis of data parallelism).
4. Compute the pipeline "bubble" fraction and say why micro-batches shrink it.

## Why this matters
This is the part of the frontier that looks most like the distributed systems you already operate — and where much of the moat lives. It lets you assess vendor claims and appreciate why "fine-tune a small model" and "train a frontier model" differ by thousands of GPUs and months.

## What you build
`parallel.py`:
1. `tensor_parallel_linear(x, w, n_shards)` — split the output dim across "devices," matmul each shard, concat (the all-gather). Assert it equals `x @ w.T` bit-for-bit.
2. `grad_accumulation(model, microbatches)` — accumulate scaled grads; equals the big-batch grad.
3. `pipeline_bubble_fraction(stages, microbatches) = (stages-1)/(microbatches+stages-1)`.

## Make-it-break
Try to "data-parallel" a model whose single replica doesn't fit on one device (simulate: assert `params > device_budget`). It's **impossible** — there's no replica that fits. *Re-derive* why tensor/pipeline parallelism become mandatory above a size threshold, and why that threshold (not money alone) gates who can train frontier models.

## Retrieval check
1. Why can't a frontier model be trained with data parallelism alone?
2. Match each to what it splits: data / tensor / pipeline / expert.
3. The recurring bottleneck across all strategies?
4. What does MoE optimize, and where does the cost reappear (hint: Module 6)?

## On-the-job
Map these onto distributed systems you run: "tensor parallelism is like sharding one hot table across nodes with chatty cross-shard joins." Anchoring new structure to systems you know is the spiral doing its job.

## Acceptance check
```bash
pytest tests/test_parallel.py       # sharded == unsharded; bubble shrinks with micro-batches
```
