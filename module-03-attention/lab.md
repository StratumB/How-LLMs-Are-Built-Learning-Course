> **Companion code lab** · Module 3 · [Lesson](module-03-attention.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 3 — Lab: derive attention, then break the mask

**Builds:** `attention.py` (and swap it into `model.py`) · **Tag:** `git tag module-03` · **Acceptance:** `pytest tests/test_attention.py`

The one module that goes derivation-deep. You write attention straight from the equation and prove it matches PyTorch's own implementation — then you cause the two most instructive attention failures on purpose.

## Callback (3 min)
From memory: the three sub-layers of a block. Which one lets tokens share information?

## Objectives — by the end you can…
1. Implement `softmax((Q·Kᵀ)/√d_k)·V` and explain every term.
2. Point at the exact term that makes attention O(n²) and say what it costs you.
3. Implement multi-head and causal masking and explain what each buys.

## Why this matters
The O(n²) grid is the *direct* reason long context is expensive. Every "we extended context to 1M tokens" headline is a story about beating this term. You can't reason about context economics without having held it in your hands.

## What you build
`attention.py`:
1. `scaled_dot_product_attention(q,k,v,causal)` — compute the `n×n` score grid, scale by `1/√d_k`, causal-mask the upper triangle to `-∞`, softmax, weight `V`. The mask uses a `diagonal` offset so it's correct for both full prefill and single-token decode (you'll need that in M6).
2. `MultiHeadAttention` — one fused `qkv` projection, reshape to `[B, n_head, T, head_dim]`, run the function per head, concat, output projection. Swap it into `Block`.

## Make-it-break (do both)
1. **Delete the causal mask** and retrain a few steps. Train loss collapses toward ~0 because each position can now read its own answer from the future — and the model becomes useless at generation. This is *why* the mask exists, felt directly.
2. **Remove `/√d_k`.** With larger `head_dim` the dot products grow, softmax saturates to near-one-hot, gradients vanish, learning stalls. That's *why* it's "scaled" attention.

## Retrieval check
1. Write the equation from memory; what does each of the four pieces do?
2. Why divide by √d_k specifically — what breaks if you don't?
3. One sentence: why is attention O(n²), and which term is responsible?
4. What does causal masking prevent, and at which step is it applied?

## On-the-job
Find your production model's context limit and per-token price. Using the O(n²) intuition, explain why doubling prompt length can *more than* double effective cost/latency at long context — and name one place trimming context pays off disproportionately.

## Acceptance check
```bash
pytest tests/test_attention.py     # matches F.scaled_dot_product_attention; mask blocks the future
```
