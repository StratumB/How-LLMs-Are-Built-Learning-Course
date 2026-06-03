> **Track A — How the Model Is Built** · Module 3 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 3 — Attention, derived (deep dive on the one concept that matters most)

**This is the only module that goes derivation-deep in the main path.** Attention is *the* idea; spending depth here pays off everywhere.

### Callback (3 min)
From memory: name the three sub-layers of a transformer block. Which one lets tokens share information with each other?

### Objectives — by the end you can…
1. Write the scaled dot-product attention equation and explain every term (Q, K, V, the scale, the softmax).
2. Explain *why* attention is O(n²) in sequence length, and what that means for context windows and cost.
3. Explain multi-head attention and what multiple heads buy you.
4. Connect causal masking to "why the model can't see the future" during generation.

### Why this matters to you
The O(n²) cost of attention is the *direct* reason long context is expensive and was historically limited. Every "we extended context to 1M tokens" announcement is fundamentally a story about beating or sidestepping this quadratic. You cannot reason about context-window economics without this module.

### Pass 1 recap → Pass 3 (the spiral tightens)
**Concept (recap):** each token asks "which other tokens are relevant to me?" and builds a weighted blend of their information.

**The math.** For an input packed into matrices, attention computes three projections — **Query**, **Key**, **Value**:

```
Q = X · W_Q     K = X · W_K     V = X · W_V
Attention(Q, K, V) = softmax( (Q · Kᵀ) / √d_k ) · V
```

Read it as a sentence:
- `Q · Kᵀ` — every token's query dotted with every token's key → an `n × n` grid of "how much should token i attend to token j." **This `n × n` grid is the source of the O(n²) cost** — double the sequence, quadruple the grid.
- `/ √d_k` — scale down so the dot products don't grow huge with dimension and saturate the softmax (push it into near-zero-gradient regions). This is *why* it's "scaled" dot-product attention.
- `softmax(…)` — turn each row into weights that sum to 1.
- `· V` — use those weights to blend the value vectors. Output: each token now carries a context-aware mixture.

**Multi-head.** Do the above `n_heads` times in parallel with separate, smaller `W_Q/W_K/W_V`, then concatenate. Each head can specialize — one tracks syntax, another long-range references, etc. More heads = more simultaneous relationship types.

**Causal masking.** During generation a token must not attend to *future* tokens (they don't exist yet). Mask the upper triangle of the `n × n` grid to `-∞` before softmax. This is what makes it a *causal* / autoregressive language model.

### Make-it-break
Picture (or sketch) the `n × n` attention grid for sequences of length 1K, 10K, 100K. The grid has 1M, 100M, 10B entries. **Now you can answer, unprompted, why naive 100K-token context was historically infeasible** and why FlashAttention (compute the grid without materializing all of it) and approximations were such a big deal. Hold the quadratic in your hand.

### Pass 3 extensions (optional)
- **Positional information.** Plain attention is *permutation-invariant* — it has no inherent sense of token order (shuffle the inputs, get the same blend). Models inject order via positional encodings; modern models use **RoPE** (rotary). This is the bridge to why context-length extension methods (e.g. position interpolation) work. → CS336 **Lecture 3**.
- **FlashAttention** — the IO-aware exact-attention algorithm that made long context practical; conceptually, it tiles the computation to stay in fast GPU memory. → CS336 **Lecture 6: Kernels, Triton**.

### Retrieval check
1. Write the scaled dot-product attention equation from memory. What does each of the four pieces do?
2. Why divide by √d_k specifically — what breaks if you don't?
3. Explain in one sentence why attention is O(n²), pointing at the exact term responsible.
4. What does causal masking prevent, and at which step is it applied?
5. Plain attention ignores word order. How do models fix that?

### On-the-job
Find the context-window limit and per-token price of your production model. Using the O(n²) intuition, explain to yourself why doubling your prompt length can more-than-double effective cost/latency at long contexts — and identify one place in your app where trimming context would pay off disproportionately.

### Resources
- *Attention Is All You Need* §3.2 — `https://arxiv.org/abs/1706.03762`
- CS336 **Lecture 3** (architecture, RoPE) and **Lecture 6** (FlashAttention/kernels).

---

### Paired resources for this module
- **3Blue1Brown Ch.6 — Attention, visually explained**: `https://www.youtube.com/watch?v=eMlx5fFNoYc` (watch before the math if it intimidates, after to consolidate)
- **Karpathy — "Let's build GPT"** (attention in code): `https://karpathy.ai/zero-to-hero.html`
- **MIT 6.S191 — RNNs, Transformers, and Attention** (attention from the RNN angle)
- **CS336 Lecture 3** (RoPE) + **Lecture 6** (FlashAttention)


---

← Previous: [Tokenization & the transformer block](../module-02-tokenization-transformer/module-02-tokenization-transformer.md)  |  Next: [Training: objective, scale, scaling laws](../module-04-training-scaling/module-04-training-scaling.md) →
