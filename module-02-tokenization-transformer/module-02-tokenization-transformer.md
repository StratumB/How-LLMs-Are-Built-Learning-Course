> **Track A — How the Model Is Built** · Module 2 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 2 — Tokenization & the transformer block (working knowledge)

**Pass 2 begins.** Now we attach mechanism and math to the picture from Module 1. This is the longest module; it's the heart of the track.

### Callback (3 min, from memory)
Before reading: list the five stages from Module 1. What does a base model do, and what doesn't it do? Only continue once you've recalled it without looking.

### Objectives — by the end you can…
1. Explain byte-pair encoding (BPE) and why models use sub-word tokens instead of words or characters.
2. Trace a single token's journey: token ID → embedding → transformer blocks → logits → probability.
3. Describe the three sub-layers of a transformer block (attention, MLP, normalization) and what each contributes.
4. Read a model config (`n_layers`, `n_heads`, `d_model`, `vocab_size`) and explain what each controls.

### Why this matters to you
Token boundaries explain a startling amount of model behavior you've probably hit: why models are bad at arithmetic and counting letters ("how many r's in strawberry"), why some languages cost more tokens (and more money) than others, why a stray space changes output. After this module those stop being mysteries.

### Pass 2 — the mechanism

**Tokenization (BPE).** Start with raw bytes; repeatedly merge the most frequent adjacent pair into a new token, building a vocabulary of ~50K–100K sub-word units. Common words become single tokens; rare words split into pieces. Consequence: the model never sees letters, only these chunks — which is *why* letter-counting and character-level arithmetic are hard. It's not reasoning over characters; it literally can't see them.

**The forward pass, concretely:**
1. **Embedding.** Each token ID indexes a row of a learned matrix `[vocab_size × d_model]`, turning the integer into a `d_model`-dimensional vector.
2. **Transformer blocks (×`n_layers`).** Each block does, in order:
   - **Self-attention** — every token looks at every other token and pulls in relevant information (the next module is entirely this).
   - **MLP / feed-forward** — a per-token two-layer network (typically expanding to ~4×`d_model` and back) that does the "thinking" on what attention gathered.
   - **Residual connections + normalization** — wrapped around both sub-layers so gradients flow through deep stacks. Modern models use **pre-norm** (normalize *before* each sub-layer) and often **RMSNorm** rather than LayerNorm — a CS336 Lecture 3 point.
3. **Unembedding → logits.** A final matrix maps each position's vector back to `vocab_size` scores (logits). **Softmax** turns logits into a probability distribution over the next token.

**The config you'll see in every release, decoded:**
- `d_model` — width of the vector each token carries.
- `n_layers` — how many transformer blocks are stacked (depth).
- `n_heads` — how many parallel attention "views" per block (Module 3).
- `vocab_size` — number of distinct tokens.
- Parameter count ≈ dominated by the per-layer attention + MLP matrices × `n_layers`, plus embeddings.

### Make-it-break
In any tokenizer playground (e.g. an online BPE/tiktoken visualizer), tokenize: `strawberry`, `1234567`, and the same sentence in English vs. a non-Latin-script language. Watch `strawberry` split into chunks that don't align with letters; watch the number fragment oddly; watch the non-English text cost 2–4× the tokens. **Now re-explain the "how many r's" failure** using what you see — that re-derivation from observation is the point.

### Pass 3 — deep dive (optional, choose based on appetite)
- **RMSNorm vs LayerNorm and pre- vs post-norm:** why the field moved, and how it affects training stability at depth. → CS336 **Lecture 3: Architectures, Hyperparameters** (`https://www.youtube.com/watch?v=ptFiH_bHnJw`).
- **Implement BPE from scratch:** CS336 **Assignment 1** ("implement the tokenizer, model architecture, optimizer necessary to train a model"). This is the deep-dive rep that makes it permanent. Course site → assignments.

### Retrieval check
1. Why can't a model reliably count the letters in a word? Answer in terms of tokens.
2. Put these in forward-pass order: softmax, embedding lookup, attention, unembedding, MLP.
3. What do `n_layers` and `d_model` each control, in one sentence apiece?
4. What does a residual connection do for a deep stack, and why does removing it break training?

### On-the-job
Take three real prompts from your application and run them through a tokenizer visualizer. Calculate the actual token cost. If you serve non-English users, quantify the token-cost multiplier — it's often a direct, unbudgeted cost line.

### Resources
- CS336 **Lecture 1** (tokenization half) and **Lecture 3** (architecture).
- *Attention Is All You Need* — now read §3 (model architecture): `https://arxiv.org/abs/1706.03762`.

---

### Paired resources for this module
- **Karpathy — tokenizer ("minBPE") video** (build BPE in code) and the **"Let's build GPT"** video: `https://karpathy.ai/zero-to-hero.html`
- **Transformer Explainer** (watch token→logits live): `https://poloclub.github.io/transformer-explainer/`
- **CS336 Lecture 1** (tokenization) + **Lecture 3** (architecture)


---

← Previous: [The whole machine, end to end](../module-01-whole-machine/module-01-whole-machine.md)  |  Next: [Attention, derived](../module-03-attention/module-03-attention.md) →
