# How LLMs Are Built — A Self-Study Curriculum

A spiral curriculum for a senior software engineer / architect who builds *on top of* models and wants to understand what's underneath the API — both **how a frontier model is built** and **how providers architect the systems that serve it**.

**Start here:** read [`00-Methodology.md`](00-Methodology.md) first (10 min — it explains *why* the curriculum is shaped this way and how to use the retrieval checks and make-it-break moments). Then work the modules in order, roughly one every 2–3 days. The spacing between sessions is doing real work — don't binge it.

---

## The path

### Track A — How the Model Is Built
| # | Module | Depth pass | Core idea |
|---|---|---|---|
| 1 | [The whole machine, end to end](module-01-whole-machine/module-01-whole-machine.md) | Conceptual | The five stages; *a base model only continues text* |
| 2 | [Tokenization & the transformer block](module-02-tokenization-transformer/module-02-tokenization-transformer.md) | Working | Token → embedding → blocks → logits |
| 3 | [Attention, derived](module-03-attention/module-03-attention.md) | **Deep dive** | Q/K/V, why it's O(n²), multi-head, masking |
| 4 | [Training: objective, scale, scaling laws](module-04-training-scaling/module-04-training-scaling.md) | Working + deep | Cross-entropy, AdamW, Chinchilla, ≈6·N·D |
| 5 | [Post-training: predictor → assistant](module-05-post-training/module-05-post-training.md) | Working + deep | SFT → RLHF/DPO; where refusals come from |
| — | [Track A — Integrative Retrieval](trackA-integrative-retrieval.md) | Capstone | Recall across the whole track |

### Track B — How Providers Architect Systems
| # | Module | Depth pass | Core idea |
|---|---|---|---|
| 6 | [Inference systems & economics](module-06-inference-serving/module-06-inference-serving.md) | Working + deep | Prefill vs decode, the KV cache, batching |
| 7 | [Training at frontier scale](module-07-distributed-training/module-07-distributed-training.md) | Working | 4D parallelism, MoE, the moat |
| 8 | [The full provider stack & bridge back](module-08-provider-stack/module-08-provider-stack.md) | Synthesis | The 7-layer stack; trace your app's pain to its origin |
| — | [Where to go after this](after-the-curriculum.md) | — | CS336 assignments, CS224G, staying current |

### Companion build track — get your hands on it
- [`CODE-PROJECT.md`](CODE-PROJECT.md) — build a small but **legitimate** nano-GPT as you go: one evolving Python package (`code/llmbuild/`) that grows one module at a time. BPE from scratch → transformer → attention → a training loop that actually trains on your laptop → SFT → a real KV cache → the provider-stack synthesis. Each module folder has a `lab.md` next to the lesson, and each lab is gated by a passing test. Runs on **CPU in 1–2 minutes**; PyTorch. Optional but transformative — the reading builds the picture, the lab attaches the mechanism.

### Reference
- [`Resource-Library.md`](Resource-Library.md) — every verified open course/lecture, mapped to modules. **Triangulate, don't drown:** one resource per concept.

---

## How each module is structured
Every module has the same skeleton — objectives, "why this matters to you," a callback to the prior module, the spiral passes, a **make-it-break** moment (do these — hitting the error is the point), a **retrieval check** (answer from memory *before* looking), and an **on-the-job** task. The consistency is deliberate: it frees your attention for the content instead of the format.

## The one rule that makes this work
The retrieval checks feel harder than re-reading, and that difficulty *is* the learning — recalling an answer builds durable memory in a way that re-reading a summary does not. Resist reading the answer first. Same for the make-it-break moments: see it fail before you see it fixed.

## Honest scope
This gets you to **read and reason about** the build expertly. Real expert *intuition* on internals comes from doing CS336's assignments (another ~40+ hrs, flagged optional throughout). And Track B flags provider internals as **[inference]** wherever the public record is silent — the curriculum says "this part is inferred" rather than inventing authority it doesn't have.
