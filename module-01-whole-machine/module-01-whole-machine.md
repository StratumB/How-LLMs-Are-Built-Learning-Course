> **Track A — How the Model Is Built** · Module 1 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 1 — The whole machine, end to end (conceptual)

**This module is Pass 1 for the entire track.** No equations. Goal: by the end you hold the full pipeline in your head as one picture, so every later module is "zooming into a box you already know," not "a new disconnected topic."

### Objectives — by the end you can…
1. Name the five stages of building an LLM and what each consumes and produces.
2. Explain the difference between *pre-training*, *post-training*, and *inference* to a non-ML engineer.
3. Locate where every later module fits on this map.
4. Read a model card (e.g. a Llama or Qwen release) and identify which stage each stated number describes.

### Why this matters to you
Every decision that frustrates you at the application layer — context limits, latency, refusals, hallucination, cost-per-token — originates at a specific stage of this pipeline. Knowing *which* stage lets you reason about what's fixable by you (prompting, retrieval), what's fixable only by fine-tuning, and what's baked into the base model forever.

### Pass 1 — the five stages
Think of it like compiling and running a very strange program:

1. **Data** — collect and clean a corpus (much of the public web, books, code). Quality and dedup dominate. *Output: a cleaned token stream.*
2. **Tokenization** — chop text into sub-word units the model can count. *Output: integer sequences.*
3. **Architecture + pre-training** — a transformer learns next-token prediction over the corpus, for weeks, on thousands of GPUs. *Output: a "base model" — a raw next-token predictor.*
4. **Post-training** — supervised fine-tuning then RLHF/preference optimization turn the raw predictor into something that follows instructions and is safe-ish. *Output: the assistant you actually talk to.*
5. **Inference** — serving the trained weights to users efficiently (KV cache, batching, quantization). *Output: tokens, at a price.*

The mental hook that makes the rest cohere: **a base model is not an assistant.** Stages 1–3 produce a system that only knows how to *continue text*. Everything that makes it feel like a helpful entity is Stage 4. Hold that distinction — it's the single most clarifying idea in the whole track.

### Make-it-break (thought experiment, no code yet)
You prompt a *base* model (pre-training only, no post-training) with: "What is the capital of France?" It replies: "What is the capital of Germany? What is the capital of Spain?" — continuing the *pattern* of quiz questions rather than answering. Why? Because it was trained to continue text, and lists of similar questions are common on the web. **Sit with why that's the *expected* behavior**, not a bug. If you understand this, you understand what post-training is *for*.

### Retrieval check (answer from memory, then verify against Pass 1)
1. Which stage produces "the base model," and what is the *only* thing a base model knows how to do?
2. You notice a model has a 200K-token context window. Which stage(s) determined that limit?
3. A model refuses a benign request. Which stage most likely introduced that behavior?
4. Order these by when they happen: RLHF, tokenization, KV cache, dedup, next-token prediction.

### On-the-job
Pull the model card for whatever model your application currently calls. Annotate it: mark each number/claim with which of the five stages it belongs to. Notice how much of what you rely on is Stage 4/5 behavior layered on a Stage 3 base.

### Resources
- CS336 **Lecture 1: Overview and Tokenization** — `https://www.youtube.com/watch?v=SQ3fZ1sAqXI` (watch the overview half; tokenization detail comes back in Module 2)
- Skim, don't study yet: the *Attention Is All You Need* abstract (Vaswani et al., 2017) — `https://arxiv.org/abs/1706.03762`

---

### Paired resources for this module
- **3Blue1Brown Ch.5 — Transformers**: `https://www.3blue1brown.com/lessons/gpt/` (visual overview of the whole machine)
- **CS336 Lecture 1** (overview half): `https://www.youtube.com/watch?v=SQ3fZ1sAqXI`
- Optional gentler on-ramp: **MIT 6.S191** intro lecture — `https://introtodeeplearning.com/`


---

← (start of curriculum)  |  Next: [Tokenization & the transformer block](../module-02-tokenization-transformer/module-02-tokenization-transformer.md) →
