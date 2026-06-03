> **Track B — How Providers Architect Systems** · Module 6 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 6 — Serving the model: inference systems & economics (working knowledge + deep dive)

### Callback (3 min, from Track A)
From memory: why is attention O(n²)? What's the difference between a base model and the assistant you call?

### Objectives — by the end you can…
1. Explain the two phases of inference (prefill vs. decode) and why they have different performance characteristics.
2. Explain what the KV cache is, why it exists, and why it dominates memory during serving.
3. Explain how batching, quantization, and speculative decoding reduce cost/latency.
4. Decompose an API bill into the system factors that actually drive it.

### Why this matters to you
This module converts "the API is slow/expensive" from a complaint into a diagnosis. Prefill vs. decode, KV-cache pressure, and batching directly explain your latency curves, your time-to-first-token, and why streaming exists. It's the most immediately *applicable* module in the whole curriculum.

### Pass 2 — the mechanism
**Two phases of generation:**
- **Prefill** — the model processes your entire prompt in parallel, in one forward pass, building up state. Compute-bound. This is your **time-to-first-token**.
- **Decode** — the model generates output tokens *one at a time*, each depending on all previous. Memory-bandwidth-bound. This is your **inter-token latency**.

Recognizing these are *different regimes* explains a lot: a long prompt with a short answer is prefill-dominated; a short prompt with a long answer is decode-dominated. They optimize differently.

**The KV cache — the central object of LLM serving.** During decode, each new token attends to all prior tokens (Track A, Module 3). Recomputing their Keys and Values every step would be ruinous, so they're **cached**. The catch: the KV cache grows with sequence length × layers × heads and **consumes enormous GPU memory** — it, not the weights, is usually what limits how many concurrent requests a GPU can hold. This is *why* long context strains serving and why context length and throughput trade off.

**The big three optimizations:**
- **Batching** (esp. *continuous* batching) — serve many requests together to keep the GPU busy; continuous batching swaps finished sequences out and new ones in without waiting for the whole batch. Huge throughput win. (This is the core idea behind serving stacks like vLLM, whose **PagedAttention** manages KV-cache memory like OS paging — a clean public reference: `https://arxiv.org/abs/2309.06180`.)
- **Quantization** — store/compute weights in lower precision (FP8, INT8, INT4) to cut memory and bandwidth, trading a little accuracy for a lot of speed/cost.
- **Speculative decoding** — a small cheap model drafts several tokens, the big model verifies them in one pass; net fewer expensive forward passes per token.

### Deep dive (optional)
- **PagedAttention / vLLM** — read the paper above; it's the clearest public window into modern KV-cache management.
- **FlashAttention** at serving time — CS336 **Lecture 6** and **Lecture 10: Inference**.
- **GPU economics** — CS336 **Lecture 5: GPUs**: memory bandwidth vs. FLOPs, and why decode is bandwidth-bound.

### Make-it-break
Reason through a naive server with **no KV cache**: every decode step recomputes attention over the entire growing sequence → per-token cost climbs with position → generating 1,000 tokens does ~1000× redundant work by the end. **Re-derive why the cache is non-optional**, then derive the *new* problem it creates (memory pressure) — that's the trade you must always see: the fix for compute became the bottleneck in memory.

### Retrieval check
1. Prefill vs. decode: which is compute-bound, which is bandwidth-bound, and which determines time-to-first-token?
2. What does the KV cache store, and why does it — not the weights — usually cap concurrency?
3. Explain continuous batching in one sentence. Why does it beat static batching?
4. How does speculative decoding reduce cost without changing the output distribution?
5. You see high time-to-first-token but fast subsequent tokens. Which phase is the bottleneck, and what would you change?

### On-the-job
Instrument one real endpoint in your app: measure time-to-first-token vs. total time separately. Classify each of your top request types as prefill- or decode-dominated. This single distinction usually reveals the highest-leverage latency fix you have — and you can act on it this week.

### Resources
- vLLM / PagedAttention — `https://arxiv.org/abs/2309.06180`
- CS336 **Lecture 5 (GPUs)** and **Lecture 10 (Inference)**.

---

### Paired resources for this module
- **Hugging Face LLM Course — inference optimization** (KV cache, MQA/GQA, FlashAttention, speculative decoding): `https://huggingface.co/learn/llm-course`
- **Brendan Bycroft — LLM Visualization** (see the KV cache fill): `https://bbycroft.net/llm`
- **CS336 Lecture 5 (GPUs)** + **Lecture 10 (Inference)**
- Paper: PagedAttention/vLLM `https://arxiv.org/abs/2309.06180`


---

← Previous: [Post-training: predictor → assistant](../module-05-post-training/module-05-post-training.md)  |  Next: [Training at frontier scale](../module-07-distributed-training/module-07-distributed-training.md) →
