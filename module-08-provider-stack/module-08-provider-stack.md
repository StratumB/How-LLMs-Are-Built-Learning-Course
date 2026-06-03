> **Track B — How Providers Architect Systems** · Module 8 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 8 — The full provider stack & bridge back to your applications (synthesis)

**The capstone.** Spiral all the way out: assemble Tracks A and B into one picture of what a frontier provider operates, then connect every piece back to decisions you make at the application layer.

### Callback (5 min — the big one, from memory)
Reconstruct the entire pipeline from Module 1 *with* everything you've since learned layered on: data → tokenization → architecture (attention, O(n²)) → pre-training (scaling laws) → post-training (SFT/RLHF) → distributed training (parallelism, MoE) → inference serving (prefill/decode, KV cache, batching). If there's a gap, that's your signal for which module to revisit.

### Objectives — by the end you can…
1. Draw the end-to-end frontier-provider stack from raw data to a served, safe API response.
2. Identify the layers a provider exposes vs. hides, and why.
3. Map each application-layer concern you face (latency, cost, context, refusals, hallucination) to its origin in the stack.
4. Make better build-vs-buy, vendor-selection, and architecture decisions grounded in how the stack actually works.

### Why this matters to you
This is the whole point of the curriculum: turning internals knowledge into *better application architecture and decisions*. After this you reason about models as systems with known properties, not magic — which is precisely what separates a senior architect from a prompt-tinkerer.

### Pass 3 — the assembled stack
Top to bottom, what a frontier provider runs (and where each came from in this curriculum):

1. **Data pipeline** — crawl, clean, dedup, filter, mix. (Track A, M1) The least-glamorous, most-determinative stage. CS336 **Lectures 13–14 (Data)**.
2. **Pre-training infrastructure** — thousands of GPUs, multi-axis parallelism, checkpointing, scaling-law-driven sizing. (Track B, M7; Track A, M4)
3. **The base model** — a transformer; attention is the engine. (Track A, M2–3)
4. **Post-training** — SFT, preference optimization, safety alignment, eval. (Track A, M5)
5. **Safety & moderation layer** — input/output classifiers, system-prompt scaffolding, refusal behavior. Largely undocumented per-provider; the *existence* is public, the *details* are **[inference]**.
6. **Inference serving** — prefill/decode, KV-cache management, continuous batching, quantization, speculative decoding, autoscaling fleets. (Track B, M6)
7. **The API surface** — tokenization in/out, rate limits, streaming, tool-use/function-calling protocols, context-window enforcement. The thin layer you actually touch.

**What's exposed vs. hidden, and why:** providers expose the API surface and model behavior; they hide data composition, exact architecture details, training infrastructure, and serving internals — partly competitive moat, partly safety, partly that it'd be useless to expose. Your leverage lives almost entirely at layers 6–7's *surface* (prompting, context management, tool design, model choice, request shaping) and layer 4's *output* (fine-tuning, if offered).

### The bridge — your concerns, traced to their origin
| What you experience at the app layer | Where it comes from | What you can actually do |
|---|---|---|
| Time-to-first-token / streaming need | Prefill phase (M6) | Trim/structure prompt; stream; cache stable prefixes if supported |
| Inter-token latency on long outputs | Decode phase, bandwidth-bound (M6) | Cap max tokens; choose faster/smaller model for the task |
| Long context is costly / capped | Attention O(n²) + KV-cache memory (M3, M6) | Retrieval instead of stuffing context; prune aggressively |
| Per-token price differences across models | Params, MoE, serving economics (M4, M6, M7) | Right-size the model per task; route easy calls to cheap models |
| Over-refusal / hedging / tone | Post-training preference optimization (M5) | Prompt steering (partial); fine-tune if offered; switch model |
| Can't recall recent facts | Pre-training cutoff + base nature (M1, M4) | Tools/retrieval — *not* fine-tuning, which teaches behavior not facts |
| Bad at letter-counting / exact arithmetic | Tokenization (M2) | Don't ask the raw model; give it tools |
| Two "same-base" models behave differently | Divergent post-training (M5) | Evaluate per-model; don't assume portability of prompts |

### Make-it-break (capstone)
Pick a real, painful incident from your own application work — a latency spike, a cost blowout, a model behaving wrongly. **Trace it down the full stack to its true origin layer, then identify which layer your fix actually lives in.** The common senior-level error this prevents: spending fine-tuning effort on something that's a serving/prefill problem, or prompt-engineering something baked into the base. Diagnosing at the correct layer *is* the capability this whole curriculum was built to give you.

### Retrieval check (final)
1. Draw the seven-layer provider stack from memory. Which layers are exposed; which are hidden, and why?
2. For each of these, name the originating layer: long-context cost, over-refusal, stale knowledge, bad arithmetic, per-token price.
3. Why is "fine-tune it to know our latest docs" usually the *wrong* tool? What's right?
4. Where does essentially all of *your* architectural leverage live, and what are three concrete levers?
5. Give one example where diagnosing the wrong layer would waste significant effort, and the correct diagnosis.

### On-the-job (capstone project)
Write a one-page "model systems map" for your current application: which provider/model, its known properties (context, price, post-training quirks you've observed), your current usage pattern classified by prefill/decode dominance, and three specific architecture changes this curriculum has made you reconsider. Circulate it to your team — teaching it is the final retrieval, and the strongest test that the knowledge is now yours (Show-Do-**Teach**).

### Resources
- CS336 **Lectures 13–14 (Data)**, **Lecture 12 (Evaluation)**, and a re-watch of **Lecture 1** to feel how much more you now understand than the first time.
- Provider engineering blogs (read critically, flag documented-vs-inferred as you go).

---

### Paired resources for this module
- **CS336 Lectures 13–14 (Data)** + **Lecture 12 (Evaluation)**
- Re-watch **CS336 Lecture 1** to feel how much more you now understand
- **Hugging Face LLM Course** for the application-layer ecosystem


---

← Previous: [Training at frontier scale](../module-07-distributed-training/module-07-distributed-training.md)  |  Next: [Where to go after this →](../after-the-curriculum.md)
