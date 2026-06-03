> **Track A — How the Model Is Built** · Module 4 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 4 — Training: objective, scale, and the laws that govern it (working knowledge + deep dive)

### Callback (3 min)
From memory: what is the one thing a base model is trained to do? What's the cost-scaling property of attention?

### Objectives — by the end you can…
1. State the pre-training objective (next-token prediction / cross-entropy) and what the loss number means.
2. Explain what an optimizer (Adam/AdamW) and a learning-rate schedule do, conceptually.
3. State what scaling laws are and what Chinchilla changed about how labs allocate compute.
4. Use the compute heuristic (≈ 6 × params × tokens) to sanity-check a training-cost claim.

### Why this matters to you
Scaling laws are *why* the frontier looks the way it does — why models got bigger then got data-hungrier, why "compute-optimal" is a phrase in every lab's planning. This is the economics that decides which models exist for you to call.

### Pass 2 — mechanism
**Objective.** Pre-training minimizes **cross-entropy loss** on next-token prediction: at each position, the model outputs a distribution; loss is how surprised it was by the actual next token. Lower loss = better prediction. Perplexity = exp(loss), an interpretable "effective branching factor."

**How learning happens.** Backpropagation computes the gradient of the loss w.r.t. every parameter (the chain rule, applied through the whole network); the **optimizer** (**AdamW** in practice) steps the parameters downhill. A **learning-rate schedule** (warmup then decay) controls step size over training — too high and it diverges, too low and it crawls.

**Scale.** Performance improves *predictably* with model size, data size, and compute — these are **scaling laws** (Kaplan et al. 2020). The **Chinchilla** result (Hoffmann et al. 2022) corrected the recipe: for a fixed compute budget, earlier models were *too big and under-trained*. Its headline finding is **equal scaling** — for every doubling of model size, you should also double the training tokens. The widely-quoted "~20 training tokens per parameter" is the *derived rule of thumb* from their compute-optimal point (their 70B Chinchilla was trained on ~1.4T tokens ≈ 20×), not the paper's primary statement — worth keeping the two straight so you cite it correctly. Either way, this is why post-2022 models are often smaller-but-trained-on-far-more-data than you'd expect.

### Deep dive — the heuristic worth memorizing
Training compute (FLOPs) ≈ **6 × N × D**, where N = parameters, D = training tokens. The 6 ≈ 2 (forward) + 4 (backward) FLOPs per parameter per token. With this you can back-of-envelope any training claim: a 70B model on 15T tokens ≈ 6 × 7×10¹⁰ × 1.5×10¹³ ≈ 6.3×10²⁴ FLOPs — then divide by (GPU throughput × utilization × GPU count) for wall-clock. **This single formula turns vague "they spent millions of GPU-hours" claims into something you can check.**

### Make-it-break
Take the compute-optimal idea and break it the *old* way: imagine training a 175B-parameter model (GPT-3 scale) on GPT-3's ~300B tokens. Chinchilla says compute-optimal for that many *parameters* wants *trillions* of tokens — so that model was significantly under-trained for its size. **Re-derive why a smaller model on more tokens can beat a bigger model on fewer**, given a fixed budget. That inversion is the whole lesson.

### Retrieval check
1. What exactly is the pre-training loss measuring? What does perplexity add?
2. What does AdamW do that plain gradient descent doesn't, in one sentence?
3. State the Chinchilla correction (the equal-scaling rule). Roughly how many training tokens per parameter does its compute-optimal point imply?
4. Estimate the training FLOPs for a 30B model on 3T tokens.
5. Why are many recent models *smaller* than peak-era models but more capable?

### On-the-job
For the model your app uses, find its parameter count and (if published) training-token count. Compute the rough training FLOPs. You now understand, quantitatively, the capital expenditure sitting behind every API call you make — useful context for build-vs-buy and vendor-risk conversations.

### Resources
- CS336 **Lecture 9: Scaling laws 1** and **Lecture 11: Scaling laws 2**.
- Chinchilla — *Training Compute-Optimal LLMs* (Hoffmann et al. 2022): `https://arxiv.org/abs/2203.15556`
- GPT-3 — *Language Models are Few-Shot Learners* (Brown et al. 2020): `https://arxiv.org/abs/2005.14165`

---

### Paired resources for this module
- **CS336 Lecture 9 & 11 — Scaling laws**
- Optional theory depth: **MIT 6.7960** (backprop, autodiff, generalization): `https://deeplearning6-7960.github.io/`
- Papers: Chinchilla `https://arxiv.org/abs/2203.15556`, GPT-3 `https://arxiv.org/abs/2005.14165`


---

← Previous: [Attention, derived](../module-03-attention/module-03-attention.md)  |  Next: [Post-training: predictor → assistant](../module-05-post-training/module-05-post-training.md) →
