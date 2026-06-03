> **Track B — How Providers Architect Systems** · Module 7 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 7 — Training at frontier scale: the distributed-systems problem (working knowledge)

### Callback (3 min)
From memory: the ≈6·N·D compute heuristic — what are N and D? Why does a bigger model cost more per token to serve?

### Objectives — by the end you can…
1. Explain why frontier pre-training is fundamentally a distributed-systems problem, not just an ML problem.
2. Distinguish data, tensor, pipeline, and expert parallelism and what each splits across devices.
3. Explain what Mixture-of-Experts (MoE) buys and its serving trade-off.
4. Reason about why training runs fail, checkpoint, and what "utilization" means at scale.

### Why this matters to you
This is the part of the frontier that looks most like the distributed systems *you already know* — and it's where the "moat" largely lives. Understanding it lets you assess vendor claims, reason about why training capacity is scarce, and appreciate why the gap between "fine-tune a small model" and "train a frontier model" is measured in thousands of GPUs and months.

### Pass 2 — the mechanism
A frontier model doesn't fit on one GPU — not the weights, not the activations, not the optimizer state. So training is split across thousands of GPUs along several axes simultaneously (**4D/5D parallelism**):

- **Data parallelism** — replicate the model, split the *batch* across replicas, average gradients. Simplest; limited by per-device model size.
- **Tensor (model) parallelism** — split individual *matrices/layers* across GPUs (each holds a shard, they communicate every layer). Heavy communication; kept within a fast-interconnect node.
- **Pipeline parallelism** — split *layers* into stages across GPUs; micro-batches flow through like an assembly line. Must manage "pipeline bubbles" (idle time).
- **Expert parallelism (for MoE)** — distribute experts across devices.

The unifying difficulty: **communication.** Every split adds inter-GPU traffic; the art is partitioning so the interconnect (NVLink within a node, InfiniBand across nodes) doesn't become the bottleneck and **GPU utilization** (the % of peak FLOPs you actually achieve, often dishearteningly low) stays high.

**Mixture-of-Experts (MoE).** Instead of every token passing through every parameter, a router sends each token to a small subset of "expert" sub-networks. Result: far more *total* parameters (capacity) for a fixed *per-token* compute cost. The trade-off lands on *serving* — all experts must be resident in memory even though each token uses few, complicating Module 6's economics. → CS336 **Lecture 4: Mixture of Experts**.

**Operational reality.** Runs spanning thousands of GPUs for weeks *will* see hardware failures; systems checkpoint frequently and restart from the last checkpoint. This is mundane distributed-systems engineering applied at unusual scale — and it's a large fraction of what frontier infrastructure teams actually do. **[inference]** on any specific lab's exact failure-recovery design; the *necessity* is certain, the implementations are mostly unpublished.

### Make-it-break
Take pure data parallelism and break it: a model whose single copy doesn't fit on one GPU **cannot** be trained with data parallelism alone — there's no replica that fits. **Re-derive why tensor/pipeline parallelism become mandatory** above a size threshold, and why that threshold (not money alone) is part of what gates who can train frontier models.

### Retrieval check
1. Why can't a frontier model be trained with data parallelism alone?
2. Match each to what it splits: data / tensor / pipeline / expert parallelism.
3. What is the recurring bottleneck across all parallelism strategies?
4. What does MoE optimize, and where does the cost reappear?
5. Why does training at this scale require frequent checkpointing?

### On-the-job
Map these concepts onto distributed systems you already operate (sharding, replication, pipeline stages, the CAP-style trade-offs). Write yourself the analogy — e.g. "tensor parallelism is like sharding a single hot table across nodes with chatty cross-shard joins." Anchoring new structure to systems you know is exactly the spiral doing its job.

### Resources
- CS336 **Lecture 4 (MoE)**, **Lecture 7: Parallelism 1**, **Lecture 8: Parallelism 2**.
- For depth: the Megatron-LM and GPipe papers (tensor and pipeline parallelism respectively) — search by name on arXiv.

---

### Paired resources for this module
- **CS336 Lecture 4 (MoE)**, **Lecture 7 & 8 (Parallelism)**
- For depth: Megatron-LM (tensor parallelism) and GPipe (pipeline parallelism) papers — search by name on arXiv


---

← Previous: [Inference systems & economics](../module-06-inference-serving/module-06-inference-serving.md)  |  Next: [The full provider stack & bridge back](../module-08-provider-stack/module-08-provider-stack.md) →
