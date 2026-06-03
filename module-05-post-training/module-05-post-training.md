> **Track A — How the Model Is Built** · Module 5 of 8 · [Index](../README.md) · [Methodology](../00-Methodology.md) · [Resource Library](../Resource-Library.md)

## Module 5 — Post-training: from text-predictor to assistant (working knowledge + deep dive)

**The payoff module.** This is the stage that creates the thing you actually integrate against — and the stage where "alignment," refusals, and instruction-following come from.

### Callback (3 min)
From memory: what's the difference between a base model and an assistant? Which stage of the pipeline creates the difference?

### Objectives — by the end you can…
1. Explain the two-phase post-training recipe: supervised fine-tuning (SFT) then preference optimization (RLHF / DPO).
2. Describe what a reward model is and where the human preference data comes from.
3. Explain at a high level how RLHF and the simpler DPO differ.
4. Attribute assistant behaviors (instruction-following, refusals, tone, format) to the correct post-training step.

### Why this matters to you
This is where your application-layer levers connect to model internals. Understanding SFT vs. RLHF tells you *what fine-tuning can and can't change*, why prompting can steer but not fully override trained behavior, and why two models on the "same" base can feel completely different. It also demystifies refusals and "alignment tax."

### Pass 2 — the mechanism
1. **Supervised fine-tuning (SFT).** Continue training the base model on a curated set of high-quality `(instruction, ideal response)` pairs. This alone converts the text-continuer into something that *attempts to follow instructions*. → It's still just next-token prediction, but on demonstration data.
2. **Preference optimization (RLHF).** Humans rank model outputs (response A vs B). Train a **reward model** to predict those preferences, then optimize the LLM (via RL, classically **PPO**) to produce outputs the reward model scores highly — with a constraint (KL penalty) to not drift too far from the SFT model. This is the **InstructGPT** recipe (Ouyang et al. 2022), the template the industry adopted.
3. **DPO (Direct Preference Optimization)** — a later, simpler alternative that optimizes directly on the preference pairs and skips the separate reward model + RL loop. Much of the field moved toward DPO-style methods for simplicity.

The mental hook: **SFT teaches the model *how to behave*; preference optimization teaches it *which behaviors humans prefer*.** Refusals, tone, helpfulness, and format compliance are largely products of these two steps — not of pre-training.

### Make-it-break
Recall the Module-1 base-model failure (continuing quiz questions instead of answering). **Now narrate exactly which step fixes it:** SFT on instruction/response pairs teaches it to answer rather than continue; preference optimization then sharpens *how* it answers (concise, safe, formatted). Tracing the fix from base behavior → SFT → RLHF, in your own words, is the retrieval that locks the whole track together.

### Deep dive (optional)
- **The RLHF loop in detail** — reward modeling, PPO, the KL constraint, reward hacking. → InstructGPT paper, and CS336 post-training coverage.
- **Why "alignment tax" exists** — heavy preference optimization can degrade some raw capabilities; labs balance this deliberately.
- **Constitutional AI** — using AI feedback (RLAIF) instead of only human labels for harmlessness (Bai et al. 2022): `https://arxiv.org/abs/2212.08073`.

### Retrieval check
1. Name the two post-training phases in order, and what each one does.
2. What is a reward model trained on, and what is it used for?
3. How does DPO differ from classic RLHF?
4. A model refuses a benign request and over-hedges. Which stage produced that, and would prompting fully override it? Why or why not?
5. Tell the full story: base model → assistant. Which step does each transformation?

### On-the-job
Identify one behavior of your production model you'd *like* to change (too verbose, wrong format, over-refuses). Classify it: is it addressable by **prompting**, by **fine-tuning** (and if so, SFT or preference data?), or **baked into the base**? This classification — now grounded in how post-training actually works — should directly change how you spend effort.

### Resources
- InstructGPT — *Training LMs to follow instructions with human feedback* (Ouyang et al. 2022): `https://arxiv.org/abs/2203.02155`
- DPO — *Direct Preference Optimization* (Rafailov et al. 2023): `https://arxiv.org/abs/2305.18290`
- CS336 post-training and **Lecture 12: Evaluation**.

---

### Paired resources for this module
- **CS336** post-training coverage + **Lecture 12 (Evaluation)**
- Papers: InstructGPT `https://arxiv.org/abs/2203.02155`, DPO `https://arxiv.org/abs/2305.18290`, Constitutional AI `https://arxiv.org/abs/2212.08073`


---

← Previous: [Training: objective, scale, scaling laws](../module-04-training-scaling/module-04-training-scaling.md)  |  Next: [Track A — Integrative Retrieval](../trackA-integrative-retrieval.md) →
