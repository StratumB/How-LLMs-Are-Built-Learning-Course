> **Companion code lab** · Module 4 · [Lesson](module-04-training-scaling.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 4 — Lab: the training loop + the 6·N·D you can check

**Builds:** `train.py`, `flops.py`, `scripts/scaling_experiment.py` · **Tag:** `git tag module-04` · **Acceptance:** `pytest tests/test_model_train.py` + `make demo` produces Shakespeare-ish text.

The payoff: after this lab your model **actually trains** and generates text that looks like its corpus. This is the "legitimate LLM" moment.

## Callback (3 min)
From memory: the one thing a base model is trained to do. The cost-scaling property of attention.

## Objectives — by the end you can…
1. Implement next-token cross-entropy and say what the loss number (and perplexity) means.
2. Implement AdamW + a warmup/cosine LR schedule + grad clipping, and say what each does.
3. Use `6·N·D` to sanity-check any training-cost claim.
4. Observe the Chinchilla intuition (smaller model + more tokens) in a tiny experiment.

## Why this matters
Scaling laws are the economics that decide *which models exist for you to call*. The `6·N·D` heuristic turns vague "millions of GPU-hours" claims into something you can check on the back of an envelope — useful in build-vs-buy and vendor-risk conversations.

## What you build
1. `train.py` — `cosine_lr()` (linear warmup → cosine decay), the loop (sample batch → forward → `cross_entropy` → backward → clip → AdamW step), loss/perplexity logging, `estimate_loss()`.
2. `flops.py` — `training_flops = 6·N·D`, `chinchilla_optimal_tokens ≈ 20·N`, a wall-clock estimator.
3. `scripts/scaling_experiment.py` — train three sizes for a fixed step budget; print loss vs. params vs. compute and watch loss fall predictably.

## Make-it-break
Set `--lr` 10× too high (e.g. `3e-2`). Watch the loss spike and go to **NaN** within a few steps — divergence. Then remove warmup and watch early instability. *Re-derive* why the schedule (warmup then decay) is not optional at the start of training.

## Retrieval check
1. What is the loss measuring? What does perplexity add?
2. One sentence: what does AdamW do that plain SGD doesn't?
3. State Chinchilla's equal-scaling rule; ~how many tokens per parameter at its optimum?
4. Estimate training FLOPs for a 30B model on 3T tokens.

## On-the-job
Find your model's parameter count and (if published) training tokens; compute rough training FLOPs. You now understand, quantitatively, the capex behind every API call you make.

## Acceptance check
```bash
pytest tests/test_model_train.py            # loss strictly decreases
make demo                                   # data → train → sample, end to end
python scripts/scaling_experiment.py        # loss falls as compute rises
```
