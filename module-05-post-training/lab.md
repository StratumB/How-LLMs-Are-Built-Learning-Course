> **Companion code lab** · Module 5 · [Lesson](module-05-post-training.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 5 — Lab: turn the text-predictor into an assistant (SFT)

**Builds:** `sft.py` · **Tag:** `git tag module-05` · **Acceptance:** SFT loss drops; base vs. SFT outputs visibly differ on an instruction.

The payoff module: you watch the Module-1 base-model failure get fixed by code you wrote.

## Callback (3 min)
From memory: the difference between a base model and an assistant. Which stage creates it?

## Objectives — by the end you can…
1. Implement supervised fine-tuning on `(instruction, response)` pairs with **prompt-masked** loss.
2. Explain why SFT is "still just next-token prediction, on demonstration data."
3. Attribute instruction-following, tone, and format to the right post-training step.
4. Describe how RLHF and the simpler DPO differ (reading-level; SFT is the part you build).

## Why this matters
This is where your application-layer levers connect to internals: SFT vs. RLHF tells you *what fine-tuning can and can't change*, why prompting steers but can't fully override trained behavior, and why two models on the same base feel different. It demystifies refusals and "alignment tax."

## What you build
`sft.py`:
1. A chat template (`### Instruction: … ### Response: …`).
2. `build_example()` — tokenize the full pair, set targets to `-1` (ignore) over the **prompt** so the model is graded only on its response.
3. `finetune()` — a short AdamW loop over a handful of pairs (define ~10 toy instructions over your corpus, e.g. "Continue this line: …" / "Who speaks first?").

## Make-it-break
Prompt the **base** checkpoint with an instruction → it *continues* the text (the Module-1 failure). Run SFT, prompt the **fine-tuned** checkpoint with the same instruction → it *answers*. Narrate the fix: SFT taught it to follow; preference optimization (reading) would then sharpen *how*. Tracing base → SFT in your own words locks the whole track together.

## Retrieval check
1. The two post-training phases, in order, and what each does.
2. What is a reward model trained on, and used for?
3. How does DPO differ from classic RLHF?
4. A model over-refuses a benign request — which stage, and would prompting fully override it? Why or why not?

## On-the-job
Pick one behavior of your production model you'd like to change (too verbose, wrong format, over-refuses). Classify it: fixable by **prompting**, by **fine-tuning** (SFT or preference data?), or **baked into the base**? That classification should change how you spend effort this week.

## Acceptance check
```bash
# after training a base checkpoint in M4:
python -c "from llmbuild.sft import build_example, PROMPT_TEMPLATE; \
print('template OK'); print(PROMPT_TEMPLATE.format(instruction='Who speaks first?'))"
# then fine-tune on your toy pairs and compare `sample` before/after.
```
