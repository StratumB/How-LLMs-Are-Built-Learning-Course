> **Companion code lab** · Module 1 · [Lesson](module-01-whole-machine.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 1 — Lab: scaffold the machine, prove "weights ≠ assistant"

**Builds:** `config.py`, `cli.py` (stage stubs) · **Tag when done:** `git tag module-01` · **Acceptance:** `python -m llmbuild --help` lists the five stages.

This module is conceptual in the reading; in code it's your **setup + a walking skeleton**. You don't train anything yet — you lay down the architecture so every later lesson is "fill in a box you already named."

## Objectives — by the end you can…
1. Stand up the repo, a CPU PyTorch env, and the `llmbuild` package.
2. Express the five stages from the lesson as CLI commands (`prepare-data`, `train`, `sample`).
3. Demonstrate, in code, that an untrained model only emits noise — "a base model is just weights."

## Why this matters
Every later lab adds exactly one mechanism to this skeleton. Getting the structure right now is what makes the module-to-module `git diff` *be* the lesson. And causing the untrained model to babble is the fastest way to internalize the single most clarifying idea in the track: stages 1–3 produce a thing that only continues text.

## What you build
1. Create the env and install the CPU wheel (see `code/README.md`).
2. Write `GPTConfig` in `config.py` — the dataclass every other file reads (`vocab_size`, `block_size`, `n_layer`, `n_head`, `n_embd`). It's the "model config you'll see in every release," made real.
3. Wire `cli.py` so `python -m llmbuild <stage>` dispatches the five stages. In a true from-scratch run, each handler starts as `raise NotImplementedError` — the skeleton compiles and `--help` works before any stage does.

## Make-it-break
Instantiate a `GPT` on random weights (or, once you have Module 2, run `sample` before `train`) and generate. You get **noise**, or an explicit "no checkpoint" error. Sit with *why that's expected*: there is no assistant in the weights until training (M4) and post-training (M5) put it there. This is the Module-1 "capital of France" thought experiment, now something you can run.

## Retrieval check (from memory, then verify)
1. Which CLI stage maps to which of the five pipeline stages?
2. What does `block_size` cap, and which later module makes you *feel* that cap?
3. Why does an untrained model produce noise rather than refusing or answering?

## On-the-job
Open the model card for the model your app calls. Map each stated number to one of your five CLI stages. Notice how much of what you rely on is stage-4/5 behavior on a stage-3 base.

## Acceptance check
```bash
python -m llmbuild --help     # shows prepare-data / train / sample
```
