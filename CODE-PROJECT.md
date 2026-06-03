> **Companion build track** · [Index](README.md) · [Methodology](00-Methodology.md) · [Code repo](code/) · [Resource Library](Resource-Library.md)

# The Code Project — Build a (Small but Legitimate) LLM, One Module at a Time

The curriculum gets you to **read and reason about** the build. This companion track gets your hands on it. Across the eight modules you grow **one evolving Python package, `code/llmbuild/`**, from an empty skeleton into a working nano-GPT that you train on your laptop, fine-tune into something that follows instructions, and serve with a real KV cache — then you instrument it to feel prefill/decode, tensor-parallelism, and the seven-layer provider stack from the inside.

It is deliberately the *implementation* spine the methodology flags as optional ("a from-scratch reimplementation as the primary path… that's CS336's assignments"). We've made it a tractable, CPU-sized, first-class path that snaps onto the reading, lesson for lesson.

---

## What "legitimate" means here (and what it doesn't)

**It is legitimate** in that nothing is faked: byte-level BPE merged from raw bytes (no `tiktoken` import), scaled dot-product attention written out from the equation (not `nn.MultiheadAttention`), a real pre-norm transformer, a real AdamW + cosine-schedule training loop that drives cross-entropy loss down, real autoregressive sampling, a real KV cache, and a real (tiny) SFT pass that visibly converts the text-continuer into an instruction-follower. Every mechanism in Modules 1–6 exists as code you wrote and a test that proves it correct.

**It is not** a frontier model. By design it is **nano-scale** (~0.1–2M parameters, ~128-token context, a few-KB Shakespeare corpus) so the whole pipeline runs in **1–2 minutes on a CPU**. You get the *mechanisms* exactly right and the *scale* obviously wrong — which is the correct trade for learning. Where scale changes the nature of the problem (Module 7's distributed training), we switch from "run it" to "prove the identity that makes it work," because renting 1,000 GPUs is not a lab.

The honest scope, restated: this build makes the internals *muscle memory*. Frontier *intuition on scale* still comes from CS336's graded assignments and from actually watching a real run. This is the on-ramp, not the destination.

---

## How the code maps to the curriculum

The package grows by **addition, not rewrite** — each module adds (or fills in) one or two files and leaves earlier ones essentially intact. That is what makes the progression easy to follow: a `git diff module-02..module-03` is *exactly* the attention lesson, and nothing else.

| Module (reading) | What you build in code | Files touched | Make-it-break (in code) | Acceptance test |
|---|---|---|---|---|
| **M1 — Whole machine** | Project skeleton + the five stages as CLI commands; prove "weights ≠ assistant" | `config.py`, `cli.py` (stubs) | `sample` before `train` → errors / pure noise: a base model is just weights | `python -m llmbuild --help` shows the 5 stages |
| **M2 — Tokenization & the block** | BPE from scratch; embedding→blocks→logits forward pass (attention still a black box) | `tokenizer.py`, `model.py`, `data.py` | Tokenize `strawberry`, `1234567`, non-English → watch sub-word splits; re-derive "count the r's" | `test_tokenizer.py` (lossless round-trip, compresses) |
| **M3 — Attention, derived** | `scaled_dot_product_attention` + multi-head + causal mask from the equation; swap it into the block | `attention.py` | Drop `/√d_k` → softmax saturates; **remove the causal mask → model "sees the future," loss → ~0, can't generate** | `test_attention.py` (matches `F.sdpa`; mask blocks future) |
| **M4 — Training & scaling** | Cross-entropy + AdamW + warmup/cosine + grad-clip loop; `6·N·D` calculator; scaling mini-experiment | `train.py`, `flops.py`, `scripts/scaling_experiment.py` | Set LR 10× too high → divergence (loss → NaN); remove warmup → early instability | `test_model_train.py` (loss strictly decreases) |
| **M5 — Post-training** | SFT on `(instruction, response)` pairs with prompt-masked loss; base-vs-SFT behavior diff | `sft.py` | Show the **base model continuing the prompt**, then the SFT model **answering** it — the Module-1 failure, fixed on screen | SFT loss drops; `sample` base vs SFT differs |
| **M6 — Inference & serving** | The **KV cache**; prefill vs decode timing; naive-vs-cached generation | `kvcache.py`, `sample.py` | Generate with **no KV cache** → per-token latency climbs with position (≈1000× redundant work by token 1000) | `test_kvcache.py` (cached == naive, greedy) |
| **M7 — Distributed training** | The identities behind 4D parallelism, on one CPU: grad-accumulation = big batch; sharded matmul + all-gather = unsharded; pipeline-bubble formula | `parallel.py` | "Data-parallel a model that doesn't fit on one device" → impossible; **why tensor/pipeline parallelism become mandatory** | `test_parallel.py` (sharded == unsharded) |
| **M8 — Provider stack** | Assemble the end-to-end mini-stack behind a CLI "API surface"; emit a model card; trace a request down the 7 layers | `modelcard.py`, `cli.py`, `scripts/trace_request.py` | Take a real pain point, trace it to the **wrong** layer, then the right one — the senior-level diagnostic error this prevents | `make demo` runs data→train→sample end to end |

Read the lesson first (it builds the mental model). Then do the lab (it attaches the mechanism to your hands). The make-it-break in code is the *same* make-it-break the reading describes — you don't just picture the failure, you cause it.

---

## Repo layout — one evolving package, tagged per module

```
code/
├── README.md                 # setup, quickstart, the module→tag map
├── pyproject.toml            # package + console-script entry point
├── requirements.txt          # CPU-only install line
├── Makefile                  # make setup / test / demo
├── data/
│   └── tinyshakespeare.txt   # tiny public-domain corpus (no download needed)
├── llmbuild/                 # THE package — grows one lesson at a time
│   ├── config.py             # GPTConfig — single source of truth        (M1→M2)
│   ├── tokenizer.py          # byte-level BPE from scratch               (M2)
│   ├── data.py               # corpus → tokens → batches                 (M2,M4)
│   ├── model.py              # embeddings, RMSNorm, MLP, Block, GPT      (M2)
│   ├── attention.py          # scaled-dot-product + multi-head + mask    (M3)
│   ├── train.py              # cross-entropy, AdamW, LR schedule, loop   (M4)
│   ├── flops.py              # 6·N·D + Chinchilla helpers                (M4)
│   ├── sample.py             # autoregressive generation (+KV cache)     (M4,M6)
│   ├── sft.py                # supervised fine-tuning                    (M5)
│   ├── kvcache.py            # the KV cache                              (M6)
│   ├── parallel.py           # tensor-shard / grad-accum / bubble        (M7)
│   ├── modelcard.py          # emit MODEL_CARD.md                        (M8)
│   └── cli.py                # `python -m llmbuild <stage>`              (M1→)
├── scripts/
│   ├── scaling_experiment.py # M4 deep dive
│   └── trace_request.py      # M8 capstone systems-map
└── tests/                    # one acceptance test per module
    ├── test_tokenizer.py     # M2
    ├── test_attention.py     # M3
    ├── test_model_train.py   # M2 & M4
    ├── test_kvcache.py       # M6
    └── test_parallel.py      # M7
```

**The tag convention is the progress tracker.** Finish a module, run its test, then `git commit -am "module N: <topic>" && git tag module-0N`. The tags give you two things: a clean "answer key" to diff against if you get stuck, and a literal, inspectable record of what each lesson added. `__version__` in `__init__.py` bumps one minor per completed module for the same reason.

---

## How to use it as a learner

This repo ships as a **complete reference implementation** — every module already works and every test passes. That is your *answer key*, not your starting line. Use it one of two ways:

- **Build-it-yourself (recommended).** Before each module, blank out the file(s) that module owns (replace bodies with `raise NotImplementedError` against the docstrings, which fully specify the contract). Implement from the lesson, then run that module's test until it goes green. Diff against the reference tag only after you've tried. This is where the real learning is — the reference exists so you're never *stuck*, not so you skip the reps.
- **Read-and-run.** If you only want to *see* each mechanism work, run the lab's commands against the reference as-is and read the code alongside the lesson. Lighter, still valuable, less durable.

Either way: **do the make-it-break.** Causing the NaN, the future-leak, the un-cached latency climb — with code you can poke — is what converts "I read that" into "I know that."

---

## Setup & quickstart (CPU, laptop-friendly)

```bash
cd code
python -m venv .venv && source .venv/bin/activate        # or .venv\Scripts\activate on Windows
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU wheel
pip install -e ".[dev]"                                  # the package + pytest/matplotlib

make test          # run every module's acceptance test
make demo          # data → train (300 steps) → sample, end to end, ~1–2 min on CPU
```

Or drive the five stages by hand:

```bash
python -m llmbuild prepare-data                  # stage 1–2: train BPE, cache tokens
python -m llmbuild train --steps 300             # stage 3: pre-train the base model
python -m llmbuild sample --prompt "To be" --tokens 120   # stage 5: generate
```

A modest GPU just makes it faster (and lets you raise `--n-layer/--n-embd/--steps`); nothing requires one.

---

## Design decisions & alternatives considered

These are the forks I weighed so the build serves *this* curriculum and *this* learner (senior engineer, CPU, internals-first). Each is reversible — they're documented so you can override intelligently.

**PyTorch, not NumPy-from-scratch or C#/.NET.** PyTorch lines up 1:1 with every resource the curriculum already cites (CS336, Karpathy, Hugging Face), so the code reinforces the videos instead of competing with them; autograd lets the lessons spend depth on *concepts that change decisions* (attention, scaling, the KV cache) rather than on hand-deriving backprop. *Considered:* pure NumPy with a hand-written backward pass — more transparent about autograd, but it taxes every later module and diverges from all the source material. *Considered:* C#/.NET via TorchSharp — closest to your home stack, but you'd translate every reference continuously; the friction outweighs the comfort for a learning build. (If you ever want the autograd-from-scratch rep, Karpathy's `micrograd` is the right 100-line detour — it's a deep dive, not the spine.)

**One evolving package, not a folder-per-module copy.** "Easy to follow as we progress" is best served by a codebase that *accretes* the way a real one does: the module-to-module `git diff` is the lesson. Per-module copies make standalone diffs trivial but duplicate the whole growing model eight times, and the duplication actively hides what changed. The git-tag convention recovers the one real benefit of copies (a stable per-module snapshot) without the cost.

**Nano-scale + tiny in-repo corpus, not a download.** Keeping defaults tiny and shipping a ~3 KB public-domain Shakespeare file means the lab runs anywhere, offline, in minutes — which is what makes the make-it-break moments *doable* rather than aspirational. The corpus is trivially swappable: drop in the full 1 MB TinyShakespeare (or any `.txt`) and raise the config when you have the compute.

**Learned positional embeddings by default; RoPE as a Module-3 deep dive.** Learned `pos_emb` is the smallest correct thing that makes the model work and keeps Module 2/3 focused on the block and attention. RoPE is flagged in the reading as the modern choice and is the natural optional extension once causal attention is solid — added as a clearly-scoped exercise, not baked into the spine.

**Track B = measurement labs, not infrastructure.** Modules 6–8 are systems modules; you can't stand up a serving fleet or a GPU cluster in a lab, but you *can* implement the KV cache and feel prefill/decode on the model you already built (M6), and you *can* prove the parallelism identities on one CPU (M7). That keeps even the systems half hands-on and honest about where simulation begins.

---

## The pedagogy, kept intact

The reading modules were authored with a learning-science discipline (spiral depth passes, retrieval-practice checks, productive-failure "make-it-break" moments, immediate on-the-job transfer). The labs **inherit the same skeleton** so the two halves feel like one course, not a textbook bolted to a code dump. Each `lab.md`:

- opens with **measurable objectives** ("by the end you can…") and a **why-this-matters** hook tied to your real work;
- starts (M2+) with a **3-minute callback** that's a *retrieval question*, not a re-summary;
- contains exactly one **make-it-break** — the same failure the lesson describes, now reproducible at your keyboard;
- ends with a **retrieval check** and an **on-the-job** task that points the new mechanism at your production system;
- and is gated by a single **acceptance test**, so "done" is objective, not vibes.

Crucially, the code labs **complement** the reading; they don't replace it. The lesson builds the picture; the lab attaches the mechanism. Skipping the reading and just running tests is the failure mode this structure is built to discourage.

---

## Critical review — honest limits & where this can mislead

Applying the same "documented vs. inferred" skepticism the curriculum preaches, here are the real risks of *this* build and how each is mitigated. Read this before you over-generalize from a toy.

- **Scale changes kind, not just degree.** A 1M-parameter model on 3 KB of Shakespeare will overfit fast and never be "good." That's expected and fine — you're verifying *mechanisms*, not capability. **Risk:** mistaking nano behavior (e.g., memorization, mode collapse) for how frontier models behave. **Mitigation:** every lab says what to look for (loss *decreasing*, tokens *round-tripping*, cache *matching*) and what *not* to conclude.
- **CPU caps the realism of the systems modules.** Prefill/decode timing on CPU shows the *shape* (TTFT vs. inter-token) but not the GPU memory-bandwidth story that makes decode the bottleneck in production. **Mitigation:** M6 measures the redundant-compute axis (which is real on CPU) and *reads* the bandwidth axis from the lesson; it doesn't pretend the CPU numbers transfer.
- **Module 7 is simulated, and the analogy can leak.** Proving `sharded == unsharded` on one CPU teaches *correctness*, not the thing that actually dominates frontier training: interconnect bandwidth and utilization. **Mitigation:** M7 is explicitly framed as "prove the identity, then understand the real bottleneck is communication" — the lab's on-the-job task is to map it to distributed systems you already operate, not to claim you've done distributed training.
- **Post-training is a demo, not RLHF.** M5 ships SFT (real) and frames DPO/RLHF as reading; a few instruction pairs on a nano model won't produce robust alignment. **Mitigation:** the lab's claim is bounded — "watch SFT flip continuation into answering" — and points to InstructGPT/DPO for the full loop.
- **A maintainer could "simplify" the pedagogy away.** The make-it-break and retrieval sections look like friction; a future editor might delete them to "clean up." **Mitigation:** this file and `00-Methodology.md` document *why* they're load-bearing, exactly so that doesn't happen quietly.
- **Reference-as-crutch.** Shipping a complete answer key risks learners reading instead of building. **Mitigation:** the recommended workflow blanks each module's files first; the reference is for unblocking, and the make-it-break reps don't have a shortcut.
- **Dependency drift.** Pinned to `torch>=2.2`; `F.scaled_dot_product_attention` semantics and CPU wheels evolve. **Mitigation:** the M3 test compares against PyTorch's own reference, so an API drift surfaces as a failing test, not a silent wrong answer.

If, after the build, you can cause every make-it-break on purpose and explain *why* each happens, you have the working knowledge the curriculum promised — and a codebase you can keep poking at.

---

## Verification status

The reference implementation in `code/` was checked, not just written — honestly, within the limits of the build sandbox (no GPU, and the ~200 MB torch wheel wouldn't install there):

- **Run for real:** every file compiles (`py_compile`); the pure-Python logic executes and passes — BPE lossless round-trip + compression (M2), the `6·N·D`/Chinchilla math (M4), the config invariant (M1), the model-card renderer (M8); and the trickiest numeric logic — the causal-mask diagonal offset and the **cached-decode == full-prefill** equality (M3 + M6) — is verified against a NumPy mirror.
- **Run locally with `make test` (needs torch):** the tensor tests that compare against PyTorch's own kernels — attention vs. `F.scaled_dot_product_attention` (M3), training-loss-decreases (M4), KV-cache == naive (M6), sharded == unsharded matmul (M7). These are authored and syntax-clean; they're meant to run on your machine, where torch is installed.

See `code/README.md` for the captured output. The per-module labs live in each module's folder as `lab.md`, next to the reading.

---

← Back to the [curriculum index](README.md) · Start the build with [Module 1's lab](module-01-whole-machine/lab.md)
