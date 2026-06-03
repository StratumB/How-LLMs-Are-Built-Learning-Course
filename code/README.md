# llmbuild — the evolving codebase for *How LLMs Are Built*

Build a small but legitimate nano-GPT, **one curriculum module at a time**. This is the companion to the reading curriculum one level up; see [`../CODE-PROJECT.md`](../CODE-PROJECT.md) for the full plan and the module→file map.

> **Scale, set honestly:** nano (~0.1–2M params, 128-token context, a few-KB corpus) so the whole pipeline runs in **1–2 minutes on a CPU**. The *mechanisms* are real; the *scale* is deliberately tiny. See the limits section in `../CODE-PROJECT.md`.

## Setup (CPU, laptop-friendly)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # the small CPU wheel
pip install -e ".[dev]"                               # package + pytest + matplotlib
```

## Quickstart — the five stages from Module 1

```bash
make test                                    # every module's acceptance test
make demo                                    # data → train → sample, end to end (~1–2 min)

# …or by hand:
python -m llmbuild prepare-data              # stage 1–2: train BPE, cache tokens
python -m llmbuild train --steps 300         # stage 3: pre-train the base model
python -m llmbuild sample --prompt "To be" --tokens 120   # stage 5: generate
```

## How to work through it

Each lesson owns one or two files (table in `../CODE-PROJECT.md`). The recommended loop:

1. Read the module's lesson (`../module-0N-*/module-0N-*.md`).
2. Do the module's lab (`../module-0N-*/lab.md`) — implement the file(s) it owns.
3. Run that module's acceptance test until green.
4. Commit and **tag**: `git commit -am "module N: <topic>" && git tag module-0N`.

The tags are your progress tracker and your answer key: `git diff module-02..module-03` is *exactly* the attention lesson. This repo ships as the complete reference — for the real reps, blank out each module's files first and implement from the lesson (the docstrings fully specify each contract).

## Layout

| File | Module | What it is |
|---|---|---|
| `llmbuild/config.py` | M1→M2 | `GPTConfig` — the one source of truth |
| `llmbuild/tokenizer.py` | M2 | byte-level BPE from scratch |
| `llmbuild/data.py` | M2,M4 | corpus → tokens → batches |
| `llmbuild/model.py` | M2 | RMSNorm, MLP, Block, GPT |
| `llmbuild/attention.py` | M3 | scaled dot-product + multi-head + causal mask |
| `llmbuild/train.py` | M4 | cross-entropy, AdamW, warmup/cosine, loop |
| `llmbuild/flops.py` | M4 | `6·N·D` + Chinchilla helpers |
| `llmbuild/sample.py` | M4,M6 | autoregressive generation (+KV cache) |
| `llmbuild/sft.py` | M5 | supervised fine-tuning (prompt-masked loss) |
| `llmbuild/kvcache.py` | M6 | the KV cache |
| `llmbuild/parallel.py` | M7 | tensor-shard / grad-accum / pipeline-bubble |
| `llmbuild/modelcard.py` | M8 | emit `MODEL_CARD.md` |
| `llmbuild/cli.py` | M1→ | `python -m llmbuild <stage>` |

## Verification status (captured at authoring time)

This scaffold was checked, not just written. **Executed in the build sandbox (no GPU, torch wheel unavailable there):**

```
# every file compiles
python -m py_compile llmbuild/*.py tests/*.py scripts/*.py   →  ALL FILES COMPILE OK

# pure-Python logic, run for real:
M1 config     OK   rejects n_embd not divisible by n_head; head_dim = 32
M2 tokenizer  OK   lossless round-trip; compresses to 51% of raw bytes; 'strawberry' -> 7 tokens, not 10 letters; vocab=400
M4 flops      OK   30B x 3T tokens = 5.40e+23 FLOPs; Chinchilla(70B) = 1.4e+12 tokens (~1.4T)
M8 modelcard  OK   renders with per-stage attribution

# attention + KV-cache MATH, verified against a NumPy mirror:
M3  softmax rows sum to 1                         OK
M3  causal mask blocks the future                 OK
M6  cached decode == full prefill (every pos)     OK
```

**Run locally with `make test` (needs torch installed):** `test_attention.py` (matches PyTorch's own `F.scaled_dot_product_attention`), `test_model_train.py` (training loss strictly decreases), `test_kvcache.py` (cached == naive decode), `test_parallel.py` (sharded matmul == unsharded). These are authored and syntax-verified; the sandbox couldn't pull the ~200 MB torch wheel, so they're meant to be run on your machine, where torch is the whole point.
