# Resource Library — Verified Open Courses & Lectures

> Every resource here is free and publicly available (verified May 2026). They're organized two ways: **by source** (what each is and who it's for) and **by module** (which to reach for when). The point isn't volume — it's **triangulation**: hearing the same concept built in code, then derived on a board, then animated, is the dual-coding the methodology is built around. Watch *one* per concept; reach for a second only if the first didn't land.

---

## The core spine

**Stanford CS336 — Language Modeling from Scratch (Spring 2025)**
The backbone of Track A. The only major university course that builds a working LLM end to end. Minimal scaffolding, an order of magnitude more code than a typical class.
- Course site + assignments: `https://stanford-cs336.github.io/spring2025/`
- Lecture playlist (free): `https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`
- For-credit version exists (~$7,875, Stanford Online) but the videos + site cover the same content; you lose graded assignments and staff, not material.

---

## Build-it-in-code (the implementation view)

**Andrej Karpathy — Neural Networks: Zero to Hero**
The single best "see it built, line by line" companion to CS336. Karpathy (ex-Tesla AI director, ex-OpenAI) builds everything from an autograd engine up to a GPT and a tokenizer, in spelled-out code. It only assumes basic Python and a vague recollection of high-school calculus.
- Playlist + notebooks: `https://karpathy.ai/zero-to-hero.html` and `https://github.com/karpathy/nn-zero-to-hero`
- Standout episodes: **"Let's build GPT: from scratch, in code, spelled out"** — builds a GPT following "Attention is All You Need" and OpenAI's GPT-2/GPT-3 — and the **tokenizer ("minBPE")** video, where a lot of weird behaviors and problems of LLMs are shown to trace back to tokenization.
- Best paired with: Track A Modules 2, 3, 4. If you do only one *outside* resource for this curriculum, make it the "build GPT" video alongside Module 3.

---

## Visual intuition (the see-it view)

**3Blue1Brown — Deep Learning series (Grant Sanderson)**
Animated explainers; widely considered the clearest visual treatment of attention anywhere. Two chapters are directly relevant:
- **Chapter 5 — "Transformers, the tech behind LLMs"**: `https://www.3blue1brown.com/lessons/gpt/` — overall structure and embeddings. Pairs with **Module 1/2**.
- **Chapter 6 — "Attention in transformers, visually explained"**: `https://www.youtube.com/watch?v=eMlx5fFNoYc` / `https://www.3blue1brown.com/lessons/attention/` — visualizes Q/K/V and how attention processes data. Pairs with **Module 3** — watch *before* the math if the equation intimidates, or *after* to consolidate.

**Interactive visualizers** (poke at internals directly):
- **Brendan Bycroft — LLM Visualization**: 3D walkthrough of a running model's internals. `https://bbycroft.net/llm`
- **Transformer Explainer** (Georgia Tech): in-browser GPT-2 you feed text and watch attention/probabilities update live. `https://poloclub.github.io/transformer-explainer/` — great for the **Module 3 make-it-break** and the **Module 2** token→logits trace.

---

## Broader university courses (alternative on-ramps)

**MIT 6.S191 — Introduction to Deep Learning**
Gentler, broader on-ramp than CS336. Week-long format, fully open-sourced (slides, videos, Colab labs), refreshed yearly. Good if you want neural-network fundamentals *before* the LLM-specific deep end, or a second voice on RNNs→attention.
- Site: `https://introtodeeplearning.com/` · Playlist: `https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI`
- Most relevant lecture: **"Recurrent Neural Networks, Transformers, and Attention."** Pairs with **Module 3** as a from-the-RNN-angle complement.

**MIT 6.7960 — Deep Learning (graduate, Fall 2025)**
The theory-heavy option. Covers neural-net architectures (MLPs, CNNs, RNNs, graph nets, transformers), backpropagation and automatic differentiation, and learning theory and generalization in high dimensions. Recordings released publicly after each class. Reach for this only if you want the deep-dive *theory* under Module 4's optimization/scaling material — it's more than most architects need.
- Site: `https://deeplearning6-7960.github.io/`

---

## Hands-on with real tooling

**Hugging Face — LLM Course**
Free, practical, library-centric. Takes you through the architecture of Transformer models — attention, encoder-decoder, and more. Best *after* you understand internals: it teaches the ecosystem (`transformers`, fine-tuning, deployment) you'd actually use on the job, and has solid sections on **inference optimization** (KV cache, MQA/GQA, FlashAttention, speculative decoding) that pair with **Module 6**.
- `https://huggingface.co/learn/llm-course`

---

## Primary papers (the source of truth)

These are cited inline per module; collected here for convenience. Read the paper, not a summary of it.
- **Attention Is All You Need** (Vaswani et al., 2017) — `https://arxiv.org/abs/1706.03762` — Modules 2–3
- **GPT-3 / Language Models are Few-Shot Learners** (Brown et al., 2020) — `https://arxiv.org/abs/2005.14165` — Module 4
- **Chinchilla / Training Compute-Optimal LLMs** (Hoffmann et al., 2022) — `https://arxiv.org/abs/2203.15556` — Module 4
- **InstructGPT / Training LMs to follow instructions with human feedback** (Ouyang et al., 2022) — `https://arxiv.org/abs/2203.02155` — Module 5
- **DPO / Direct Preference Optimization** (Rafailov et al., 2023) — `https://arxiv.org/abs/2305.18290` — Module 5
- **Constitutional AI** (Bai et al., 2022) — `https://arxiv.org/abs/2212.08073` — Module 5 (optional)
- **PagedAttention / vLLM** (Kwon et al., 2023) — `https://arxiv.org/abs/2309.06180` — Module 6

---

## How to use this without drowning

1. **Default path:** CS336 lecture for each module + the one flagged companion. That's enough.
2. **If a concept won't land:** add the *visual* (3Blue1Brown) or the *code* (Karpathy) version of that one concept. Different encoding, same idea.
3. **If you want the real reps:** do CS336's assignments, using Karpathy's videos as a walkthrough when stuck.
4. **Ignore the rest** until a specific need arises. A bookmarked-but-unwatched course teaches nothing; one finished lecture you can explain afterward teaches a lot.
