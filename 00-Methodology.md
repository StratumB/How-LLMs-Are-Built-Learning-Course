# 00 — Methodology & How to Use This Curriculum

> A self-study + instructor-style curriculum on **how frontier LLMs are built** and **how frontier providers architect their systems**, written for a senior software engineer / architect who builds applications *on top of* models and wants to stop treating them as a black box.

---

## Who this is for

You can read code, reason about distributed systems, and have shipped production software. You do **not** need a research background. You need: comfort with Python, a working memory of linear algebra (matrix multiply, dot product) and calculus (the chain rule, what a gradient *is*), and willingness to read three or four primary papers. Everything else is built up here.

If a section's deep dive loses you on the math, that is expected and fine — the design (below) guarantees you already understood the *concept* before the math showed up. Drop back a layer and keep moving. You can return to the derivation after the whole picture has closed.

---

## The design: a spiral, not a staircase

Most "learn how LLMs work" material is a **staircase** — it front-loads all the mathematics of attention in lecture two and loses everyone who isn't already a researcher. This curriculum is a **spiral** (Bruner's spiral curriculum): every core concept is visited **three times at increasing depth**.

- **Pass 1 — Conceptual.** Build the mental model. No matrices. Analogies, diagrams, "what problem does this solve and why." You should be able to explain it to a smart colleague at a whiteboard after this pass.
- **Pass 2 — Working knowledge.** Attach the equations and a from-scratch implementation to the mental model you already have. You read the math *with* a picture already in your head, so it lands instead of bouncing.
- **Pass 3 — Deep dive.** Derivation-level, but **only on the concepts that repay the effort**: attention, scaling laws, the post-training stack, and inference economics. We deliberately do *not* grind every topic to bedrock — that is how curricula die. Depth is spent where it changes how you make decisions.

The three passes are interleaved across modules, not stacked. You finish Module 1 (conceptual whole-system view) before Module 2 (working-knowledge build), so the spiral turns once before it tightens. That ordering is **foundation-up** — each module is a prerequisite for the next — which is the correct heuristic for deep technical material (vs. frequency-of-encounter, which suits operator training).

---

## Why these sources and not "general knowledge"

The training-outline skill that shaped this has one iron rule: **every fact traces to a citable source**, never to vibes or "what a typical system looks like." For an internal-system course that source is a runbook. Here the source of truth is the **public literature**, and I've held to the same discipline:

- **The model-internals spine is Stanford CS336 — *Language Modeling from Scratch* (Spring 2025)**, the only major university course that builds a working LLM end to end, from tokenizer to inference. Lecture map and assignments: `https://stanford-cs336.github.io/spring2025/`. Lecture videos (free): `https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_`.
- **Concepts are pinned to primary papers** (Attention Is All You Need; GPT-3; InstructGPT; Chinchilla; etc.), listed per module, so you read the source, not a summary of a summary.
- **The provider-systems half** is anchored on those same papers plus public engineering writing from frontier labs. Where a claim is provider-specific and *not* publicly documented, it is flagged as **[inference]** rather than asserted. I will not invent internal architecture details I can't cite.

When a resource is paywalled (the for-credit version of CS336 is ~$7,875), the **free lecture videos and the public course site cover the same material** — you lose the graded assignments and staff support, not the content.

---

## How each module is structured (and why)

Every module uses the **same skeleton**. Consistency is itself a retention aid — you stop spending attention on "where am I?" and spend it on the material.

| Section | What it is | Why it's there |
|---|---|---|
| **Objectives** | 3–5 "by the end you can…" statements | Goal-setting (Locke): measurable targets beat "understand X" |
| **Why this matters to you** | The application-layer payoff | Andragogy (Knowles): adults learn what they can *use* |
| **Callback** (modules 2+) | 3-min retrieval of prior module | Spacing (Ebbinghaus): fights the forgetting curve |
| **Pass 1 / 2 / 3** | The spiral | The core method |
| **Make-it-break** | A scripted thing that goes *wrong* | Productive failure (Kapur): hit the error before the fix and it sticks |
| **Retrieval check** | Questions you answer from memory, *then* check | Retrieval practice (Roediger & Karpicke): recall > reread, by a lot |
| **On-the-job** | What to do in your real work this week | 70-20-10: learning transfers when applied immediately |
| **Resources** | The exact videos/papers, with links | Traceability |

The **retrieval checks are questions, not summaries**, on purpose. Re-reading a summary feels productive and barely moves retention; struggling to recall the answer and *then* checking is what builds durable memory. Resist the urge to read the answer first.

The **make-it-break moments are not decoration.** Seeing *why* a model collapses without positional encodings, or why a naive KV cache OOMs, teaches the concept more durably than seeing it work. Do them.

---

## Pacing

Each module is a **~60–90 minute session** of focused work, plus the on-the-job application which is open-ended. There are **8 modules** split into two tracks:

- **Track A — How the model is built** (Modules 1–5)
- **Track B — How providers architect systems** (Modules 6–8)

Do not try to do this in one sitting. The spacing *between* sessions is doing real work — it's not just scheduling convenience. One module every two or three days beats eight modules in a weekend, by a wide margin, for what you'll still know in a month.

**Total realistic time:** ~15–20 hours of focused study to get genuine working knowledge across both tracks, plus the CS336 assignments if you want the deep-dive implementation reps (those are another 40+ hours and are optional but transformative).

---

## What this curriculum deliberately excludes

- **Application-layer engineering** (RAG, prompt engineering, agent frameworks, evals-for-your-app). That is a different and largely disjoint syllabus — Stanford CS224G's territory. This curriculum is about what's *under* the API, by your explicit request. The final module bridges back to your application work, but the body is internals.
- **A from-scratch reimplementation as the primary path.** That's CS336's assignments. This curriculum gets you to *read and reason about* the build; pointers to do the full build yourself are flagged as optional deep dives.
- **Mathematical rigor for its own sake.** We derive attention and scaling laws because they change your decisions. We do not derive, say, the convergence properties of Adam, because knowing them doesn't change how you'd architect anything.
- **Provider trade secrets stated as fact.** Where the public record stops, the curriculum says so.

---

## A note on honesty as you go

You'll encounter a lot of confident, wrong content about this topic online (the "Stanford masterclass" genre that prompted this — repackaged lectures with invented embellishments, e.g. claims about "leaked source code"). Two habits protect you: **(1)** when a claim about a specific provider's internals sounds precise, ask "is this documented or inferred?" — and **(2)** prefer the primary paper over the explainer. This curriculum models both.
