> **Companion code lab** · Module 8 · [Lesson](module-08-provider-stack.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 8 — Lab: assemble the stack, trace the pain

**Builds:** `modelcard.py`, the end-to-end `cli.py` path, `scripts/trace_request.py` · **Tag:** `git tag module-08` · **Acceptance:** `make demo` runs data→train→sample end to end; `trace_request.py` prints the 7-layer map.

The capstone. Spiral all the way out: every box you built becomes one layer of a provider stack, and you connect each back to a decision you make at the application layer.

## Callback (5 min — the big one)
Reconstruct the whole pipeline from memory *with* everything layered on: data → tokenization → architecture (attention, O(n²)) → pre-training (scaling laws) → post-training (SFT/RLHF) → distributed training (parallelism, MoE) → inference (prefill/decode, KV cache, batching). A gap is a signal for which module to revisit.

## Objectives — by the end you can…
1. Run your own end-to-end mini-stack: data → tokenizer → model → (SFT) → cached inference behind a CLI "API."
2. Emit a model card listing your model's known properties, each tagged to its originating stage.
3. Map each application-layer concern (latency, cost, context, refusals, stale facts, bad arithmetic) to the layer that causes it — and the layer your fix lives in.

## Why this matters
This is the whole point: turning internals knowledge into better architecture decisions. After this you reason about models as systems with known properties, not magic — which is what separates a senior architect from a prompt-tinkerer.

## What you build
1. `modelcard.py` — `render()` emits `MODEL_CARD.md`: params, context, vocab, training tokens, `6·N·D` compute, final loss, post-training status — each row tagged with its curriculum stage.
2. Confirm `cli.py` runs the full chain (`prepare-data → train → sample`) — that *is* your stack's data path and API surface.
3. `scripts/trace_request.py` — the 7-layer table mapping "what you feel" → "originating layer" → "your lever."

## Make-it-break (capstone)
Take a real, painful incident from your own work — a latency spike, a cost blowout, a wrong behavior. **Trace it down the full stack to its true origin layer, then name the layer your fix actually lives in.** The senior-level error this prevents: spending fine-tuning effort on a serving/prefill problem, or prompt-engineering something baked into the base.

## Retrieval check (final)
1. Draw the 7-layer stack from memory. Which layers are exposed; which hidden, and why?
2. For each: long-context cost, over-refusal, stale knowledge, bad arithmetic, per-token price — name the originating layer.
3. Why is "fine-tune it to know our latest docs" usually the wrong tool? What's right?
4. Where does essentially all of *your* leverage live, and name three concrete levers.

## On-the-job (capstone project)
Write a one-page "model systems map" for your current app: provider/model, known properties, usage classified by prefill/decode dominance, and three architecture changes this curriculum made you reconsider. Circulate it — teaching it is the final retrieval (Show-Do-**Teach**).

## Acceptance check
```bash
make demo                                # full pipeline, end to end
python scripts/trace_request.py          # the 7-layer diagnostic map
python -c "from llmbuild.modelcard import render; from llmbuild.config import GPTConfig; \
print(render(GPTConfig(), 1_000_000, 3_000_000, 1.8))"
```
