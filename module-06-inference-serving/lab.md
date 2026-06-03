> **Companion code lab** · Module 6 · [Lesson](module-06-inference-serving.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 6 — Lab: the KV cache, and prefill vs. decode

**Builds:** `kvcache.py`, the cached path in `sample.py` · **Tag:** `git tag module-06` · **Acceptance:** `pytest tests/test_kvcache.py`

The most immediately *applicable* module. You implement the central object of LLM serving and feel the two phases of generation.

## Callback (3 min, from Track A)
From memory: why is attention O(n²)? What does causal masking let you reuse during decode?

## Objectives — by the end you can…
1. Explain prefill (compute-bound, sets TTFT) vs. decode (bandwidth-bound, sets inter-token latency).
2. Implement a KV cache and explain why it — not the weights — usually caps concurrency.
3. Show that cached decode and naive decode produce identical tokens, at very different cost.

## Why this matters
This converts "the API is slow/expensive" from a complaint into a diagnosis. Prefill vs. decode and KV-cache pressure directly explain your latency curves, your time-to-first-token, and why streaming exists.

## What you build
1. `kvcache.py` — `KVCache.update(k,v)` appends new keys/values along the time axis and returns the full history; `memory_bytes()` reports its growth.
2. `sample.py` — a cached generate path: **prefill** the prompt once (fills the cache), then **decode** feeding only the *new* token each step with a `pos_offset`. Keep the naive path for comparison.

## Make-it-break
Run generation with `use_kv_cache=False` and print per-step wall-time. Watch per-token cost **climb with position** — by token N you're redoing ~N× the work. *Re-derive* why the cache is non-optional, then state the new problem it creates (memory pressure, which grows with seq × layers × heads). That trade — fix for compute becomes the memory bottleneck — is the one to always see.

## Retrieval check
1. Prefill vs. decode: which is compute-bound, which bandwidth-bound, which sets TTFT?
2. What does the KV cache store, and why does it cap concurrency before the weights do?
3. Why does cached decode produce the *same* tokens as naive decode?
4. High TTFT but fast subsequent tokens — which phase is the bottleneck, and what do you change?

## On-the-job
Instrument one real endpoint: measure TTFT vs. total time separately. Classify your top request types as prefill- or decode-dominated. That single split usually reveals your highest-leverage latency fix.

## Acceptance check
```bash
pytest tests/test_kvcache.py        # cached == naive (greedy), so the cache is correct
```
