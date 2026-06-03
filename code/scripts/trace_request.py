"""Module 8 capstone: trace a request down the 7-layer provider stack.

Maps each thing you feel at the app layer to the stack layer that causes it --
the diagnostic skill the whole curriculum exists to give you.
"""
STACK = [
    ("1. Data pipeline",        "stale knowledge / training cutoff",      "use retrieval, not fine-tuning"),
    ("2. Pre-training infra",   "the capex behind every token (~6.N.D)",  "build-vs-buy framing"),
    ("3. Base model (attn)",    "long context is costly (O(n^2))",        "prune context, use retrieval"),
    ("4. Post-training",        "over-refusal / tone / format",           "prompt; fine-tune if offered"),
    ("5. Safety / moderation",  "refusals on benign inputs",              "rephrase; escalate to provider"),
    ("6. Inference serving",    "TTFT (prefill) & inter-token (decode)",  "cap tokens; cache prefixes; batch"),
    ("7. API surface",          "rate limits, streaming, tool protocol",  "request shaping, model routing"),
]

print(f"{'Layer':<24}{'What you feel':<42}{'Your lever'}")
print("-" * 96)
for layer, symptom, lever in STACK:
    print(f"{layer:<24}{symptom:<42}{lever}")
