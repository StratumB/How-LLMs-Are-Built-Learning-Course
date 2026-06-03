> **Companion code lab** · Module 2 · [Lesson](module-02-tokenization-transformer.md) · [Code repo](../code/) · [Build plan](../CODE-PROJECT.md)

# Module 2 — Lab: BPE from scratch + the forward pass

**Builds:** `tokenizer.py`, `data.py`, `model.py` (attention stays a black box until M3) · **Tag:** `git tag module-02` · **Acceptance:** `pytest tests/test_tokenizer.py`

The longest lesson, and the heart of the build. You implement the tokenizer that explains half the model's "weird" behavior, then the token→embedding→blocks→logits path.

## Callback (3 min, from memory)
List the five stages from Module 1. What does a base model do, and what doesn't it? Only continue once you've recalled it without looking.

## Objectives — by the end you can…
1. Implement byte-level BPE (train / encode / decode) and explain why sub-word, not word or char.
2. Trace a token: ID → embedding → blocks → logits, in code you wrote.
3. Name the three sub-layers of a block (attention, MLP, norm) and what each contributes.
4. Read `n_layer / n_head / n_embd / vocab_size` off `GPTConfig` and say what each controls.

## Why this matters
Token boundaries explain the arithmetic failures, the "how many r's" failure, and the non-English token tax that quietly inflates your bill. After you've *built* the tokenizer, those stop being mysteries and become predictions.

## What you build
1. `tokenizer.py` — `BPETokenizer.train()` merges the most-frequent adjacent byte pair, repeatedly, into new ids; `encode`/`decode` round-trip losslessly. Start from raw `text.encode("utf-8")` — bytes, not characters. That choice *is* the "can't see letters" property.
2. `data.py` — `encode_corpus()` and `get_batch()` (random windows; `y` is `x` shifted by one).
3. `model.py` — `RMSNorm`, `MLP`, `Block` (pre-norm: norm→sublayer→residual), and `GPT` (token + positional embeddings → blocks → final norm → tied `lm_head` → logits). For now, attention can be a placeholder you replace in M3.

## Make-it-break
Run the tokenizer on `strawberry`, `1234567`, and a sentence in English vs. a non-Latin script. Watch `strawberry` fragment into chunks that don't align to letters, the number split oddly, the non-English text cost 2–4× the tokens. **Now re-explain "how many r's" from what you just saw** — that re-derivation from your own output is the point.

## Retrieval check
1. Why can't the model reliably count letters? Answer in terms of tokens.
2. Forward-pass order: softmax, embedding lookup, attention, unembedding, MLP.
3. One sentence each: what do `n_layer` and `n_embd` control?
4. What does a residual connection do for a deep stack; why does removing it break training?

## On-the-job
Run three real prompts from your app through your tokenizer; compute actual token cost. If you serve non-English users, quantify the multiplier — it's usually an unbudgeted line item.

## Acceptance check
```bash
pytest tests/test_tokenizer.py      # lossless round-trip + compression
python -c "from llmbuild import GPTConfig, GPT; import torch; \
m=GPT(GPTConfig(vocab_size=300)); print(m(torch.zeros(1,8,dtype=torch.long))[0].shape)"
```
