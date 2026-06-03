"""Module 6 acceptance: KV-cache decode == naive decode (greedy), but cheaper."""
import torch
from llmbuild.config import GPTConfig
from llmbuild.model import GPT
from llmbuild.sample import generate


def test_cache_matches_naive_greedy():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, block_size=64, n_layer=2, n_head=2, n_embd=32)
    model = GPT(cfg)
    idx = torch.randint(0, 64, (1, 5))
    a = generate(model, idx, max_new_tokens=20, temperature=0.0, use_kv_cache=True)
    b = generate(model, idx, max_new_tokens=20, temperature=0.0, use_kv_cache=False)
    assert torch.equal(a, b)       # identical tokens -> cache is correct
