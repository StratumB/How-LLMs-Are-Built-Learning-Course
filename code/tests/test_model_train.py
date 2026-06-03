"""Modules 2 & 4 acceptance: forward shapes are right and loss goes down."""
import torch
from llmbuild.config import GPTConfig
from llmbuild.model import GPT
from llmbuild.train import train


def _tiny_data(n=2000, vocab=64):
    torch.manual_seed(0)
    return torch.randint(0, vocab, (n,))


def test_forward_shapes():
    cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPT(cfg)
    idx = torch.randint(0, 64, (3, 16))
    logits, loss = model(idx, targets=idx)
    assert logits.shape == (3, 16, 64)
    assert torch.isfinite(loss)


def test_loss_decreases():
    cfg = GPTConfig(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=64)
    model = GPT(cfg)
    data = _tiny_data(vocab=64)
    hist = train(model, data, steps=120, batch_size=16, block_size=32,
                 lr=3e-3, warmup=10, eval_interval=1000)
    assert hist[-1] < hist[0]      # it actually learns
