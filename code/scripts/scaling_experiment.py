"""Module 4 deep dive: a hand-rolled scaling-law experiment, CPU-sized.

Trains three model sizes for a fixed step budget on the same data and prints
final loss vs. parameter count and vs. ~6.N.D compute. You should see loss fall
as compute rises -- the predictability that scaling laws formalise.
"""
import torch
from llmbuild.config import GPTConfig
from llmbuild.model import GPT
from llmbuild.train import train, estimate_loss
from llmbuild.flops import training_flops

torch.manual_seed(0)
data = torch.randint(0, 96, (20000,))
STEPS, BS, BLOCK = 150, 16, 64

print(f"{'params':>10} {'tokens':>9} {'~6ND FLOPs':>12} {'final loss':>11}")
for n_embd, n_layer in [(32, 2), (64, 3), (128, 4)]:
    cfg = GPTConfig(vocab_size=96, block_size=BLOCK, n_layer=n_layer,
                    n_head=4, n_embd=n_embd)
    model = GPT(cfg)
    train(model, data, steps=STEPS, batch_size=BS, block_size=BLOCK,
          lr=3e-3, eval_interval=1000, log=lambda *_: None)
    loss = estimate_loss(model, data, BLOCK, BS, iters=20)
    tokens = STEPS * BS * BLOCK
    print(f"{model.num_params():>10,} {tokens:>9,} {training_flops(model.num_params(), tokens):>12.1e} {loss:>11.3f}")
