"""`python -m llmbuild <stage>` -- the five stages from Module 1, as commands.

    prepare-data   stage 1-2: train BPE, cache tokens
    train          stage 3:   pre-train the base model
    sample         stage 5:   generate text from a checkpoint

This file exists from Module 1 as a walking skeleton (stages raise
NotImplementedError); each later module fills one in.
"""
from __future__ import annotations
import argparse
import os
import pickle

import torch

from .config import GPTConfig
from .tokenizer import BPETokenizer
from .data import encode_corpus
from .model import GPT
from .train import train as train_loop
from .sample import generate

ART = "artifacts"


def _prepare(args):
    text = open(args.corpus, encoding="utf-8").read()
    tok = BPETokenizer()
    tok.train(text, vocab_size=args.vocab_size, verbose=True)
    os.makedirs(ART, exist_ok=True)
    tok.save(os.path.join(ART, "tokenizer.json"))
    ids = encode_corpus(text, tok)
    torch.save(ids, os.path.join(ART, "tokens.pt"))
    print(f"[prepare-data] {len(text)} chars -> {len(ids)} tokens | vocab {tok.vocab_size}")


def _train(args):
    tok = BPETokenizer().load(os.path.join(ART, "tokenizer.json"))
    data = torch.load(os.path.join(ART, "tokens.pt"))
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(cfg)
    print(f"[train] {model.num_params():,} params")
    train_loop(model, data, steps=args.steps, batch_size=args.batch_size,
               block_size=cfg.block_size, lr=args.lr)
    torch.save({"model": model.state_dict(), "cfg": cfg.to_dict()},
               os.path.join(ART, "ckpt.pt"))
    print(f"[train] saved {ART}/ckpt.pt")


def _sample(args):
    tok = BPETokenizer().load(os.path.join(ART, "tokenizer.json"))
    ckpt = torch.load(os.path.join(ART, "ckpt.pt"))
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    start = tok.encode(args.prompt) or [0]
    idx = torch.tensor([start], dtype=torch.long)
    out = generate(model, idx, max_new_tokens=args.tokens, temperature=args.temperature,
                   top_k=args.top_k, use_kv_cache=not args.no_cache)
    print(tok.decode(out[0].tolist()))


def main(argv=None):
    p = argparse.ArgumentParser(prog="llmbuild")
    sub = p.add_subparsers(dest="stage", required=True)

    a = sub.add_parser("prepare-data"); a.add_argument("--corpus", default="data/tinyshakespeare.txt")
    a.add_argument("--vocab-size", type=int, default=512, dest="vocab_size"); a.set_defaults(fn=_prepare)

    b = sub.add_parser("train")
    for name, default in [("steps", 200), ("batch-size", 16), ("block-size", 128),
                          ("n-layer", 4), ("n-head", 4), ("n-embd", 128)]:
        b.add_argument(f"--{name}", type=int, default=default, dest=name.replace("-", "_"))
    b.add_argument("--lr", type=float, default=3e-4); b.set_defaults(fn=_train)

    c = sub.add_parser("sample"); c.add_argument("--prompt", default="\n")
    c.add_argument("--tokens", type=int, default=200); c.add_argument("--temperature", type=float, default=0.8)
    c.add_argument("--top-k", type=int, default=40, dest="top_k"); c.add_argument("--no-cache", action="store_true")
    c.set_defaults(fn=_sample)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
