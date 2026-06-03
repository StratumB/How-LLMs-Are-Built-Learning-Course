"""Module 2 acceptance: BPE is a lossless round-trip and actually compresses."""
from llmbuild.tokenizer import BPETokenizer

TEXT = open("data/tinyshakespeare.txt", encoding="utf-8").read()


def test_roundtrip_is_lossless():
    tok = BPETokenizer()
    tok.train(TEXT, vocab_size=400)
    assert tok.decode(tok.encode(TEXT)) == TEXT


def test_merges_compress():
    tok = BPETokenizer()
    tok.train(TEXT, vocab_size=400)
    assert len(tok.encode(TEXT)) < len(TEXT.encode("utf-8"))
    assert tok.vocab_size <= 400


def test_strawberry_is_not_characters():
    """The Module 2 'why can't it count letters' point, as an assertion."""
    tok = BPETokenizer()
    tok.train(TEXT + "strawberry " * 20, vocab_size=400)
    assert len(tok.encode("strawberry")) < len("strawberry")  # not 1 token per letter
