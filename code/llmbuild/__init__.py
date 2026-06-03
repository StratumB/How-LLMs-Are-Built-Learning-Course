"""llmbuild -- build a (small but legitimate) LLM as you walk the curriculum.

The package grows one module per lesson. Tag the repo at the end of each module
(`git tag module-03`) so you can always diff what a lesson added.
"""
from .config import GPTConfig
from .tokenizer import BPETokenizer
from .model import GPT
from .train import train
from .sample import generate

__version__ = "0.8.0"   # one minor per completed module
__all__ = ["GPTConfig", "BPETokenizer", "GPT", "train", "generate"]
