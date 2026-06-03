"""Module 7 acceptance: the parallelism identities hold on one CPU."""
import torch
from llmbuild.parallel import tensor_parallel_linear, pipeline_bubble_fraction


def test_tensor_parallel_equals_unsharded():
    torch.manual_seed(0)
    x = torch.randn(4, 16)
    w = torch.randn(32, 16)            # out_features=32
    ref = x @ w.T
    for shards in (1, 2, 4, 8):
        assert torch.allclose(tensor_parallel_linear(x, w, shards), ref, atol=1e-5)


def test_pipeline_bubble_shrinks_with_microbatches():
    assert pipeline_bubble_fraction(4, 1) > pipeline_bubble_fraction(4, 16)
