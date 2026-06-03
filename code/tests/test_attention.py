"""Module 3 acceptance: our from-scratch attention matches PyTorch's reference."""
import torch
import torch.nn.functional as F
from llmbuild.attention import scaled_dot_product_attention


def test_matches_pytorch_causal():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 16, 8) for _ in range(3))
    ours = scaled_dot_product_attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_causal_mask_blocks_future():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 4, 8) for _ in range(3))
    out_full = scaled_dot_product_attention(q, k, v, causal=True)
    # position 0 must depend only on key 0; changing later keys must not move it
    k2 = k.clone(); k2[:, :, 2:, :] += 5.0
    out_changed = scaled_dot_product_attention(q, k2, v, causal=True)
    assert torch.allclose(out_full[:, :, 0, :], out_changed[:, :, 0, :], atol=1e-5)
