import torch

from self_attention.attention import ScaledDotProductAttention

Q = torch.randn(8, 128, 64)
K = torch.randn(8, 128, 64)
V = torch.randn(8, 128, 32)

attention = ScaledDotProductAttention()

Z, A = attention(Q, K, V)

assert Z.shape == (8, 128, 32)
assert A.shape == (8, 128, 128)

assert torch.allclose(
    A.sum(dim=-1),
    torch.ones(8, 128),
    atol=1e-6
)