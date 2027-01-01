import torch
import torch.nn.functional as F

from self_attention.attention import ScaledDotProductAttention


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

B = 2
H = 8
T = 16
D = 64

attention = ScaledDotProductAttention().to(device)

Q = torch.randn(B, H, T, D, device=device, requires_grad=True)
K = torch.randn(B, H, T, D, device=device, requires_grad=True)
V = torch.randn(B, H, T, D, device=device, requires_grad=True)


# Test both bidirectional and causal attention
for is_causal in [False, True]:

    Z, A = attention(Q, K, V, is_causal=is_causal)

    # 1. Shape verification
    assert Z.shape == (B, H, T, D)
    assert A.shape == (B, H, T, T)

    # 2. Attention probabilities sum to one
    torch.testing.assert_close(
        A.sum(dim=-1),
        torch.ones(B, H, T, device=device)
    )

    # 3. Numerical stability
    assert torch.isfinite(Z).all()
    assert torch.isfinite(A).all()

    # 4. Compare against PyTorch reference
    reference = F.scaled_dot_product_attention(
        Q, K, V,
        dropout_p=0.0,
        is_causal=is_causal
    )

    torch.testing.assert_close(
        Z, reference,
        atol=1e-5,
        rtol=1e-4
    )

    # 5. Verify causal masking
    if is_causal:

        assert torch.count_nonzero(
            torch.triu(A, diagonal=1)
        ).item() == 0

        expected = torch.zeros(B, H, T, device=device)
        expected[..., 0] = 1.0

        torch.testing.assert_close(
            A[..., 0, :], expected
        )

    print(f"PASS: is_causal={is_causal}")


# 6. Backpropagation
Z, A = attention(Q, K, V, is_causal=True)

loss = Z.square().mean()
loss.backward()

for name, tensor in [("Q", Q), ("K", K), ("V", V)]:
    assert tensor.grad is not None
    assert torch.isfinite(tensor.grad).all()

    print(f"PASS: {name} gradient {tensor.grad.shape}")

print("All scaled dot-product attention tests passed!")