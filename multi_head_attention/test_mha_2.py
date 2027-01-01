import torch

from multi_head_attention.mha import MultiHeadSelfAttention


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

B = 2
T = 16
D = 512
H = 8

model = MultiHeadSelfAttention(
    d_model=D,
    num_heads=H,
    dropout_p=0.2,
    is_causal=True
).to(device)

model.eval()

x = torch.randn(
    B, T, D,
    device=device,
    requires_grad=True
)

output, weights = model(x)


# 1. Tensor shapes
assert output.shape == (B, T, D)
assert weights.shape == (B, H, T, T)

print("PASS: Output shapes")


# 2. Parameter count
params = sum(p.numel() for p in model.parameters())

assert params == 4 * D * D

print("PASS: Parameter count:", params)


# 3. Causal masking
assert torch.count_nonzero(
    torch.triu(weights, diagonal=1)
).item() == 0

print("PASS: Causal masking")


# 4. Attention probabilities
torch.testing.assert_close(
    weights.sum(dim=-1),
    torch.ones(B, H, T, device=device)
)

print("PASS: Attention probabilities")


# 5. Future-token leakage test
with torch.no_grad():

    x1 = x.detach().clone()
    x2 = x1.clone()

    # Change only the final eight tokens
    x2[:, 8:, :] = torch.randn_like(x2[:, 8:, :])

    output1, _ = model(x1)
    output2, _ = model(x2)

    # First eight outputs must remain unchanged
    torch.testing.assert_close(
        output1[:, :8, :],
        output2[:, :8, :],
        atol=1e-6,
        rtol=1e-5
    )

print("PASS: No future-token leakage")


# 6. Gradient causality test
model.zero_grad(set_to_none=True)

output, _ = model(x)

# Calculate loss using only the first eight tokens
loss = output[:, :8, :].square().mean()
loss.backward()

# Future tokens must receive zero input gradients
assert torch.count_nonzero(
    x.grad[:, 8:, :] # type: ignore
).item() == 0

print("PASS: Gradient causality")


# 7. Parameter gradients
for name, param in model.named_parameters():

    assert param.grad is not None
    assert torch.isfinite(param.grad).all()

    print(f"PASS: {name} | {param.grad.shape}")

print("\nAll multi-head causal attention tests passed!")