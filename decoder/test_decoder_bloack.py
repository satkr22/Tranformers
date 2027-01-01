import torch

from decoder.decoder_block import TransformerDecoderBlock


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

B = 2
T = 16
D = 512
H = 8
FF = 2048

model = TransformerDecoderBlock(
    d_model=D,
    num_heads=H,
    d_ff=FF,
    dropout_p=0.1
).to(device)

x = torch.randn(
    B, T, D,
    device=device,
    requires_grad=True
)


# 1. Shape verification
model.train()

output = model(x)

assert output.shape == x.shape
assert torch.isfinite(output).all()

print("PASS: Output shape:", output.shape)


# 2. Parameter count
total_params = sum(p.numel() for p in model.parameters())

assert total_params == 3_150_336

print("PASS: Parameter count:", total_params)


# 3. Gradient propagation
loss = output.square().mean()
loss.backward()

assert x.grad is not None
assert torch.isfinite(x.grad).all()

for name, param in model.named_parameters():

    assert param.grad is not None, f"No gradient: {name}"
    assert torch.isfinite(param.grad).all()

    print(f"PASS: Gradient | {name} | {param.shape}")


# 4. Dropout behavior during training
model.train()

with torch.no_grad():
    y1 = model(x)
    y2 = model(x)

assert not torch.equal(y1, y2)

print("PASS: Training dropout")


# 5. Deterministic evaluation mode
model.eval()

with torch.no_grad():
    y1 = model(x)
    y2 = model(x)

torch.testing.assert_close(y1, y2)

print("PASS: Evaluation mode")


# 6. Forward causality
with torch.no_grad():

    x1 = x.detach().clone()
    x2 = x1.clone()

    x2[:, 8:, :] = torch.randn_like(x2[:, 8:, :])

    y1 = model(x1)
    y2 = model(x2)

    torch.testing.assert_close(
        y1[:, :8, :],
        y2[:, :8, :],
        atol=1e-6,
        rtol=1e-5
    )

print("PASS: Forward causality")


# 7. Backward causality
model.zero_grad(set_to_none=True)

x.grad = None

output = model(x)

loss = output[:, :8, :].square().mean()
loss.backward()

assert torch.count_nonzero(
    x.grad[:, 8:, :] # type: ignore
).item() == 0

print("PASS: Backward causality")


# 8. Identity residual path
with torch.no_grad():

    for param in model.causal_mha.parameters():
        param.zero_()

    for param in model.ffn.parameters():
        param.zero_()

    output = model(x)

    torch.testing.assert_close(output, x)

print("PASS: Identity residual path")

print("\nAll decoder block tests passed.")