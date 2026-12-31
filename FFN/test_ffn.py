import torch

from FFN.ffn import FeedForwardNetwork

torch.manual_seed(42)

ffn = FeedForwardNetwork(512, 2048)

x = torch.randn(2, 16, 512, requires_grad=True)

y = ffn(x)

assert y.shape == x.shape

# Compare custom GELU against PyTorch
torch.testing.assert_close(
    ffn.gelu(x),
    torch.nn.functional.gelu(x, approximate="tanh")
)

# Compare complete FFN against PyTorch operations
reference = torch.nn.functional.linear(
    torch.nn.functional.gelu(
        torch.nn.functional.linear(x, ffn.W1.T, ffn.B1),
        approximate="tanh"
    ),
    ffn.W2.T,
    ffn.B2
)

torch.testing.assert_close(y, reference)

# Gradient propagation
loss = y.square().mean()
loss.backward()

assert x.grad is not None

for name, param in ffn.named_parameters():
    assert param.grad is not None
    print(name, param.grad.shape)

print("Parameters:", sum(p.numel() for p in ffn.parameters()))
print("All tests passed")