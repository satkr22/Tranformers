import torch

from dropout.dout import Dropout


torch.manual_seed(42)

dropout = Dropout(p=0.2)

x = torch.ones(100_000, requires_grad=True)

# Training mode
dropout.train()

y = dropout(x)

assert y.shape == x.shape

dropped_fraction = (y == 0).float().mean()

print("Dropped fraction:", dropped_fraction.item())
print("Input mean:", x.mean().item())
print("Output mean:", y.mean().item())

assert abs(dropped_fraction.item() - 0.2) < 0.01
assert abs(y.mean().item() - 1.0) < 0.01

# Backpropagation
y.sum().backward()

assert torch.all(x.grad[y == 0] == 0)
assert torch.allclose(
    x.grad[y != 0],
    torch.full_like(x.grad[y != 0], 1.25)
)

print("PASS: Backpropagation")

# Inference mode
dropout.eval()

y = dropout(x)

assert torch.equal(x, y)

print("PASS: Inference mode")

# Boundary probabilities
assert torch.equal(Dropout(0.0)(x), x)
assert torch.count_nonzero(Dropout(1.0)(x)).item() == 0

print("PASS: Boundary probabilities")
print("All tests passed.")