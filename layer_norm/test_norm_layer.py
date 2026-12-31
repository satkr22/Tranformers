# import torch

# from layer_norm.norm_layer import LayerNormalization

# x = torch.randn(2, 16, 512)

# pytorch_ln = torch.nn.LayerNorm(512)

# layer_norm = LayerNormalization(d_model=512)

# print(torch.allclose(layer_norm(x), pytorch_ln(x), atol=1e-5))  # True





import torch
import torch.nn as nn

from layer_norm.norm_layer import LayerNormalization

torch.manual_seed(42)

x = torch.randn(2, 16, 512, requires_grad=True)
x_ref = x.detach().clone().requires_grad_(True)

custom = LayerNormalization(512)
reference = nn.LayerNorm(512)

y = custom(x)
y_ref = reference(x_ref)

# Forward correctness
print("Output shape:", y.shape)

print("Forward match:",
      torch.allclose(y, y_ref, atol=1e-6))

# Backward correctness
grad = torch.randn_like(y)

y.backward(grad)
y_ref.backward(grad)

print("Input gradient match:",
      torch.allclose(x.grad, x_ref.grad, atol=1e-6))

print("Gamma gradient match:",
      torch.allclose(custom.gamma.grad,
                     reference.weight.grad, atol=1e-5))

print("Beta gradient match:",
      torch.allclose(custom.beta.grad,
                     reference.bias.grad, atol=1e-5))

print("Parameters:",
      sum(p.numel() for p in custom.parameters()))