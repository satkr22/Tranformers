import torch

from layer_norm.norm_layer import LayerNormalization

x = torch.randn(2, 16, 512)

pytorch_ln = torch.nn.LayerNorm(512)

layer_norm = LayerNormalization(d_model=512)

print(torch.allclose(layer_norm(x), pytorch_ln(x), atol=1e-5))  # True