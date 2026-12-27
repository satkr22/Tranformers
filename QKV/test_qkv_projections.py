import torch
from QKV.qvk_projections import QKVProjections

projections = QKVProjections(
    d_model=512,
    d_k=64,
    d_v=64
)

x = torch.randn(8, 128, 512)

Q, K, V = projections(x)

print(Q.shape)
print(K.shape)
print(V.shape)