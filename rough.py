import torch
import torch.nn as nn

E = nn.Parameter(torch.randn(5, 2))

token_ids = torch.tensor([1, 3, 1])

embeddings = E[token_ids]

loss = embeddings.sum()
loss.backward()

print(E.grad)