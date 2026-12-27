import torch

from embeddings.embed import TokenEmbedding

embedding = TokenEmbedding(
    vocab_size=100,
    d_model=512
)

token_ids = torch.tensor([
    [2, 5, 7, 1],
    [4, 8, 3, 0]
])

print(token_ids.shape)

output = embedding(token_ids)

print(output.shape)