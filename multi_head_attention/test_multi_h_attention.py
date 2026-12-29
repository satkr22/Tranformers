import torch

from multi_head_attention.multi_h_attention import MultiHeadSelfAttention

mha = MultiHeadSelfAttention(
    d_model=512,
    num_heads=8
)

x = torch.randn(2, 16, 512)

output, weights = mha(x)

print(output.shape)
print(weights.shape)

print(sum(p.numel() for p in mha.parameters()))


heads = mha.split_heads(x)
merged = mha.merge_heads(heads)

assert torch.equal(x, merged)


loss = output.square().mean()
loss.backward()

for name, parameter in mha.named_parameters():
    print(name, parameter.grad is not None)