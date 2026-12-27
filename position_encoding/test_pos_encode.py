import torch
from position_encoding.pos_encode import PositionalEncoding

pe = PositionalEncoding(
    d_model=4,
    max_seq_len=100
)

x = torch.zeros(2, 3, 4)

output = pe(x)

print(output.shape)
print(output[0])
print(sum(p.numel() for p in pe.parameters()))