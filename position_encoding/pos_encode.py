import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    
    def __init__(
        self, 
        d_model: int,
        max_seq_len: int = 5000,
    ) -> None:
        super().__init__()
        
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # genertae positional encoding matrix
        pe = torch.zeros(max_seq_len, d_model) 
        
        pos = torch.arange(0, self.max_seq_len).unsqueeze(1)
        
        i = torch.arange(0, self.d_model, 2, dtype=torch.float32)
                
        freq = torch.exp(
            i * -(math.log(10000.0)/self.d_model)
        )
                
        angles = pos * freq
                
        pe[:, 0::2] = torch.sin(angles) # even dim
        pe[:, 1::2] = torch.cos(angles) # odd dim
        
        # register is as buffer so that it could move to cuda by pytorch automatically
        self.pe: torch.Tensor
        self.register_buffer("pe", pe, persistent=False)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        # x shape: (B, T, D)
        
        # get positional encodings for current sequence 'x'
        
        seq_len = x.shape[1]
        
        if seq_len > self.max_seq_len:
            raise ValueError("Max. sequence length exceeded")

        return x + self.pe[:seq_len, :].to(dtype=x.dtype) # shape: (B, T, D)