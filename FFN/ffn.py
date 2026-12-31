from typing import Any

import torch
import torch.nn as nn

from FFN.activation import GELUTanh

class FeedForwardNetwork(nn.Module):
    
    def __init__(
        self,
        d_model: int,
        d_ff: int,
    ) -> None:
        
        super().__init__()
        
        self.d_model = d_model
        self.d_ff = d_ff
        
        # initialize w1, b1
        self.W1 = nn.Parameter(torch.empty(self.d_model, self.d_ff))
        self.B1 = nn.Parameter(torch.empty(self.d_ff))
        
        # initialize w2, b2
        self.W2 = nn.Parameter(torch.empty(self.d_ff, self.d_model))
        self.B2 = nn.Parameter(torch.empty(self.d_model))
        
        # initialize gelu activation
        self.gelu = GELUTanh()
        
        self.reset_parameters()
        
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W1)
        nn.init.zeros_(self.B1)
        
        nn.init.xavier_uniform_(self.W2)
        nn.init.zeros_(self.B2)
        
        
        
    def forward(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        
        # up projection
        up = x @ self.W1 + self.B1
        
        # gelu activation
        activation = self.gelu(up)
        
        # down projection
        down = activation @ self.W2 + self.B2
        
        return down
        
        
        
    