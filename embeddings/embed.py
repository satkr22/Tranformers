from typing import Any

import torch
import torch.nn as nn
import math

if torch.cuda.is_available():
    print("CUDA Device:", torch.cuda.get_device_name(), "\n\n")
else:
    print("CUDA Device:", torch.cpu.current_device(), "\n\n")
    
    
"""

B: Batch size
T: Sequence length
D: Model dimension
V: Vocabulary size

"""

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # create embedding tensor/matrix space
        self.E = nn.Parameter(torch.empty(vocab_size, d_model))
        
        # initialize tensor/matrix
        self.reset_parameters()
        
    def reset_parameters(self) -> None:
        # normal initialization  
        nn.init.normal_(self.E, mean=0.0, std=0.02)
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        
        # input shape: (B, T)
        # output shape: (B, T, D)
        
        # embedding lookup
        embeddings = self.E[token_ids]
        
        # apply scaling
        scaled_embeddings = embeddings * math.sqrt(self.d_model)
        
        return scaled_embeddings
    

