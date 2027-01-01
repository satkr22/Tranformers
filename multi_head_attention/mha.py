import torch
import torch.nn as nn
import math

from QKV.qvk_projections import QKVProjections
from self_attention.attention import ScaledDotProductAttention

class MultiHeadSelfAttention(nn.Module):
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout_p: float = 0.1,
        is_causal: bool = False,
    ) -> None:
        
        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        
        # initialize W_Q, W_K, W_V, W_O as trainable parameters space
        self.projections = QKVProjections(
            d_model=d_model,
            d_k=d_model,
            d_v=d_model
        )
        
        # initialize self attention
        self.attention = ScaledDotProductAttention(dropout_p=self.dropout_p)
        
    def split_heads(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        
        x = x.reshape(*x.shape[:-1], self.num_heads, self.head_dim)
        
        return x.transpose(-3, -2)
        
    def merge_heads(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        
        x = x.transpose(dim0=-3, dim1=-2)
        
        return x.contiguous().view(*x.shape[:-2], self.d_model)
        
        
    def forward(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Calculate Q, K, V and W_O from QKV module
        Q, K, V, W_O = self.projections(x)
        
        # split attention heads
        Q_split = self.split_heads(Q)
        K_split = self.split_heads(K)
        V_split = self.split_heads(V)
        
        # scaled dot product attention
        Z, A = self.attention(Q_split, K_split, V_split, self.is_causal)
        
        # merge attention heads
        Z_merged = self.merge_heads(Z)
        
        Z_final = Z_merged @ W_O
        
        return (Z_final, A)
        
        