import torch 
import torch.nn as nn
import math

def stable_softmax(
    x: torch.Tensor,
    dim: int = -1
) -> torch.Tensor:
    
    # maximum along the given dimension.
    m = torch.amax(x, dim=dim, keepdim=True)
    
    # subtract from original tensor 
    d = x - m
    
    # calculate exp
    exp_d = torch.exp(d)
    
    # softmax
    return exp_d / exp_d.sum(dim=dim, keepdim=True)


class ScaledDotProductAttention(nn.Module):
    
    def __init__(self) -> None:
        super().__init__()
        
    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        # Q: (B, T, d_k)
        # K: (B, T, d_k)
        # V: (B, T, d_v)
        
        # attention scores
        scores = Q @ K.transpose(dim0=-2, dim1=-1)
        
        # apply scaling
        scaled_scores = scores / math.sqrt(Q.shape[-1])
        
        # apply stable softmax (attention weights)
        A = stable_softmax(scaled_scores, dim=-1)
        
        # aggregate values
        Z = A @ V
        
        return (Z, A)
        
        
        