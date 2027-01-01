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
        V: torch.Tensor,
        is_causal: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        
        # Q: (B, T, d_k)
        # K: (B, T, d_k)
        # V: (B, T, d_v)
        
        # attention scores
        scores = Q @ K.transpose(dim0=-2, dim1=-1)
        
        # apply scaling
        scaled_scores = scores / math.sqrt(Q.shape[-1])
        
        # for casual attention (decoder only model)
        if is_causal:
            # construct boolean casual mask
            casual_mask = torch.triu(
                torch.ones(
                    scaled_scores.shape[-2], scaled_scores.shape[-2], dtype=torch.bool, device=scores.device
                ),
                diagonal=1
            )
            
            scaled_scores = scaled_scores.masked_fill(casual_mask, float("-inf"))
            
        # apply stable softmax (attention weights)
        A = stable_softmax(scaled_scores, dim=-1)
        
        # aggregate values
        Z = A @ V
        
        return (Z, A)
        
        
        