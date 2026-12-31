import torch
import torch.nn as nn


class LayerNormalization(nn.Module):

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
    ) -> None:

        super().__init__()

        self.d_model = d_model
        self.eps = eps
        
        # initialize trainable gamma
        self.gamma = nn.Parameter(torch.ones(d_model))

        # initialize trainable beta
        self.beta = nn.Parameter(torch.zeros(d_model))
        

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # calculate mean
        mean = x.mean(dim=-1, keepdim=True)

        # calculate variance
        var = x.var(dim=-1, keepdim=True, correction=0)
        
        # standardize input
        centered = (x - mean) 
        normalized = centered * torch.rsqrt(var + self.eps)

        # apply learnable scale(gamma) and shift(beta)
        output = (normalized * self.gamma) + self.beta
        
        return output