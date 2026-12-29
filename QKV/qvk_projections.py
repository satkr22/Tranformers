import torch
import torch.nn as nn


class QKVProjections(nn.Module):
    
    def __init__(
        self,
        d_model: int,
        d_k: int,
        d_v: int
    ) -> None:
        
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        
        # create W_Q, W_K, W_V, W_O as trainable parameters space
        self.W_Q = nn.Parameter(torch.zeros(d_model, d_k))
        self.W_K = nn.Parameter(torch.zeros(d_model, d_k))
        self.W_V = nn.Parameter(torch.zeros(d_model, d_v))
        self.W_O = nn.Parameter(torch.zeros(d_model, d_model))
        
        # initialize parameters
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W_Q)
        nn.init.xavier_uniform_(self.W_K)
        nn.init.xavier_uniform_(self.W_V)
        nn.init.xavier_uniform_(self.W_O)
        
    def forward(
        self,
        x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
         
        #  calculate Q, K, V
        Q = x @ self.W_Q
        K = x @ self.W_K
        V = x @ self.W_V
        
        return (Q, K, V, self.W_O)
        
        