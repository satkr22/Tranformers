import torch
import torch.nn as nn


class Dropout(nn.Module):

    def __init__(
        self,
        p: float = 0.1,
    ) -> None:

        super().__init__()

        # validate and store probability
        if not 0.0 <= p <= 1.0:
            raise ValueError("Dropout probalility must be between 0 and 1")
        
        self.p = p
        
    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # Handle inference mode
        if not self.training or self.p == 0.0:
            return x
        
        # Handle boundary probabilities
        if self.p == 1.0:
            return x * 0.0

        # Generate random boolean mask
        r = torch.rand_like(x, device=x.device, dtype=x.dtype) >= self.p

        # Apply mask and scaling
        return x * r / (1.0 - self.p)