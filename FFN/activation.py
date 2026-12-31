import torch
import torch.nn as nn
import math


_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

class GELUTanh(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))

