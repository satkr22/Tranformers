import torch
import torch.nn as nn

from layer_norm.norm_layer import LayerNormalization

from FFN.ffn import FeedForwardNetwork

from multi_head_attention.mha import MultiHeadSelfAttention

from dropout.dout import Dropout


class TransformerDecoderBlock(nn.Module):

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float = 0.1,
        eps: float = 1e-5,
    ) -> None:

        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.dropout_p = dropout_p 
        self.eps = eps

        # Initialize LayerNorm 1
        self.layer_norm_1 = LayerNormalization(
            d_model= self.d_model,
            eps=self.eps
        )

        # Initialize causal multi-head attention
        self.causal_mha = MultiHeadSelfAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout_p=self.dropout_p,
            is_causal=True
        )

        # Initialize attention residual dropout
        self.attention_dropout = Dropout(p=self.dropout_p)

        # Initialize LayerNorm 2
        self.layer_norm_2 = LayerNormalization(
            d_model= self.d_model,
            eps=self.eps
        )

        # Initialize feed-forward network
        self.ffn = FeedForwardNetwork(
            d_model=self.d_model,
            d_ff=self.d_ff
        )

        # Initialize FFN residual dropout
        self.ffn_dropout = Dropout(p=self.dropout_p)
        

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # layer 1: x1 = x + dropout(mha(ln1(x)))
        # layer 2: x2 = x1 + dropout(ffn(ln2(x1)))
        
        # x2 is output of one decoder block
        
        
        # Attention sublayer
        # 1. Normalize
        layer_norm_1 = self.layer_norm_1(x)
        
        # 2. Causal self-attention
        attention, _ = self.causal_mha(layer_norm_1) 
        
        # 3. Dropout
        attention_dropout = self.attention_dropout(attention)
        
        # 4. Residual addition
        x1 = x + attention_dropout

        # Feed-forward sublayer
        # 1. Normalize
        layer_norm_2 = self.layer_norm_2(x1)
        
        # 2. FFN
        ffn = self.ffn(layer_norm_2)
        
        # 3. Dropout
        ffn_dropout = self.ffn_dropout(ffn)
        
        # 4. Residual addition
        x2 = x1 + ffn_dropout

        # Return final output
        return x2
        