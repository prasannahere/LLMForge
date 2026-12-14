import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()

        self.n_heads=n_heads
        self.head_dim=d_model//n_heads

        self.q_proj = nn.Linear(d_model, d_model) # Conceptually 4 Heads of dim head_dim stacked 
        self.k_proj = nn.Linear(d_model, d_model) # Looks like one attention head but its 4 aranged
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        B, T, D = x.shape #Batch, Tokens, Dimensions (d_model)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x) #Learn how it broadcasts

        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # Transpose is because every token is independent of heads and heads,                                                                        
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # but they should all belong to the same sequence (T) 
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # as matrix mul in pytorch takes the last 2 dims, we do it

        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True
        )

        out = out.transpose(1,2).reshape(B, T, D)

        return self.out_proj(out)