import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=64, n_heads=4, max_seq_len=2048):
        super().__init__()

        assert d_model % n_heads == 0

        self.max_seq_len=max_seq_len
        self.n_heads=n_heads
        self.head_dim=d_model//n_heads

        self.q_proj = nn.Linear(d_model, d_model) # Conceptually 4 Heads of dim head_dim stacked 
        self.k_proj = nn.Linear(d_model, d_model) # Looks like one attention head but its 4 aranged
        self.v_proj = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model, d_model) # What is this? 
    
    def forward(self, x, past_key_value=None):
        B, T, D = x.shape #Batch, Tokens, Dimensions (d_model)

        prev_len=(
            
            0 if past_key_value is None
            else past_key_value[0].size(2)
        )

        total_len = prev_len + T

        if total_len > self.max_seq_len:
            raise ValueError(
                f"Context length exceeded: "
                f"past={prev_len}, "
                f"incoming={T}, "
                f"total={total_len}, "
                f"maximum={self.max_seq_len}"
        )

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x) #Learn how it broadcasts

        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # Transpose is because every token is independent of heads and heads,                                                                        
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # but they should all belong to the same sequence (T) 
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1,2) # as matrix mul in pytorch takes the last 2 dims, we do it

        past_len = 0

        if past_key_value is not None:

            past_k, past_v = past_key_value
            past_len = past_k.size(2)

            k= torch.concat([past_k, k], dim =2) # Q arent we appending after projection and all? 
            v= torch.concat([past_v, v], dim =2) # couldnt have we stopped the past from top? [actually it happens outside the training loop]
                                                 # we only pass the last token neatly [https://chatgpt.com/c/6b1ffade-64f4-83ee-8261-665278e8d2c0]

            # The above 2 concat are not simple,
            # They are reassigned everytimr
            # When size goes on order of 10s
            # The reorganizing of 10s happen, very expensive 
        q_position=torch.arange( #not arrange, this is a-range
            past_len,
            past_len+T,
            device=x.device #note this device thing
        )

        k_position=torch.arange(
            k.size(2),
            device=x.device
        )

        mask= (k_position[None, :]
                <= q_position[:, None])

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            is_causal=False # Q  We set false from True, why?
        )

        out = out.transpose(1,2).reshape(B, T, D)

        return self.out_proj(out) , (k,v)



""" project only on the q k v now by trimming out past tokens in input, 
    take the cached previous and append with current k and v and perform attention"""

"""reshape remiand like normal"""