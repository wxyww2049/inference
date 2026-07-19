import torch
import torch.nn.functional as F
from torch import nn
from diffusers.utils.torch_utils import maybe_allow_in_graph


def _native_scaled_dot_product_attention(query, key, value, attn_mask):
    """Run SDPA with the PyTorch 2.4 API and return [B, S, H, D]."""
    query, key, value = (
        tensor.transpose(1, 2) for tensor in (query, key, value)
    )
    hidden_states = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return hidden_states.transpose(1, 2)

# from src.utils.rope import apply_rotary_emb

@maybe_allow_in_graph
class Z_SingleAttention(nn.Module):
    def __init__(
        self,
        pretrained_attn,
    ):
        super().__init__()
        self.attn = pretrained_attn

    def forward(
        self,
        hidden_states,
        RoPE_embeds,
        attn_mask,
    ):
        attn = self.attn
        _dtype = hidden_states.dtype

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
    
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        def apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
                freqs_cis = freqs_cis.unsqueeze(2)
                x_out = torch.view_as_real(x * freqs_cis).flatten(3)
                return x_out.type_as(x_in)  # todo

        if RoPE_embeds is not None:
            query = apply_rotary_emb(query, RoPE_embeds)
            key = apply_rotary_emb(key, RoPE_embeds)

        # dtype = query.dtype
        # query, key = query.to(dtype), key.to(dtype)
        if attn_mask is not None and attn_mask.ndim < 4:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[:, None, None, :]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None, :, :]

        hidden_states = _native_scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
        ).flatten(2, 3).to(_dtype)

        hidden_states = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:  # dropout
            hidden_states = attn.to_out[1](hidden_states)

        return hidden_states


@maybe_allow_in_graph
class Z_JointAttention(nn.Module):
    def __init__(
        self,
        pretrained_attn,
    ):
        super().__init__()
        self.attn = pretrained_attn

    def forward(
        self,
        hidden_states,
        RoPE_embeds,
        attn_mask,
    ):
        attn = self.attn
        _dtype = hidden_states.dtype

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
    
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        def apply_rotary_emb(x_in: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
                freqs_cis = freqs_cis.unsqueeze(2)
                x_out = torch.view_as_real(x * freqs_cis).flatten(3)
                return x_out.type_as(x_in)  # todo

        if RoPE_embeds is not None:
            query = apply_rotary_emb(query, RoPE_embeds)
            key = apply_rotary_emb(key, RoPE_embeds)

        # dtype = query.dtype
        # query, key = query.to(dtype), key.to(dtype)
        if attn_mask is not None and attn_mask.ndim < 4:
            if attn_mask.ndim == 2:
                attn_mask = attn_mask[:, None, None, :]
            elif attn_mask.ndim == 3:
                attn_mask = attn_mask[:, None, :, :]

        hidden_states = _native_scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
        ).flatten(2, 3).to(_dtype)
    

        hidden_states = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:  # dropout
            hidden_states = attn.to_out[1](hidden_states)

        return hidden_states
