import torch
import torch.nn as nn
from typing import Optional, Tuple, Union
from flash_attn import flash_attn_func
from .rope import to_cos_sin as _to_cos_sin
from .rope import apply_rope
class GQA(nn.Module):
    has_aux_loss: bool = False

    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.n_heads = getattr(args, 'n_heads', 64)
        self.n_kv_heads = getattr(args, 'n_kv_heads', 8)
        self.head_dim = getattr(args, 'head_dim', self.dim // self.n_heads)
        self.dtype = args.dtype
        
        self.wqkv = nn.Linear(self.dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=args.bias, dtype=args.dtype)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False, dtype=args.dtype)
    
    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], dict],
        mask: Optional[torch.Tensor] = None,
        start_pos: int = 0
    ):
        B, S, _ = x.shape
        
        q, k, v = self.wqkv(x).split([
            self.n_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
            self.n_kv_heads * self.head_dim
        ], dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)

        if isinstance(freqs_cis, dict):
            key_dim = int(self.head_dim)
            if key_dim not in freqs_cis:
                raise KeyError(f"Missing RoPE table for head_dim={key_dim} in provided map.")
            freqs_input = freqs_cis[key_dim]
        else:
            freqs_input = freqs_cis

        cos, sin = _to_cos_sin(
            freqs_cis=freqs_input,
            head_dim=self.head_dim,
            batch_size=B,
            seqlen=S,
            device=x.device,
            dtype=x.dtype,
            start_pos=start_pos,
        )
        q, k = apply_rope(q, k, (cos, sin), start_pos=start_pos)

        if past_kv is not None:
            k_cache, v_cache = past_kv
            k_cache[:, start_pos:start_pos + S] = k
            v_cache[:, start_pos:start_pos + S] = v
            k_attn = k_cache[:, :start_pos + S]
            v_attn = v_cache[:, :start_pos + S]
            attn_out = flash_attn_func(q, k_attn, v_attn, causal=True,
                                        softmax_scale=1.0 / (self.head_dim ** 0.5))
        else:
            attn_out = flash_attn_func(q, k, v, causal=True,
                                        softmax_scale=1.0 / (self.head_dim ** 0.5))

        attn_out = attn_out.reshape(B, S, self.n_heads * self.head_dim)
        return self.wo(attn_out)

    def allocate_cache(self, max_len: int, batch_size: int):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return (
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.head_dim, device=device, dtype=dtype)
        )

    @property
    def rope_dim(self) -> Optional[int]:
        """GQA uses head_dim for RoPE."""
        return int(self.head_dim)