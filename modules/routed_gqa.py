import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from flash_attn import flash_attn_func
from .rope import to_cos_sin as _to_cos_sin
from .rope import apply_rope
from torch.nn import RMSNorm


class RoutedGQA(nn.Module):
    has_aux_loss: bool = True

    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.n_heads = getattr(args, 'n_heads', 64)
        self.n_kv_heads = getattr(args, 'n_kv_heads', 8)
        self.head_dim = getattr(args, 'head_dim', self.dim // self.n_heads)
        self.q_per_kv = self.n_heads // self.n_kv_heads
        self.dtype = args.dtype
        # router config
        self.use_ema = getattr(args, 'use_ema', False)
        self.router_ema_decay = getattr(args, 'router_ema_decay', 0.99)
        if self.router_ema_decay == 1.0:
            self.use_ema = False
        self.topk = getattr(args, "topk", 1)
        # projections
        self.wqkv = nn.Linear(self.dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=args.bias, dtype=args.dtype)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False, dtype=args.dtype)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        # router: predicts score for each Q head
        router_dtype = torch.float32 if args.router_fp32 else args.dtype
        self.router = nn.Linear(self.dim, self.n_heads, bias=True, dtype=router_dtype)
        self.router_norm = RMSNorm(self.dim)
        
        # Add Z-Loss Coefficient
        self.router_z_loss_coef = getattr(args, 'router_z_loss_coef', 1)
        self.register_buffer('head_usage_ema', torch.ones(self.n_heads) / self.n_heads)
    
    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], dict],
        mask: Optional[torch.Tensor] = None,
        start_pos: int = 0
    ):
        B, S, _ = x.shape
        
        # Fast path: inference with single token
        if not self.training and S == 1:
            return self._forward_inference_single(x, past_kv, freqs_cis, start_pos)
        
        B, S, _ = x.shape
        
        q, k, v = self.wqkv(x).split([
            self.n_heads * self.head_dim,
            self.n_kv_heads * self.head_dim,
            self.n_kv_heads * self.head_dim
        ], dim=-1)
        q = q.view(B, S, self.n_heads, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)

        # Normalize freqs and apply RoPE once on (q, k).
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

        # routing: pick best Q head per KV group
        router_input = self.router_norm(x.to(self.router.weight.dtype))
        router_logits = self.router(router_input)  # (B, S, n_heads)
        
        # reshape to (B, S, n_kv_heads, q_per_kv) and softmax
        router_scores = F.softmax(router_logits, dim=-1).view(B, S, self.n_kv_heads, self.q_per_kv) * self.n_kv_heads
        
        # pick top-1 Q head per KV group
        values, indices = router_scores.topk(self.topk, dim=-1)  # (B, S, n_kv_heads, 1)

        # compute aux loss and update EMA
        if self.training:
            router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean() * self.router_z_loss_coef
            aux_loss = self._update_routing_stats(router_scores, indices) + router_z_loss
            
        else:
            aux_loss = None

        # gather selected Q heads
        # indices: (B, S, n_kv_heads) - which Q within each group
        # need to convert to absolute Q head indices
        kv_offsets = torch.arange(self.n_kv_heads, device=x.device) * self.q_per_kv
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)
        
        # gather from q: (B, S, n_heads, head_dim) -> (B, S, n_kv_heads, head_dim)
        abs_indices_expanded = abs_indices.unsqueeze(-1).expand(-1, -1, -1, -1, self.head_dim)
        flat_abs_indices = abs_indices.view(B, S, self.n_kv_heads * self.topk) # (B, S, total_selected)
        flat_abs_indices_expanded = flat_abs_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        
        q_selected = torch.gather(q, dim=2, index=flat_abs_indices_expanded) 
        q_selected = self.q_norm(q_selected)
        k = self.k_norm(k)

        # handle KV cache
        if past_kv is not None:
            k_cache, v_cache = past_kv

            k_cache[:, start_pos:start_pos + S] = k
            v_cache[:, start_pos:start_pos + S] = v

            k = k_cache[:, :start_pos + S]
            v = v_cache[:, :start_pos + S]

        attn_out = flash_attn_func(q_selected, k, v, causal=True,
                                    softmax_scale=1.0 / (self.head_dim ** 0.5))
        
        # Reshape to separate KV groups and topk selections
        attn_out = attn_out.view(B, S, self.n_kv_heads, self.topk, self.head_dim)
        
        # scale by router values
        scale = values.to(attn_out.dtype).unsqueeze(-1)
        attn_out = attn_out * scale  # (B, S, n_kv_heads, topk, head_dim)

        # scatter to full size
        full_out = torch.zeros(B, S, self.n_heads, self.head_dim, device=attn_out.device, dtype=attn_out.dtype)
        # abs_indices is (B, S, n_kv_heads, topk), expand to match attn_out
        scatter_idx = abs_indices.unsqueeze(-1).expand(-1, -1, -1, -1, self.head_dim)  # (B, S, n_kv_heads, topk, head_dim)
        # flatten kv and topk dims for scatter
        scatter_idx = scatter_idx.view(B, S, self.n_kv_heads * self.topk, self.head_dim)
        attn_out_flat = attn_out.view(B, S, self.n_kv_heads * self.topk, self.head_dim)
        full_out.scatter_add_(2, scatter_idx, attn_out_flat)

        # reshape and project
        full_out = full_out.reshape(B, S, self.n_heads * self.head_dim)
        return self.wo(full_out), aux_loss
                
    def _forward_inference_single(
        self,
        x: torch.Tensor,
        past_kv: Tuple[torch.Tensor, torch.Tensor],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], dict],
        start_pos: int = 0
    ):
        B, S, _ = x.shape  # S=1 but keep the dim
        
        # Route first
        router_input = self.router_norm(x.to(self.router.weight.dtype))
        router_logits = self.router(router_input)  # (B, S, n_heads)
        router_scores = F.softmax(router_logits, dim=-1).view(B, S, self.n_kv_heads, self.q_per_kv) * self.n_kv_heads
        values, indices = router_scores.topk(self.topk, dim=-1)  # (B, S, n_kv_heads, topk)
        
        kv_offsets = torch.arange(self.n_kv_heads, device=x.device) * self.q_per_kv
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)  # (B, S, n_kv_heads, topk)
        flat_indices = abs_indices.view(B, S, -1)  # (B, S, n_kv_heads * topk)
        n_selected = flat_indices.shape[-1]
        
        # Sparse Q projection
        wq = self.wqkv.weight[:self.n_heads * self.head_dim].view(self.n_heads, self.head_dim, self.dim)
        wq_selected = wq[flat_indices]  # (B, S, n_selected, head_dim, dim)
        
        q_selected = torch.einsum('bsd,bsnhd->bsnh', x, wq_selected)  # (B, S, n_selected, head_dim)
        
        if self.wqkv.bias is not None:
            bq = self.wqkv.bias[:self.n_heads * self.head_dim].view(self.n_heads, self.head_dim)
            q_selected = q_selected + bq[flat_indices]  # (B, S, n_selected, head_dim)
        
        # K, V - full projection
        kv_weight = self.wqkv.weight[self.n_heads * self.head_dim:]
        kv_bias = self.wqkv.bias[self.n_heads * self.head_dim:] if self.wqkv.bias is not None else None
        kv = F.linear(x, kv_weight, kv_bias)
        k, v = kv.split([self.n_kv_heads * self.head_dim] * 2, dim=-1)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)
        
        # RoPE
        if isinstance(freqs_cis, dict):
            freqs_input = freqs_cis[int(self.head_dim)]
        else:
            freqs_input = freqs_cis
        
        cos, sin = _to_cos_sin(freqs_input, self.head_dim, B, S, x.device, x.dtype, start_pos)
        # cos, sin: (B, S, head_dim)
        
        q, k = apply_rope(q_selected, k, (cos, sin), start_pos=start_pos)


        q = self.q_norm(q)
        k = self.k_norm(k)
        
        # KV cache
        k_cache, v_cache = past_kv
        k_cache[:, start_pos:start_pos + S] = k
        v_cache[:, start_pos:start_pos + S] = v
        k = k_cache[:, :start_pos + S]
        v = v_cache[:, :start_pos + S]
        

        attn_out = flash_attn_func(q, k, v, causal=False,
                                softmax_scale=1.0 / (self.head_dim ** 0.5))
        
        # Scale
        scale = values.view(B, S, n_selected, 1).to(attn_out.dtype) 
        attn_out = attn_out * scale  # (B, S, n_selected, head_dim)
        
        # Sparse output projection
        wo = self.wo.weight.view(self.dim, self.n_heads, self.head_dim)
        wo_selected = wo[:, flat_indices[0, 0]]  # (dim, n_selected, head_dim) - assuming B=1, S=1 for now
        
        out = torch.einsum('bsnh,dnh->bsd', attn_out, wo_selected)
        
        return out, None

    def _update_routing_stats(self, router_scores: torch.Tensor, indices: torch.Tensor):
        """Update EMA stats and compute aux loss."""
        # indices shape: (B, S, n_kv, topk)
        B, S, n_kv, topk = indices.shape
        
        # Compute absolute indices
        kv_offsets = torch.arange(self.n_kv_heads, device=indices.device) * self.q_per_kv
        # Broadcast offsets against topk dim
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)
        
        # --- CHANGE 6: Update stats calculation for topk ---
        head_counts = torch.zeros(self.n_heads, device=indices.device)
        # Flatten indices to scatter
        head_counts.scatter_add_(0, abs_indices.view(-1), torch.ones_like(abs_indices.view(-1), dtype=torch.float))
        
        total_tokens = B * S * self.n_kv_heads
        
        if self.use_ema:
            # Normalize by total selections made (each token selects topk heads)
            head_freq = head_counts / (total_tokens * self.topk)
            
            with torch.no_grad():
                self.head_usage_ema.mul_(self.router_ema_decay).add_(head_freq, alpha=1 - self.router_ema_decay)
                
                target_bias = torch.log(1.0 / (self.head_usage_ema + 1e-6))
                target_bias = target_bias - target_bias.mean()
                self.router.bias.lerp_(target_bias, self.router_ema_decay)
        
        # aux loss
        router_probs = router_scores.mean(dim=(0, 1))  # (n_kv_heads, q_per_kv)
        
        # Fraction of time each specific physical head was chosen.
        # Note: head_counts sums to (Total * topk), so we divide by that to get a probability distribution summing to 1
        fraction_per_expert = head_counts.view(self.n_kv_heads, self.q_per_kv) / (total_tokens * self.topk)
        
        aux = (router_probs * fraction_per_expert).sum() * self.n_kv_heads * self.q_per_kv
        return aux

    def allocate_cache(self, max_len: int, batch_size: int):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return (
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.head_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.head_dim, device=device, dtype=dtype)
        )

    @property
    def rope_dim(self) -> Optional[int]:
        """R-GQA uses head_dim for RoPE."""
        return int(self.head_dim)