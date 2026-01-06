import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from flash_attn import flash_attn_func
from .rope import to_cos_sin as _to_cos_sin
from .rope import apply_rope
from torch.nn import RMSNorm

class RoutedMLA(nn.Module):
    has_aux_loss: bool = True

    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.n_heads = getattr(args, 'n_heads', 64)
        self.n_kv_heads = getattr(args, 'n_kv_heads', 8)
        self.q_per_kv = self.n_heads // self.n_kv_heads
        self.dtype = args.dtype
        
        # MLA dimensions
        self.q_lora_rank = getattr(args, 'q_lora_rank', 128)
        self.kv_lora_rank = getattr(args, 'kv_lora_rank', 64)
        self.qk_nope_head_dim = getattr(args, 'qk_nope_head_dim', 32)
        self.qk_rope_head_dim = getattr(args, 'qk_rope_head_dim', 32)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = self.qk_head_dim
        
        # --- Router Config (Fix #2: Restore EMA logic from GQA) ---
        self.topk = getattr(args, "topk", 1)
        self.router_z_loss_coef = getattr(args, 'router_z_loss_coef', 1.0)
        self.use_ema = getattr(args, 'use_ema', False)
        self.router_ema_decay = getattr(args, 'router_ema_decay', 0.99)
        if self.router_ema_decay == 1.0:
            self.use_ema = False
            
        # Register buffer for load balancing (Critical for convergence)
        self.register_buffer('head_usage_ema', torch.ones(self.n_heads) / self.n_heads)
        
        # --- Projections ---
        # Q path: x -> low-rank -> expand to n_heads
        self.wq_a = nn.Linear(self.dim, self.q_lora_rank, bias=False, dtype=args.dtype)
        self.q_norm = RMSNorm(self.q_lora_rank)
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_head_dim, bias=False, dtype=args.dtype)
        
        self.wkv_a = nn.Linear(self.dim, self.kv_lora_rank, bias=False, dtype=args.dtype)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = nn.Linear(self.kv_lora_rank, self.n_kv_heads * (self.qk_head_dim + self.v_head_dim), bias=False, dtype=args.dtype)

        # --- Router (Fix #1: Route on dim, not q_lora_rank) ---
        router_dtype = torch.float32 if getattr(args, 'router_fp32', True) else args.dtype
        # We input 'x' (dim) to the router, not the latent
        self.router = nn.Linear(self.dim, self.n_heads, bias=True, dtype=router_dtype)
        self.router_norm = RMSNorm(self.dim) # Fix #3: Add normalization for router input

        self.wo = nn.Linear(self.n_heads * self.v_head_dim, self.dim, bias=False, dtype=args.dtype)
        
        self.softmax_scale = self.qk_head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], dict],
        mask: Optional[torch.Tensor] = None,
        start_pos: int = 0
    ):
        B, S, _ = x.shape
        
        # === Q path ===
        # Standard MLA generation
        q_latent = self.wq_a(x)
        q_latent = self.q_norm(q_latent)
        
        # === Routing (Fix #1: Use x for routing) ===
        # We use x for routing because q_latent is too compressed (bottleneck) 
        # and shifts too much during training to be a stable router input.
        router_input = self.router_norm(x.to(self.router.weight.dtype))
        router_logits = self.router(router_input)  # (B, S, n_heads)
        
        router_scores = F.softmax(router_logits, dim=-1).view(B, S, self.n_kv_heads, self.q_per_kv) * self.n_kv_heads
        values, indices = router_scores.topk(self.topk, dim=-1)  # (B, S, n_kv_heads, topk)
        
        if self.training:
            router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean() * self.router_z_loss_coef
            # Use the robust update function from GQA
            aux_loss = self._update_routing_stats(router_scores, indices) + router_z_loss
        else:
            aux_loss = None
        
        # === Generate Heads ===
        # We still project q_latent to get the actual head content
        q = self.wq_b(q_latent)
        q = q.view(B, S, self.n_heads, self.qk_head_dim)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # === KV path ===
        kv_latent = self.wkv_a(x)
        kv_latent = self.kv_norm(kv_latent)
        kv_expanded = self.wkv_b(kv_latent)
        kv_expanded = kv_expanded.view(B, S, self.n_kv_heads, self.qk_head_dim + self.v_head_dim)
        
        k, v = kv_expanded.split([self.qk_head_dim, self.v_head_dim], dim=-1)
        k_nope, k_rope = k.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        
        # === RoPE ===
        if isinstance(freqs_cis, dict):
            freqs_input = freqs_cis[self.qk_rope_head_dim]
        else:
            freqs_input = freqs_cis
            
        cos, sin = _to_cos_sin(
            freqs_cis=freqs_input,
            head_dim=self.qk_rope_head_dim,
            batch_size=B,
            seqlen=S,
            device=x.device,
            dtype=x.dtype,
            start_pos=start_pos,
        )
        q_rope, k_rope = apply_rope(q_rope, k_rope, (cos, sin), start_pos=start_pos)
        
        # Recombine
        q = torch.cat([q_nope, q_rope], dim=-1)
        k = torch.cat([k_nope, k_rope], dim=-1)
        
        # === Gather selected Q heads ===
        kv_offsets = torch.arange(self.n_kv_heads, device=x.device) * self.q_per_kv
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)
        
        flat_abs_indices = abs_indices.view(B, S, self.n_kv_heads * self.topk)
        idx_expanded = flat_abs_indices.unsqueeze(-1).expand(-1, -1, -1, self.qk_head_dim)
        q_sel = torch.gather(q, dim=2, index=idx_expanded)
        
        # === KV Cache ===
        # Note: Materializing K/V heads here negates MLA memory benefits, 
        # but is required for this specific FlashAttn implementation.
        if past_kv is not None:
            k_cache, v_cache = past_kv
            k_cache[:, start_pos:start_pos + S] = k
            v_cache[:, start_pos:start_pos + S] = v
            k_attn = k_cache[:, :start_pos + S]
            v_attn = v_cache[:, :start_pos + S]
            attn_out = flash_attn_func(q_sel, k_attn, v_attn, causal=True, softmax_scale=self.softmax_scale)
        else:
            attn_out = flash_attn_func(q_sel, k, v, causal=True, softmax_scale=self.softmax_scale)
        
        # === Scatter back ===
        attn_out = attn_out.view(B, S, self.n_kv_heads, self.topk, self.v_head_dim)
        scale = values.to(attn_out.dtype).unsqueeze(-1)
        attn_out = attn_out * scale
        
        full_out = torch.zeros(B, S, self.n_heads, self.v_head_dim, device=attn_out.device, dtype=attn_out.dtype)
        scatter_idx = abs_indices.unsqueeze(-1).expand(-1, -1, -1, -1, self.v_head_dim)
        scatter_idx = scatter_idx.view(B, S, self.n_kv_heads * self.topk, self.v_head_dim)
        attn_out_flat = attn_out.view(B, S, self.n_kv_heads * self.topk, self.v_head_dim)
        full_out.scatter_add_(2, scatter_idx, attn_out_flat)
        
        full_out = full_out.reshape(B, S, self.n_heads * self.v_head_dim)
        return self.wo(full_out), aux_loss

    def _update_routing_stats(self, router_scores: torch.Tensor, indices: torch.Tensor):
        """Standard MoE Load Balancing stats (ported from your GQA class)."""
        B, S, n_kv, topk = indices.shape
        
        kv_offsets = torch.arange(self.n_kv_heads, device=indices.device) * self.q_per_kv
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)
        
        head_counts = torch.zeros(self.n_heads, device=indices.device)
        head_counts.scatter_add_(0, abs_indices.view(-1), torch.ones_like(abs_indices.view(-1), dtype=torch.float))
        
        total_tokens = B * S * self.n_kv_heads
        
        if self.use_ema:
            head_freq = head_counts / (total_tokens * self.topk)
            with torch.no_grad():
                self.head_usage_ema.mul_(self.router_ema_decay).add_(head_freq, alpha=1 - self.router_ema_decay)
                
                # Apply bias to router to encourage usage of under-utilized heads
                target_bias = torch.log(1.0 / (self.head_usage_ema + 1e-6))
                target_bias = target_bias - target_bias.mean()
                self.router.bias.lerp_(target_bias, self.router_ema_decay)
        
        router_probs = router_scores.mean(dim=(0, 1))
        fraction_per_expert = head_counts.view(self.n_kv_heads, self.q_per_kv) / (total_tokens * self.topk)
        
        # Aux loss: minimizes (prob * fraction), pushing towards uniform distribution
        aux = (router_probs * fraction_per_expert).sum() * self.n_kv_heads * self.q_per_kv
        return aux

    def allocate_cache(self, max_len: int, batch_size: int):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return (
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.qk_head_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, max_len, self.n_kv_heads, self.v_head_dim, device=device, dtype=dtype)
        )

    @property
    def rope_dim(self) -> Optional[int]:
        """R-MLA uses qk_rope_dim for RoPE."""
        return int(self.qk_rope_head_dim)