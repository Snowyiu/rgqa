import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from flash_attn import flash_attn_func
from .rope import to_cos_sin as _to_cos_sin
from .rope import apply_rope
from torch.nn import RMSNorm

import grouped_gemm

import warnings

try:
    import grouped_gemm
    HAS_GROUPED_GEMM = True
except ImportError:
    HAS_GROUPED_GEMM = False
    warnings.warn("grouped_gemm not found. Using fallback.")

def scatter2scatter(X, W, sorted_expert_idxs, sorted_scattered_idxs, k,
                    b=None,
                    x_grouped=False, y_grouped=False,
                    out=None,
                    counts=None,
                    counts_cpu=None,
                    out_shape=None
                    ):
    """
    Optimized Hybrid implementation using grouped_gemm.
    """
    
    # 1. Prepare Input (Gather)
    if not x_grouped:
        X_in = X[sorted_scattered_idxs.long()]
    else:
        X_in = X

    # 2. Get Expert Counts
    if counts is None:
        num_experts = W.size(0)
        counts = torch.bincount(sorted_expert_idxs.int(), minlength=num_experts)

    # --- FAST PATH: grouped_gemm ---
    if HAS_GROUPED_GEMM and X.is_cuda and W.is_cuda:
        X_in = X_in.contiguous()
        if counts_cpu is None:
            counts_cpu = counts.cpu()
        
        # trans_b=False means W is (Experts, In, Out)
        Y_grouped = grouped_gemm.ops.gmm(X_in, W, counts_cpu, trans_b=False)
        
        if b is not None:
            bias_expanded = torch.repeat_interleave(b, counts, dim=0)
            Y_grouped = Y_grouped + bias_expanded

    # --- FALLBACK PATH: PyTorch Loop ---
    else:
        Y_grouped = torch.empty((X_in.size(0), W.size(2)), device=X.device, dtype=X.dtype)
        valid_counts_list = counts.tolist()
        x_splits = torch.split(X_in, valid_counts_list)
        
        start_idx = 0
        for i, count in enumerate(valid_counts_list):
            if count > 0:
                x_chunk = x_splits[i]
                w_expert = W[i]
                y_chunk = torch.matmul(x_chunk, w_expert)
                if b is not None:
                    y_chunk = y_chunk + b[i]
                Y_grouped[start_idx : start_idx + count] = y_chunk
            start_idx += count

    # 3. Output Handling
    if y_grouped:
        return Y_grouped
    else:
        if out is None:
            if out_shape is not None:
                final_out = torch.zeros(out_shape, device=X.device, dtype=X.dtype)
            else:
                out_size = int(sorted_scattered_idxs.max().item()) + 1
                final_out = torch.zeros((out_size, W.size(2)), device=X.device, dtype=X.dtype)
        else:
            final_out = out
            
        # Always use index_add_ (Summation) for Attention Output
        final_out.index_add_(0, sorted_scattered_idxs.long(), Y_grouped)
            
        return final_out
class RoutedGQA(AttentionBase):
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
        # router
        router_dtype = torch.float32 if args.router_fp32 else args.dtype
        self.router = nn.Linear(self.dim, self.n_heads, bias=True, dtype=router_dtype)
        self.router_norm = RMSNorm(self.dim)
        self._wq_cached = None
        self._wo_cached = None
        self.router_z_loss_coef = getattr(args, 'router_z_loss_coef', 1)
        self.register_buffer('head_usage_ema', torch.ones(self.n_heads) / self.n_heads)
    
    def _update_weight_views(self):
        wq = self.wqkv.weight[:self.n_heads * self.head_dim].view(self.n_heads, self.head_dim, self.dim)
        self._wq_cached = wq.transpose(1, 2).contiguous()
        wo = self.wo.weight.view(self.dim, self.n_heads, self.head_dim)
        self._wo_cached = wo.permute(1, 2, 0).contiguous()

    def forward(self, x, past_kv, freqs_cis, mask=None, start_pos=0):
        B, S, _ = x.shape
        if self.training:
            wq = self.wqkv.weight[:self.n_heads * self.head_dim].view(self.n_heads, self.head_dim, self.dim)
            wq = wq.transpose(1, 2).contiguous()
        else:
            if self._wq_cached is None:
                self._update_weight_views()
            wq = self._wq_cached
        # 1. Routing (unchanged)
        router_input = self.router_norm(x.to(self.router.weight.dtype))
        router_logits = self.router(router_input)
        router_scores = F.softmax(router_logits, dim=-1).view(B, S, self.n_kv_heads, self.q_per_kv) * self.n_kv_heads
        values, indices = router_scores.topk(self.topk, dim=-1)
        
        kv_offsets = torch.arange(self.n_kv_heads, device=x.device) * self.q_per_kv
        abs_indices = indices + kv_offsets.view(1, 1, -1, 1)
        flat_indices = abs_indices.view(B, S, -1)
        n_selected_per_token = flat_indices.shape[-1]
        
        if self.training:
            router_z_loss = torch.logsumexp(router_logits, dim=-1).pow(2).mean() * self.router_z_loss_coef
            aux_loss = self._update_routing_stats(router_scores, indices) + router_z_loss
        else:
            aux_loss = None
        
        # 2. Sort Selection
        flat_indices_flat = flat_indices.view(-1)
        sorted_expert_idxs, sort_order = flat_indices_flat.sort()
        sorted_expert_idxs = sorted_expert_idxs.int()
        
        counts = torch.bincount(sorted_expert_idxs, minlength=self.n_heads)
        counts_cpu = counts.cpu()
        
        q_gather_idxs = (sort_order // n_selected_per_token).int()
        
        # 3. Sparse Q Projection (cached weights + fused bias)
        if self._wq_cached is None:
            self._update_weight_views()
        
        bq = None
        if self.wqkv.bias is not None:
            bq = self.wqkv.bias[:self.n_heads * self.head_dim].view(self.n_heads, self.head_dim)
        
        x_flat = x.view(B * S, self.dim)
        q_sorted = scatter2scatter(
            x_flat, self._wq_cached,
            sorted_expert_idxs, q_gather_idxs,
            k=1,
            b=bq,
            x_grouped=False, y_grouped=True,
            counts=counts,
            counts_cpu=counts_cpu
        )
        # q_sorted stays sorted - don't unsort yet
        
        # 4. K, V - Dense Projection (unchanged)
        kv_weight = self.wqkv.weight[self.n_heads * self.head_dim:]
        kv_bias = self.wqkv.bias[self.n_heads * self.head_dim:] if self.wqkv.bias is not None else None
        kv = F.linear(x, kv_weight, kv_bias)
        k, v = kv.split([self.n_kv_heads * self.head_dim] * 2, dim=-1)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        v = v.view(B, S, self.n_kv_heads, self.head_dim)
        
        # 5. RoPE - need to unsort q for this
        if isinstance(freqs_cis, dict):
            freqs_input = freqs_cis[int(self.head_dim)]
        else:
            freqs_input = freqs_cis
        
        cos, sin = _to_cos_sin(freqs_input, self.head_dim, B, S, x.device, x.dtype, start_pos)
        
        # Unsort for RoPE + attention (can't avoid this - need position-aligned q)
        q_selected = torch.empty_like(q_sorted)
        q_selected[sort_order] = q_sorted
        q_selected = q_selected.view(B, S, -1, self.head_dim)
        
        q_selected, k = apply_rope(q_selected, k, (cos, sin), start_pos=start_pos)
        
        q_selected = self.q_norm(q_selected)
        k = self.k_norm(k)
        
        # KV Cache
        if past_kv is not None:
            k_cache, v_cache = past_kv
            k_cache[:, start_pos:start_pos + S] = k
            v_cache[:, start_pos:start_pos + S] = v
            k_attn = k_cache[:, :start_pos + S]
            v_attn = v_cache[:, :start_pos + S]
        else:
            k_attn = k
            v_attn = v
        
        # 6. Flash Attention
        attn_out = flash_attn_func(
            q_selected, k_attn, v_attn, 
            causal=(past_kv is None),
            softmax_scale=1.0 / (self.head_dim ** 0.5)
        )
        
        scale = values.view(B, S, -1, 1).to(attn_out.dtype)
        attn_out = attn_out * scale
        
        # 7. Sparse Output Projection (cached weights)
        if self._wo_cached is None:
            self._update_weight_views()
        
        attn_flat = attn_out.view(B * S * n_selected_per_token, self.head_dim)
        attn_sorted = attn_flat[sort_order]

        out_projected = scatter2scatter(
            attn_sorted, self._wo_cached,
            sorted_expert_idxs, q_gather_idxs,
            k=1,
            x_grouped=True, y_grouped=False,
            counts=counts,
            counts_cpu=counts_cpu,
            out_shape=(B * S, self.dim)
        )

        out = out_projected.view(B, S, self.dim).to(x.dtype)
        
        return out, aux_loss

    def _update_routing_stats(self, router_scores, indices):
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
                target_bias = torch.log(1.0 / (self.head_usage_ema + 1e-6))
                target_bias = target_bias - target_bias.mean()
                self.router.bias.lerp_(target_bias, self.router_ema_decay)
        
        router_probs = router_scores.mean(dim=(0, 1))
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