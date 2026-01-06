import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, Dict
import math
from flash_attn import flash_attn_func

from .rope import to_cos_sin, apply_rope
from torch.nn import RMSNorm

# Try to import cvmm.
# If you copied the file from the SwitchHead repo, this will work.
try:
    from .cvmm import cvmm, cvmm_prepare_sel2
    HAS_CVMM = True
except ImportError:
    HAS_CVMM = False
    print("Warning: cvmm not found. SwitchHead will fail unless you provide the cvmm module.")

class SwitchHeadAttention(nn.Module):

    def __init__(self, args):
        super().__init__()
        if not HAS_CVMM:
            raise ImportError("SwitchHead requires 'cvmm' module (cvmm.py + cpp kernel).")

        self.dim = args.dim
        self.n_heads = args.n_heads          # Physical heads
        self.head_dim = args.head_dim
        self.num_experts = args.num_experts  # Experts PER HEAD
        self.topk = args.topk
        self.expert_dropout = getattr(args, 'expert_dropout', 0.0)
        self.init_scale = getattr(args, 'init_scale', 1.0)

        # Internal dimensions
        self.total_experts = self.n_heads * self.num_experts
        
        # 1. Q / K Projections (Dense, Physical Heads)
        # Note: SwitchHead fuses these usually, but we keep distinct for clarity or use Linear
        self.q = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False)
        self.k = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False)

        # 2. V - Source-Side MoE
        # Shape: [n_heads * n_experts, In, Out]
        self.v = nn.Parameter(torch.empty(self.total_experts, self.dim, self.head_dim))
        # Gate: [n_heads * n_experts, In]
        self.sel_v = nn.Parameter(torch.empty(self.total_experts, self.dim))

        # 3. O - Destination-Side MoE
        # Shape: [n_heads * n_experts, In, Out] -> In is HeadDim, Out is ModelDim
        self.o = nn.Parameter(torch.empty(self.total_experts, self.head_dim, self.dim))
        self.sel_o = nn.Parameter(torch.empty(self.total_experts, self.dim))

        # Norms and Scaling
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self._init_weights()

    def _init_weights(self):
        # Matches SwitchHeadCore logic
        # 1. Init Gates
        nn.init.normal_(self.sel_v, 0, self.init_scale / math.sqrt(self.dim))
        self._renorm_rows(self.sel_v)
        
        nn.init.normal_(self.sel_o, 0, self.init_scale / math.sqrt(self.dim))
        self._renorm_rows(self.sel_o)

        # 2. Init Projections
        nn.init.normal_(self.k.weight, 0, self.init_scale / math.sqrt(self.dim))
        nn.init.normal_(self.q.weight, 0, self.init_scale / math.sqrt(self.dim))
        
        # 3. Init Experts
        nn.init.normal_(self.v, 0, self.init_scale / math.sqrt(self.dim))
        # O projects from HeadDim
        nn.init.normal_(self.o, 0, self.init_scale / math.sqrt(self.n_heads * self.head_dim))

    def _renorm_rows(self, x: torch.Tensor):
        with torch.no_grad():
            std_t = x.std(dim=-1, keepdim=True)
            x.div_(x.norm(dim=-1, keepdim=True) + 1e-6)
            x.mul_(std_t / (x.std() + 1e-6))

    def _get_sel(self, t: torch.Tensor, w: torch.Tensor):
        """
        Computes the selection indices and scales for CVMM.
        Matches `SwitchHeadCore.get_sel` logic.
        """
        # Linear projection for gates: [B, S, TotalExperts]
        sel = F.linear(t, w).float()
        
        # Reshape to [B, S, n_heads, n_experts]
        sel = sel.view(*sel.shape[:-1], self.n_heads, -1)
        sel = sel.sigmoid()

        # Dropout (Training only)
        if self.expert_dropout > 0 and self.training:
            mask = torch.rand_like(sel) < self.expert_dropout
            sel_masked = sel.masked_fill(mask, float('-inf'))
        else:
            sel_masked = sel

        # TopK selection per head
        # sel_index: [B, S, n_heads, topk]
        _, sel_index = sel_masked.topk(self.topk, dim=-1, sorted=False)
        
        # Gather the actual sigmoid values for the topk
        sel_val = torch.gather(sel, -1, sel_index)

        # Shift indices to global pool space
        # e.g. Head 1's expert 0 is actually index (1 * n_experts + 0) in the global param tensor
        offset = (torch.arange(self.n_heads, device=sel_index.device, dtype=sel_index.dtype) * self.num_experts)
        offset = offset.unsqueeze(-1) # [n_heads, 1]
        
        sel_index_shifted = offset + sel_index # Broadcasts
        
        # Flatten for CVMM: [B, S, n_heads * topk]
        # CVMM expects [..., SelectionDim]
        # We flatten the last two dims because cvmm processes (Batch*Seq, Heads*TopK) roughly
        return cvmm_prepare_sel2(sel_index_shifted.flatten(-2, -1), sel_val)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], dict],
        mask: Optional[torch.Tensor] = None,
        start_pos: int = 0
    ) -> torch.Tensor:
        
        B, S, _ = x.shape

        # --- 1. Q / K Projections ---
        # Standard Dense
        q = self.q(x) # [B, S, n_heads * head_dim]
        k = self.k(x) # [B, S, n_heads * head_dim]
        
        # Reshape for RoPE / Attn
        q = q.view(B, S, self.n_heads, self.head_dim)
        k = k.view(B, S, self.n_heads, self.head_dim)

        # --- 2. V Projection (Source MoE) ---
        # Calculate selection based on x (Source)
        v_sel = self._get_sel(x, self.sel_v)
        
        # CVMM: [B, S, In] + Selection + [Experts, In, Out] -> [B, S, Heads * Out]
        # Note: CVMM output is usually [B, S, n_heads, head_dim] but flattened?
        # The reference does: cvmm(v_src, v_sel, self.v).transpose(-2, -3)
        # self.v is [TotalExperts, Dim, HeadDim]
        # CVMM output will be [B, S, n_heads * HeadDim] -> No wait, CVMM is smart about shapes.
        # Reference implies output is [B, S, n_heads, HeadDim] if we look at `transpose` usage.
        
        # Actually, looking at reference:
        # v = cvmm(v_src, v_sel, self.v) -> returns [B, S, n_heads, head_dim] ?
        # Then .transpose(-2,-3) makes it [B, n_heads, S, head_dim] (Torch order)
        # We want [B, S, n_heads, head_dim] for FlashAttn
        
        v = cvmm(x, v_sel, self.v) # [B, S, n_heads, head_dim]

        # --- 3. O Selection Preparation ---
        # We calculate O-selection NOW based on x (Source), because O-gate depends on x.
        # But we apply it LATER to the attention result.
        o_sel = self._get_sel(x, self.sel_o)

        # --- 4. RoPE ---
        if isinstance(freqs_cis, dict):
            freqs_input = freqs_cis[self.head_dim]
        else:
            freqs_input = freqs_cis
        cos, sin = to_cos_sin(freqs_input, self.head_dim, B, S, x.device, x.dtype, start_pos)
        q, k = apply_rope(q, k, (cos, sin), start_pos=start_pos)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # --- 5. Cache & Attention ---
        if past_kv is not None:
            k_cache, v_cache = past_kv
            k_cache[:, start_pos:start_pos + S] = k
            v_cache[:, start_pos:start_pos + S] = v
            k_attn = k_cache[:, :start_pos + S]
            v_attn = v_cache[:, :start_pos + S]
        else:
            k_attn, v_attn = k, v

        attn_out = flash_attn_func(
            q, k_attn, v_attn,
            causal=(past_kv is None),
            softmax_scale=self.scale
        )
        
        # attn_out: [B, S, n_heads, head_dim]

        # --- 6. Output Projection (Destination MoE) ---
        # Reference:
        # o_sel.sel_index = o_sel.out_index // o_sel.reduction_weight.shape[-1] 
        # ... complicated index logic in reference ...
        
        # The logic in `SwitchHeadCore` regarding `o_sel` adjustments is 
        # because they want to reduce the Heads dimension AND the TopK dimension.
        # CVMM standard behavior routes 1 input -> K experts -> Sum -> 1 output.
        # But here we have 'n_heads' inputs (from attention) that need to be merged into 1 output vector (Dim).
        
        # Let's perform the adjustment as per reference:
        # The reference code:
        #   o_sel.sel_index = o_sel.out_index // o_sel.reduction_weight.shape[-1]
        #   o_sel.reduction_weight = o_sel.reduction_weight.flatten(-2)
        #   out = cvmm(res, o_sel, self.o)
        
        # Explanation:
        # 'res' (attn_out) is [B, S, n_heads, head_dim].
        # 'self.o' is [TotalExperts, HeadDim, Dim].
        # We want output [B, S, Dim].
        # Standard CVMM maps [Batch, In] -> [Batch, Out].
        # Here our "Batch" for CVMM is effectively B*S, but we have an extra `n_heads` dimension in input.
        # By flattening `reduction_weight`, we tell CVMM to sum over the heads as well.
        
        # We need to flatten attn_out to [B, S, n_heads * head_dim] or keep it?
        # Reference passes `res` (attn_out) directly.
        
        # Prepare o_sel structure modification similar to reference
        # Note: reduction_weight is [B, S, n_heads, topk].
        # We want to sum over heads and topk.
        o_sel.sel_index = o_sel.out_index // o_sel.reduction_weight.shape[-1]
        o_sel.reduction_weight = o_sel.reduction_weight.flatten(-2) # [B, S, n_heads * topk]
        
        # attn_out needs to be viewable as compatible with the selection?
        # Actually cvmm handles the n_heads dimension if inputs are shaped right.
        out = cvmm(attn_out, o_sel, self.o)

        return out

    def allocate_cache(self, max_len: int, batch_size: int):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return (
            torch.zeros(batch_size, max_len, self.n_heads, self.head_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, max_len, self.n_heads, self.head_dim, device=device, dtype=dtype)
        )