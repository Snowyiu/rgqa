import math
from typing import Optional, Tuple, Union, Dict

import torch

try:
    # Local Triton RoPE kernel that operates on [B, T, H, D]
    from .rope_bthd import LigerRopeFunction
except Exception as e:
    LigerRopeFunction = None


def precompute_freqs_cis(args: "ModelArgs") -> torch.Tensor:
    """
    Precompute complex exponentials e^{i θ} for rotary embeddings.

    Uses MLA's context-extension aware variant when the relevant fields are present
    (beta_fast/beta_slow/original_seq_len/rope_factor), otherwise falls back to
    the standard LLAMA/Mistral variant.

    Returns a complex tensor of shape [max_seq_len, rope_dim/2].
    """
    dim = int(getattr(args, "qk_rope_head_dim", getattr(args, "head_dim", 0)))
    seqlen = int(getattr(args, "max_seq_len", 8192))
    base = float(getattr(args, "rope_theta", 10000.0))
    factor = float(getattr(args, "rope_factor", 1.0))

    # Default: standard inv_freq
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    # MLA extension correction, if fields exist and we are extending context
    beta_fast = getattr(args, "beta_fast", None)
    beta_slow = getattr(args, "beta_slow", None)
    original_seq_len = int(getattr(args, "original_seq_len", seqlen))

    if None not in (beta_fast, beta_slow) and seqlen > original_seq_len:
        def _find_correction_dim(num_rotations: float, dim: int, base: float, max_seq_len: int) -> float:
            return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

        def _find_correction_range(low_rot: float, high_rot: float, dim: int, base: float, max_seq_len: int) -> Tuple[int, int]:
            low = math.floor(_find_correction_dim(low_rot, dim, base, max_seq_len))
            high = math.ceil(_find_correction_dim(high_rot, dim, base, max_seq_len))
            return max(low, 0), min(high, dim - 1)

        def _linear_ramp_factor(min_idx: float, max_idx: float, dim: int) -> torch.Tensor:
            if min_idx == max_idx:
                max_idx = max_idx + 1e-3
            linear = (torch.arange(dim, dtype=torch.float32) - min_idx) / (max_idx - min_idx)
            return torch.clamp(linear, 0.0, 1.0)

        low, high = _find_correction_range(float(beta_fast), float(beta_slow), dim, base, original_seq_len)
        smooth = 1.0 - _linear_ramp_factor(low, high, dim // 2)
        inv_freq = inv_freq / factor * (1.0 - smooth) + inv_freq * smooth

    t = torch.arange(seqlen, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [seqlen, dim/2]
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex phasors
    return freqs_cis


def to_cos_sin(
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    head_dim: int,
    batch_size: int,
    seqlen: int,
    device: torch.device,
    dtype: torch.dtype,
    start_pos: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Normalize `freqs_cis` into separate (cos, sin) shaped [1 or B, T, D].

    Accepts:
      - tuple(cos, sin) with last dim either D/2 or D
      - complex tensor of shape [T, D/2] or [B, T, D/2]
      - already-broadcast real tensors [1 or B, T, D]
    We also slice by start_pos if freqs length > seqlen.
    """
    if isinstance(freqs_cis, tuple) and len(freqs_cis) == 2:
        cos, sin = freqs_cis
        # If provided as half-dim, expand to D by duplicating halves.
        if cos.shape[-1] * 2 == head_dim:
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)
    elif torch.is_tensor(freqs_cis) and freqs_cis.is_complex():
        # Complex e^{iθ} -> (cos θ, sin θ), half-dim input.
        half = freqs_cis  # [T, D/2] or [B, T, D/2]
        cos_half = half.real
        sin_half = half.imag
        cos = torch.cat([cos_half, cos_half], dim=-1)
        sin = torch.cat([sin_half, sin_half], dim=-1)
        if cos.dim() == 2:  # [T, D] -> [1, T, D]
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
    elif torch.is_tensor(freqs_cis):
        raise TypeError("Pass freqs as (cos, sin) tuple or complex table.")
    else:
        raise TypeError("Unsupported freqs_cis type.")

    # Ensure batch broadcast and correct slice wrt start_pos.
    if cos.shape[0] == 1 and batch_size > 1:
        cos = cos.expand(batch_size, -1, -1)
        sin = sin.expand(batch_size, -1, -1)

    # Slice to our current segment if needed.
    if cos.shape[1] != seqlen:
        if start_pos + seqlen > cos.shape[1]:
            raise ValueError(
                f"freqs length {cos.shape[1]} too short for start_pos {start_pos} + seqlen {seqlen}."
            )
        cos = cos[:, start_pos : start_pos + seqlen]
        sin = sin[:, start_pos : start_pos + seqlen]

    return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    *,
    start_pos: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE using the local Triton kernel on (q, k) with shape [B, T, H, D].
    Returns the rotated (q, k).
    """
    if LigerRopeFunction is None:
        raise ImportError("rope_bthd.LigerRopeFunction is required but not available.")

    bsz, seqlen, _, head_dim = q.shape
    cos, sin = to_cos_sin(
        freqs_cis=freqs_cis,
        head_dim=head_dim,
        batch_size=bsz,
        seqlen=seqlen,
        device=q.device,
        dtype=q.dtype,
        start_pos=start_pos,
    )
    return LigerRopeFunction.apply(q, k, cos, sin)


def apply_rope_to_slice(
    q_full: Optional[torch.Tensor],
    k_full: Optional[torch.Tensor],
    rope_dim: int,
    freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
    *,
    start_pos: int = 0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Apply RoPE only to the first `rope_dim` of the head dimension on q_full and k_full.

    Inputs:
      q_full: [B, T, Hq, Dq_total] or None
      k_full: [B, T, Hk, Dk_total] or None

    Returns: (q_rotated, k_rotated), where provided tensors are rotated within their
    first `rope_dim` slice and the remainder is copied through unchanged.
    """
    if rope_dim <= 0:
        return q_full, k_full

    def _split(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x[..., :rope_dim], x[..., rope_dim:]

    q_rot = None
    k_rot = None

    q_rope = q_rest = None
    k_rope = k_rest = None

    if q_full is not None:
        q_rope, q_rest = _split(q_full)
    if k_full is not None:
        k_rope, k_rest = _split(k_full)

    # Ensure we have non-None tensors for the kernel call
    if q_rope is None and k_rope is None:
        return q_full, k_full

    # If one of them is None, create a dummy zero tensor (it will be discarded)
    if q_rope is None:
        q_rope = torch.zeros(
            k_rope.size(0), k_rope.size(1), 1, k_rope.size(-1), device=k_rope.device, dtype=k_rope.dtype
        )
    if k_rope is None:
        k_rope = torch.zeros(
            q_rope.size(0), q_rope.size(1), 1, q_rope.size(-1), device=q_rope.device, dtype=q_rope.dtype
        )

    q_rope, k_rope = apply_rope(q_rope, k_rope, freqs_cis, start_pos=start_pos)

    if q_full is not None:
        q_rot = torch.cat([q_rope, q_rest], dim=-1)
    if k_full is not None:
        k_rot = torch.cat([k_rope, k_rest], dim=-1)

    return q_rot, k_rot


class RopeCache:
    """
    Global RoPE cache that maintains per-group complex frequency tables keyed by rope_dim
    (and base params from `args`). It provides fast slicing for each module’s needs.
    """
    def __init__(self, args: "ModelArgs"):
        self.args = args
        self._tables: Dict[Tuple[int, float, float, int, float, float], torch.Tensor] = {}
        # key: (rope_dim, base, factor, original_seq_len, beta_fast, beta_slow)

    def _key(self, rope_dim: int) -> Tuple[int, float, float, int, float, float]:
        base = float(getattr(self.args, "rope_theta", 10000.0))
        factor = float(getattr(self.args, "rope_factor", 1.0))
        original = int(getattr(self.args, "original_seq_len", getattr(self.args, "max_seq_len", 8192)))
        beta_fast = float(getattr(self.args, "beta_fast", 0.0))
        beta_slow = float(getattr(self.args, "beta_slow", 0.0))
        return (int(rope_dim), base, factor, original, beta_fast, beta_slow)

    def ensure(self, rope_dim: int, required_len: int) -> None:
        key = self._key(rope_dim)
        cur = self._tables.get(key)
        if cur is None or cur.shape[0] < required_len:
            # Create a shallow copy of args with overridden dim and max length
            tmp = type("Tmp", (), {})()
            for k, v in vars(self.args).items():
                setattr(tmp, k, v)
            setattr(tmp, "qk_rope_head_dim", int(rope_dim))
            setattr(tmp, "max_seq_len", int(required_len))
            # Keep complex dtype from precompute (do not cast to model dtype)
            self._tables[key] = precompute_freqs_cis(tmp)

    def get_slice(self, rope_dim: int, start_pos: int, seqlen: int, device: torch.device) -> torch.Tensor:
        self.ensure(rope_dim, start_pos + seqlen)
        table = self._tables[self._key(rope_dim)]
        return table[start_pos : start_pos + seqlen].to(device)
