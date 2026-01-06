"""
Simple example demonstrating Routed Grouped-Query Attention (R-GQA).

This script shows how to:
1. Initialize an R-GQA layer
2. Run a forward pass with auxiliary loss
3. Compare with standard GQA baseline
"""

import torch
from modules.routed_gqa import RoutedGQA
from modules.gqa import GQA
from modules.rope import precompute_freqs_cis


class Args:
    """Configuration for attention layers."""
    dim = 512
    n_heads = 32          # Query heads
    n_kv_heads = 8        # KV groups (4-to-1 grouping)
    head_dim = 64
    dtype = torch.float16
    bias = False

    # R-GQA specific
    topk = 1              # Select 1 Q head per KV group
    use_ema = True
    router_ema_decay = 0.99
    router_z_loss_coef = 1
    router_fp32 = False


def main():
    print("R-GQA Reference Implementation Example")
    print("=" * 50)

    # Auto-detect device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    if device == 'cpu':
        print("Warning: CUDA not available, using CPU. Flash Attention requires CUDA.")
        print("This example will fail without CUDA GPU.")

    # Config
    batch_size = 2
    seq_len = 128
    max_len = 2048

    # Initialize configs
    args = Args()

    # Create attention layers
    print(f"\nInitializing attention layers:")
    print(f"  - Query heads: {args.n_heads}")
    print(f"  - KV groups: {args.n_kv_heads}")
    print(f"  - Top-k: {args.topk}")

    rgqa = RoutedGQA(args).to(device).eval()
    gqa = GQA(args).to(device).eval()

    # Precompute RoPE frequencies
    freqs_cis = precompute_freqs_cis(
        head_dim=args.head_dim,
        max_seq_len=max_len,
        theta=10000.0,
        device=device
    )

    # Allocate KV cache for inference
    rgqa_cache = rgqa.allocate_cache(max_len, batch_size)
    gqa_cache = gqa.allocate_cache(max_len, batch_size)

    # Create input
    x = torch.randn(batch_size, seq_len, args.dim, dtype=args.dtype, device=device)

    print(f"\nInput shape: {x.shape}")

    # Forward pass
    print(f"\nRunning forward pass...")

    with torch.no_grad():
        # R-GQA (returns tuple: output, aux_loss)
        rgqa_out, rgqa_aux = rgqa(x, rgqa_cache, freqs_cis, start_pos=0)
        print(f"  R-GQA output: {rgqa_out.shape}, aux_loss: {rgqa_aux:.6f}")

        # Standard GQA (returns only output)
        gqa_out = gqa(x, gqa_cache, freqs_cis, start_pos=0)
        print(f"  GQA output:   {gqa_out.shape}")

    # Single-token inference (optimized path)
    print(f"\nSingle-token inference (optimized path):")
    x_single = torch.randn(batch_size, 1, args.dim, dtype=args.dtype, device=device)

    with torch.no_grad():
        rgqa_out_single, _ = rgqa(x_single, rgqa_cache, freqs_cis, start_pos=seq_len)
        print(f"  R-GQA output: {rgqa_out_single.shape}")

        gqa_out_single = gqa(x_single, gqa_cache, freqs_cis, start_pos=seq_len)
        print(f"  GQA output:   {gqa_out_single.shape}")

    # Parameter comparison
    rgqa_params = sum(p.numel() for p in rgqa.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())

    print(f"\nParameter count:")
    print(f"  R-GQA: {rgqa_params:,}")
    print(f"  GQA:   {gqa_params:,}")
    print(f"  Overhead: {(rgqa_params / gqa_params - 1) * 100:.2f}%")

    print(f"\nDone!")


if __name__ == "__main__":
    main()
