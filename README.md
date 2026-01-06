# R-GQA: Routed Grouped-Query Attention

Reference implementation of **Routed Grouped-Query Attention** from the paper [Routed Grouped-Query Attention: Learned Query Head Selection for Efficient Transformers](rgqa_paper.pdf).

![Architecture Diagram](figures/architecture_diagram.png)

## Overview

R-GQA reduces the computational complexity of grouped-query attention from **O(n × s²)** to **O(g × k × s²)** by learning to route only the most relevant query heads per KV group:
- **n** = number of query heads
- **g** = number of KV groups
- **k** = top-k selected query heads per group

This can achieve significant training throughput improvements **15-39% in our experiments** and improve inference speed on very long contexts.

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- PyTorch >= 2.4 (for `torch.nn.RMSNorm`)
- flash-attn >= 2.0
- triton >= 2.0
- grouped-gemm (optional, for optimized implementation)

## Usage

```python
import torch
from modules.routed_gqa import RoutedGQA
from modules.rope import precompute_freqs_cis

# Configuration
class Args:
    dim = 512
    n_heads = 32          # Query heads
    n_kv_heads = 8        # KV groups
    head_dim = 64
    dtype = torch.float16
    bias = False
    topk = 1              # Select 1 Q head per KV group
    use_ema = True
    router_ema_decay = 0.99
    router_z_loss_coef = 1

args = Args()
rgqa = RoutedGQA(args)

# Forward pass (returns output, aux_loss)
x = torch.randn(2, 128, 512)  # (batch, seq_len, dim)
freqs_cis = precompute_freqs_cis(head_dim=64, max_seq_len=2048)
cache = rgqa.allocate_cache(max_len=2048, batch_size=2)

output, aux_loss = rgqa(x, cache, freqs_cis, start_pos=0)

# Training: add aux_loss to your total loss
total_loss = loss + aux_loss * aux_loss_coef
```

## Modules

| Module | Description |
|--------|-------------|
| [`routed_gqa.py`](modules/routed_gqa.py) | **R-GQA** implementation with EMA routing and z-loss |
| [`routed_gqa_grouped_gemm.py`](modules/routed_gqa_grouped_gemm.py) | Optimized R-GQA using grouped GEMM kernels |
| [`routed_mla.py`](modules/routed_mla.py) | R-GQA applied to Multi-head Latent Attention (MLA) |
| [`gqa.py`](modules/gqa.py) | Standard GQA baseline |
| [`switchhead.py`](modules/switchhead.py) | SwitchHead baseline (competitor) |
| [`rope.py`](modules/rope.py) | Rotary Position Embedding utilities |

## Example

Run the example script:
```bash
python example.py
```

## Model Configs

The [`configs/`](configs/) directory contains YAML configuration files for the model architectures used in the paper:

### 512dim (~82M params)
- [`gqa_82m.yaml`](configs/512dim/gqa_82m.yaml) - GQA baseline
- [`rgqa_82m.yaml`](configs/512dim/rgqa_82m.yaml) - R-GQA (main results)
- [`rmla_76m.yaml`](configs/512dim/rmla_76m.yaml) - R-MLA (Routed Multi-head Latent Attention)

### 768dim (~162M params)
- [`gqa_162m.yaml`](configs/768dim/gqa_162m.yaml) - GQA baseline
- [`rgqa_162m.yaml`](configs/768dim/rgqa_162m.yaml) - R-GQA
- [`switchhead_162m.yaml`](configs/768dim/switchhead_162m.yaml) - SwitchHead baseline

### 768dim MoE (~940M params)
- [`gqa_940m_moe.yaml`](configs/768dim_moe/gqa_940m_moe.yaml) - GQA + Grouped MoE
- [`rgqa_940m_moe.yaml`](configs/768dim_moe/rgqa_940m_moe.yaml) - R-GQA + Grouped MoE

**Note:** These configs are provided as reference. You'll need to set `tokenizer`, `cache_dir`, and paths for your training framework.

## Key Features

- **Learned routing**: Selects relevant query heads per token using a lightweight router
- **Auxiliary losses**: Load balancing loss + z-loss for stable training
- **EMA bias correction**: Exponential moving average for router bias (hard to tune, might want to just disable)
- **Single-token optimization**: Fast path for inference with S=1
- **KV cache support**: Standard inference interface with cache allocation

## Citation

```bibtex
@article{sparkuhl2025rgqa,
  title={Routed Grouped-Query Attention: Learned Query Head Selection for Efficient Transformers},
  author={Sparkuhl, Alice Luna},
  year={2025}
}
```

## License

CC-BY-4.0

This work is licensed under the Creative Commons Attribution 4.0 International License. This matches the arXiv paper license - you are free to use and modify this code with proper attribution.
