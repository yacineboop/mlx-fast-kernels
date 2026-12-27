# mlx-fast-kernels

Fast Metal quantization and LLM kernel utilities for Apple Silicon `MLX` and `mlx-lm`: `fast_quantize` (`2.30x-3.52x` speedup, `433-436 GB/s`), `fast_fake_quantize` (`2.28x-2.97x` speedup), `safe_quantized_matmul` (4-byte alignment guard for `FP16` `mx.as_strided` views), `fix_mlxlm_norm_dtypes` (`1.07x-1.39x` prefill and `1.01x-1.24x` decode speedup), `fused_qk_norm_rope`, and single-pass `STELinear`.

## Features

1. `fast_quantize(x, mode="mxfp8" | "mxfp4" | "nvfp4")` (`2.30x-3.52x` speedup over `mx.quantize`)
   - Vectorized 64-bit SIMD/quad Metal quantizer sustaining `433-436 GB/s` on M4 Max (`80%` of `546 GB/s` peak DRAM bandwidth) and `248-257 GB/s` on M5 Pro (`81%-84%` of `307.2 GB/s` peak bandwidth).
   - Bit-exact match with `mx.quantize` across `float16`, `bfloat16`, and `float32`, including `+/-0.0`, subnormals, `+/-Inf`, `+/-NaN` (matching both MLX `0.32.x` and MLX `0.33.0+` OCP MX `NaN` encoding), non-contiguous slices, and `> 2^31`-element 64-bit tensors.
2. `fast_fake_quantize(x, mode="mxfp8" | "mxfp4" | "nvfp4")` (`2.28x-2.97x` speedup)
   - Single-pass in-register Metal fake quantizer that avoids intermediate packed-weight and block-scale DRAM roundtrips (`429-439 GB/s` on M4 Max, `238-259 GB/s` on M5 Pro, bit-exact match with two-pass `quantize` + `dequantize`).
3. `safe_quantized_matmul(...)` and `ensure_aligned_4b(x)` (4-byte alignment guard for `FP16` `mx.as_strided` views)
   - Drop-in wrapper around `mx.quantized_matmul`.
   - In MLX `0.32.4` (`fp_qmv_wide_impl` on `Apple9`, `2 <= M <= 15`) and MLX `0.33.0` (`qmm_nax` on `Apple10`, `M >= 16`), passing a 2-byte-offset (`offset % 4 != 0`) `float16` `mx.as_strided` view produces `108%-159%` relative L2 error from misaligned packed loads.
   - `ensure_aligned_4b` uses `x.view(mx.uint32).view(x.dtype)` inside `@mx.custom_function` (`0` Metal dispatches when already 4-byte-aligned; automatic C++ alignment copy only when unaligned).
4. `fix_mlxlm_norm_dtypes(model, target_dtype=None)` (`1.07x-1.39x` prefill and `1.01x-1.24x` decode speedup)
   - When `nn.quantize(model, mode="mxfp8" | "mxfp4" | "nvfp4")` runs on a `float16` `mlx-lm` model, `nn.QuantizedEmbedding` uses `uint8` block scales and `mx.dequantize(..., dtype=None)` defaults to `bfloat16`; multiplying `bfloat16` embeddings by `float16` `RMSNorm` weights promotes the residual stream and `KVCache` to `float32`.
   - Aligning norm and bias dtypes at load time restores `16-bit` execution and halves KV-cache memory.
5. `fused_qk_norm_rope(...)`
   - Single-dispatch per-head Q/K `RMSNorm` + `RoPE` Metal kernel for `M = 1` decode across arbitrary GQA head counts (`head_dim` in `{64, 128}`, `float16` / `bfloat16` / `float32`), verified `0`-ULP exact up to `pos = 40,959`.
6. `ste_linear(...)`, `STELinear`, and `apply_ste(model, mode=...)`
   - `mx.compile`-compatible single-pass straight-through estimator (STE) VJP using `fast_quantize` + `safe_quantized_matmul` so `FP32` master weights are quantized once per training step instead of twice.

## Installation

```bash
pip install git+https://github.com/yacineboop/mlx-fast-kernels.git
```

## Quickstart

```python
import mlx.core as mx
import mlx.nn as nn
from mlx_fast_kernels import (
    apply_ste,
    fast_fake_quantize,
    fast_quantize,
    fix_mlxlm_norm_dtypes,
    fused_qk_norm_rope,
    safe_quantized_matmul,
)

x = mx.random.normal((4096, 4096), dtype=mx.float16)
w_q, scales = fast_quantize(x, mode="mxfp4")
x_fq = fast_fake_quantize(x, mode="mxfp8")

y = safe_quantized_matmul(x[:8], w_q, scales, transpose=True, group_size=32, bits=4, mode="mxfp4")

nn.quantize(model, group_size=32, bits=4, mode="mxfp4")
fix_mlxlm_norm_dtypes(model)

q_out, k_out = fused_qk_norm_rope(
    q, k, q_gamma, k_gamma, offset=2048, num_q_heads=32, num_kv_heads=8, head_dim=128
)

apply_ste(trainable_model, mode="mxfp8")
```

## Benchmarks (`M4 Max` and `M5 Pro`)

### Metal Quantization and Fake Quantization (`12288 x 4096`, Out-of-SLC)

| Kernel | Format | Stock MLX (`M4 Max`) | `mlx-fast-kernels` (`M4 Max`) | M4 Max Speedup | M5 Pro Bandwidth and Speedup |
|---|---|---:|---:|---:|---:|
| `fast_quantize` | `mxfp8` | `0.808 ms` (`188.8 GB/s`) | `0.352 ms` (`433.4 GB/s`) | `2.30x` | `248.5 GB/s` (`2.78x`) |
| `fast_quantize` | `mxfp4` | `0.880 ms` (`144.8 GB/s`) | `0.292 ms` (`435.7 GB/s`) | `3.01x` | `248.3 GB/s` (`3.52x`) |
| `fast_quantize` | `nvfp4` | `0.746 ms` (`172.9 GB/s`) | `0.297 ms` (`434.4 GB/s`) | `2.51x` | `256.8 GB/s` (`2.86x`) |
| `fast_fake_quantize` | `mxfp8` | `1.171 ms` | `0.463 ms` (`434.4 GB/s`) | `2.53x` | `238.3 GB/s` (`2.92x`) |
| `fast_fake_quantize` | `mxfp4` | `1.196 ms` | `0.469 ms` (`429.2 GB/s`) | `2.55x` | `259.0 GB/s` (`2.97x`) |
| `fast_fake_quantize` | `nvfp4` | `1.046 ms` | `0.459 ms` (`438.5 GB/s`) | `2.28x` | `248.0 GB/s` (`2.40x`) |

### `fix_mlxlm_norm_dtypes` Throughput on `mlx-lm` (`Qwen3-1.7B` and `Qwen3-8B`)

| Platform and Model | Quantization | Unpatched `mlx-lm` (`float32` KV) Prefill / Decode | Fixed `mlx-lm` (`16-bit` KV) Prefill / Decode | Speedup (`Prefill` / `Decode`) |
|---|---|---:|---:|---:|
| M4 Max - `Qwen3-1.7B` | `mxfp8` | `3,623.3 / 172.3 tok/s` | `3,996.6 / 192.3 tok/s` | `1.10x / 1.12x` |
| M4 Max - `Qwen3-1.7B` | `mxfp4` | `3,851.9 / 255.6 tok/s` | `4,110.1 / 316.9 tok/s` | `1.07x / 1.24x` |
| M4 Max - `Qwen3-8B` | `mxfp8` | `617.9 / 46.7 tok/s` | `712.2 / 46.9 tok/s` | `1.15x / 1.00x` |
| M4 Max - `Qwen3-8B` | `mxfp4` | `601.4 / 82.1 tok/s` | `708.4 / 91.2 tok/s` | `1.18x / 1.11x` |
| M5 Pro - `Qwen3-1.7B` | `mxfp8` | `4,453.1 / 111.7 tok/s` | `5,711.4 / 121.6 tok/s` | `1.28x / 1.09x` |
| M5 Pro - `Qwen3-1.7B` | `mxfp4` | `4,839.3 / 178.8 tok/s` | `6,061.4 / 211.8 tok/s` | `1.25x / 1.18x` |
| M5 Pro - `Qwen3-8B` | `mxfp8` | `949.4 / 30.7 tok/s` | `1,316.5 / 31.1 tok/s` | `1.39x / 1.01x` |
| M5 Pro - `Qwen3-8B` | `mxfp4` | `1,102.4 / 54.5 tok/s` | `1,510.7 / 57.9 tok/s` | `1.37x / 1.06x` |

## Examples

Standalone diagnostic scripts are provided in [`examples/`](examples/):

- [`examples/fp16_offset_qmm_alignment.py`](examples/fp16_offset_qmm_alignment.py) - Demonstrates 2-byte-offset `FP16` `mx.as_strided` view behavior in `mx.quantized_matmul` and the 4-byte alignment guard.
- [`examples/mlxlm_quant_embedding_norm_dtype.py`](examples/mlxlm_quant_embedding_norm_dtype.py) - Demonstrates `nn.QuantizedEmbedding` `bfloat16 * float16 -> float32` KV-cache promotion and norm parameter dtype alignment.

## Related Repositories

- [mlx-nvfp4](https://github.com/yacineboop/mlx-nvfp4) - Blackwell two-stage `NVFP4` quantization, custom Metal kernels, `NVFP4Linear` / `NVFP4Embedding` / `LoRA` / `STE` layers, and `ModelOpt` / `vLLM` `.safetensors` checkpoint loading for Apple Silicon MLX.
- [apple-vs-blackwell-bench](https://github.com/yacineboop/apple-vs-blackwell-bench) - Reproducible LLM inference, GEMM roofline, memory-bandwidth utilization, and matched-boundary power benchmarks comparing Apple Silicon (`M4 Max`, `M5 Pro`) and NVIDIA Blackwell (`RTX 5080`, `RTX 5090`).

## License

MIT - see [LICENSE](LICENSE).
