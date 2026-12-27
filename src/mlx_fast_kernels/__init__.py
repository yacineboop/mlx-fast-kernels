"""Fast Metal quantization, alignment and norm-dtype utilities, fused QK-Norm+RoPE, and STE ops for MLX."""
from __future__ import annotations

from .guards import (
    ensure_aligned_4b,
    fix_mlxlm_norm_dtypes,
    safe_quantized_matmul,
)
from .ops import (
    STELinear,
    apply_ste,
    fused_qk_norm_rope,
    ste_linear,
)
from .quantize import (
    FORMATS,
    FormatSpec,
    fast_fake_quantize,
    fast_quantize,
    get_format_spec,
)

__version__ = "0.1.0"

__all__ = [
    "FORMATS",
    "FormatSpec",
    "STELinear",
    "__version__",
    "apply_ste",
    "ensure_aligned_4b",
    "fast_fake_quantize",
    "fast_quantize",
    "fix_mlxlm_norm_dtypes",
    "fused_qk_norm_rope",
    "get_format_spec",
    "safe_quantized_matmul",
    "ste_linear",
]
