"""Buffer alignment and normalization dtype utilities for MLX and mlx-lm."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

_REALIGN_ODD_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_realign_copy",
    input_names=["inp"],
    output_names=["out"],
    source=r"""
    size_t total = 1;
    for (int d = 0; d < inp_ndim; ++d) {
        total *= size_t(inp_shape[d]);
    }
    size_t idx = size_t(thread_position_in_grid.x) +
                 size_t(threads_per_grid.x) * size_t(thread_position_in_grid.y);
    if (idx < total) {
        out[idx] = inp[idx];
    }
    """,
    ensure_row_contiguous=True,
)


def _copy_grid(n_elems: int, tg: int = 256) -> tuple[int, int, int]:
    max_gx = 1 << 24
    if n_elems <= max_gx:
        return (((n_elems + tg - 1) // tg) * tg, 1, 1)
    return (max_gx, (n_elems + max_gx - 1) // max_gx, 1)


@mx.custom_function
def ensure_aligned_4b(x: mx.array) -> mx.array:
    """Ensure 4-byte backing buffer alignment for float16 and bfloat16 tensor views."""
    if x.dtype in (mx.float16, mx.bfloat16) and x.ndim >= 1 and x.size > 0:
        if (x.shape[-1] % 2) == 0:
            return x.view(mx.uint32).view(x.dtype)
        return _REALIGN_ODD_KERNEL(
            inputs=[x],
            grid=_copy_grid(x.size, 256),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
    return x


@ensure_aligned_4b.vjp
def _ensure_aligned_4b_vjp(primal, cotan, output):
    return cotan


def safe_quantized_matmul(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array | None = None,
    *,
    transpose: bool = True,
    group_size: int | None = None,
    bits: int | None = None,
    mode: str = "affine",
) -> mx.array:
    """Execute mx.quantized_matmul after ensuring 4-byte buffer alignment on the activation input."""
    if not isinstance(x, mx.array):
        raise TypeError(f"Expected activation x as mlx.core.array; got {type(x).__name__}")
    x_safe = ensure_aligned_4b(x)
    return mx.quantized_matmul(
        x_safe,
        w,
        scales,
        biases,
        transpose=transpose,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )


_NORM_TYPES = tuple(
    t
    for t in (
        getattr(nn, "RMSNorm", None),
        getattr(nn, "LayerNorm", None),
        getattr(nn, "GroupNorm", None),
        getattr(nn, "InstanceNorm", None),
    )
    if t is not None
)


def _infer_mlxlm_activation_dtype(model: nn.Module) -> mx.Dtype:
    leaves = tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
    for _, mod in leaves:
        if hasattr(mod, "out_dtype") and getattr(mod, "out_dtype") in (mx.float16, mx.bfloat16, mx.float32):
            return getattr(mod, "out_dtype")
        if isinstance(mod, nn.QuantizedEmbedding):
            sc = mod["scales"]
            return sc.dtype if sc.dtype in (mx.float16, mx.bfloat16, mx.float32) else mx.bfloat16
        if isinstance(mod, nn.Embedding) and mod.weight.dtype in (mx.float16, mx.bfloat16, mx.float32):
            return mod.weight.dtype

    for _, mod in leaves:
        if not isinstance(mod, _NORM_TYPES) and "weight" in mod:
            w = mod["weight"]
            if isinstance(w, mx.array) and w.dtype in (mx.float16, mx.bfloat16, mx.float32):
                return w.dtype
    return mx.float16


def _is_norm_module(path: str, mod: nn.Module) -> bool:
    if isinstance(mod, _NORM_TYPES):
        return True
    if "norm" in type(mod).__name__.lower():
        return True
    return "norm" in path.rsplit(".", 1)[-1].lower()


def fix_mlxlm_norm_dtypes(
    model: nn.Module,
    target_dtype: mx.Dtype | None = None,
    *,
    include_biases: bool = True,
) -> nn.Module:
    """Align normalization layer parameters and optional biases to the model activation dtype."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected mlx.nn.Module; got {type(model).__name__}")
    if target_dtype is None:
        target_dtype = _infer_mlxlm_activation_dtype(model)
    elif target_dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"Unsupported target_dtype {target_dtype}")

    for path, mod in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if _is_norm_module(path, mod):
            for key in ("weight", "bias"):
                if key in mod and isinstance(mod[key], mx.array):
                    arr = mod[key]
                    if mx.issubdtype(arr.dtype, mx.floating) and arr.dtype != target_dtype:
                        mod[key] = arr.astype(target_dtype)
        elif (
            include_biases
            and not hasattr(mod, "quantize_activations")
            and "bias" in mod
            and isinstance(mod["bias"], mx.array)
        ):
            b = mod["bias"]
            if mx.issubdtype(b.dtype, mx.floating) and b.dtype != target_dtype:
                mod["bias"] = b.astype(target_dtype)
    return model
