"""Fused QK-RMSNorm+RoPE Metal kernel and single-pass straight-through estimator linear layers."""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
import inspect
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from .guards import safe_quantized_matmul
from .quantize import fast_fake_quantize, fast_quantize, get_format_spec

_FUSED_QK_NORM_ROPE_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_fused_qk_norm_rope",
    input_names=["q", "k", "q_gamma", "k_gamma", "offset", "log2_base", "eps"],
    output_names=["out_q", "out_k"],
    source=r"""
    uint lane = thread_index_in_simdgroup;
    uint h = threadgroup_position_in_grid.x;
    bool is_q = h < QH;
    uint head = is_q ? h : (h - QH);

    constexpr uint ELEMS = D / 32u;
    constexpr uint HALF_D = D / 2u;

    const device T* src = (is_q ? q : k) + head * D + lane * ELEMS;
    const device T* gamma = (is_q ? q_gamma : k_gamma) + lane * ELEMS;
    device T* dst = (is_q ? out_q : out_k) + head * D;

    float local[ELEMS];
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < ELEMS; ++j) {
        local[j] = float(src[j]);
        sq += local[j] * local[j];
    }
    sq = simd_sum(sq);
    float inv_rms = metal::precise::rsqrt(sq / float(D) + eps[0]);

    int pos = offset[0];
    float lb = log2_base[0];
    #pragma unroll
    for (uint j = 0; j < ELEMS; ++j) {
        T normed = T(float(gamma[j]) * float(T(local[j] * inv_rms)));
        T partner = simd_shuffle_xor(normed, 16);
        if (lane < 16u) {
            uint idx = lane * ELEMS + j;
            float freq_exp = float(idx) / float(HALF_D);
            float inv_freq = metal::exp2(-freq_exp * lb);
            float theta = float(pos) * inv_freq;
            float c = metal::fast::cos(theta);
            float s = metal::fast::sin(theta);
            float x1 = float(normed);
            float x2 = float(partner);
            dst[idx]          = T(x1 * c - x2 * s);
            dst[idx + HALF_D] = T(x1 * s + x2 * c);
        }
    }
    """,
    ensure_row_contiguous=True,
)


def _as_int32_1d(val: mx.array | int) -> mx.array:
    if isinstance(val, bool):
        raise TypeError("Expected integer offset; got bool")
    if isinstance(val, int):
        return mx.array([val], dtype=mx.int32)
    if (
        not isinstance(val, mx.array)
        or val.size != 1
        or val.dtype == mx.bool_
        or not mx.issubdtype(val.dtype, mx.integer)
    ):
        raise ValueError(f"Expected scalar int or 1-element integer mx.array offset; got {val!r}")
    return val.reshape(1).astype(mx.int32)


def fused_qk_norm_rope(
    q: mx.array,
    k: mx.array,
    q_gamma: mx.array,
    k_gamma: mx.array,
    offset: mx.array | int,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Apply per-head Q and K RMSNorm followed by RoPE in a single Metal dispatch for single-token decode."""
    if not isinstance(q, mx.array) or not isinstance(k, mx.array):
        raise TypeError("q and k must be mlx.core.array instances")
    if not isinstance(q_gamma, mx.array) or not isinstance(k_gamma, mx.array):
        raise TypeError("q_gamma and k_gamma must be mlx.core.array instances")
    if num_q_heads <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"Head counts and head_dim must be positive; got ({num_q_heads}, {num_kv_heads}, {head_dim})"
        )
    if not (math.isfinite(rope_theta) and rope_theta > 0.0) or not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError(f"Expected finite rope_theta > 0 and eps >= 0; got rope_theta={rope_theta}, eps={eps}")
    if q.ndim < 2 or k.ndim < 2 or q.shape[:2] != k.shape[:2] or q.size == 0:
        raise ValueError(f"Expected non-empty matching (B, S, ...) Q/K tensors; got {q.shape}, {k.shape}")
    if q.dtype not in (mx.float16, mx.bfloat16, mx.float32) or k.dtype != q.dtype:
        raise ValueError(f"Expected matching floating-point Q/K dtypes; got {q.dtype} vs {k.dtype}")

    b, s = q.shape[0], q.shape[1]
    if (
        q.size != b * s * num_q_heads * head_dim
        or k.size != b * s * num_kv_heads * head_dim
        or q_gamma.shape != (head_dim,)
        or k_gamma.shape != (head_dim,)
    ):
        raise ValueError(
            f"Q/K or gamma shape mismatch for num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}, head_dim={head_dim}"
        )

    off_i32 = _as_int32_1d(offset)
    qg = q_gamma if q_gamma.dtype == q.dtype else q_gamma.astype(q.dtype)
    kg = k_gamma if k_gamma.dtype == k.dtype else k_gamma.astype(k.dtype)

    if b == 1 and s == 1 and head_dim in (64, 128):
        total_heads = num_q_heads + num_kv_heads
        out_q, out_k = _FUSED_QK_NORM_ROPE_KERNEL(
            inputs=[
                q,
                k,
                qg,
                kg,
                off_i32,
                mx.array([math.log2(rope_theta)], dtype=mx.float32),
                mx.array([eps], dtype=mx.float32),
            ],
            template=[("T", q.dtype), ("QH", num_q_heads), ("D", head_dim)],
            grid=(total_heads * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, num_q_heads, 1, head_dim), (1, num_kv_heads, 1, head_dim)],
            output_dtypes=[q.dtype, k.dtype],
        )
        return out_q, out_k

    q_h = mx.fast.rms_norm(q.reshape(b, s, num_q_heads, head_dim), qg, eps).transpose(0, 2, 1, 3)
    k_h = mx.fast.rms_norm(k.reshape(b, s, num_kv_heads, head_dim), kg, eps).transpose(0, 2, 1, 3)
    rope_off = offset if isinstance(offset, int) else off_i32.reshape(())
    q_r = mx.fast.rope(q_h, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=rope_off)
    k_r = mx.fast.rope(k_h, head_dim, traditional=False, base=rope_theta, scale=1.0, offset=rope_off)
    return q_r, k_r


@cache
def _make_ste_linear_op(mode: str, quantize_activations: bool = False):
    spec = get_format_spec(mode)

    @mx.custom_function
    def op(x: mx.array, master_w: mx.array):
        compute_dtype = x.dtype
        x_in = fast_fake_quantize(x, mode=mode) if quantize_activations else x
        w_q, w_s = fast_quantize(master_w, mode=mode)
        y = safe_quantized_matmul(
            x_in,
            w_q,
            w_s,
            transpose=True,
            group_size=spec.group_size,
            bits=spec.bits,
            mode=spec.mode,
        )
        y_out = y if y.dtype == compute_dtype else y.astype(compute_dtype)
        return y_out, w_q, w_s, x_in

    @op.vjp
    def op_vjp(primals, cotans, outputs):
        x, master_w = primals
        cotan = cotans[0]
        compute_dtype = x.dtype
        dy_c = cotan if cotan.dtype == compute_dtype else cotan.astype(compute_dtype)
        _, w_q, w_s, x_c = outputs

        dx = safe_quantized_matmul(
            dy_c,
            w_q,
            w_s,
            transpose=False,
            group_size=spec.group_size,
            bits=spec.bits,
            mode=spec.mode,
        )
        if dx.dtype != x.dtype:
            dx = dx.astype(x.dtype)

        k = x_c.shape[-1]
        n = dy_c.shape[-1]
        dw = (dy_c.reshape(-1, n).T @ x_c.reshape(-1, k)).astype(master_w.dtype)
        return dx, dw

    return op


def ste_linear(
    x: mx.array,
    master_weight: mx.array,
    bias: mx.array | None = None,
    *,
    mode: str = "mxfp8",
    quantize_activations: bool = False,
) -> mx.array:
    """Compute a straight-through estimator linear projection that quantizes master weights once per step."""
    spec = get_format_spec(mode)
    if not isinstance(x, mx.array) or not isinstance(master_weight, mx.array):
        raise TypeError("x and master_weight must be mlx.core.array instances")
    if x.ndim < 1 or x.size == 0:
        raise ValueError(f"Expected non-empty activation tensor with ndim >= 1; got shape {x.shape}")
    if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"Expected floating-point activation (float16, bfloat16, float32); got {x.dtype}")
    if (
        master_weight.ndim != 2
        or master_weight.size == 0
        or master_weight.shape[1] != x.shape[-1]
        or (master_weight.shape[1] % spec.group_size) != 0
    ):
        raise ValueError(
            f"Incompatible master_weight shape {master_weight.shape} for activation {x.shape} and mode={mode}"
        )
    if master_weight.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"Expected floating-point master_weight; got {master_weight.dtype}")

    y = _make_ste_linear_op(mode, quantize_activations)(x, master_weight)[0]
    if bias is not None:
        if bias.shape != (master_weight.shape[0],):
            raise ValueError(f"Expected bias of shape ({master_weight.shape[0]},); got {bias.shape}")
        y = y + (bias if bias.dtype == y.dtype else bias.astype(y.dtype))
    return y


class STELinear(nn.Module):
    """Straight-through estimator linear module for mxfp8, mxfp4, and nvfp4 training."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        bias: bool = True,
        *,
        mode: str = "mxfp8",
        quantize_activations: bool = False,
    ):
        super().__init__()
        spec = get_format_spec(mode)
        if input_dims <= 0 or output_dims <= 0:
            raise ValueError(f"input_dims and output_dims must be positive; got ({input_dims}, {output_dims})")
        if (input_dims % spec.group_size) != 0:
            raise ValueError(
                f"STELinear(mode={mode!r}) requires input_dims divisible by {spec.group_size}; got {input_dims}"
            )
        self.mode = mode
        self.group_size = spec.group_size
        self.bits = spec.bits
        self.quantize_activations = bool(quantize_activations)

        scale = math.sqrt(1.0 / input_dims)
        self.weight = mx.random.uniform(low=-scale, high=scale, shape=(output_dims, input_dims), dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.float32)

    @property
    def input_dims(self) -> int:
        return int(self.weight.shape[1])

    @property
    def output_dims(self) -> int:
        return int(self.weight.shape[0])

    def _extra_repr(self) -> str:
        return (
            f"input_dims={self.input_dims}, output_dims={self.output_dims}, bias={'bias' in self}, "
            f"mode={self.mode}, quantize_activations={self.quantize_activations}"
        )

    @classmethod
    def from_linear(
        cls,
        linear_layer: nn.Module,
        *,
        mode: str = "mxfp8",
        quantize_activations: bool = False,
    ) -> STELinear:
        spec = get_format_spec(mode)
        if not hasattr(linear_layer, "weight"):
            raise TypeError(f"Expected module with `.weight`; got {type(linear_layer).__name__}")
        w = linear_layer.weight
        if w.ndim != 2 or (w.shape[1] % spec.group_size) != 0:
            raise ValueError(
                f"Expected 2D weight with input_dims divisible by {spec.group_size}; got shape {w.shape}"
            )
        has_bias = "bias" in linear_layer
        ste = cls(w.shape[1], w.shape[0], bias=has_bias, mode=mode, quantize_activations=quantize_activations)
        ste.weight = w if w.dtype == mx.float32 else w.astype(mx.float32)
        if has_bias:
            b = linear_layer.bias
            ste.bias = b if b.dtype == mx.float32 else b.astype(mx.float32)
        return ste

    def to_quantized_linear(self, *, bias_dtype: mx.Dtype = mx.float16) -> nn.QuantizedLinear:
        """Export trained FP32 master weights into a frozen mlx.nn.QuantizedLinear module."""
        ql = nn.Module.__new__(nn.QuantizedLinear)
        nn.Module.__init__(ql)
        ql.group_size = self.group_size
        ql.bits = self.bits
        ql.mode = self.mode
        ql.weight, ql.scales = fast_quantize(self.weight, mode=self.mode)
        ql.biases = None
        if "bias" in self:
            ql.bias = self.bias.astype(bias_dtype)
        ql.freeze()
        return ql

    def __call__(self, x: mx.array) -> mx.array:
        bias = self.bias if "bias" in self else None
        return ste_linear(
            x,
            self.weight,
            bias,
            mode=self.mode,
            quantize_activations=self.quantize_activations,
        )


def _call_predicate(predicate: Callable, path: str, mod: nn.Module) -> bool:
    try:
        sig = inspect.signature(predicate)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if not has_varargs and len(params) == 1:
            return bool(predicate(mod))
    except (TypeError, ValueError):
        pass
    return bool(predicate(path, mod))


def apply_ste(
    model: nn.Module,
    *,
    mode: str = "mxfp8",
    quantize_activations: bool = False,
    class_predicate: Callable | None = None,
) -> nn.Module:
    """Replace eligible Linear submodules with single-pass STELinear layers in place."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected mlx.nn.Module; got {type(model).__name__}")
    spec = get_format_spec(mode)

    def _default_pred(_path: str, m: nn.Module) -> bool:
        return (
            isinstance(m, nn.Linear)
            and isinstance(m.weight, mx.array)
            and m.weight.ndim == 2
            and (m.weight.shape[1] % spec.group_size) == 0
        )

    pred = _default_pred if class_predicate is None else class_predicate

    def _convert(path: str, m: nn.Module) -> nn.Module:
        if isinstance(m, STELinear):
            return m
        if not _call_predicate(pred, path, m):
            return m
        if not isinstance(m, nn.Linear):
            raise ValueError(f"apply_ste can only convert mlx.nn.Linear; got {type(m).__name__} at {path!r}")
        return STELinear.from_linear(m, mode=mode, quantize_activations=quantize_activations)

    leaves = tree_map_with_path(_convert, model.leaf_modules(), is_leaf=nn.Module.is_module)
    model.update_modules(leaves)
    return model
