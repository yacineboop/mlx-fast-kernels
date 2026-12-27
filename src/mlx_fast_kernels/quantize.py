"""Vectorized 64-bit Metal quantizer and single-pass fake quantizer for MXFP8, MXFP4, and NVFP4."""
from __future__ import annotations

from dataclasses import dataclass
import re

import mlx.core as mx


@dataclass(frozen=True)
class FormatSpec:
    """Block-scaled quantization format specification."""
    mode: str
    bits: int
    group_size: int


FORMATS: dict[str, FormatSpec] = {
    "mxfp8": FormatSpec(mode="mxfp8", bits=8, group_size=32),
    "mxfp4": FormatSpec(mode="mxfp4", bits=4, group_size=32),
    "nvfp4": FormatSpec(mode="nvfp4", bits=4, group_size=16),
}


def get_format_spec(mode: str) -> FormatSpec:
    """Return the FormatSpec corresponding to a quantization mode string."""
    if mode not in FORMATS:
        raise ValueError(f"Unsupported low-bit format {mode!r}; expected one of {tuple(FORMATS)}")
    return FORMATS[mode]


_MLX_VERSION_PARTS = tuple(int(p) for p in re.findall(r"\d+", getattr(mx, "__version__", "0.32.4"))[:3])
_MLX_OCP_NAN_SEMANTICS = _MLX_VERSION_PARTS >= (0, 33, 0)
_MLX_OCP_NAN_DEFINE = f"#define MLX_OCP_NAN_SEMANTICS {1 if _MLX_OCP_NAN_SEMANTICS else 0}\n"

_QUANT_HEADER = _MLX_OCP_NAN_DEFINE + r"""
constant constexpr float F8E4M3_MAX_VAL = 448.0f;
constant constexpr float F4E2M1_MAX_VAL = 6.0f;
constant constexpr float NVFP4_TWOSTAGE_MAX = F8E4M3_MAX_VAL * F4E2M1_MAX_VAL;

inline uchar encode_e4m3_exact(float f) {
#if MLX_OCP_NAN_SEMANTICS
    if (metal::isnan(f)) {
        return 0x7Fu;
    }
#endif
    uint fp8_max = 543u << 21;
    uint denorm_mask = 141u << 23;
    uint f_bits = as_type<uint>(f);
    uint sign = f_bits & 0x80000000u;
    f_bits ^= sign;
    uchar bits;
    if (f_bits >= fp8_max) {
        bits = 0x7Eu;
    } else if (f_bits < (121u << 23)) {
        f_bits = as_type<uint>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
        bits = uchar(f_bits - denorm_mask);
    } else {
        uchar mant_odd = uchar((f_bits >> 20) & 1u);
        f_bits += (uint(7 - 127) << 23) + 0x7FFFFu;
        f_bits += uint(mant_odd);
        bits = uchar(f_bits >> 20);
    }
    return bits | uchar(sign >> 24);
}

inline float decode_e4m3_exact(uchar bits) {
    ushort v = ushort(bits & 127u);
    ushort sign_bit = ushort((bits >> 7) & 1u) << 15;
    ushort u = ushort((v << 7) | (((v + 1u) >> 7) << 14) | sign_bit);
    half converted = as_type<half>(u);
    return float(half(converted * half(256.0h)));
}

inline uchar encode_e2m1_exact(float x) {
    if (metal::isnan(x)) {
        return 0x7u;
    }
    uchar sign_bit = metal::signbit(x) ? 0x8u : 0x0u;
    float ax = metal::abs(x);
    uchar bits;
    if (ax > 5.0f)        bits = 0x7u;
    else if (ax >= 3.5f)  bits = 0x6u;
    else if (ax > 2.5f)   bits = 0x5u;
    else if (ax >= 1.75f) bits = 0x4u;
    else if (ax > 1.25f)  bits = 0x3u;
    else if (ax >= 0.75f) bits = 0x2u;
    else if (ax > 0.25f)  bits = 0x1u;
    else                  bits = 0x0u;
    return bits | sign_bit;
}

inline float decode_e2m1_exact(uchar bits) {
    half converted = as_type<half>(ushort((bits & 7u) << 9));
    converted *= half(16384.0h);
    return float((bits & 8u) ? -converted : converted);
}

inline float decode_e8m0_exact(uchar bits) {
#if MLX_OCP_NAN_SEMANTICS
    uint out = (bits == 0u) ? 0x00400000u : ((bits == 0xFFu) ? 0x7FC00000u : (uint(bits) << 23));
#else
    uint out = (bits == 0u) ? 0x00400000u : (uint(bits) << 23);
#endif
    return as_type<float>(out);
}

inline uchar encode_e8m0_round_up(float x, thread float& scale_out) {
    if (!metal::isfinite(x)) {
        scale_out = decode_e8m0_exact(0xFFu);
        return 0xFFu;
    }
    if (x <= 0.0f) {
        scale_out = decode_e8m0_exact(0u);
        return 0x00u;
    }
    float le = metal::log2(x);
    int n = int(metal::round(le));
    n = n < -127 ? -127 : (n > 127 ? 127 : n);
    uchar bits = uchar(n + 127);
    float s_val = decode_e8m0_exact(bits);
    if (bits < 0xFEu && s_val < x) {
        bits += 1u;
        s_val = decode_e8m0_exact(bits);
    }
    scale_out = s_val;
    return bits;
}
"""

_FAST_QUANT_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_quantize_vec8_64",
    input_names=["inp"],
    output_names=["w_out", "s_out"],
    header=_QUANT_HEADER,
    source=r"""
    size_t total_elems = 1;
    for (int d = 0; d < inp_ndim; ++d) {
        total_elems *= size_t(inp_shape[d]);
    }
    size_t n_vec8 = total_elems >> 3;
    size_t tid = size_t(thread_position_in_grid.x) +
                 size_t(threads_per_grid.x) * size_t(thread_position_in_grid.y);
    bool active = tid < n_vec8;

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
        const device T* base = inp + (tid << 3);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            v[i] = float(base[i]);
        }
    }

    float local_max = (GROUP_SIZE == 32) ? metal::abs(v[0]) : 0.0f;
    #pragma unroll
    for (uint i = (GROUP_SIZE == 32 ? 1u : 0u); i < 8u; ++i) {
        local_max = max(local_max, metal::abs(v[i]));
    }

    float group_max;
    if constexpr (GROUP_SIZE == 32) {
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        group_max = max(local_max, simd_shuffle_xor(local_max, 2));
    } else {
        group_max = max(local_max, simd_shuffle_xor(local_max, 1));
    }

    if (!active) return;

    float needed = group_max / (BITS == 4 ? F4E2M1_MAX_VAL : F8E4M3_MAX_VAL);
    uchar q_scale;
    float scale_dec;
    if constexpr (GROUP_SIZE == 32) {
        q_scale = encode_e8m0_round_up(needed, scale_dec);
        if ((tid & 3ul) == 0ul) {
            s_out[tid >> 2] = q_scale;
        }
    } else {
        q_scale = encode_e4m3_exact(needed);
        scale_dec = decode_e4m3_exact(q_scale);
        if ((tid & 1ul) == 0ul) {
            s_out[tid >> 1] = q_scale;
        }
    }

    float inv_scale = (scale_dec == 0.0f) ? 0.0f : (1.0f / scale_dec);

    if constexpr (BITS == 8) {
        uchar4 q0 = uchar4(
            encode_e4m3_exact(v[0] * inv_scale),
            encode_e4m3_exact(v[1] * inv_scale),
            encode_e4m3_exact(v[2] * inv_scale),
            encode_e4m3_exact(v[3] * inv_scale));
        uchar4 q1 = uchar4(
            encode_e4m3_exact(v[4] * inv_scale),
            encode_e4m3_exact(v[5] * inv_scale),
            encode_e4m3_exact(v[6] * inv_scale),
            encode_e4m3_exact(v[7] * inv_scale));
        reinterpret_cast<device uint2*>(w_out)[tid] = uint2(as_type<uint>(q0), as_type<uint>(q1));
    } else {
        uint packed = 0u;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            packed |= uint(encode_e2m1_exact(v[i] * inv_scale)) << (i * 4u);
        }
        w_out[tid] = packed;
    }
    """,
    ensure_row_contiguous=True,
)

_FAST_FAKE_QUANT_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_fake_quantize_vec8_64",
    input_names=["inp"],
    output_names=["out"],
    header=_QUANT_HEADER,
    source=r"""
    size_t total_elems = 1;
    for (int d = 0; d < inp_ndim; ++d) {
        total_elems *= size_t(inp_shape[d]);
    }
    size_t n_vec8 = total_elems >> 3;
    size_t tid = size_t(thread_position_in_grid.x) +
                 size_t(threads_per_grid.x) * size_t(thread_position_in_grid.y);
    bool active = tid < n_vec8;

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
        const device T* base = inp + (tid << 3);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            v[i] = float(base[i]);
        }
    }

    float local_max = (GROUP_SIZE == 32) ? metal::abs(v[0]) : 0.0f;
    #pragma unroll
    for (uint i = (GROUP_SIZE == 32 ? 1u : 0u); i < 8u; ++i) {
        local_max = max(local_max, metal::abs(v[i]));
    }

    float group_max;
    if constexpr (GROUP_SIZE == 32) {
        local_max = max(local_max, simd_shuffle_xor(local_max, 1));
        group_max = max(local_max, simd_shuffle_xor(local_max, 2));
    } else {
        group_max = max(local_max, simd_shuffle_xor(local_max, 1));
    }

    if (!active) return;

    float needed = group_max / (BITS == 4 ? F4E2M1_MAX_VAL : F8E4M3_MAX_VAL);
    float scale_dec;
    if constexpr (GROUP_SIZE == 32) {
        encode_e8m0_round_up(needed, scale_dec);
    } else {
        uchar q_scale = encode_e4m3_exact(needed);
        scale_dec = decode_e4m3_exact(q_scale);
    }

    float inv_scale = (scale_dec == 0.0f) ? 0.0f : (1.0f / scale_dec);
    device T* out_base = out + (tid << 3);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        if constexpr (BITS == 8) {
            uchar q = encode_e4m3_exact(v[i] * inv_scale);
            out_base[i] = T(scale_dec * decode_e4m3_exact(q));
        } else {
            uchar q = encode_e2m1_exact(v[i] * inv_scale);
            out_base[i] = T(scale_dec * decode_e2m1_exact(q));
        }
    }
    """,
    ensure_row_contiguous=True,
)

_FAST_AMAX_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_amax_blocks_64",
    input_names=["inp"],
    output_names=["block_out"],
    source=r"""
    size_t total_elems = 1;
    for (int d = 0; d < inp_ndim; ++d) {
        total_elems *= size_t(inp_shape[d]);
    }
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    size_t gid = size_t(thread_position_in_grid.x);
    size_t stride = size_t(threads_per_grid.x);

    float lmax = 0.0f;
    bool seen_nan = false;
    for (size_t base = gid * 8ul; base + 8ul <= total_elems; base += stride * 8ul) {
        const device T* ptr = inp + base;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            float v = metal::abs(float(ptr[i]));
            seen_nan = seen_nan || metal::isnan(v);
            lmax = max(lmax, v);
        }
    }
    size_t tail_start = (total_elems & ~7ul) + gid;
    if (tail_start < total_elems) {
        float v = metal::abs(float(inp[tail_start]));
        seen_nan = seen_nan || metal::isnan(v);
        lmax = max(lmax, v);
    }

    bool warp_nan = simd_any(seen_nan);
    float wmax = warp_nan ? NAN : simd_max(lmax);
    threadgroup float shared_max[8];
    if (lane == 0u) {
        shared_max[warp] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        float val = (lane < 8u) ? shared_max[lane] : 0.0f;
        bool blk_nan = simd_any(metal::isnan(val));
        float bmax = simd_max(val);
        if (lane == 0u) {
            block_out[threadgroup_position_in_grid.x] = blk_nan ? NAN : bmax;
        }
    }
    """,
    ensure_row_contiguous=True,
)

_FAST_FAKE_QUANT_NVFP4_2STAGE_KERNEL = mx.fast.metal_kernel(
    name="mlx_fast_kernels_fake_quantize_nvfp4_twostage_vec8_64",
    input_names=["inp", "amax_buf"],
    output_names=["out"],
    header=_QUANT_HEADER,
    source=r"""
    size_t total_elems = 1;
    for (int d = 0; d < inp_ndim; ++d) {
        total_elems *= size_t(inp_shape[d]);
    }
    size_t n_vec8 = total_elems >> 3;
    size_t tid = size_t(thread_position_in_grid.x) +
                 size_t(threads_per_grid.x) * size_t(thread_position_in_grid.y);
    bool active = tid < n_vec8;

    float amax_v = float(amax_buf[0]);
    bool nan_amax = metal::isnan(amax_v);
    bool inf_amax = metal::isinf(amax_v);
    bool pos_amax = !nan_amax && !inf_amax && (amax_v > 0.0f);
    bool tiny_amax = pos_amax && (amax_v < 0x1.0p-96f);
    float pre_lift = tiny_amax ? 0x1.0p+108f : 1.0f;
    float amax_eff = amax_v * pre_lift;

    float dec_scale_eff = 1.0f;
    float enc_scale_eff = 1.0f;
    if (nan_amax) {
        dec_scale_eff = NAN;
        enc_scale_eff = NAN;
    } else if (inf_amax) {
        dec_scale_eff = INFINITY;
        enc_scale_eff = 0.0f;
    } else if (tiny_amax) {
        dec_scale_eff = max(amax_eff / NVFP4_TWOSTAGE_MAX, 0x1.0p-18f);
        enc_scale_eff = 1.0f / dec_scale_eff;
    } else if (pos_amax) {
        dec_scale_eff = amax_eff / NVFP4_TWOSTAGE_MAX;
        enc_scale_eff = NVFP4_TWOSTAGE_MAX / amax_eff;
    }
    float dec_scale_real = tiny_amax ? (dec_scale_eff * 0x1.0p-108f) : dec_scale_eff;

    float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (active) {
        const device T* base = inp + (tid << 3);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            v[i] = float(base[i]) * pre_lift;
        }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        local_max = max(local_max, metal::abs(v[i]));
    }
    float group_max = max(local_max, simd_shuffle_xor(local_max, 1));

    if (!active) return;

    float needed = (group_max / F4E2M1_MAX_VAL) * enc_scale_eff;
    uchar q_scale = encode_e4m3_exact(needed);
    float scale_dec = decode_e4m3_exact(q_scale);
    float scale_enc_b = (scale_dec == 0.0f) ? 0.0f : (enc_scale_eff / scale_dec);

    device T* out_base = out + (tid << 3);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        uchar q = encode_e2m1_exact(v[i] * scale_enc_b);
        out_base[i] = T((scale_dec * decode_e2m1_exact(q)) * dec_scale_real);
    }
    """,
    ensure_row_contiguous=True,
)


def _fast_amax_f32(x: mx.array) -> mx.array:
    if x.size < 65536:
        return mx.max(mx.abs(x)).astype(mx.float32).reshape(1)
    n_blocks = min(1024, max(64, (x.size + (256 * 64) - 1) // (256 * 64)))
    partial = _FAST_AMAX_KERNEL(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(n_blocks * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.max(partial).reshape(1)


def _vec8_grid(n_threads: int, tg: int = 256) -> tuple[int, int, int]:
    max_grid_x = 1 << 24
    if n_threads <= max_grid_x:
        return (((n_threads + tg - 1) // tg) * tg, 1, 1)
    grid_y = (n_threads + max_grid_x - 1) // max_grid_x
    return (max_grid_x, grid_y, 1)


def _validate_quant_input(x: mx.array, spec: FormatSpec) -> None:
    if not isinstance(x, mx.array):
        raise TypeError(f"Expected mlx.core.array; got {type(x).__name__}")
    if x.ndim < 1 or x.size == 0:
        raise ValueError(f"Expected non-empty array with at least 1 dimension; got shape {x.shape}")
    k = x.shape[-1]
    if (k % spec.group_size) != 0:
        raise ValueError(f"Last dimension {k} must be divisible by group_size={spec.group_size} for {spec.mode}")
    if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError(f"Expected floating-point dtype (float16, bfloat16, float32); got {x.dtype}")


def fast_quantize(x: mx.array, mode: str = "mxfp8") -> tuple[mx.array, mx.array]:
    """Quantize a floating-point tensor into packed weights and uint8 block scales for mxfp8, mxfp4, or nvfp4."""
    spec = get_format_spec(mode)
    _validate_quant_input(x, spec)
    n_threads = x.size // 8
    tg = 256
    k = x.shape[-1]
    w_shape = (*x.shape[:-1], (k * spec.bits) // 32)
    s_shape = (*x.shape[:-1], k // spec.group_size)
    w_q, scales = _FAST_QUANT_KERNEL(
        inputs=[x],
        template=[("T", x.dtype), ("BITS", spec.bits), ("GROUP_SIZE", spec.group_size)],
        grid=_vec8_grid(n_threads, tg),
        threadgroup=(tg, 1, 1),
        output_shapes=[w_shape, s_shape],
        output_dtypes=[mx.uint32, mx.uint8],
    )
    return w_q, scales


def fast_fake_quantize(x: mx.array, mode: str = "mxfp8", *, twostage_nvfp4: bool = False) -> mx.array:
    """Apply single-pass in-register fake quantization to a floating-point tensor."""
    spec = get_format_spec(mode)
    _validate_quant_input(x, spec)
    n_threads = x.size // 8
    tg = 256
    if mode == "nvfp4" and twostage_nvfp4:
        amax = _fast_amax_f32(x)
        return _FAST_FAKE_QUANT_NVFP4_2STAGE_KERNEL(
            inputs=[x, amax],
            template=[("T", x.dtype)],
            grid=_vec8_grid(n_threads, tg),
            threadgroup=(tg, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
    return _FAST_FAKE_QUANT_KERNEL(
        inputs=[x],
        template=[("T", x.dtype), ("BITS", spec.bits), ("GROUP_SIZE", spec.group_size)],
        grid=_vec8_grid(n_threads, tg),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
