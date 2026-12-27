"""Unit tests for mlx-fast-kernels quantization, alignment and norm-dtype utilities, RoPE, and STE."""
from __future__ import annotations

import ctypes
from functools import partial
import gc
from pathlib import Path
import subprocess
import sys
import unittest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import mlx_fast_kernels
from mlx_fast_kernels import (
    FORMATS,
    STELinear,
    apply_ste,
    ensure_aligned_4b,
    fast_fake_quantize,
    fast_quantize,
    fix_mlxlm_norm_dtypes,
    fused_qk_norm_rope,
    safe_quantized_matmul,
    ste_linear,
)


class FastQuantizeTests(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        mx.clear_cache()

    def test_public_api_exports(self):
        expected = {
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
        }
        self.assertEqual(set(mlx_fast_kernels.__all__), expected)
        for name in mlx_fast_kernels.__all__:
            self.assertTrue(hasattr(mlx_fast_kernels, name), name)

    def test_fast_quantize_bit_exact_with_mlx_all_modes_dtypes_and_special_values(self):
        mx.random.seed(20261113)
        for mode, spec in FORMATS.items():
            for dtype in (mx.float16, mx.bfloat16, mx.float32):
                for shape in ((64,), (17, 128), (3, 5, 96)):
                    with self.subTest(mode=mode, dtype=str(dtype), shape=shape):
                        x = (mx.random.normal(shape) * 1.7).astype(dtype)
                        x_ref = x[None, :] if x.ndim == 1 else x
                        w_ref, s_ref = mx.quantize(x_ref, group_size=spec.group_size, bits=spec.bits, mode=mode)
                        if x.ndim == 1:
                            w_ref, s_ref = w_ref[0], s_ref[0]
                        w_act, s_act = fast_quantize(x, mode=mode)
                        mx.eval(w_ref, s_ref, w_act, s_act)
                        np.testing.assert_array_equal(np.array(s_act), np.array(s_ref))
                        np.testing.assert_array_equal(np.array(w_act), np.array(w_ref))

        special = np.zeros((7, 64), dtype=np.float32)
        special[0, :] = 0.0
        special[1, :] = -0.0
        special[2, :] = np.ldexp(1.0, np.arange(-32, 32))
        special[3, :] = np.linspace(-1000.0, 1000.0, 64, dtype=np.float32)
        special[4, :32] = 1e-39
        special[4, 32:] = 448.0
        special[5, :32] = np.array([0.0, np.inf, -np.inf] + [1.0] * 29, dtype=np.float32)
        special[5, 32:] = np.array([-0.0, -np.inf, np.inf] + [-2.5] * 29, dtype=np.float32)
        special[6, :32] = np.array([np.nan, -np.nan, 0.0, -0.5] + [0.5] * 28, dtype=np.float32)
        special[6, 32:] = np.nan
        x_f32 = mx.array(special)
        sliced = mx.random.normal((10, 128), dtype=mx.float16)[::2, 32:96]

        for mode, spec in FORMATS.items():
            for label, arr in (("special_f32", x_f32), ("non_contiguous_slice", sliced)):
                with self.subTest(mode=mode, case=label):
                    w_ref, s_ref = mx.quantize(arr, group_size=spec.group_size, bits=spec.bits, mode=mode)
                    w_act, s_act = fast_quantize(arr, mode=mode)
                    mx.eval(w_ref, s_ref, w_act, s_act)
                    np.testing.assert_array_equal(np.array(s_act), np.array(s_ref))
                    np.testing.assert_array_equal(np.array(w_act), np.array(w_ref))

    def test_fast_fake_quantize_1pass_bit_exact_and_64bit_indexing(self):
        mx.random.seed(909)
        for mode, spec in FORMATS.items():
            for dtype in (mx.float16, mx.bfloat16, mx.float32):
                x = (mx.random.normal((5, 7, 64)) * 0.19).astype(dtype)
                fk = fast_fake_quantize(x, mode=mode)
                wq, ws = fast_quantize(x, mode=mode)
                ref = mx.dequantize(wq, ws, group_size=spec.group_size, bits=spec.bits, mode=mode, dtype=dtype)
                mx.eval(fk, ref)
                if dtype == mx.float32:
                    np.testing.assert_array_equal(np.array(fk), np.array(ref))
                else:
                    np.testing.assert_array_equal(np.array(fk.view(mx.uint16)), np.array(ref.view(mx.uint16)))

        x_tiny = mx.array([[0.0, 1.5e-38] + [0.0] * 14], dtype=mx.float32)
        fq_2s = fast_fake_quantize(x_tiny, mode="nvfp4", twostage_nvfp4=True)
        mx.eval(fq_2s)
        fq_np = np.array(fq_2s)
        self.assertTrue(np.isfinite(fq_np).all())
        self.assertLess(abs(float(fq_np[0, 1]) - 1.5e-38) / 1.5e-38, 0.10)

        x_2b = mx.ones((32768, 65536), dtype=mx.float16)
        mx.eval(x_2b)
        wq, ws = fast_quantize(x_2b, mode="mxfp4")
        mx.eval(wq, ws)
        self.assertEqual(wq.shape, (32768, 8192))
        self.assertEqual(ws.shape, (32768, 2048))
        dq_last = mx.dequantize(wq[-1:, -4:], ws[-1:, -1:], group_size=32, bits=4, mode="mxfp4", dtype=mx.float32)
        mx.eval(dq_last)
        np.testing.assert_allclose(np.array(dq_last), 1.0)
        del x_2b, wq, ws, dq_last

        for bad_args in (
            (mx.zeros((4, 32), dtype=mx.float16), "int8"),
            (mx.array(1.0, dtype=mx.float16), "mxfp8"),
            (mx.zeros((0, 32), dtype=mx.float16), "mxfp8"),
            (mx.zeros((2, 30), dtype=mx.float16), "mxfp8"),
            (mx.zeros((2, 24), dtype=mx.float16), "nvfp4"),
            (mx.zeros((2, 32), dtype=mx.int32), "mxfp4"),
        ):
            with self.assertRaises(ValueError):
                fast_quantize(*bad_args)
            with self.assertRaises(ValueError):
                fast_fake_quantize(*bad_args)


class GuardsAndOpsTests(unittest.TestCase):
    def tearDown(self):
        gc.collect()
        mx.clear_cache()

    def test_safe_quantized_matmul_zero_copy_when_aligned_and_fixes_2byte_offset_bug(self):
        mx.random.seed(41)
        aligned_buf = mx.random.normal((36, 256), dtype=mx.float16)
        mx.eval(aligned_buf)
        guarded_aligned = ensure_aligned_4b(aligned_buf)
        mx.eval(guarded_aligned)
        addr_in = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(aligned_buf)))
        addr_out = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(guarded_aligned)))
        self.assertEqual(addr_in, addr_out, "Already 4-byte-aligned tensor must incur zero buffer copy")

        for mode, spec in FORMATS.items():
            wq, ws = fast_quantize(mx.random.normal((33, 256), dtype=mx.float16) * 0.05, mode=mode)
            mx.eval(wq, ws)
            c_qmm = mx.compile(
                lambda z, wq=wq, ws=ws, spec=spec: safe_quantized_matmul(
                    z, wq, ws, transpose=True, group_size=spec.group_size, bits=spec.bits, mode=spec.mode
                )
            )
            for m in (1, 2, 4, 8, 15, 16, 32):
                v = mx.as_strided(aligned_buf.reshape(-1), shape=(m, 256), strides=(256, 1), offset=1)
                vc = mx.array(np.array(v))
                y_eager = safe_quantized_matmul(
                    v, wq, ws, transpose=True, group_size=spec.group_size, bits=spec.bits, mode=spec.mode
                )
                y_comp = c_qmm(v)
                y_ref = mx.quantized_matmul(
                    vc, wq, ws, transpose=True, group_size=spec.group_size, bits=spec.bits, mode=spec.mode
                )
                mx.eval(y_eager, y_comp, y_ref)
                np.testing.assert_array_equal(np.array(y_eager), np.array(y_ref))
                np.testing.assert_array_equal(np.array(y_comp), np.array(y_ref))

            dy_odd = mx.as_strided(aligned_buf.reshape(-1), shape=(4, 33), strides=(33, 1), offset=1)
            dy_odd_c = mx.array(np.array(dy_odd))
            dx_v = safe_quantized_matmul(
                dy_odd, wq, ws, transpose=False, group_size=spec.group_size, bits=spec.bits, mode=spec.mode
            )
            dx_c = mx.quantized_matmul(
                dy_odd_c, wq, ws, transpose=False, group_size=spec.group_size, bits=spec.bits, mode=spec.mode
            )
            mx.eval(dx_v, dx_c)
            np.testing.assert_array_equal(np.array(dx_v), np.array(dx_c))

            v4 = mx.as_strided(aligned_buf.reshape(-1), shape=(4, 256), strides=(256, 1), offset=1)
            val, gx = mx.value_and_grad(lambda z, c_qmm=c_qmm: mx.sum(c_qmm(z).astype(mx.float32)))(v4)
            mx.eval(val, gx)
            self.assertEqual(gx.shape, (4, 256))
            self.assertTrue(bool(mx.all(mx.isfinite(gx)).item()))

        wq_m4, ws_m4 = fast_quantize(mx.random.normal((32, 256), dtype=mx.float16) * 0.05, mode="mxfp4")
        s1d = aligned_buf.reshape(-1)[1 : 1 + 4 * 256].reshape(4, 256)
        s1d_c = mx.array(np.array(s1d))
        y_s1d = safe_quantized_matmul(s1d, wq_m4, ws_m4, group_size=32, bits=4, mode="mxfp4")
        y_s1d_ref = mx.quantized_matmul(s1d_c, wq_m4, ws_m4, group_size=32, bits=4, mode="mxfp4")
        mx.eval(y_s1d, y_s1d_ref)
        np.testing.assert_array_equal(np.array(y_s1d), np.array(y_s1d_ref))

        for view_ex in (
            mx.random.normal((2, 256, 3), dtype=mx.float16).transpose(0, 2, 1),
            mx.broadcast_to(mx.random.normal((1, 256), dtype=mx.float16), (4, 256)),
        ):
            yv = ensure_aligned_4b(view_ex)
            mx.eval(yv, view_ex)
            np.testing.assert_array_equal(np.array(yv), np.array(view_ex))

        g1_fn = mx.grad(
            lambda z: mx.sum(
                safe_quantized_matmul(z, wq_m4, ws_m4, group_size=32, bits=4, mode="mxfp4").astype(mx.float32) ** 2
            )
        )
        g2 = mx.grad(lambda z: mx.sum(g1_fn(z).astype(mx.float32)))(s1d_c)
        mx.eval(g2)
        self.assertTrue(bool(mx.all(mx.isfinite(g2)).item()))

    def test_fix_mlxlm_norm_dtypes_eliminates_fp32_promotion_with_and_without_biases(self):
        class _BiasedMiniLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(128, 64)
                self.norm = nn.RMSNorm(64)
                self.q_proj = nn.Linear(64, 64, bias=True)
                self.k_proj = nn.Linear(64, 64, bias=False)

            def __call__(self, ids):
                h = self.norm(self.embed_tokens(ids))
                return self.q_proj(h), self.k_proj(h)

        m = _BiasedMiniLM()
        m.set_dtype(mx.float16)
        nn.quantize(m, group_size=32, bits=4, mode="mxfp4")
        mx.eval(m.parameters())
        ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

        q_before, k_before = m(ids)
        mx.eval(q_before, k_before)
        self.assertEqual(q_before.dtype, mx.float32)
        self.assertEqual(k_before.dtype, mx.float32)

        fix_mlxlm_norm_dtypes(m)
        mx.eval(m.parameters())
        q_after, k_after = m(ids)
        mx.eval(q_after, k_after)
        self.assertEqual(q_after.dtype, mx.bfloat16)
        self.assertEqual(k_after.dtype, mx.bfloat16)

        m.ste = STELinear(64, 64, bias=True, mode="mxfp8")
        fix_mlxlm_norm_dtypes(m)
        self.assertEqual(m.ste.bias.dtype, mx.float32)

    def test_fused_qk_norm_rope_0ulp_at_40k_and_arbitrary_gqa(self):
        mx.random.seed(7)
        for dtype, tol in ((mx.float16, 2e-3), (mx.bfloat16, 1.5e-2), (mx.float32, 1e-4)):
            for hq, hk, hd in ((16, 8, 128), (12, 4, 64), (7, 1, 64)):
                for seq_len, off_val in ((1, 0), (1, 137), (4, 19)):
                    q = mx.random.normal((1, seq_len, hq * hd), dtype=dtype)
                    k = mx.random.normal((1, seq_len, hk * hd), dtype=dtype)
                    qg = (1.0 + 0.1 * mx.random.normal((hd,))).astype(dtype)
                    kg = (1.0 + 0.1 * mx.random.normal((hd,))).astype(dtype)
                    oq, ok = fused_qk_norm_rope(
                        q, k, qg, kg, off_val, num_q_heads=hq, num_kv_heads=hk, head_dim=hd,
                        rope_theta=1_000_000.0, eps=1e-6,
                    )
                    rq = mx.fast.rope(
                        mx.fast.rms_norm(q.reshape(1, seq_len, hq, hd), qg, 1e-6).transpose(0, 2, 1, 3),
                        hd, traditional=False, base=1_000_000.0, scale=1.0, offset=off_val,
                    )
                    rk = mx.fast.rope(
                        mx.fast.rms_norm(k.reshape(1, seq_len, hk, hd), kg, 1e-6).transpose(0, 2, 1, 3),
                        hd, traditional=False, base=1_000_000.0, scale=1.0, offset=off_val,
                    )
                    mx.eval(oq, ok, rq, rk)
                    self.assertEqual(oq.dtype, dtype)
                    np.testing.assert_allclose(np.array(oq.astype(mx.float32)), np.array(rq.astype(mx.float32)), rtol=tol, atol=tol)
                    np.testing.assert_allclose(np.array(ok.astype(mx.float32)), np.array(rk.astype(mx.float32)), rtol=tol, atol=tol)

        q_long = mx.random.normal((1, 1, 16 * 128), dtype=mx.float16)
        k_long = mx.random.normal((1, 1, 8 * 128), dtype=mx.float16)
        g_one = mx.ones((128,), dtype=mx.float16)
        fq, fk = fused_qk_norm_rope(
            q_long, k_long, g_one, g_one, 40959,
            num_q_heads=16, num_kv_heads=8, head_dim=128, rope_theta=1_000_000.0, eps=1e-6,
        )
        rq = mx.fast.rope(
            mx.fast.rms_norm(q_long.reshape(1, 1, 16, 128), g_one, 1e-6).transpose(0, 2, 1, 3),
            128, traditional=False, base=1_000_000.0, scale=1.0, offset=40959,
        )
        mx.eval(fq, fk, rq)
        np.testing.assert_array_equal(np.array(fq), np.array(rq))

        with self.assertRaises(ValueError):
            fused_qk_norm_rope(
                q_long, k_long, g_one, g_one, 0,
                num_q_heads=16, num_kv_heads=8, head_dim=128, rope_theta=0.0,
            )
        with self.assertRaises(ValueError):
            fused_qk_norm_rope(
                q_long, k_long, g_one, g_one, 0,
                num_q_heads=16, num_kv_heads=8, head_dim=128, eps=-1e-6,
            )
        with self.assertRaises(TypeError):
            fused_qk_norm_rope(
                q_long, k_long, g_one, g_one, True,
                num_q_heads=16, num_kv_heads=8, head_dim=128,
            )
        with self.assertRaises(ValueError):
            fused_qk_norm_rope(
                q_long, k_long, g_one, g_one, mx.array([1.5], dtype=mx.float32),
                num_q_heads=16, num_kv_heads=8, head_dim=128,
            )

    def test_ste_linear_vjp_exactness_apply_ste_and_compiled_training(self):
        mx.random.seed(123)
        for dtype, tol in ((mx.float16, 2e-3), (mx.bfloat16, 1.5e-2), (mx.float32, 1e-4)):
            for mode, spec in FORMATS.items():
                for q_act in (False, True):
                    x = mx.random.normal((2, 8, 64), dtype=dtype)
                    w = mx.random.normal((32, 64), dtype=mx.float32) * 0.05

                    def loss_ste(x_in, w_in, mode=mode, q_act=q_act):
                        return mx.mean(ste_linear(x_in, w_in, mode=mode, quantize_activations=q_act).astype(mx.float32) ** 2)

                    def loss_ref(x_in, w_in, mode=mode, spec=spec, q_act=q_act, dtype=dtype):
                        wq, ws = fast_quantize(w_in, mode=mode)
                        wdq = mx.dequantize(wq, ws, group_size=spec.group_size, bits=spec.bits, mode=mode, dtype=dtype)
                        if q_act:
                            xq, xs = fast_quantize(x_in, mode=mode)
                            xdq = mx.dequantize(xq, xs, group_size=spec.group_size, bits=spec.bits, mode=mode, dtype=dtype)
                            x_use = x_in + mx.stop_gradient(xdq - x_in)
                        else:
                            x_use = x_in
                        w_use = w_in.astype(dtype) + mx.stop_gradient(wdq - w_in.astype(dtype))
                        return mx.mean((x_use @ w_use.T).astype(mx.float32) ** 2)

                    ls, (dxs, dws) = mx.value_and_grad(loss_ste, argnums=(0, 1))(x, w)
                    lr, (dxr, dwr) = mx.value_and_grad(loss_ref, argnums=(0, 1))(x, w)
                    mx.eval(ls, lr, dxs, dws, dxr, dwr)
                    self.assertAlmostEqual(float(ls.item()), float(lr.item()), delta=2e-3 if dtype == mx.bfloat16 else 1e-4)
                    np.testing.assert_allclose(np.array(dxs.astype(mx.float32)), np.array(dxr.astype(mx.float32)), rtol=tol, atol=tol)
                    np.testing.assert_allclose(np.array(dws), np.array(dwr), rtol=tol, atol=tol)

        class _MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(64, 64, bias=True)
                self.fc2 = nn.Linear(64, 32, bias=False)

            def __call__(self, z):
                return self.fc2(nn.silu(self.fc1(z)))

        mlp = _MLP()
        apply_ste(mlp, mode="mxfp8")
        self.assertIsInstance(mlp.fc1, STELinear)
        self.assertIsInstance(mlp.fc2, STELinear)

        x_tr = mx.random.normal((4, 64), dtype=mx.float16)
        y_tr = mx.random.normal((4, 32), dtype=mx.float16) * 0.2
        opt = optim.AdamW(1e-2)
        mlp_state = [mlp.state, opt.state]

        @partial(mx.compile, inputs=mlp_state, outputs=mlp_state)
        def _compiled_mlp_step(x_in, t_in):
            loss_v, grads_v = nn.value_and_grad(
                mlp, lambda m, z, t: mx.mean((m(z) - t).astype(mx.float32) ** 2)
            )(mlp, x_in, t_in)
            opt.update(mlp, grads_v)
            return loss_v

        losses = []
        for _ in range(5):
            l = _compiled_mlp_step(x_tr, y_tr)
            mx.eval(mlp_state, l)
            losses.append(float(l.item()))
        self.assertLess(losses[-1], losses[0])
        ql = mlp.fc1.to_quantized_linear()
        self.assertIsInstance(ql, nn.QuantizedLinear)

    def test_example_scripts_execute_cleanly(self):
        repo_root = Path(__file__).resolve().parent.parent
        for script_name in (
            "fp16_offset_qmm_alignment.py",
            "mlxlm_quant_embedding_norm_dtype.py",
        ):
            script_path = repo_root / "examples" / script_name
            self.assertTrue(script_path.is_file(), f"Missing {script_path}")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{script_name} failed:\n{proc.stderr}\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
