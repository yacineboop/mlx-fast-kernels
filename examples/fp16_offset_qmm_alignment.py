"""Demonstrate 4-byte buffer alignment handling for 2-byte-offset FP16 views in mx.quantized_matmul."""
from __future__ import annotations

import argparse
import platform

import mlx.core as mx
import numpy as np


def main() -> int:
    """Compare stock mx.quantized_matmul against 4-byte-aligned views on 2-byte-offset FP16 slices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fail-on-bug",
        action="store_true",
        help="Exit with non-zero status if stock MLX exhibits 2-byte FP16 offset error",
    )
    args = parser.parse_args()

    dev = mx.device_info()
    print(f"MLX version : {mx.__version__}")
    print(f"OS / Python : {platform.platform()} / Python {platform.python_version()}")
    print(f"Metal GPU   : {dev.get('device_name')} ({dev.get('architecture')})\n")

    mx.random.seed(42)
    k, n = 256, 32
    buf = mx.random.normal((40 * k + 16,), dtype=mx.float16)
    w = mx.random.normal((n, k), dtype=mx.float16) * 0.05

    max_observed_err = 0.0
    print(f"{'Mode':<8} {'M':>4} {'Stock MLX Rel. L2 Err':>24} {'Guarded Rel. L2 Err':>22}")
    print("-" * 62)

    for mode, gs, bits in (("mxfp8", 32, 8), ("mxfp4", 32, 4), ("nvfp4", 16, 4)):
        wq, ws = mx.quantize(w, group_size=gs, bits=bits, mode=mode)
        mx.eval(buf, wq, ws)
        for m in (1, 2, 4, 8, 16, 32):
            view_2b = mx.as_strided(buf, shape=(m, k), strides=(k, 1), offset=1)
            contiguous_copy = mx.array(np.array(view_2b))

            y_stock = mx.quantized_matmul(view_2b, wq, ws, transpose=True, group_size=gs, bits=bits, mode=mode)
            y_guarded = mx.quantized_matmul(
                view_2b.view(mx.uint32).view(view_2b.dtype),
                wq,
                ws,
                transpose=True,
                group_size=gs,
                bits=bits,
                mode=mode,
            )
            y_ref = mx.quantized_matmul(contiguous_copy, wq, ws, transpose=True, group_size=gs, bits=bits, mode=mode)
            mx.eval(y_stock, y_guarded, y_ref)

            ref_np = np.array(y_ref, dtype=np.float64)
            err_stock = float(np.linalg.norm(np.array(y_stock, dtype=np.float64) - ref_np) / np.linalg.norm(ref_np))
            err_guarded = float(np.linalg.norm(np.array(y_guarded, dtype=np.float64) - ref_np) / np.linalg.norm(ref_np))
            max_observed_err = max(max_observed_err, err_stock)
            flag = "  <-- MISALIGNED" if err_stock > 1e-2 else ""
            print(f"{mode:<8} {m:>4d} {err_stock:>23.4%} {err_guarded:>21.4%}{flag}")

    print(f"\nMax observed stock MLX relative error: {max_observed_err:.4%}")
    if args.fail_on_bug and max_observed_err > 1e-2:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
