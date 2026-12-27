"""Demonstrate norm parameter dtype alignment after nn.quantize on float16 transformer blocks."""
from __future__ import annotations

import argparse
import platform

import mlx.core as mx
import mlx.nn as nn


class MiniTransformerBlock(nn.Module):
    """Minimal transformer block with embedding, RMSNorm, and QKV projections."""

    def __init__(self, vocab: int = 256, dims: int = 128):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dims)
        self.norm = nn.RMSNorm(dims)
        self.q_proj = nn.Linear(dims, dims, bias=False)
        self.k_proj = nn.Linear(dims, dims, bias=False)
        self.v_proj = nn.Linear(dims, dims, bias=False)

    def __call__(self, ids: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        emb = self.embed_tokens(ids)
        h = self.norm(emb)
        return emb, h, self.k_proj(h), self.v_proj(h)


def main() -> int:
    """Inspect activation and KV-cache dtypes before and after norm weight dtype alignment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fail-on-bug",
        action="store_true",
        help="Exit with non-zero status if stock nn.quantize promotes float16 activations to float32",
    )
    args = parser.parse_args()

    dev = mx.device_info()
    print(f"MLX version : {mx.__version__}")
    print(f"OS / Python : {platform.platform()} / Python {platform.python_version()}")
    print(f"Metal GPU   : {dev.get('device_name')} ({dev.get('architecture')})\n")

    model = MiniTransformerBlock()
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())

    ids = mx.array([[1, 7, 19, 42]], dtype=mx.int32)
    _, h_fp16, k_fp16, _ = model(ids)
    mx.eval(h_fp16, k_fp16)
    print(f"Before nn.quantize (all float16): norm_out={h_fp16.dtype}, kv_cache={k_fp16.dtype}")

    nn.quantize(model, group_size=32, bits=4, mode="mxfp4")
    emb_q, h_q, k_q, v_q = model(ids)
    mx.eval(emb_q, h_q, k_q, v_q)
    print(
        f"After  nn.quantize(mode='mxfp4'): embed_out={emb_q.dtype}, norm.weight={model.norm.weight.dtype} "
        f"-> norm_out={h_q.dtype}, kv_cache={k_q.dtype}"
    )

    promoted = k_q.dtype == mx.float32
    if promoted:
        print("  Note: bfloat16 * float16 promoted activations and KV cache to float32.")

    model.norm.weight = model.norm.weight.astype(emb_q.dtype)
    _, h_fixed, k_fixed, _ = model(ids)
    mx.eval(h_fixed, k_fixed)
    print(f"After  aligning norm.weight     : norm_out={h_fixed.dtype}, kv_cache={k_fixed.dtype}")

    if args.fail_on_bug and promoted:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
