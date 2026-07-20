#!/usr/bin/env python
"""
Drop-in front-end for benchmark_rmsnorm_linear_fusion.py that understands
COMPRESSED-TENSORS checkpoints (the format llm-compressor / compressed-tensors
emits), not just modelopt's NVFP4 export.

The repo's benchmark assumed modelopt naming:
    <linear>.weight          (uint8 packed FP4)
    <linear>.weight_scale    (fp8 per-block)
    <linear>.weight_scale_2  (fp32 global, MULTIPLIED in)

These checkpoints instead use compressed-tensors naming:
    non-fused (nvfp4-pack-quantized):
        <linear>.weight_packed        uint8     [out, in/2]   two E2M1 codes/byte
        <linear>.weight_scale         fp8_e4m3  [out, in/16]  per-group (gs=16) scale
        <linear>.weight_global_scale  fp32      scalar        global scale (DIVIDED out)
    fused (int4 pack-quantized / GPTQ-W4A16):
        <linear>.weight_packed, .weight_scale, .weight_shape   (NOT handled here)

FP4 code decoding and low-nibble-first packing match compressed-tensors'
unpack_fp4_from_uint8 exactly, so we reuse the repo's bit-twiddling and only
fix (a) the key names and (b) the global-scale direction (divide, not multiply).

Usage is identical to the original script; just point SCRIPT at this file:
    SCRIPT=run_fusion_ct.py scripts/run_itamar_bench_layers.sh \
        --dir DIR --layers "0 30 61" --fusion-variant V1
or directly:
    python run_fusion_ct.py --dir DIR --layer-path model.layers.0.self_attn \
        --fusion-variant V1
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import torch

import benchmark_rmsnorm_linear_fusion as B


# ---------------------------------------------------------------------------
# Shard-scanning checkpoint reader.
#
# Some NVFP4 exports ship a model.safetensors.index.json whose weight_map lists
# DENSE names (e.g. "...q_proj.weight") while the actual shards store the packed
# NVFP4 tensors ("...q_proj.weight_packed" / ".weight_scale" / ".weight_global_scale").
# Trusting that index makes has("weight_packed") return False, the NVFP4 branch is
# skipped, and the dense fallback dies with "File does not contain tensor ...weight".
# Build the key map from the shards themselves so the real (packed) keys win.
# ---------------------------------------------------------------------------

class _CkptReaderScan(B.CkptReader):
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._handles = {}
        self.weight_map = {}
        for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            shard = os.path.basename(path)
            for k in self._handle(shard).keys():
                self.weight_map[k] = shard
        self.keys = set(self.weight_map)


B.CkptReader = _CkptReaderScan


# ---------------------------------------------------------------------------
# compressed-tensors NVFP4 dequant (weight_packed / weight_scale / weight_global_scale)
# ---------------------------------------------------------------------------

def dequant_nvfp4_ct(
    weight_packed: torch.Tensor,      # uint8   [out, in/2]
    weight_scale_f8: torch.Tensor,    # fp8     [out, in/16]
    weight_global_scale: torch.Tensor,  # fp32  scalar (per-tensor)
    high_nibble_first: bool = False,
    group_size: int = 16,
) -> torch.Tensor:
    out, in_half = weight_packed.shape
    wu = weight_packed.to(torch.int32)
    lo = wu & 0xF
    hi = (wu >> 4) & 0xF

    codes = torch.empty(out, in_half * 2, dtype=torch.int32)
    if high_nibble_first:
        codes[:, 0::2], codes[:, 1::2] = hi, lo
    else:
        codes[:, 0::2], codes[:, 1::2] = lo, hi

    lut = torch.tensor(B._E2M1_MAG, dtype=torch.float32)
    sign = torch.where((codes & 0x8) > 0, -1.0, 1.0)
    vals = sign * lut[codes & 0x7]                          # [out, in], fp32

    scale = weight_scale_f8.float().repeat_interleave(group_size, dim=1)  # [out, in]
    gs = weight_global_scale.float().reshape(-1)
    # NVFP4 global scale is per-tensor; divide it back out.
    gs = gs.item() if gs.numel() == 1 else gs.view(-1, 1)
    w = vals * scale / gs
    return w.to(torch.bfloat16)


def _load_param(reader, full_key: str, high_nibble_first: bool) -> torch.Tensor:
    """Replacement for B._load_param: handle compressed-tensors + modelopt + dense."""
    base = full_key[:-7] if full_key.endswith(".weight") else None
    if base is not None:
        # compressed-tensors NVFP4 (nvfp4-pack-quantized)
        if reader.has(base + ".weight_packed") and reader.has(base + ".weight_global_scale"):
            return dequant_nvfp4_ct(
                reader.get(base + ".weight_packed"),
                reader.get(base + ".weight_scale"),
                reader.get(base + ".weight_global_scale"),
                high_nibble_first=high_nibble_first,
            )
        # compressed-tensors int4 GPTQ (pack-quantized) -- not supported as a
        # fusion weight source; fail loud rather than silently wrong.
        if reader.has(base + ".weight_packed") and reader.has(base + ".weight_shape"):
            raise KeyError(
                f"{base}: int4 pack-quantized (GPTQ-W4A16, fused ckpt). This dequant "
                f"path only supports NVFP4. Use the non-fused checkpoint as the "
                f"fusion weight source (--fusion-src non-fused, the default)."
            )
        # original modelopt NVFP4 (weight + weight_scale + weight_scale_2)
        if reader.has(base + ".weight_scale") and reader.has(base + ".weight_scale_2"):
            return B.dequant_nvfp4(
                reader.get(full_key),
                reader.get(base + ".weight_scale"),
                reader.get(base + ".weight_scale_2"),
                high_nibble_first=high_nibble_first,
            )
    # dense / unquantized (norms etc.)
    if reader.has(full_key):
        return reader.get(full_key).to(torch.bfloat16)
    raise KeyError(f"Missing in checkpoint (no packed/dense form found): {full_key}")


# B._materialize() looks up _load_param in B's module globals, so overriding it
# there is enough to redirect every loader call through the patched version.
B._load_param = _load_param


# ---------------------------------------------------------------------------
# CLI -- mirrors the subset of benchmark_rmsnorm_linear_fusion.py we need
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="RMSNorm+QKV fusion benchmark over compressed-tensors checkpoints.")
    p.add_argument("--dir", required=True)
    p.add_argument("--layer-path", default="model.layers.0.self_attn")
    p.add_argument("--dtype", choices=list(B._DTYPE_MAP), default="bf16")
    p.add_argument("--pre-norm", dest="pre_norm", action="store_true", default=True)
    p.add_argument("--no-pre-norm", dest="pre_norm", action="store_false")
    p.add_argument("--high-nibble-first", action="store_true")
    p.add_argument("--fusion-variant", choices=["V1", "V2", "V3"], default=None)
    p.add_argument("--fusion-src", choices=["non-fused", "fused"], default="non-fused")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    B.DTYPE = B._DTYPE_MAP[args.dtype]

    if args.inspect:
        B.inspect_checkpoints(args.dir, args.layer_path)
        return 0
    if args.self_test:
        B.self_test(args.dir, args.layer_path)
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}  CUDA: {torch.version.cuda}")
    print(f"[compressed-tensors loader] dir={args.dir}  layer={args.layer_path}  "
          f"dtype={args.dtype}  high_nibble_first={args.high_nibble_first}")
    print(f"Warmup: {B.WARMUP_ITERS}  Measure: {B.MEASURE_ITERS}")

    if args.fusion_variant:
        results = B.run_fusion_benchmark(
            args.dir, args.layer_path, args.fusion_variant,
            args.fusion_src, args.high_nibble_first)
    else:
        results = B.run_benchmark(
            args.dir, args.layer_path, args.pre_norm, args.high_nibble_first)

    B.print_summary_table(results)
    B.save_csv(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
