#!/usr/bin/env python3
"""Offline RMSNorm->q/k/v fusion by STREAMING safetensors shards (no full load).

Why this exists
---------------
The in-memory fusers (scripts/fuse_model.py, quant/fuse_and_quant.py) need the
whole 480B model materialized as real tensors. On a 4x96 GB box that forces
device_map="auto" offload, which leaves some params on the META device -> the
gamma multiply then fails ("Tensor.item() cannot be called on meta tensors").

This script never builds the nn.Module. It reads each safetensors shard, applies
the fusion math directly to the raw tensors, and writes new shards:

    for each decoder layer L:
        gamma = model.layers.L.input_layernorm.weight
        for proj in (q_proj, k_proj, v_proj):
            W = W * gamma            # fp32 math, cast back
        model.layers.L.input_layernorm.weight = ones_like(gamma)

Everything else (experts, embeddings, lm_head, norms) is copied through byte-for
-byte. Peak memory = a few shards' worth of tensors, never the whole model.

This produces an SGLANG-COMPATIBLE fused BF16 checkpoint (gamma baked in, norm
set to 1) -- identical result to fuse_model.py, just memory-safe. Feed the output
to GPTQ (quant/quantize_gptq.py) next.

Disk note: the fused output is ~the same size as the input (~960 GB). With a
1.6 TB volume that already holds the 960 GB original you CANNOT keep both. Use
--delete-input-shards to remove each source shard right after it is rewritten
(in place into --output-dir), or point --output-dir at a second volume.

Usage
-----
    python scripts/fuse_safetensors.py \
        --model-path /root/models/Qwen3-Coder-480B-A35B-Instruct \
        --output-dir /root/models/qwen3-480b-fused-bf16
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _is_qkv_proj(name: str) -> Optional[tuple[int, str]]:
    """Return (layer_idx, proj) if name is a q/k/v proj weight, else None."""
    # e.g. model.layers.12.self_attn.q_proj.weight
    parts = name.split(".")
    if (
        len(parts) >= 6
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[3] == "self_attn"
        and parts[4] in ("q_proj", "k_proj", "v_proj")
        and parts[5] == "weight"
    ):
        return int(parts[2]), parts[4]
    return None


def _input_ln_layer(name: str) -> Optional[int]:
    """Return layer_idx if name is an input_layernorm weight, else None."""
    parts = name.split(".")
    if (
        len(parts) >= 5
        and parts[0] == "model"
        and parts[1] == "layers"
        and parts[3] == "input_layernorm"
        and parts[4] == "weight"
    ):
        return int(parts[2])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model-path", required=True, help="Original BF16 checkpoint dir.")
    ap.add_argument("--output-dir", required=True, help="Destination for fused shards.")
    ap.add_argument(
        "--delete-input-shards",
        action="store_true",
        help="Delete each source .safetensors right after its fused copy is "
        "written (saves disk when input+output don't both fit).",
    )
    args = ap.parse_args()

    src = args.model_path
    dst = args.output_dir
    os.makedirs(dst, exist_ok=True)

    # ---- locate shard files + weight->shard map ----------------------------
    index_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        # single-shard model
        shards = [f for f in os.listdir(src) if f.endswith(".safetensors")]
        weight_map = None

    print(f"[fuse-st] {len(shards)} shard(s) to process")

    # ---- PASS 1: read every input_layernorm gamma (tiny, fits in RAM) -------
    # We need each layer's gamma available when we hit its q/k/v shard, which may
    # be a different file. Gammas are [hidden] vectors -> a few MB total.
    print("[fuse-st] Pass 1: collecting input_layernorm gammas...")
    gammas: dict[int, torch.Tensor] = {}
    for shard in shards:
        with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                li = _input_ln_layer(name)
                if li is not None:
                    gammas[li] = f.get_tensor(name).float()
    print(f"[fuse-st]   found {len(gammas)} input_layernorm vectors")

    # ---- PASS 2: rewrite each shard, fusing q/k/v and zeroing the norm ------
    print("[fuse-st] Pass 2: rewriting shards with fused q/k/v...")
    n_fused = 0
    for si, shard in enumerate(shards):
        src_file = os.path.join(src, shard)
        dst_file = os.path.join(dst, shard)
        tensors: dict[str, torch.Tensor] = {}
        metadata = {}
        with safe_open(src_file, framework="pt", device="cpu") as f:
            md = f.metadata()
            if md:
                metadata = dict(md)
            for name in f.keys():
                t = f.get_tensor(name)
                qkv = _is_qkv_proj(name)
                ln = _input_ln_layer(name)
                if qkv is not None:
                    li, proj = qkv
                    gamma = gammas.get(li)
                    if gamma is not None:
                        orig_dtype = t.dtype
                        # W_new[:, j] = W[:, j] * gamma[j]  (broadcast over rows)
                        t = (t.float() * gamma.unsqueeze(0)).to(orig_dtype)
                        n_fused += 1
                elif ln is not None:
                    # set input_layernorm gamma to identity (ones)
                    t = torch.ones_like(t)
                tensors[name] = t
        save_file(tensors, dst_file, metadata=metadata or None)
        if args.delete_input_shards and os.path.abspath(src_file) != os.path.abspath(dst_file):
            os.remove(src_file)
        print(f"[fuse-st]   [{si + 1}/{len(shards)}] {shard} done"
              + ("  (src removed)" if args.delete_input_shards else ""))

    print(f"[fuse-st] Fused {n_fused} q/k/v projection tensors across "
          f"{len(gammas)} layers.")

    # ---- copy through all non-weight files (config, tokenizer, index) -------
    print("[fuse-st] Copying config / tokenizer / index files...")
    for fn in os.listdir(src):
        if fn.endswith(".safetensors"):
            continue
        s = os.path.join(src, fn)
        d = os.path.join(dst, fn)
        if os.path.isfile(s) and not os.path.exists(d):
            shutil.copy2(s, d)

    print(f"[fuse-st] Done. Fused BF16 checkpoint -> {dst}")
    print("[fuse-st] Next: GPTQ it with quant/quantize_gptq.py "
          "(or stream-load for serving).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
