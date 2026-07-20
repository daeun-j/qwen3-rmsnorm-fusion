#!/usr/bin/env python3
"""Fuse RMSNorm into q/k/v, then GPTQ-W4A16 quantize -- in ONE process.

WHY THIS EXISTS (disk-constrained path)
---------------------------------------
The normal flow writes a ~960 GB intermediate fused BF16 checkpoint, then
quantizes it to a ~240 GB compressed-tensors checkpoint. That needs room for
BOTH at once. When the volume only has ~640 GB free after the original download,
the intermediate does not fit.

This script avoids the intermediate entirely:

    load original BF16  ->  fuse in memory (gamma -> q/k/v, norm=1)  ->  GPTQ
    ->  write ONLY the ~240 GB compressed-tensors output

Disk peak = original (~960 GB) + GPTQ output (~240 GB) ~= 1.2 TB, which fits a
1.6 TB volume. No 960 GB intermediate is ever written.

The math is identical to running fuse_model.py then quantize_gptq.py: GPTQ sees
the FUSED weights, so the absorbed RMSNorm gamma is baked into the 4-bit tensors.

CORRECTNESS NOTE
----------------
Because no separate fused BF16 checkpoint is saved, use the ORIGINAL model as the
accuracy baseline for eval. Fusion is mathematically weight-only (fused == original
in exact arithmetic), so "GPTQ vs original" top-1 agreement is the meaningful
accuracy metric anyway:

    python bench/evaluate_accuracy.py \
        --model-path  <OUTPUT_DIR> \
        --baseline-path /root/models/Qwen3-Coder-480B-A35B-Instruct \
        --tasks wikitext

Usage
-----
    python quant/fuse_and_quant.py \
        --model-path /root/models/Qwen3-Coder-480B-A35B-Instruct \
        --output-dir /root/models/qwen3-480b-fused-gptq \
        --calib-dataset wikitext --num-calib-samples 512 --seq-len 2048
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the repo root importable so `quant.*` resolves when run as a script.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _fuse_layer_inplace(layer, *, torch) -> None:
    """Bake input_layernorm gamma into q/k/v weights, then set the norm to 1.

    fp32 math for numerical safety, cast back to the original dtype. Idempotent:
    a layer whose norm is already all-ones is skipped. This is a self-contained
    copy of scripts/fuse_model.py:fuse_layer_inplace so this file has no
    dependency on the scripts/ dir being importable.
    """
    attn = layer.self_attn
    ln = layer.input_layernorm
    gamma = ln.weight.data

    if torch.allclose(gamma, torch.ones_like(gamma)):
        return  # already fused

    gamma_f32 = gamma.float()
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
        w = proj.weight.data
        proj.weight.data = (w.float() * gamma_f32).to(w.dtype)
    ln.weight.data = torch.ones_like(gamma)


def run_fuse_and_quant(
    model_path: str,
    output_dir: str,
    *,
    bits: int = 4,
    group_size: int = 128,
    calib_dataset: str = "wikitext",
    num_calib_samples: int = 512,
    seq_len: int = 2048,
    ignore: list[str] | None = None,
    trust_remote_code: bool = True,
) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmcompressor.modifiers.quantization import GPTQModifier

    try:
        from llmcompressor import oneshot
    except ImportError:  # pragma: no cover - legacy llmcompressor < 0.4
        from llmcompressor.transformers import oneshot

    # Reuse the project's MoE-aware ignore list + calibration loader.
    from quant.quantize_gptq import DEFAULT_IGNORE
    from quant.calibration import get_calibration_dataset

    if bits != 4:
        raise ValueError(f"Only W4A16 (bits=4) is supported; got bits={bits}.")
    if group_size != 128:
        raise ValueError(
            f"--group-size={group_size} unsupported: the W4A16 preset is fixed at 128."
        )

    ignore = list(ignore) if ignore is not None else list(DEFAULT_IGNORE)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )

    # Loading strategy (env-controlled, same proven path as the baseline bench):
    #   FQ_GPU_MEM_GIB   per-GPU budget for loading (default 40 -> leave room on
    #                    96 GB cards for the MoE expert-merge temp tensors that
    #                    recent transformers builds at load time; filling the GPU
    #                    makes that torch.cat/stack OOM).
    #   FQ_CPU_MEM_GIB   CPU RAM budget (default 800; box has ~956 GB free).
    #   FQ_OFFLOAD_DIR   optional disk spill dir if GPU+CPU is not enough.
    # Pure device_map="cpu" was tried and got OS-OOM-killed (the merge briefly
    # holds original + merged copies > 1 TB). device_map="auto" + max_memory
    # spreads the load across 4 GPUs + CPU (+ disk) and is what succeeded for the
    # 480B baseline, so we reuse it here.
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_gib = os.environ.get("FQ_GPU_MEM_GIB", "40")
    cpu_gib = os.environ.get("FQ_CPU_MEM_GIB", "800")
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    if n_gpu > 0:
        max_memory = {i: f"{gpu_gib}GiB" for i in range(n_gpu)}
        max_memory["cpu"] = f"{cpu_gib}GiB"
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = max_memory
        offload_dir = os.environ.get("FQ_OFFLOAD_DIR")
        if offload_dir:
            load_kwargs["offload_folder"] = offload_dir
        print(
            f"[fuse+gptq] Loading {model_path}\n"
            f"[fuse+gptq]   device_map=auto across {n_gpu} GPU(s) @ {gpu_gib}GiB "
            f"each + {cpu_gib}GiB CPU"
            + (f" + disk:{offload_dir}" if os.environ.get('FQ_OFFLOAD_DIR') else ""),
            flush=True,
        )
    else:
        load_kwargs["device_map"] = "cpu"
        print(f"[fuse+gptq] Loading {model_path} on CPU (no CUDA visible).", flush=True)

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

    # ---- IN-MEMORY FUSION (no intermediate checkpoint on disk) --------------
    n_layers = len(model.model.layers)
    print(f"[fuse+gptq] Fusing RMSNorm -> q/k/v for {n_layers} decoder layers...")
    for i, layer in enumerate(model.model.layers):
        _fuse_layer_inplace(layer, torch=torch)
        if (i + 1) % 10 == 0 or i == n_layers - 1:
            print(f"  fused layer {i + 1}/{n_layers}")
    print("[fuse+gptq] Fusion complete (input_layernorm now identity).")

    # ---- GPTQ W4A16 on the FUSED weights ------------------------------------
    print(
        f"[fuse+gptq] Building calibration set '{calib_dataset}' "
        f"({num_calib_samples} samples @ seq_len={seq_len})"
    )
    calibration = get_calibration_dataset(
        calib_dataset, num_calib_samples, seq_len, tokenizer
    )

    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore)
    print("[fuse+gptq] Running oneshot GPTQ (sequential layer-by-layer)...")
    print(f"[fuse+gptq]   ignore={ignore}")

    oneshot(
        model=model,
        dataset=calibration,
        recipe=recipe,
        max_seq_length=seq_len,
        num_calibration_samples=num_calib_samples,
        output_dir=output_dir,
        tokenizer=tokenizer,
    )
    tokenizer.save_pretrained(output_dir)

    print(f"[fuse+gptq] Done. compressed-tensors checkpoint -> {output_dir}")
    print(
        "[fuse+gptq] Serve with: MODE=fused-gptq MODEL_PATH="
        f"{output_dir} TP_SIZE=8 bash scripts/serve_sglang.sh"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fuse RMSNorm->q/k/v then GPTQ W4A16 in one process "
        "(disk-constrained path: no 960 GB intermediate)."
    )
    p.add_argument("--model-path", required=True,
                   help="Path to the ORIGINAL downloaded BF16 checkpoint.")
    p.add_argument("--output-dir", required=True,
                   help="Destination for the fused+GPTQ compressed-tensors model.")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--calib-dataset", default="wikitext")
    p.add_argument("--num-calib-samples", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--ignore", nargs="*", default=None,
                   help="Override the high-precision ignore list (default: lm_head + router).")
    p.add_argument("--no-trust-remote-code", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_fuse_and_quant(
        model_path=args.model_path,
        output_dir=args.output_dir,
        bits=args.bits,
        group_size=args.group_size,
        calib_dataset=args.calib_dataset,
        num_calib_samples=args.num_calib_samples,
        seq_len=args.seq_len,
        ignore=args.ignore,
        trust_remote_code=not args.no_trust_remote_code,
    )


if __name__ == "__main__":
    main()
