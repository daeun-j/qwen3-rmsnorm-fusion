"""GPTQ W4A16 quantization of the FUSED Qwen3 bf16 checkpoint.

This runs **after** RMSNorm+Linear fusion (see repo contract / ``quant.__init__``).
Fusion has already absorbed each decoder layer's ``input_layernorm`` gamma into the
q/k/v projection weights and reset the LayerNorm to identity; GPTQ then quantizes
those fused weights so the absorbed gamma is baked into the 4-bit packed tensors.
**NEVER quantize before fusing** -- the fused weights are the calibration target.

What this produces
------------------
A ``compressed-tensors`` checkpoint (W4A16, group_size 128) that SGLang/vLLM serve
directly with ``--quantization compressed-tensors``. ``save_pretrained`` writes the
packed weight tensors + a ``quantization_config`` (compressed-tensors scheme) into
``config.json``, plus the tokenizer.

MoE awareness
-------------
``Qwen/Qwen3-Coder-480B-A35B-Instruct`` is an MoE model. We quantize **all** Linear
layers, *including the per-expert* ``gate_proj`` / ``up_proj`` / ``down_proj``, but
we IGNORE:
  * ``lm_head``                 -- output head stays high precision (standard).
  * the MoE router / gate Linear (``mlp.gate``) -- keeping the router in high
    precision avoids expert-selection drift from 4-bit routing logits.
We use ``GPTQModifier(targets="Linear", ignore=[...])`` so every nn.Linear --
attention projections and every expert -- is matched, then the ignore list carves
out the head and router.

480B sequential-offload notes
-----------------------------
- llm-compressor runs GPTQ **layer-by-layer**: it materializes one decoder layer at
  a time on GPU, computes the Hessian from the calibration activations, quantizes,
  then offloads. With ``device_map="auto"`` + accelerate this keeps peak VRAM far
  below the full model size, so the 480B fused checkpoint can be quantized on a
  single multi-GPU H100/B200 node (or even partially CPU-offloaded).
- For the 480B, prefer ``--num-calib-samples 512 --seq-len 2048`` and ensure enough
  CPU RAM for the offloaded shards. oneshot auto-selects its "sequential" pipeline
  for large decoder models.

Hardware / version assumptions
------------------------------
- Targets NVIDIA H100 / B200 clusters (bf16 + GPTQ). Does NOT run on the dev Mac.
- Requires ``llmcompressor>=0.4``, ``transformers``, ``datasets``, ``torch``,
  ``compressed-tensors``. API used: top-level ``llmcompressor.oneshot`` +
  ``llmcompressor.modifiers.quantization.GPTQModifier``. (In llmcompressor 0.4+,
  ``oneshot`` is a top-level export; the legacy ``llmcompressor.transformers``
  shim was removed/deprecated.)
"""

from __future__ import annotations

import argparse
import os
import sys

# Allow running as a script (`python quant/quantize_gptq.py`): ensure the repo
# root is importable so `from quant.calibration import ...` resolves.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# Modules to keep in full precision. ``lm_head`` is the output projection; the MoE
# router (``mlp.gate``, a small Linear that selects experts) must stay high
# precision so 4-bit rounding never changes which experts fire. Patterns use the
# llm-compressor / compressed-tensors matching syntax ("re:" => regex on module
# name). We anchor on ".gate" (NOT "gate_proj") so expert weights are still
# quantized while the router is excluded.
DEFAULT_IGNORE = [
    "lm_head",
    "re:.*mlp\\.gate$",
    "re:.*\\.gate$",
]


def run_gptq_quantization(
    model_path: str,
    output_dir: str,
    *,
    bits: int = 4,
    group_size: int = 128,
    calib_dataset: str = "open_platypus",
    num_calib_samples: int = 512,
    seq_len: int = 2048,
    ignore: list[str] | None = None,
    trust_remote_code: bool = True,
) -> None:
    """Quantize a fused bf16 checkpoint to W4A16 compressed-tensors with GPTQ.

    Args:
        model_path: Path to the FUSED bf16 checkpoint (output of ``fuse_model.py``).
        output_dir: Where to ``save_pretrained`` the quantized model + tokenizer.
        bits: Weight bit-width (4 for W4A16).
        group_size: GPTQ group size. Must be 128 -- the named W4A16 preset is
            hard-wired to group 128; any other value raises (see body).
        calib_dataset: Calibration dataset name (see ``quant.calibration``).
        num_calib_samples: Number of calibration samples.
        seq_len: Calibration sequence length.
        ignore: Module name patterns to keep high precision. Defaults to
            ``DEFAULT_IGNORE`` (lm_head + MoE router).
        trust_remote_code: Forwarded to HF loaders (Qwen3 needs custom code paths).
    """
    # Imported lazily so the module is importable (and the CLI ``--help`` works)
    # on machines without the heavy GPU stack installed (e.g. the dev Mac).
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmcompressor.modifiers.quantization import GPTQModifier

    # ``oneshot`` is a top-level export in current llmcompressor (0.4.x / 0.5.x+).
    # The legacy ``llmcompressor.transformers.oneshot`` shim was removed in 0.4, so
    # prefer the top-level import and only fall back for very old (<0.4) installs.
    try:
        from llmcompressor import oneshot
    except ImportError:  # pragma: no cover - legacy llmcompressor < 0.4
        from llmcompressor.transformers import oneshot

    from quant.calibration import get_calibration_dataset

    if bits != 4:
        # The compressed-tensors W4A16 scheme below is fixed at 4-bit; other widths
        # would need a different scheme string. Fail loudly rather than silently
        # producing a mislabeled checkpoint.
        raise ValueError(
            f"Only W4A16 (bits=4) is supported by this pipeline; got bits={bits}."
        )

    ignore = list(ignore) if ignore is not None else list(DEFAULT_IGNORE)

    print(f"[gptq] Loading FUSED bf16 checkpoint from: {model_path}")
    print("[gptq] (GPTQ runs AFTER fusion; gamma already absorbed into q/k/v.)")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )

    # device_map="auto" + bf16 lets accelerate shard the model across GPUs and
    # offload to CPU; llm-compressor's sequential GPTQ pipeline then walks one
    # decoder layer at a time, keeping peak VRAM low even for the 480B model.
    #
    # On a box where the model does NOT fit in VRAM, cap per-GPU usage via
    # GPTQ_GPU_MEM_GIB / GPTQ_CPU_MEM_GIB so accelerate leaves headroom on each
    # card for (a) the MoE expert-merge temp tensors built at load time and
    # (b) llm-compressor onloading a layer for calibration. Unlike a manual
    # weight edit, oneshot tolerates offloaded/meta params, so this load is safe.
    import os
    load_kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=trust_remote_code,
        device_map="auto",
    )
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu > 0 and os.environ.get("GPTQ_GPU_MEM_GIB"):
        gpu_gib = os.environ["GPTQ_GPU_MEM_GIB"]
        cpu_gib = os.environ.get("GPTQ_CPU_MEM_GIB", "800")
        mm = {i: f"{gpu_gib}GiB" for i in range(n_gpu)}
        mm["cpu"] = f"{cpu_gib}GiB"
        load_kwargs["max_memory"] = mm
        off = os.environ.get("GPTQ_OFFLOAD_DIR")
        if off:
            load_kwargs["offload_folder"] = off
        print(f"[gptq] load: device_map=auto {n_gpu} GPU @ {gpu_gib}GiB + {cpu_gib}GiB CPU"
              + (f" + disk:{off}" if off else ""), flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)

    print(
        f"[gptq] Building calibration set: '{calib_dataset}' "
        f"({num_calib_samples} samples @ seq_len={seq_len})"
    )
    calibration = get_calibration_dataset(
        calib_dataset, num_calib_samples, seq_len, tokenizer
    )

    # GPTQModifier with the named ``W4A16`` preset, targeting EVERY Linear
    # (attention q/k/v/o projections AND every MoE expert gate_proj/up_proj/
    # down_proj). The ignore list excludes lm_head and the MoE router.
    #
    # NOTE: in current llmcompressor a named ``scheme`` (e.g. "W4A16") is a preset
    # that already fixes the quantization args -- W4A16 == 4-bit weights, group
    # size 128. ``group_size`` is NOT a valid top-level constructor kwarg when a
    # named scheme is passed (it is ignored or raises depending on version), so we
    # do NOT pass it here. The W4A16 preset already implies group_size=128.
    if group_size != 128:
        # The named W4A16 preset is hard-wired to group 128. A custom group size
        # would require building an explicit QuantizationScheme / config_groups
        # instead of the preset; that is out of scope here, so fail loudly rather
        # than silently producing a group-128 checkpoint that contradicts the flag.
        raise ValueError(
            f"--group-size={group_size} is unsupported: the W4A16 preset is fixed "
            "at group_size=128. Use 128, or implement an explicit QuantizationScheme "
            "for a non-128 group size."
        )
    # sequential_targets controls how much is onloaded to GPU at once for Hessian
    # accumulation. Default = a whole decoder layer, but a Qwen3-MoE layer has
    # ~160 experts whose activations all land on one GPU during calibration ->
    # that GPU OOMs even when weights are sharded. Quantizing at the per-expert
    # module granularity ("Qwen3MoeMlp") keeps the live Hessian set tiny.
    # Override via GPTQ_SEQUENTIAL_TARGETS (comma-separated) if the class name
    # differs for this transformers version.
    import os as _os
    _seq = _os.environ.get("GPTQ_SEQUENTIAL_TARGETS", "Qwen3MoeMLP,Qwen3MoeMlp")
    sequential_targets = [s.strip() for s in _seq.split(",") if s.strip()]

    recipe = GPTQModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=ignore,
        sequential_targets=sequential_targets,
    )

    print("[gptq] Running oneshot GPTQ (sequential layer-by-layer)...")
    print("[gptq]   targets=Linear  scheme=W4A16 (preset => 4-bit, group_size=128)")
    print(f"[gptq]   ignore={ignore}")

    # Let oneshot do the (single) serialization: passing ``output_dir`` writes the
    # compressed-tensors checkpoint, and forwarding the tokenizer makes the dir
    # self-contained / SGLang-loadable. We deliberately do NOT also call
    # ``model.save_pretrained(..., save_compressed=True)`` afterwards: that would
    # double-serialize, and ``save_compressed`` is an llmcompressor-injected kwarg
    # that raises TypeError if the patch is not active for this model object.
    oneshot(
        model=model,
        dataset=calibration,
        recipe=recipe,
        max_seq_length=seq_len,
        num_calibration_samples=num_calib_samples,
        output_dir=output_dir,
        tokenizer=tokenizer,
    )

    # Belt-and-suspenders: ensure the tokenizer is present even if a given
    # llmcompressor version does not forward it through oneshot. This is a stock
    # transformers call (no llmcompressor-only kwargs), so it is always safe.
    print(f"[gptq] Saved compressed-tensors checkpoint to: {output_dir}")
    tokenizer.save_pretrained(output_dir)

    print("[gptq] Done.")
    print(
        "[gptq] Serve with: sglang ... --model-path "
        f"{output_dir} --quantization compressed-tensors"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "GPTQ W4A16 quantization of a FUSED Qwen3 bf16 checkpoint -> "
            "compressed-tensors (SGLang/vLLM). Run AFTER fusion."
        )
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to the FUSED bf16 checkpoint (output of scripts/fuse_model.py).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Destination dir for the quantized compressed-tensors model.",
    )
    parser.add_argument("--bits", type=int, default=4, help="Weight bits (W4A16 => 4).")
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        help=(
            "GPTQ group size. Must be 128: the W4A16 preset is fixed at group 128. "
            "Other values raise (a custom group size needs an explicit scheme)."
        ),
    )
    parser.add_argument(
        "--calib-dataset",
        default="open_platypus",
        help="Calibration dataset name/id (see quant.calibration).",
    )
    parser.add_argument(
        "--num-calib-samples",
        type=int,
        default=512,
        help="Number of calibration samples (default 512).",
    )
    parser.add_argument(
        "--seq-len", type=int, default=2048, help="Calibration sequence length."
    )
    parser.add_argument(
        "--ignore",
        nargs="*",
        default=None,
        help=(
            "Override the high-precision ignore list. Default keeps lm_head and the "
            "MoE router (mlp.gate) unquantized."
        ),
    )
    parser.add_argument(
        "--no-trust-remote-code",
        action="store_true",
        help="Disable trust_remote_code for HF loaders.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run_gptq_quantization(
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
