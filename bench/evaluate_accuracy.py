#!/usr/bin/env python3
"""Accuracy / numerics evaluation for the Qwen3 RMSNorm-fusion + GPTQ pipeline.

Three checks:

  1. wikitext perplexity  -- sliding-window PPL on wikitext-2 (raw) test split.
  2. top-1 token agreement -- the hard correctness gate from the references:
     compares argmax next-token predictions of ``--model-path`` against a
     ``--baseline-path`` model over a fixed prompt set. Fusion (BF16) must be
     near-100%; GPTQ on the fused ckpt is allowed a small drop.
  3. lm-eval-harness pass-through (optional) -- runs ``--tasks`` via lm_eval if
     installed and the task list is non-empty.

Pipeline ordering: run AFTER fusion (to validate numerics) and again AFTER
GPTQ-on-fused (to quantify the quantization delta). Compare a fused ckpt vs the
baseline, and a fused-gptq ckpt vs the fused (or baseline) ckpt.

Hardware: targets H100/B200; auto-detects CUDA, falls back to CPU for small models.

Example:
    python -m bench.evaluate_accuracy \
        --model-path /ckpts/qwen3-fused-gptq \
        --baseline-path /ckpts/qwen3-baseline-bf16 \
        --tasks "" \
        --out results/accuracy.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import torch


# Fixed prompt set for the top-1 agreement gate (stable for reproducibility).
DEFAULT_AGREEMENT_PROMPTS = [
    "The capital of France is",
    "In computer science, a hash table is a data structure that",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "The theory of relativity, developed by Albert Einstein,",
    "To sort a list in Python you can call the",
    "Water boils at a temperature of approximately",
    "The mitochondria is often described as the",
    "import numpy as np\narr = np.array([1, 2, 3])\nprint(arr.",
    "Once upon a time, in a kingdom far away, there lived a",
    "The derivative of x squared with respect to x is",
    "SELECT name, age FROM users WHERE age >",
    "The largest planet in our solar system is",
]


@dataclass
class EvalResult:
    model_path: str
    baseline_path: Optional[str]
    device: str
    dtype: str

    wikitext_perplexity: Optional[float] = None
    wikitext_loss: Optional[float] = None
    wikitext_tokens: int = 0

    top1_agreement_pct: Optional[float] = None
    top1_num_prompts: int = 0
    top1_num_match: int = 0

    lm_eval_results: Optional[dict[str, Any]] = None

    env: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _resolve_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path: str, device: str):
    """Load a model for evaluation.

    Default puts the whole model on one GPU (device_map={"": 0}) -- fine for
    small / quantized checkpoints. For a model that does NOT fit on one GPU
    (e.g. the ~960 GB BF16 480B baseline on 4x 96 GB cards), set
    EVAL_SHARD=1 to spread it across all visible GPUs + CPU RAM + a disk
    offload folder via accelerate. Optional env knobs:

      EVAL_SHARD=1                  enable multi-GPU + CPU/disk offload
      EVAL_GPU_MEM_GIB=90          per-GPU budget (default 90, leave headroom on 96 GB)
      EVAL_CPU_MEM_GIB=480         CPU RAM budget for offloaded weights
      EVAL_OFFLOAD_DIR=/root/offload   disk spill dir if RAM is also short
    """
    import os
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": torch.bfloat16}

    shard = os.environ.get("EVAL_SHARD", "0") == "1"
    cpu_load = os.environ.get("EVAL_CPU_LOAD", "0") == "1"

    if cpu_load:
        # Load entirely on CPU RAM (no device_map="auto"). Recent transformers
        # merges this MoE checkpoint's split expert tensors at load time; with
        # device_map=auto that torch.cat/stack runs on a nearly-full GPU and
        # OOMs. On CPU (1 TB RAM) the merge has room. Forward passes then run on
        # CPU -> slow but stable; fine for a perplexity-only accuracy reference.
        # Keep --ppl-max-chars small (e.g. 4000) so the CPU PPL run finishes.
        kwargs["low_cpu_mem_usage"] = True
        print("[eval] EVAL_CPU_LOAD=1 -> loading fully on CPU (slow forward, OOM-safe).", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        model = model.to("cpu")
    elif shard and device == "cuda":
        n_gpu = torch.cuda.device_count()
        gpu_gib = os.environ.get("EVAL_GPU_MEM_GIB", "90")
        cpu_gib = os.environ.get("EVAL_CPU_MEM_GIB", "480")
        max_memory = {i: f"{gpu_gib}GiB" for i in range(n_gpu)}
        max_memory["cpu"] = f"{cpu_gib}GiB"
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = max_memory
        kwargs["low_cpu_mem_usage"] = True
        offload_dir = os.environ.get("EVAL_OFFLOAD_DIR")
        if offload_dir:
            kwargs["offload_folder"] = offload_dir
        print(
            f"[eval] EVAL_SHARD=1 -> device_map=auto across {n_gpu} GPU(s) "
            f"@ {gpu_gib}GiB each + {cpu_gib}GiB CPU"
            + (f" + disk:{offload_dir}" if offload_dir else "")
        )
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    elif device == "cuda":
        kwargs["device_map"] = {"": 0}
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        model = model.to(device)

    model.eval()
    return model


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# --------------------------------------------------------------------------- #
# 1. Wikitext perplexity (sliding window)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def compute_wikitext_perplexity(
    model, tokenizer, device: str, max_length: int = 2048,
    stride: int = 1024, max_chars: Optional[int] = None,
) -> tuple[float, float, int]:
    """Standard HF sliding-window PPL on wikitext-2-raw-v1 test."""
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    if max_chars:
        text = text[:max_chars]

    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.size(1)

    nll_sum = 0.0
    n_tokens = 0
    prev_end = 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end  # newly-scored tokens in this window.
        ids = input_ids[:, begin:end]
        target = ids.clone()
        target[:, :-trg_len] = -100  # only score the new region.

        out = model(ids, labels=target)
        num_scored = max(1, trg_len - 1)
        nll_sum += out.loss.float().item() * num_scored
        n_tokens += num_scored

        prev_end = end
        if end == seq_len:
            break

    mean_nll = nll_sum / max(1, n_tokens)
    ppl = math.exp(mean_nll) if mean_nll < 50 else float("inf")
    return ppl, mean_nll, n_tokens


# --------------------------------------------------------------------------- #
# 2. Top-1 next-token agreement vs baseline
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def _next_token_argmax(model, tokenizer, prompt: str, device: str) -> int:
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    logits = model(ids).logits[:, -1, :]
    return int(logits.argmax(dim=-1).item())


def compute_top1_agreement(
    model, baseline, tokenizer, prompts: list[str], device: str,
) -> tuple[float, int, int]:
    match = 0
    for prompt in prompts:
        a = _next_token_argmax(model, tokenizer, prompt, device)
        b = _next_token_argmax(baseline, tokenizer, prompt, device)
        if a == b:
            match += 1
    n = len(prompts)
    pct = 100.0 * match / n if n else 0.0
    return pct, n, match


# --------------------------------------------------------------------------- #
# 3. lm-eval-harness pass-through
# --------------------------------------------------------------------------- #
def run_lm_eval(model, tokenizer, tasks: list[str],
                batch_size: int = 1) -> Optional[dict[str, Any]]:
    """Optional lm-eval-harness pass-through over the ALREADY-LOADED model.

    We wrap the existing model object (which may be sharded across GPUs + CPU via
    device_map=auto) rather than passing a path string. Passing a path would make
    HFLM load a SECOND full copy onto a single GPU -> OOM for the 480B baseline
    (this is exactly the CUDA-OOM seen on 96 GB cards). Reusing the sharded model
    honors its existing placement.
    """
    if not tasks:
        return None
    try:
        from lm_eval import simple_evaluate
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        return {"error": "lm-eval not installed; skip (pip install lm-eval)"}

    # pretrained=<loaded model> -> HFLM uses it in place; do NOT pass device=
    # (that would try to .to() a device_map-sharded model and fail).
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    out = simple_evaluate(model=lm, tasks=tasks)
    return out.get("results", out) if isinstance(out, dict) else out


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_evaluation(args: argparse.Namespace) -> EvalResult:
    device = _resolve_device(args.device)
    # EVAL_CPU_LOAD keeps the whole model on CPU; force inputs to CPU too so the
    # perplexity / top-1 tensors land on the same device as the weights.
    if os.environ.get("EVAL_CPU_LOAD", "0") == "1":
        device = "cpu"
    tokenizer = load_tokenizer(args.model_path)
    model = load_model(args.model_path, device)

    result = EvalResult(
        model_path=args.model_path,
        baseline_path=args.baseline_path,
        device=device,
        dtype="bfloat16",
        env={
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    )

    # 1. Perplexity.
    if not args.skip_perplexity:
        try:
            ppl, loss, ntok = compute_wikitext_perplexity(
                model, tokenizer, device,
                max_length=args.ppl_max_length, stride=args.ppl_stride,
                max_chars=args.ppl_max_chars)
            result.wikitext_perplexity = round(ppl, 4)
            result.wikitext_loss = round(loss, 6)
            result.wikitext_tokens = ntok
        except Exception as e:  # noqa: BLE001
            result.notes += f"perplexity failed: {e!r}; "

    # 2. Top-1 agreement vs baseline.
    if args.baseline_path:
        prompts = DEFAULT_AGREEMENT_PROMPTS
        if args.agreement_prompts_file:
            with open(args.agreement_prompts_file, encoding="utf-8") as f:
                prompts = [ln.rstrip("\n") for ln in f if ln.strip()]
        try:
            baseline = load_model(args.baseline_path, device)
            pct, n, m = compute_top1_agreement(
                model, baseline, tokenizer, prompts, device)
            result.top1_agreement_pct = round(pct, 4)
            result.top1_num_prompts = n
            result.top1_num_match = m
            del baseline
            if device == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            result.notes += f"top1 agreement failed: {e!r}; "

    # 3. lm-eval pass-through.
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else []
    if tasks:
        try:
            result.lm_eval_results = run_lm_eval(
                model, tokenizer, tasks, args.lm_eval_batch_size)
        except Exception as e:  # noqa: BLE001
            result.notes += f"lm-eval failed: {e!r}; "

    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Accuracy/numerics eval: wikitext PPL, top-1 agreement, lm-eval.")
    p.add_argument("--model-path", required=True,
                   help="Model under test (fused BF16 or fused-GPTQ ckpt).")
    p.add_argument("--baseline-path", default=None,
                   help="Reference model for top-1 token agreement (e.g. baseline BF16).")
    p.add_argument("--tasks", default="",
                   help="Comma-separated lm-eval tasks (empty to skip).")
    p.add_argument("--device", default=None, help="cuda|cpu (auto-detect if unset).")

    p.add_argument("--skip-perplexity", action="store_true")
    p.add_argument("--ppl-max-length", type=int, default=2048)
    p.add_argument("--ppl-stride", type=int, default=1024)
    p.add_argument("--ppl-max-chars", type=int, default=None,
                   help="Truncate wikitext to N chars (for quick smoke tests).")

    p.add_argument("--agreement-prompts-file", default=None,
                   help="Optional file with one prompt per line (overrides defaults).")
    p.add_argument("--lm-eval-batch-size", type=int, default=1)

    p.add_argument("--out", default=None, help="Path to write JSON result.")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_evaluation(args)
    text = json.dumps(asdict(result), indent=2)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"[eval] wrote {args.out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
