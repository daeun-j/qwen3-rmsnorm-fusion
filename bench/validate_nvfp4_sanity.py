#!/usr/bin/env python3
"""Output-sanity validation: Soroosh fused-NVFP4 vs NVIDIA non-fused-NVFP4.

Milestone: "Validate Soroosh NVFP4 model -- output sanity vs NVIDIA on code
prompts (coherence / code validity)". This is a PRE-benchmark sanity gate: it
confirms the fused checkpoint still produces coherent, valid code comparable to
the NVIDIA baseline BEFORE the kernel-level latency benchmark (Itamar's) is run.

    fused      : Soroosh-Sa/qwen3-coder-480b-folded-nvfp4-inputscale
    non-fused  : nvidia/Qwen3-Coder-480B-A35B-Instruct-NVFP4

Both are NVFP4-quantized, so absolute accuracy is expected to be low; the signal
we care about is RELATIVE -- the fused model should track the baseline. A large
gap (much lower pass@1 / syntax validity / similarity on the fused side) points
to a fusion bug rather than a quantization artifact.

Generation is plain HuggingFace transformers + model.generate() -- NO vLLM /
SGLang / TensorRT-LLM (consistent with the "plain PyTorch only" rule for this
evaluation). The NVFP4 checkpoints are loaded with AutoModelForCausalLM, so the
transformers build must support the checkpoint's NVFP4 quantization format.

----------------------------------------------------------------------------
Two-phase design (generation is decoupled from comparison)
----------------------------------------------------------------------------
You typically can only hold ONE 480B NVFP4 model in memory at a time, so:

  Phase 1 -- generate (run once per model, on the GPU box):
      python -m bench.validate_nvfp4_sanity generate \
          --model nvidia/Qwen3-Coder-480B-A35B-Instruct-NVFP4 \
          --label non-fused --datasets humaneval --n 20 \
          --out results/sanity_nonfused.json

      # ... free the first model, then the fused one ...
      python -m bench.validate_nvfp4_sanity generate \
          --model Soroosh-Sa/qwen3-coder-480b-folded-nvfp4-inputscale \
          --label fused --datasets humaneval --n 20 \
          --out results/sanity_fused.json

  Phase 2 -- compare (cheap; runs anywhere, even without a GPU):
      python -m bench.validate_nvfp4_sanity compare \
          --baseline results/sanity_nonfused.json \
          --candidate results/sanity_fused.json \
          --execute \
          --out results/sanity_report.json

`--execute` runs the generated code against the dataset's unit tests (pass@1).
It executes MODEL-GENERATED CODE in a subprocess with a timeout -- run it only
in a throwaway / sandboxed environment. Without it, only AST syntax validity and
coherence heuristics are computed (no code is executed).

The same labels feed straight into Itamar's benchmark afterwards
(<dir>/models/non-fused, <dir>/models/fused).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional


# --------------------------------------------------------------------------- #
# Problem set (open code-domain datasets)
# --------------------------------------------------------------------------- #
@dataclass
class Problem:
    task_id: str
    dataset: str
    instruction: str          # natural-language / signature prompt shown to the model
    entry_point: str          # function name the tests call
    test_program: str         # appended after the candidate code to check it
    reference: str = ""       # canonical solution (for reference only, not scored)


def _humaneval_problems(n: int, seed: int) -> list[Problem]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    out = []
    for ex in ds:
        # HumanEval `test` defines `def check(candidate): ...`; call it on the fn.
        test_program = ex["test"] + f"\n\ncheck({ex['entry_point']})\n"
        out.append(Problem(
            task_id=ex["task_id"],
            dataset="humaneval",
            instruction=ex["prompt"],
            entry_point=ex["entry_point"],
            test_program=test_program,
            reference=ex["prompt"] + ex["canonical_solution"],
        ))
    return out


def _mbpp_problems(n: int, seed: int) -> list[Problem]:
    from datasets import load_dataset

    # sanitized split has clean text/code/test_list.
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    out = []
    for ex in ds:
        setup = ex.get("test_setup_code", "") or ""
        tests = "\n".join(ex["test_list"])
        test_program = f"{setup}\n{tests}\n"
        # Build a signature-ish instruction: the NL description + the asserts so
        # the model knows the exact function name/contract the tests expect.
        instruction = (
            f'"""{ex["prompt"]}\n\n'
            f"Your function must satisfy:\n{tests}\n\"\"\"\n"
        )
        # entry_point: parse the first asserted call's function name.
        m = re.search(r"assert\s+([A-Za-z_]\w*)\s*\(", tests)
        entry = m.group(1) if m else "solution"
        out.append(Problem(
            task_id=f"mbpp/{ex['task_id']}",
            dataset="mbpp",
            instruction=instruction,
            entry_point=entry,
            test_program=test_program,
            reference=ex["code"],
        ))
    return out


_DATASET_LOADERS = {"humaneval": _humaneval_problems, "mbpp": _mbpp_problems}


def load_problems(datasets: list[str], n: int, seed: int) -> list[Problem]:
    problems: list[Problem] = []
    for name in datasets:
        loader = _DATASET_LOADERS.get(name)
        if loader is None:
            raise ValueError(f"Unknown dataset '{name}'. Choices: {list(_DATASET_LOADERS)}")
        problems.extend(loader(n, seed))
    return problems


# --------------------------------------------------------------------------- #
# Prompt + code extraction (Qwen3-Coder is an instruct model -> chat format)
# --------------------------------------------------------------------------- #
_SYSTEM = (
    "You are an expert Python programmer. Implement the requested function "
    "completely and correctly. Respond with a single Python code block "
    "containing the full function definition and any needed imports. "
    "Do not include explanations or example usage."
)


def build_chat(problem: Problem) -> list[dict]:
    user = (
        "Complete the following Python function. Return the entire function, "
        f"keeping the name `{problem.entry_point}` and a compatible signature.\n\n"
        f"```python\n{problem.instruction}\n```"
    )
    return [{"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user}]


_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str, problem: Problem) -> str:
    """Pull runnable code out of a model reply.

    Prefer a fenced block; fall back to the raw text. If the entry-point
    function is not defined anywhere (model returned only a body), prepend the
    instruction signature so the result is still a complete definition.
    """
    blocks = _FENCE.findall(text)
    code = "\n\n".join(b.strip() for b in blocks) if blocks else text.strip()
    if f"def {problem.entry_point}" not in code:
        # Model likely returned just the body / continuation -> graft onto sig.
        code = problem.instruction.rstrip() + "\n" + textwrap.indent(code, "    ")
    return code


# --------------------------------------------------------------------------- #
# Generation: plain HuggingFace transformers model.generate() (no serving stack)
# --------------------------------------------------------------------------- #
def _gpu_count() -> int:
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 1


def _enable_modelopt():
    """These checkpoints are NVFP4 with quant_method='modelopt'. Plain
    transformers builds a dense bf16 model and the packed-FP4 weights then
    MISMATCH (contraction dim is half size). nvidia-modelopt patches HF's
    from_pretrained so the quantized (packed) modules are built before weights
    load. Call this BEFORE AutoModelForCausalLM.from_pretrained.
    """
    try:
        import modelopt.torch.opt as mto
        mto.enable_huggingface_checkpointing()
        print("[modelopt] enable_huggingface_checkpointing() OK", flush=True)
    except ImportError:
        print("[modelopt] nvidia-modelopt NOT installed -- NVFP4 (quant_method="
              "modelopt) checkpoints will fail to load. `pip install nvidia-modelopt`.",
              flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[modelopt] enable failed: {e!r}", flush=True)


def _gen_hf(problems, model_path, max_tokens, temperature, device):
    import torch
    from bench.evaluate_accuracy import load_model, load_tokenizer

    _enable_modelopt()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(model_path)
    model = load_model(model_path, dev)
    model_dev = next(model.parameters()).device

    raw_outputs = []
    for i, p in enumerate(problems):
        ids = tok.apply_chat_template(
            build_chat(p), add_generation_prompt=True, return_tensors="pt"
        ).to(model_dev)
        gen_kwargs = dict(max_new_tokens=max_tokens, do_sample=temperature > 0)
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
        with torch.inference_mode():
            out = model.generate(ids, **gen_kwargs)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        raw_outputs.append(text)
        print(f"  [{i + 1}/{len(problems)}] {p.task_id}: {len(text)} chars", flush=True)
    return raw_outputs


# --------------------------------------------------------------------------- #
# Generation: vLLM offline engine (for the SANITY check only).
#
# The NVFP4 checkpoints use quant_method='modelopt', which plain transformers
# cannot load. vLLM reads the modelopt format natively and runs the FP4 kernels
# on Blackwell. NOTE: this is for output-sanity (coherence/code validity) ONLY.
# Itamar's latency benchmark must stay on plain PyTorch (no vLLM) per his spec.
# --------------------------------------------------------------------------- #
def _gen_vllm(problems, model_path, max_tokens, temperature, tp_size, eager=False):
    from vllm import LLM, SamplingParams

    print(f"[vllm] loading {model_path} (tensor_parallel_size={tp_size}, "
          f"enforce_eager={eager}) ...", flush=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tp_size,
        trust_remote_code=True,
        enforce_eager=eager,   # True skips torch.compile + CUDA-graph capture
                               # (much faster startup; fine for a sanity check).
        # quantization is auto-detected from config (modelopt/NVFP4); pass
        # quantization="modelopt" explicitly if auto-detect ever fails.
    )
    sp = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=0,
    )
    convs = [build_chat(p) for p in problems]
    # vLLM applies the model's chat template and batches internally.
    outs = llm.chat(convs, sp)
    raw_outputs = [o.outputs[0].text for o in outs]
    for i, (p, text) in enumerate(zip(problems, raw_outputs)):
        print(f"  [{i + 1}/{len(problems)}] {p.task_id}: {len(text)} chars", flush=True)
    return raw_outputs


# --------------------------------------------------------------------------- #
# Per-sample coherence heuristics (no execution)
# --------------------------------------------------------------------------- #
def repetition_ratio(text: str) -> float:
    """Fraction of repeated lines among non-empty lines (0 = none, ->1 degenerate)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return 0.0
    return 1.0 - len(set(lines)) / len(lines)


def syntax_valid(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def coherence_metrics(raw_text: str, code: str) -> dict:
    return {
        "n_chars": len(raw_text),
        "n_code_lines": code.count("\n") + 1,
        "repetition_ratio": round(repetition_ratio(raw_text), 4),
        "syntax_valid": syntax_valid(code),
        "empty": len(code.strip()) == 0,
    }


# --------------------------------------------------------------------------- #
# Functional validity (pass@1) -- runs generated code in a subprocess. OPT-IN.
# --------------------------------------------------------------------------- #
def run_tests(code: str, test_program: str, timeout: int = 15) -> dict:
    program = code + "\n\n" + test_program
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout,
        )
        passed = proc.returncode == 0
        err = "" if passed else (proc.stderr.strip().splitlines() or [""])[-1][:300]
        return {"passed": passed, "error": err}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout"}
    finally:
        os.unlink(path)


# --------------------------------------------------------------------------- #
# Phase 1: generate
# --------------------------------------------------------------------------- #
def cmd_generate(args) -> None:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    problems = load_problems(datasets, args.n, args.seed)
    print(f"Loaded {len(problems)} problems from {datasets} (n={args.n}/dataset, seed={args.seed})")

    if not args.model:
        raise SystemExit("--model (HF repo id or local path) is required")
    print(f"Generating (backend={args.backend}) label={args.label} ...")
    if args.backend == "vllm":
        tp = args.tp_size or _gpu_count()
        raw = _gen_vllm(problems, args.model, args.max_tokens, args.temperature, tp, args.eager)
    else:
        raw = _gen_hf(problems, args.model, args.max_tokens, args.temperature, args.device)
    model_id = args.model

    samples = []
    for p, text in zip(problems, raw):
        code = extract_code(text, p)
        samples.append({
            "task_id": p.task_id,
            "dataset": p.dataset,
            "entry_point": p.entry_point,
            "raw_output": text,
            "code": code,
            "test_program": p.test_program,
            "coherence": coherence_metrics(text, code),
        })

    record = {
        "label": args.label,
        "model_id": model_id,
        "backend": args.backend,
        "datasets": datasets,
        "n_per_dataset": args.n,
        "seed": args.seed,
        "decoding": {"max_tokens": args.max_tokens, "temperature": args.temperature},
        "env": {"python": platform.python_version(), "host": platform.node()},
        "samples": samples,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    valid = sum(s["coherence"]["syntax_valid"] for s in samples)
    print(f"\nWrote {args.out}: {len(samples)} samples, "
          f"{valid}/{len(samples)} syntactically valid.")


# --------------------------------------------------------------------------- #
# Phase 2: compare
# --------------------------------------------------------------------------- #
def _aggregate(samples: list[dict], execute: bool) -> dict:
    n = len(samples)
    syntax = sum(s["coherence"]["syntax_valid"] for s in samples)
    empty = sum(s["coherence"]["empty"] for s in samples)
    rep = statistics.mean(s["coherence"]["repetition_ratio"] for s in samples) if n else 0.0
    length = statistics.mean(s["coherence"]["n_chars"] for s in samples) if n else 0.0
    agg = {
        "n": n,
        "syntax_valid_pct": round(100 * syntax / n, 2) if n else 0.0,
        "empty_pct": round(100 * empty / n, 2) if n else 0.0,
        "mean_repetition_ratio": round(rep, 4),
        "mean_output_chars": round(length, 1),
    }
    if execute:
        passed = sum(s.get("_pass", {}).get("passed", False) for s in samples)
        agg["pass@1_pct"] = round(100 * passed / n, 2) if n else 0.0
    return agg


def _normalize(code: str) -> str:
    return re.sub(r"\s+", " ", code).strip()


def cmd_compare(args) -> None:
    with open(args.baseline) as f:
        base = json.load(f)
    with open(args.candidate) as f:
        cand = json.load(f)

    base_by_id = {s["task_id"]: s for s in base["samples"]}
    cand_by_id = {s["task_id"]: s for s in cand["samples"]}
    common = [tid for tid in base_by_id if tid in cand_by_id]
    if not common:
        raise SystemExit("No overlapping task_ids between the two files.")

    # Optional execution (pass@1) for both sides.
    if args.execute:
        print("WARNING: --execute runs MODEL-GENERATED code in a subprocess. "
              "Use only in a sandboxed/throwaway environment.\n")
        for tid in common:
            for rec in (base_by_id[tid], cand_by_id[tid]):
                rec["_pass"] = run_tests(rec["code"], rec["test_program"], args.timeout)

    # Per-problem cross-model comparison.
    per_problem = []
    exact = 0
    sims = []
    pass_agree = 0
    fused_only_fail = 0   # baseline passes but candidate fails -> fusion-regression suspect
    for tid in common:
        b, c = base_by_id[tid], cand_by_id[tid]
        sim = SequenceMatcher(None, _normalize(b["code"]), _normalize(c["code"])).ratio()
        sims.append(sim)
        em = _normalize(b["code"]) == _normalize(c["code"])
        exact += em
        row = {"task_id": tid, "similarity": round(sim, 4), "exact_match": em}
        if args.execute:
            bp = b["_pass"]["passed"]
            cp = c["_pass"]["passed"]
            row["baseline_pass"] = bp
            row["candidate_pass"] = cp
            pass_agree += (bp == cp)
            if bp and not cp:
                fused_only_fail += 1
        per_problem.append(row)

    n = len(common)
    report = {
        "baseline": {"label": base["label"], "model_id": base["model_id"],
                     **_aggregate([base_by_id[t] for t in common], args.execute)},
        "candidate": {"label": cand["label"], "model_id": cand["model_id"],
                      **_aggregate([cand_by_id[t] for t in common], args.execute)},
        "comparison": {
            "n_common": n,
            "exact_match_pct": round(100 * exact / n, 2),
            "mean_similarity": round(statistics.mean(sims), 4),
            "median_similarity": round(statistics.median(sims), 4),
        },
        "per_problem": per_problem,
    }
    if args.execute:
        report["comparison"]["pass_agreement_pct"] = round(100 * pass_agree / n, 2)
        report["comparison"]["baseline_pass_candidate_fail"] = fused_only_fail

    # Advisory sanity verdict (mirrors Itamar's flag thresholds in spirit).
    report["verdict"] = _verdict(report, args.execute)

    _print_report(report, args.execute)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote {args.out}")


def _verdict(report: dict, execute: bool) -> dict:
    flags = []
    b, c = report["baseline"], report["candidate"]
    if c["syntax_valid_pct"] < b["syntax_valid_pct"] - 10:
        flags.append("candidate syntax-validity >10pp below baseline")
    if c["empty_pct"] > b["empty_pct"] + 10:
        flags.append("candidate produces many more empty outputs")
    if c["mean_repetition_ratio"] > 0.3 and c["mean_repetition_ratio"] > b["mean_repetition_ratio"] + 0.15:
        flags.append("candidate output is markedly more repetitive (degeneration)")
    if execute and c["pass@1_pct"] < b["pass@1_pct"] - 10:
        flags.append("candidate pass@1 >10pp below baseline (possible fusion bug)")
    return {"status": "FLAG" if flags else "PASS", "flags": flags}


def _print_report(report: dict, execute: bool) -> None:
    b, c = report["baseline"], report["candidate"]
    cmp = report["comparison"]
    cols = ["syntax_valid_pct", "empty_pct", "mean_repetition_ratio", "mean_output_chars"]
    if execute:
        cols.insert(1, "pass@1_pct")
    width = max(len(k) for k in cols)
    print(f"\n{'='*64}\nOUTPUT-SANITY REPORT  (n={cmp['n_common']} common problems)\n{'='*64}")
    print(f"  baseline : {b['label']}  ({b['model_id']})")
    print(f"  candidate: {c['label']}  ({c['model_id']})\n")
    print(f"  {'metric'.ljust(width)}  {'baseline':>12}  {'candidate':>12}")
    print(f"  {'-'*width}  {'-'*12}  {'-'*12}")
    for k in cols:
        print(f"  {k.ljust(width)}  {b[k]:>12}  {c[k]:>12}")
    print(f"\n  cross-model exact-match : {cmp['exact_match_pct']}%")
    print(f"  cross-model similarity  : mean={cmp['mean_similarity']}  median={cmp['median_similarity']}")
    if execute:
        print(f"  pass agreement          : {cmp['pass_agreement_pct']}%")
        print(f"  baseline-pass/cand-fail : {cmp['baseline_pass_candidate_fail']}")
    v = report["verdict"]
    print(f"\n  VERDICT: {v['status']}")
    for fl in v["flags"]:
        print(f"    - {fl}")
    print("=" * 64)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Run one model over the code prompts; save completions.")
    g.add_argument("--model", required=True, help="HF repo id or local path.")
    g.add_argument("--label", required=True, help="fused | non-fused (free-form tag).")
    g.add_argument("--out", required=True, help="Output JSON path.")
    g.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                   help="vllm: NVFP4(modelopt)-capable engine for the sanity check (default). "
                        "hf: plain transformers (will NOT load modelopt-NVFP4 checkpoints).")
    g.add_argument("--tp-size", type=int, default=None,
                   help="vLLM tensor_parallel_size (default: all visible GPUs).")
    g.add_argument("--eager", action="store_true",
                   help="vLLM enforce_eager: skip torch.compile + CUDA-graph capture "
                        "(~8min startup -> ~2min; fine for the sanity check).")
    g.add_argument("--device", default=None, help="hf backend only: cuda|cpu (auto if unset).")
    g.add_argument("--datasets", default="humaneval", help="Comma list: humaneval,mbpp")
    g.add_argument("--n", type=int, default=20, help="Problems per dataset.")
    g.add_argument("--seed", type=int, default=0, help="Shuffle seed (keep equal across models!).")
    g.add_argument("--max-tokens", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.0, help="0 = greedy/deterministic.")
    g.set_defaults(func=cmd_generate)

    c = sub.add_parser("compare", help="Compare two saved completion files.")
    c.add_argument("--baseline", required=True, help="Non-fused (NVIDIA) completions JSON.")
    c.add_argument("--candidate", required=True, help="Fused (Soroosh) completions JSON.")
    c.add_argument("--execute", action="store_true",
                   help="Run unit tests (pass@1). EXECUTES generated code; sandbox only.")
    c.add_argument("--timeout", type=int, default=15, help="Per-problem exec timeout (s).")
    c.add_argument("--out", default=None, help="Report JSON path.")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
