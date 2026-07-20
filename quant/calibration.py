"""Calibration dataset loading for GPTQ W4A16 quantization.

GPTQ needs a small set of representative forward passes to estimate the per-layer
Hessian used for error-compensated rounding. For an instruction-tuned model like
``Qwen/Qwen3-Coder-480B-A35B-Instruct`` an instruction-style corpus
(``open_platypus``) is a good default; ``wikitext`` / ``c4`` are provided as
plain-text fallbacks.

The public entry point is :func:`get_calibration_dataset`, which returns a
``datasets.Dataset`` of pre-tokenized samples with ``input_ids`` /
``attention_mask`` columns -- the exact shape ``llmcompressor.oneshot`` expects
when passed as ``dataset=<Dataset>``.

Hardware / env assumptions
--------------------------
- Pure CPU work; no GPU required. Safe to run on the dev Mac.
- Requires ``datasets`` and ``transformers``. ``open_platypus`` is openly licensed
  and mirrored on the HF hub; ``wikitext`` and ``c4`` are also on the hub.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import only for type checking
    from datasets import Dataset
    from transformers import PreTrainedTokenizerBase


# ---------------------------------------------------------------------------
# Text builders: map a raw dataset example dict -> a single training string.
# ---------------------------------------------------------------------------
def _platypus_text(example: dict) -> str:
    instruction = (example.get("instruction") or "").strip()
    inp = (example.get("input") or "").strip()
    output = (example.get("output") or "").strip()
    if inp:
        return f"{instruction}\n\n{inp}\n\n{output}".strip()
    return f"{instruction}\n\n{output}".strip()


def _plain_text(example: dict) -> str:
    return (example.get("text") or "").strip()


# Registry of supported calibration sources.
# name -> (hf_path, hf_config_or_None, split, text_builder)
_DATASETS = {
    "open_platypus": ("garage-bAInd/Open-Platypus", None, "train", _platypus_text),
    "wikitext": ("wikitext", "wikitext-2-raw-v1", "train", _plain_text),
    "c4": ("allenai/c4", "en", "train", _plain_text),
}

DEFAULT_DATASET = "open_platypus"


def list_supported_datasets() -> list[str]:
    """Return the names accepted by :func:`get_calibration_dataset`."""
    return sorted(_DATASETS)


def get_calibration_dataset(
    name: str,
    num_samples: int,
    seq_len: int,
    tokenizer: "PreTrainedTokenizerBase",
    *,
    seed: int = 42,
) -> "Dataset":
    """Load and tokenize a calibration set for GPTQ.

    Args:
        name: One of :func:`list_supported_datasets` (e.g. ``"open_platypus"``,
            ``"wikitext"``, ``"c4"``). Also accepts an arbitrary HF dataset id
            with a ``text`` column as a best-effort fallback.
        num_samples: Number of (non-empty, long-enough) samples to keep.
        seq_len: Max sequence length; samples are tokenized + truncated to this.
        tokenizer: A loaded HF tokenizer (must match the model being quantized).
        seed: Shuffle seed for reproducible sample selection.

    Returns:
        A ``datasets.Dataset`` with ``input_ids`` and ``attention_mask`` columns,
        ready to hand to ``llmcompressor.oneshot(dataset=...)``.
    """
    from datasets import load_dataset

    if name in _DATASETS:
        path, config, split, builder = _DATASETS[name]
    else:
        # Best-effort: treat ``name`` as an HF dataset id with a "text" column.
        path, config, split, builder = name, None, "train", _plain_text

    # Over-fetch (x8 + 256) so that after dropping empty/short rows we still have
    # enough usable samples.
    fetch = max(num_samples * 8, num_samples + 256)
    raw = load_dataset(path, config, split=f"{split}[:{fetch}]")
    raw = raw.shuffle(seed=seed)

    def _to_text(example: dict) -> dict:
        return {"text": builder(example)}

    raw = raw.map(_to_text, remove_columns=raw.column_names)

    # Drop very short strings -- they make poor calibration data and waste samples.
    min_chars = 16
    raw = raw.filter(lambda ex: len(ex["text"]) >= min_chars)
    raw = raw.select(range(min(num_samples, len(raw))))

    def _tokenize(example: dict) -> dict:
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=seq_len,
            padding=False,
            add_special_tokens=True,
        )

    tokenized = raw.map(_tokenize, remove_columns=["text"])
    return tokenized


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Smoke-test calibration loading (tokenizes a few samples)."
    )
    parser.add_argument(
        "--tokenizer", required=True, help="HF model/tokenizer id or path."
    )
    parser.add_argument(
        "--name", default=DEFAULT_DATASET, choices=list_supported_datasets()
    )
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ds = get_calibration_dataset(args.name, args.num_samples, args.seq_len, tok)
    print(f"Loaded {len(ds)} samples from '{args.name}'.")
    print("Columns:", ds.column_names)
    print("First sample length:", len(ds[0]["input_ids"]))
