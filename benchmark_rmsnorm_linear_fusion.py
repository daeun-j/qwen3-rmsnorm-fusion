"""
Benchmark: RMSNorm + Linear Fusion vs Non-Fused (NVFP4 Quantized)
PyTorch + CUDA  --  Qwen3-MoE / NVFP4(modelopt) adaptation, layer-scoped loader

Repo-adapted version of Itamar's benchmark_rmsnorm_linear_fusion.py. The original
assumed a transformers-loadable, dense, single-tensor-output layer and loaded the
FULL model with AutoModelForCausalLM.from_pretrained. Neither holds here:

  * These checkpoints are NVFP4 **deployment exports** (quant_method='modelopt',
    quant_algo='NVFP4'): each Linear is stored as
        weight          uint8     [out, in/2]   -- two E2M1 (FP4) codes per byte
        weight_scale    fp8_e4m3  [out, in/16]  -- per-block (group_size=16) scale
        weight_scale_2  fp32      scalar        -- global scale
        input_scale     fp32      scalar        -- activation quant scale (unused here)
    There is NO modelopt_state, so modelopt restore / enable_huggingface_checkpointing
    does NOT rebuild the quantized modules, and plain transformers (which has no
    'modelopt' quant backend) skips quantization and dies on a shape mismatch
    (dense [out,in] vs packed [out,in/2]). See docs/NVFP4_FUSION_SANITY_REPORT.md S6.

  * Even if it loaded, the original reloaded BOTH full ~273 GB models PER layer.

So this version does NOT load the full model. For a given --layer-path it:
  1. Builds the model skeleton on the META device from config (zero memory) to get
     the exact Qwen3-MoE module structure + signatures.
  2. Reads ONLY that submodule's tensors from the safetensors shards.
  3. Dequantizes each NVFP4 Linear weight to bf16 (weight-only fake-quant: the FP4
     weight precision is preserved exactly; activation FP4 is dropped) and assigns
     it into the real module.
  4. Benchmarks latency / memory / numerical-equivalence (fused vs non-fused).

This is true plain PyTorch (no vLLM / SGLang / Blackwell kernel), and loads a few
hundred MB (attention) to ~tens of GB (one MoE layer) instead of 273 GB.

NORM PLACEMENT (important for a fair comparison)
  In Qwen3 the norm is a SIBLING of the benchmarked submodule, not inside it
  (input_layernorm before self_attn; post_attention_layernorm before mlp). The
  "fused" checkpoint folds that norm's gamma into the projection weights. To keep
  the comparison apples-to-apples AND mathematically complete, this script prepends
  each side's OWN sibling norm by default (--pre-norm, on by default for the known
  fusion sites). Disable with --no-pre-norm to benchmark the bare submodule.

CAVEAT: weight-only dequant. The FP4 *weights* are reconstructed exactly, but
activation FP4 quant (input_scale) is not simulated. That isolates the fusion
effect and is plenty for a fusion latency/equivalence gate; it is NOT a full NVFP4
numerics reproduction. The dequant assumes the standard NVFP4 layout (E2M1 codes,
low-nibble-first packing, group_size=16, two-level scale). Run --self-test once to
sanity-check magnitudes; use --high-nibble-first if your export packs the other way.

Usage:
    python benchmark_rmsnorm_linear_fusion.py --dir DIR [--layer-path PATH]
    python benchmark_rmsnorm_linear_fusion.py --dir DIR --inspect --layer-path PATH
    python benchmark_rmsnorm_linear_fusion.py --dir DIR --self-test --layer-path PATH
        DIR/models/fused/      and  DIR/models/non-fused/

Requirements:
    pip install torch transformers accelerate safetensors
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEVICE = "cuda"
_DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
DTYPE = torch.bfloat16

# Shape sweep: (batch, seq_len, hidden, out). hidden comes from config at runtime.
SHAPE_SWEEP: List[Tuple[int, int, int, int]] = [
    (1,   128,  4096, 4096),
    (1,   512,  4096, 4096),
    (1,  2048,  4096, 4096),
    (8,   128,  4096, 4096),
    (8,   512,  4096, 4096),
    (8,  2048,  4096, 4096),
    (32,  128,  4096, 4096),
    (32,  512,  4096, 4096),
    (32, 2048,  4096, 4096),
]

WARMUP_ITERS    = 50
MEASURE_ITERS   = 200
NUMERICAL_ITERS = 10

# E2M1 (FP4) magnitude lookup for the 3 magnitude bits (sign handled separately).
_E2M1_MAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_NVFP4_BLOCK = 16   # group_size from the checkpoint's quantization_config


# ---------------------------------------------------------------------------
# Checkpoint reader (lazy, shard-aware) + NVFP4 dequant
# ---------------------------------------------------------------------------

class CkptReader:
    """Lazily read tensors from a sharded safetensors checkpoint by key."""

    def __init__(self, model_dir: str):
        from safetensors import safe_open  # noqa: F401  (import check)
        self.model_dir = model_dir
        self._handles: Dict[str, object] = {}
        index = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index) as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            # Single / unindexed: scan every shard and union their keys.
            self.weight_map = {}
            for path in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
                for k in self._handle(os.path.basename(path)).keys():
                    self.weight_map[k] = os.path.basename(path)
        self.keys = set(self.weight_map)

    def _handle(self, shard: str):
        from safetensors import safe_open
        if shard not in self._handles:
            self._handles[shard] = safe_open(
                os.path.join(self.model_dir, shard), framework="pt", device="cpu"
            )
        return self._handles[shard]

    def has(self, key: str) -> bool:
        return key in self.keys

    def get(self, key: str) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_tensor(key)


def dequant_nvfp4(
    weight_u8: torch.Tensor,
    weight_scale_f8: torch.Tensor,
    weight_scale_2: torch.Tensor,
    high_nibble_first: bool = False,
) -> torch.Tensor:
    """Reconstruct a bf16 weight [out, in] from NVFP4 packed storage.

        weight_u8        uint8     [out, in/2]   two E2M1 codes per byte
        weight_scale_f8  fp8_e4m3  [out, in/16]  per-block scale
        weight_scale_2   fp32      scalar        global scale
    """
    out, in_half = weight_u8.shape
    wu = weight_u8.to(torch.int32)
    lo = wu & 0xF
    hi = (wu >> 4) & 0xF

    codes = torch.empty(out, in_half * 2, dtype=torch.int32)
    if high_nibble_first:
        codes[:, 0::2], codes[:, 1::2] = hi, lo
    else:
        codes[:, 0::2], codes[:, 1::2] = lo, hi

    lut = torch.tensor(_E2M1_MAG, dtype=torch.float32)
    sign = torch.where((codes & 0x8) > 0, -1.0, 1.0)
    vals = sign * lut[codes & 0x7]                      # [out, in], float32

    scale = weight_scale_f8.float().repeat_interleave(_NVFP4_BLOCK, dim=1)  # [out, in]
    w = vals * scale * float(weight_scale_2.float())
    return w.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Meta-skeleton model + layer-scoped weight loading
# ---------------------------------------------------------------------------

def _build_meta_model(model_dir: str):
    """Build the model skeleton on the meta device (no memory) and return
    (meta_model, config). Used only for structure / module signatures."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from accelerate import init_empty_weights

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    model = model.to(torch.bfloat16)
    model.eval()
    return model, config


def _get_nested_attr(obj, dot_path: str):
    for part in dot_path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _sibling_norm_name(layer_path: str) -> Optional[str]:
    """The norm that feeds the benchmarked submodule (Qwen3 convention)."""
    if layer_path.endswith("self_attn"):
        return "input_layernorm"
    if layer_path.endswith("mlp"):
        return "post_attention_layernorm"
    return None


def _load_param(reader: CkptReader, full_key: str, high_nibble_first: bool) -> torch.Tensor:
    """Load one parameter, dequantizing if it is stored as NVFP4."""
    base = full_key[:-7] if full_key.endswith(".weight") else None
    if base is not None and reader.has(base + ".weight_scale"):
        return dequant_nvfp4(
            reader.get(full_key),
            reader.get(base + ".weight_scale"),
            reader.get(base + ".weight_scale_2"),
            high_nibble_first=high_nibble_first,
        )
    if reader.has(full_key):
        return reader.get(full_key).to(torch.bfloat16)
    raise KeyError(f"Missing in checkpoint (dense and NVFP4 both absent): {full_key}")


def _materialize(module: nn.Module, prefix: str, reader: CkptReader,
                 high_nibble_first: bool) -> nn.Module:
    """Fill a meta module's parameters from the checkpoint under `prefix`."""
    state = {}
    missing = []
    for name, _ in module.named_parameters():
        full = f"{prefix}.{name}"
        try:
            state[name] = _load_param(reader, full, high_nibble_first)
        except KeyError as e:
            missing.append(str(e))
    if missing:
        raise RuntimeError("Could not materialize module:\n  " + "\n  ".join(missing))
    module.load_state_dict(state, strict=False, assign=True)
    return module


def _build_rotary(config, meta_model, device):
    """Instantiate a real rotary embedding (meta model's has meta inv_freq)."""
    rcls = type(getattr(meta_model.model, "rotary_emb"))
    for kwargs in ({"config": config, "device": device}, {"config": config}):
        try:
            return rcls(**kwargs).to(device)
        except Exception:  # noqa: BLE001
            continue
    return None  # runner falls back to manual RoPE


def load_side(model_dir: str, layer_path: str, pre_norm: bool, high_nibble_first: bool,
              meta_model, config):
    """Load one checkpoint's benchmarked submodule (+ optional sibling norm)."""
    reader = CkptReader(model_dir)
    is_attn = layer_path.endswith("self_attn")

    submodule = _get_nested_attr(meta_model, layer_path)
    submodule = _materialize(submodule, layer_path, reader, high_nibble_first)

    norm = None
    if pre_norm:
        nname = _sibling_norm_name(layer_path)
        if nname is not None:
            parent_path = layer_path.rsplit(".", 1)[0]
            norm = _get_nested_attr(meta_model, f"{parent_path}.{nname}")
            norm = _materialize(norm, f"{parent_path}.{nname}", reader, high_nibble_first)

    rotary = _build_rotary(config, meta_model, "cpu") if is_attn else None
    return _ModuleRunner(submodule, is_attn, config, rotary, norm)


# ---------------------------------------------------------------------------
# Module driver: accept bare hidden_states, return bare hidden_states
# ---------------------------------------------------------------------------

class _ModuleRunner(nn.Module):
    def __init__(self, module, is_attn, config, rotary=None, pre_norm=None):
        super().__init__()
        self.module = module
        self.is_attn = is_attn
        self.config = config
        self.rotary = rotary
        self.pre_norm = pre_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_norm is not None:
            x = self.pre_norm(x)
        out = self._call_attn(x) if self.is_attn else self.module(x)
        if isinstance(out, tuple):
            out = out[0]
        return out

    def _position_embeddings(self, x):
        bsz, seq = x.shape[0], x.shape[1]
        pos = torch.arange(seq, device=x.device).unsqueeze(0).expand(bsz, -1)
        if self.rotary is not None:
            try:
                return self.rotary(x, pos), pos
            except Exception:  # noqa: BLE001
                pass
        # Manual RoPE fallback (default Qwen rope, no scaling).
        cfg = self.config
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        base = getattr(cfg, "rope_theta", 10000.0)
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim))
        freqs = pos[..., None].float() * inv
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos().to(x.dtype), emb.sin().to(x.dtype)), pos

    def _call_attn(self, x):
        pos_emb, pos = self._position_embeddings(x)
        try:
            return self.module(x, position_embeddings=pos_emb,
                               attention_mask=None, position_ids=pos)
        except TypeError:
            try:
                return self.module(x, position_embeddings=pos_emb)
            except TypeError:
                return self.module(x)


# ---------------------------------------------------------------------------
# Fusion mode: stock (input_layernorm + q/k/v_proj) vs repo fused RMSNorm+QKV
# ---------------------------------------------------------------------------
# This is the actual "RMSNorm+Linear fusion" measurement. The two-checkpoint
# comparison above runs both sides through STOCK modules, so it only validates
# the fold numerically (speedup ~1.0). To see the fusion's runtime benefit we
# compare, ON THE SAME (dequantized) weights, the stock norm->q/k/v path against
# the repo's fused module (src/fused_forward.py) built via src/weight_transform.
#
# Variants: V3 (512-thread CUDA kernel, recommended), V1 (256-thread kernel),
# V2 (pure-PyTorch side-stream, no custom kernel -> the "plain PyTorch" variant).
# V1/V3 JIT-compile the CUDA kernel on import (needs nvcc / CUDA toolkit).

class _StockQKV(nn.Module):
    """Baseline: input_layernorm(x) -> q/k/v_proj, concatenated [q|k|v]."""

    def __init__(self, norm, q, k, v):
        super().__init__()
        self.norm, self.q, self.k, self.v = norm, q, k, v

    def forward(self, x):
        h = self.norm(x)
        return torch.cat([self.q(h), self.k(h), self.v(h)], dim=-1)


class _FusedQKV(nn.Module):
    """Repo fused RMSNorm+combined-QKV module; output concatenated [q|k|v]."""

    def __init__(self, fused_module):
        super().__init__()
        self.fused = fused_module

    def forward(self, x):
        parts = self.fused(x)            # [q, k, v]
        return torch.cat(parts, dim=-1)


def _build_fusion_pair(model_dir, layer_path, variant, high_nibble_first, meta, config):
    """Materialize one decoder layer's norm+QKV and return (fused, stock) runners."""
    from src.weight_transform import transform_qwen3_layer
    from src.fused_forward import (
        FusedRMSNormCombinedLinearV1,
        FusedRMSNormCombinedLinearV2,
        FusedRMSNormCombinedLinearV3,
    )
    variant_cls = {"V1": FusedRMSNormCombinedLinearV1,
                   "V2": FusedRMSNormCombinedLinearV2,
                   "V3": FusedRMSNormCombinedLinearV3}[variant]

    reader = CkptReader(model_dir)
    parent_path = layer_path.rsplit(".", 1)[0]              # model.layers.N
    decoder = _get_nested_attr(meta, parent_path)

    # Materialize input_layernorm + self_attn (q/k/v needed) in place.
    _materialize(decoder.input_layernorm, f"{parent_path}.input_layernorm",
                 reader, high_nibble_first)
    _materialize(decoder.self_attn, f"{parent_path}.self_attn",
                 reader, high_nibble_first)

    # Stock baseline.
    a = decoder.self_attn
    stock = _StockQKV(decoder.input_layernorm, a.q_proj, a.k_proj, a.v_proj)

    # Fused: absorb gamma into combined QKV, wrap in the chosen kernel variant.
    W, b, splits, h, eps = transform_qwen3_layer(decoder)["attn_qkv"]
    # Qwen3 q/k/v have no bias -> b is None. The V1/V3 CUDA kernels require a
    # bias Tensor (they fold it in); pass zeros (additive identity) so they run.
    if b is None:
        b = torch.zeros(W.size(0), dtype=W.dtype, device=W.device)
    fused_mod = variant_cls(W, b, splits, h, eps)
    fused = _FusedQKV(fused_mod)
    return fused, stock


def run_fusion_benchmark(base_dir, layer_path, variant, fusion_src,
                         high_nibble_first) -> List[ShapeResult]:
    if not layer_path.endswith("self_attn"):
        raise SystemExit("--fusion-variant requires a self_attn --layer-path "
                         "(the repo only fuses RMSNorm+QKV).")
    model_dir = os.path.join(base_dir, "models", fusion_src)
    meta, config = _build_meta_model(model_dir)
    hidden_dim = int(config.hidden_size)
    print(f"  FUSION mode: stock(norm+QKV) vs {variant}  src={fusion_src}  "
          f"hidden={hidden_dim}  layer={layer_path}")

    print(f"  Building fused/{variant} + stock from dequantized weights ...")
    fused, stock = _build_fusion_pair(model_dir, layer_path, variant,
                                      high_nibble_first, meta, config)
    fused = fused.to(DEVICE).eval()
    stock = stock.to(DEVICE).eval()

    results = []
    for (batch, seq_len, _, _) in SHAPE_SWEEP:
        hidden = hidden_dim
        print(f"\n{'='*60}\nShape: batch={batch}, seq={seq_len}, hidden={hidden}\n{'='*60}")
        x = torch.randn(batch, seq_len, hidden, device=DEVICE, dtype=DTYPE)
        r = ShapeResult(batch=batch, seq_len=seq_len, hidden=hidden, out_dim=hidden)

        print("  Measuring latency (stock)...")
        r.nonfused_latencies = measure_latency(stock, x)
        print(f"  Measuring latency (fused/{variant})...")
        r.fused_latencies = measure_latency(fused, x)
        print("  Measuring peak memory...")
        r.nonfused_peak_mem_mb = measure_peak_memory(stock, x)
        r.fused_peak_mem_mb = measure_peak_memory(fused, x)
        print("  Measuring numerical equivalence...")
        r.max_abs_diff, r.cosine_sim, r.kl_divergence = \
            measure_numerical_equivalence(fused, stock, x)

        print(f"\n  Latency (median ms):  fused={r.fused_median_ms:.3f}  stock={r.nonfused_median_ms:.3f}  speedup={r.speedup:.2f}x")
        print(f"  Throughput (tok/s):   fused={r.fused_throughput:,.0f}  stock={r.nonfused_throughput:,.0f}")
        print(f"  Peak mem (MB):        fused={r.fused_peak_mem_mb:.1f}  stock={r.nonfused_peak_mem_mb:.1f}")
        print(f"  Numerical equivalence: max|diff|={r.max_abs_diff:.6f}  cos={r.cosine_sim:.6f}  KL={r.kl_divergence:.6f}")

        del x
        gc.collect(); torch.cuda.empty_cache()
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Inspect / self-test
# ---------------------------------------------------------------------------

def inspect_checkpoints(base_dir: str, layer_path: str) -> None:
    for sub in ("non-fused", "fused"):
        model_dir = os.path.join(base_dir, "models", sub)
        print(f"\n{'='*70}\n{sub.upper()}  ({model_dir})\n{'='*70}")
        meta, config = _build_meta_model(model_dir)
        print(f"  model_type={config.model_type}  hidden={config.hidden_size}")
        module = _get_nested_attr(meta, layer_path)
        print(f"  module @ {layer_path}: {type(module).__name__}")
        print(module)
        nname = _sibling_norm_name(layer_path)
        if nname:
            parent = _get_nested_attr(meta, layer_path.rsplit(".", 1)[0])
            print(f"  sibling norm '{nname}': {type(getattr(parent, nname, None)).__name__}")
        reader = CkptReader(model_dir)
        sample = sorted(k for k in reader.keys if k.startswith(layer_path + "."))[:16]
        print("  checkpoint keys (sample):")
        for k in sample:
            print(f"    {k}")


def self_test(base_dir: str, layer_path: str) -> None:
    """Dequant one weight both nibble orders; print stats to sanity-check."""
    sub = "non-fused"
    reader = CkptReader(os.path.join(base_dir, "models", sub))
    cand = [k for k in reader.keys
            if k.startswith(layer_path + ".") and k.endswith(".weight")
            and reader.has(k[:-7] + ".weight_scale")]
    if not cand:
        print(f"No NVFP4 weights under {layer_path} in {sub}."); return
    key = sorted(cand)[0]
    base = key[:-7]
    wu = reader.get(key); ws = reader.get(base + ".weight_scale"); w2 = reader.get(base + ".weight_scale_2")
    print(f"self-test on {key}")
    print(f"  packed weight {tuple(wu.shape)} {wu.dtype} | scale {tuple(ws.shape)} {ws.dtype} | scale_2 {float(w2.float()):.6g}")
    for hnf in (False, True):
        w = dequant_nvfp4(wu, ws, w2, high_nibble_first=hnf).float()
        nz = (w != 0).float().mean().item()
        print(f"  nibble={'high' if hnf else 'low'}-first  shape={tuple(w.shape)} "
              f"absmean={w.abs().mean():.5f} max={w.abs().max():.4f} nonzero={nz*100:.1f}%")
    print("  -> pick the order whose absmean/max look like normal bf16 weights "
          "(~1e-2..1e-1); pass --high-nibble-first if that's the better one.")


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------

@dataclass
class ShapeResult:
    batch: int
    seq_len: int
    hidden: int
    out_dim: int
    fused_latencies: List[float] = field(default_factory=list)
    nonfused_latencies: List[float] = field(default_factory=list)
    fused_peak_mem_mb: float = 0.0
    nonfused_peak_mem_mb: float = 0.0
    max_abs_diff: float = 0.0
    cosine_sim: float = 0.0
    kl_divergence: float = 0.0

    @property
    def fused_median_ms(self):
        return statistics.median(self.fused_latencies) if self.fused_latencies else float("nan")

    @property
    def nonfused_median_ms(self):
        return statistics.median(self.nonfused_latencies) if self.nonfused_latencies else float("nan")

    @property
    def fused_p99_ms(self):
        return _percentile(self.fused_latencies, 99)

    @property
    def nonfused_p99_ms(self):
        return _percentile(self.nonfused_latencies, 99)

    @property
    def speedup(self):
        return float("nan") if self.fused_median_ms == 0 else self.nonfused_median_ms / self.fused_median_ms

    @property
    def fused_throughput(self):
        return (self.batch * self.seq_len) / (self.fused_median_ms / 1000.0)

    @property
    def nonfused_throughput(self):
        return (self.batch * self.seq_len) / (self.nonfused_median_ms / 1000.0)


def _percentile(data, pct):
    if not data:
        return float("nan")
    s = sorted(data)
    return s[min(int(len(s) * pct / 100), len(s) - 1)]


def _sync_time(fn, *args):
    start = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return time.perf_counter() - start


def measure_latency(model, x, warmup=WARMUP_ITERS, measure=MEASURE_ITERS):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()
        return [_sync_time(model, x) * 1000.0 for _ in range(measure)]


def measure_peak_memory(model, x):
    model.eval()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2


def measure_numerical_equivalence(fused, nonfused, x, n_iters=NUMERICAL_ITERS):
    fused.eval(); nonfused.eval()
    max_diffs, cosines, kls = [], [], []
    with torch.no_grad():
        for _ in range(n_iters):
            out_f = fused(x).float()
            out_nf = nonfused(x).float()
            max_diffs.append((out_f - out_nf).abs().max().item())
            f_flat = out_f.view(out_f.size(0), -1)
            nf_flat = out_nf.view(out_nf.size(0), -1)
            cosines.append(F.cosine_similarity(f_flat, nf_flat, dim=1).mean().item())
            p = F.softmax(out_f, dim=-1).clamp(min=1e-10)
            q = F.softmax(out_nf, dim=-1).clamp(min=1e-10)
            kls.append((p * (p / q).log()).sum(dim=-1).mean().item())
    return statistics.mean(max_diffs), statistics.mean(cosines), statistics.mean(kls)


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def run_benchmark(base_dir, layer_path, pre_norm, high_nibble_first) -> List[ShapeResult]:
    # One meta skeleton drives module structure for both checkpoints.
    meta, config = _build_meta_model(os.path.join(base_dir, "models", "non-fused"))
    hidden_dim = int(config.hidden_size)
    print(f"  hidden_dim={hidden_dim} (config.hidden_size)  layer={layer_path}  pre_norm={pre_norm}")

    print("  Loading non-fused submodule (dequant NVFP4 -> bf16) ...")
    nonfused = load_side(os.path.join(base_dir, "models", "non-fused"),
                         layer_path, pre_norm, high_nibble_first, meta, config)
    nonfused = nonfused.to(DEVICE).eval()

    # Re-build meta for the fused side (assign=True consumed the first skeleton).
    meta_f, config_f = _build_meta_model(os.path.join(base_dir, "models", "fused"))
    print("  Loading fused submodule (dequant NVFP4 -> bf16) ...")
    fused = load_side(os.path.join(base_dir, "models", "fused"),
                      layer_path, pre_norm, high_nibble_first, meta_f, config_f)
    fused = fused.to(DEVICE).eval()

    results = []
    for (batch, seq_len, _, _) in SHAPE_SWEEP:
        hidden = hidden_dim
        print(f"\n{'='*60}\nShape: batch={batch}, seq={seq_len}, hidden={hidden}\n{'='*60}")
        x = torch.randn(batch, seq_len, hidden, device=DEVICE, dtype=DTYPE)
        r = ShapeResult(batch=batch, seq_len=seq_len, hidden=hidden, out_dim=hidden)

        print("  Measuring latency (non-fused)...")
        r.nonfused_latencies = measure_latency(nonfused, x)
        print("  Measuring latency (fused)...")
        r.fused_latencies = measure_latency(fused, x)
        print("  Measuring peak memory...")
        r.nonfused_peak_mem_mb = measure_peak_memory(nonfused, x)
        r.fused_peak_mem_mb = measure_peak_memory(fused, x)
        print("  Measuring numerical equivalence...")
        r.max_abs_diff, r.cosine_sim, r.kl_divergence = \
            measure_numerical_equivalence(fused, nonfused, x)

        print(f"\n  Latency (median ms):  fused={r.fused_median_ms:.3f}  non-fused={r.nonfused_median_ms:.3f}  speedup={r.speedup:.2f}x")
        print(f"  Latency (p99 ms):     fused={r.fused_p99_ms:.3f}  non-fused={r.nonfused_p99_ms:.3f}")
        print(f"  Throughput (tok/s):   fused={r.fused_throughput:,.0f}  non-fused={r.nonfused_throughput:,.0f}")
        print(f"  Peak mem (MB):        fused={r.fused_peak_mem_mb:.1f}  non-fused={r.nonfused_peak_mem_mb:.1f}")
        print(f"  Numerical equivalence: max|diff|={r.max_abs_diff:.6f}  cos={r.cosine_sim:.6f}  KL={r.kl_divergence:.6f}")

        del x
        gc.collect(); torch.cuda.empty_cache()
        results.append(r)
    return results


def print_summary_table(results):
    header = (f"{'batch':>5} {'seq':>5} {'hidden':>7} {'fused_med':>10} {'nf_med':>10} "
              f"{'speedup':>8} {'fused_p99':>10} {'nf_p99':>10} {'fused_mem':>10} "
              f"{'nf_mem':>10} {'cos_sim':>9} {'kl_div':>9}")
    print(f"\n{'='*len(header)}\nSUMMARY TABLE\n{'='*len(header)}\n{header}\n{'-'*len(header)}")
    for r in results:
        print(f"{r.batch:>5} {r.seq_len:>5} {r.hidden:>7} {r.fused_median_ms:>10.3f} "
              f"{r.nonfused_median_ms:>10.3f} {r.speedup:>7.2f}x {r.fused_p99_ms:>10.3f} "
              f"{r.nonfused_p99_ms:>10.3f} {r.fused_peak_mem_mb:>10.1f} {r.nonfused_peak_mem_mb:>10.1f} "
              f"{r.cosine_sim:>9.6f} {r.kl_divergence:>9.6f}")
    print(f"{'='*len(header)}")


def save_csv(results, path="benchmark_results.csv"):
    import csv
    fields = ["batch", "seq_len", "hidden", "out_dim", "fused_median_ms", "nonfused_median_ms",
              "speedup", "fused_p99_ms", "nonfused_p99_ms", "fused_throughput", "nonfused_throughput",
              "fused_peak_mem_mb", "nonfused_peak_mem_mb", "max_abs_diff", "cosine_sim", "kl_divergence"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in results:
            w.writerow({
                "batch": r.batch, "seq_len": r.seq_len, "hidden": r.hidden, "out_dim": r.out_dim,
                "fused_median_ms": r.fused_median_ms, "nonfused_median_ms": r.nonfused_median_ms,
                "speedup": r.speedup, "fused_p99_ms": r.fused_p99_ms, "nonfused_p99_ms": r.nonfused_p99_ms,
                "fused_throughput": r.fused_throughput, "nonfused_throughput": r.nonfused_throughput,
                "fused_peak_mem_mb": r.fused_peak_mem_mb, "nonfused_peak_mem_mb": r.nonfused_peak_mem_mb,
                "max_abs_diff": r.max_abs_diff, "cosine_sim": r.cosine_sim, "kl_divergence": r.kl_divergence,
            })
    print(f"\nResults saved to: {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Benchmark RMSNorm+Linear fusion vs non-fused (NVFP4 Qwen3-MoE, layer-scoped).")
    p.add_argument("--dir", required=True, help="Base dir with models/fused/ and models/non-fused/.")
    p.add_argument("--layer-path", default="model.layers.0.self_attn",
                   help="Submodule to benchmark (default: model.layers.0.self_attn).")
    p.add_argument("--dtype", choices=list(_DTYPE_MAP), default="bf16",
                   help="Activation dtype into the layers (default: bf16).")
    p.add_argument("--pre-norm", dest="pre_norm", action="store_true", default=True,
                   help="Prepend each side's sibling norm (default: on for known fusion sites).")
    p.add_argument("--no-pre-norm", dest="pre_norm", action="store_false",
                   help="Benchmark the bare submodule without its sibling norm.")
    p.add_argument("--high-nibble-first", action="store_true",
                   help="FP4 packing: high nibble is the first element (see --self-test).")
    p.add_argument("--fusion-variant", choices=["V1", "V2", "V3"], default=None,
                   help="Run FUSION mode: stock(norm+QKV) vs repo fused kernel on the "
                        "SAME weights. V3=512t CUDA kernel (rec), V1=256t, V2=pure-PyTorch. "
                        "Requires a self_attn --layer-path. Without this flag, the default "
                        "two-checkpoint (fused-vs-non-fused) comparison runs.")
    p.add_argument("--fusion-src", choices=["non-fused", "fused"], default="non-fused",
                   help="Which checkpoint's weights to source for FUSION mode (default: non-fused).")
    p.add_argument("--inspect", action="store_true",
                   help="Print structure + checkpoint keys for both sides and exit.")
    p.add_argument("--self-test", action="store_true",
                   help="Dequant one weight both nibble orders, print stats, and exit.")
    args = p.parse_args()

    DTYPE = _DTYPE_MAP[args.dtype]

    if args.inspect:
        inspect_checkpoints(args.dir, args.layer_path); sys.exit(0)
    if args.self_test:
        self_test(args.dir, args.layer_path); sys.exit(0)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run this benchmark.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}  CUDA: {torch.version.cuda}")
    print(f"Base dir: {args.dir}  Layer: {args.layer_path}  dtype={args.dtype}  "
          f"pre_norm={args.pre_norm}  high_nibble_first={args.high_nibble_first}")
    print(f"Warmup: {WARMUP_ITERS}  Measure: {MEASURE_ITERS}")

    if args.fusion_variant:
        results = run_fusion_benchmark(args.dir, args.layer_path, args.fusion_variant,
                                       args.fusion_src, args.high_nibble_first)
    else:
        results = run_benchmark(args.dir, args.layer_path, args.pre_norm, args.high_nibble_first)
    print_summary_table(results)
    save_csv(results)
