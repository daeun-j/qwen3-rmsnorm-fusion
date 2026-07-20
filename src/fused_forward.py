"""
Fused (RMSNorm-divide + combined QKV Linear) forward modules for Qwen3.

The gamma scale of input_layernorm is absorbed into W_combined offline (see
weight_transform.py), so the only RMSNorm work left at runtime is dividing by
rms(x) = sqrt(mean(x^2) + eps) over the hidden dim.

Three variants, identical constructor signature
(W_combined, b_combined, split_sizes, h, eps) and identical list[Tensor]
([q, k, v]) return:

  V1: one F.linear, then the custom CUDA kernel
      denominator_cuda.rmsnorm_normalize (256-thread, in-place normalize of the
      raw matmul output, folds in b_combined), then torch.split.
  V3: same as V1 but denominator_cuda.rmsnorm_normalize_512 (512-thread Welford).
  V2: OPTIONAL pure-PyTorch + side-CUDA-stream variant (no custom kernel),
      adapted from the Kimi reference ops/fused_rmsnorm_linear.py.  Computes the
      rms denominator on a side CUDA stream concurrently with the matmul, then
      divides and splits.  Best for Blackwell / kernel-less environments; falls
      back gracefully to plain PyTorch on CPU.
"""

import os
import torch
import torch.nn.functional as F

from src.load_cuda import denominator_cuda

# Optional NVTX annotations for Nsight profiling
_USE_NVTX = os.environ.get("FUSED_LN_NVTX", "0") == "1"


def _nvtx_range(name):
    """Context manager for NVTX range annotation (no-op if disabled)."""
    if _USE_NVTX:
        return torch.cuda.nvtx.range(name)
    return _NullContext()


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class FusedRMSNormCombinedLinearV1(torch.nn.Module):
    """
    V1: Fused RMSNorm + combined Linear projections (256-thread CUDA kernel).

    Replaces multiple RMSNorm+Linear pairs that share the same norm (Q/K/V) with
    a single matmul + single normalize-kernel call.  Returns a list of tensors
    split along the output dimension.
    """

    def __init__(self, W_combined: torch.Tensor, b_combined: torch.Tensor,
                 split_sizes: list[int], h: int, eps: float):
        super().__init__()
        self.register_buffer("W_combined", W_combined)
        if b_combined is not None:
            self.register_buffer("b_combined", b_combined)
        else:
            self.b_combined = None
        self.split_sizes = split_sizes
        self.h = h
        self.eps = eps

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        with _nvtx_range("FusedRMSNormCombinedLinear_V1"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))

            raw_output = F.linear(x_2d, self.W_combined)
            denominator_cuda.rmsnorm_normalize(
                x_2d, raw_output, self.b_combined, self.h, self.eps
            )

            # Split along output dim and make contiguous (split on dim=-1 of a
            # row-major 2D tensor produces non-contiguous views).
            parts = torch.split(raw_output, self.split_sizes, dim=-1)
            batch_shape = orig_shape[:-1]
            return [p.contiguous().reshape(*batch_shape, p.size(-1)) for p in parts]


class FusedRMSNormCombinedLinearV3(torch.nn.Module):
    """
    V3: Fused RMSNorm + combined Linear projections (512-thread Welford kernel).
    """

    def __init__(self, W_combined: torch.Tensor, b_combined: torch.Tensor,
                 split_sizes: list[int], h: int, eps: float):
        super().__init__()
        self.register_buffer("W_combined", W_combined)
        if b_combined is not None:
            self.register_buffer("b_combined", b_combined)
        else:
            self.b_combined = None
        self.split_sizes = split_sizes
        self.h = h
        self.eps = eps

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        with _nvtx_range("FusedRMSNormCombinedLinear_V3"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))

            raw_output = F.linear(x_2d, self.W_combined)
            denominator_cuda.rmsnorm_normalize_512(
                x_2d, raw_output, self.b_combined, self.h, self.eps
            )

            parts = torch.split(raw_output, self.split_sizes, dim=-1)
            batch_shape = orig_shape[:-1]
            return [p.contiguous().reshape(*batch_shape, p.size(-1)) for p in parts]


class FusedRMSNormCombinedLinearV2(torch.nn.Module):
    """
    V2: Fused RMSNorm + combined Linear projections, pure-PyTorch with a
    concurrent CUDA side stream (no custom kernel).

    Adapted from the Kimi reference ops/fused_rmsnorm_linear.py: the rms
    denominator runs on a side stream while the combined matmul runs on the
    default stream, hiding the cheap reduction behind the matmul.  Both read
    x_2d (no write conflict -> safe concurrency).  On CPU (no CUDA) it degrades
    to a straight PyTorch computation so it stays usable in correctness tests on
    machines without a GPU.

    Timeline:
      Default stream | ========== matmul (x @ W_combined.T) ==========\\
      Side stream    | === rms reduction ===\\                         ||
                     |                       || sync ------------------//
                     |                       --> out = raw / rms (+bias) -> split
    """

    def __init__(self, W_combined: torch.Tensor, b_combined: torch.Tensor,
                 split_sizes: list[int], h: int, eps: float):
        super().__init__()
        self.register_buffer("W_combined", W_combined)
        if b_combined is not None:
            self.register_buffer("b_combined", b_combined)
        else:
            self.b_combined = None
        self.split_sizes = split_sizes
        self.h = h
        self.eps = eps
        # Lazily-created persistent side stream (only meaningful on CUDA).
        self._side_stream = None

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        with _nvtx_range("FusedRMSNormCombinedLinear_V2"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))

            if x_2d.is_cuda:
                if self._side_stream is None:
                    self._side_stream = torch.cuda.Stream()

                # Default stream: matmul (enqueued, runs asynchronously).
                with _nvtx_range("matmul"):
                    raw = F.linear(x_2d, self.W_combined)

                # Side stream: RMS denominator (concurrent with the matmul).
                with torch.cuda.stream(self._side_stream):
                    with _nvtx_range("rms_reduction"):
                        rms = torch.sqrt(
                            x_2d.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
                            + self.eps
                        ).to(x_2d.dtype)            # [T, 1]

                # Sync: default stream waits for the rms result.
                torch.cuda.current_stream().wait_stream(self._side_stream)
            else:
                raw = F.linear(x_2d, self.W_combined)
                rms = torch.sqrt(
                    x_2d.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
                    + self.eps
                ).to(x_2d.dtype)

            with _nvtx_range("apply_norm"):
                out = raw / rms
                if self.b_combined is not None:
                    out = out + self.b_combined

            parts = torch.split(out, self.split_sizes, dim=-1)
            batch_shape = orig_shape[:-1]
            return [p.contiguous().reshape(*batch_shape, p.size(-1)) for p in parts]
