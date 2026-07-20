"""Load the CUDA denominator extension, building via JIT if needed.

Faithful port of the Qwen3 reference src/load_cuda.py. Exposes the compiled
extension as the module-level handle ``denominator_cuda``. Kernels used by the
fused runtime path:
    denominator_cuda.rmsnorm_normalize(x_2d, raw_output, bias, h, eps)      # V1, 256 threads
    denominator_cuda.rmsnorm_normalize_512(x_2d, raw_output, bias, h, eps)  # V3, 512 threads (Welford)

HARDWARE/VERSION ASSUMPTIONS: requires an NVIDIA GPU + CUDA toolkit (will NOT
build on the Mac dev machine). Gencode targets sm_89 (Ada), sm_90 (Hopper/H100),
sm_100 (Blackwell B200), sm_120 (Blackwell consumer); sm_100/sm_120 need
CUDA >= 12.8. The build-cache dir can be overridden via the DENOMINATOR_BUILD_DIR
env var (useful for persistent caches on cluster filesystems).
"""
import os
import torch.utils.cpp_extension as ext

# Bypass CUDA version check (driver is forward-compatible with the 12.8+ toolkit)
_orig_check = ext._check_cuda_version
ext._check_cuda_version = lambda *a, **k: None

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Optional persistent build-cache dir (env-overridable per the contract).
_BUILD_DIR = os.environ.get("DENOMINATOR_BUILD_DIR")
if _BUILD_DIR:
    os.makedirs(_BUILD_DIR, exist_ok=True)

denominator_cuda = ext.load(
    name="denominator_cuda",
    sources=[
        os.path.join(_ROOT, "csrc", "denominator.cpp"),
        os.path.join(_ROOT, "csrc", "denominator_kernel.cu"),
    ],
    extra_cuda_cflags=[
        "-O3",
        "--use_fast_math",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=sm_90",
        "-gencode=arch=compute_100,code=sm_100",
        "-gencode=arch=compute_120,code=sm_120",
    ],
    extra_cflags=["-O3"],
    build_directory=_BUILD_DIR,
    verbose=False,
)

ext._check_cuda_version = _orig_check
