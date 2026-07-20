"""
Pre-compute fused RMSNorm+Linear weights for Qwen3 / Qwen3-MoE.

For RMSNorm(gamma) followed by Linear(W, b):
    RMSNorm(x) = x / rms(x) * gamma,   rms(x) = sqrt(mean(x^2) + eps)
    Linear(RMSNorm(x)) = (x / rms(x)) @ (W * gamma).T + b

So the RMSNorm scale (gamma) is absorbed into the weight:
    W_new = W * gamma     (element-wise, broadcast over the in_features dim)
    b_new = b             (RMSNorm has no beta)
and only the 1/rms(x) normalization remains at runtime.

The scaling is computed in fp32 and cast back to the original (bf16) dtype so
the column-wise multiply does not lose precision.

For Qwen3 attention the q/k/v projections share one input_layernorm, so their
gamma-absorbed weights are concatenated along dim 0 into a single combined
weight; a single (rms-divide + matmul) then replaces three (RMSNorm + Linear)
pairs and the output is split back into q/k/v via ``split_sizes``.

Qwen3's per-head q_norm / k_norm are independent and untouched.  The MoE MLP is
NOT fused (the router sits between the post-attention norm and the experts).
"""

import torch
import torch.nn as nn


def compute_fused_weights_rmsnorm(
    rms_norm,
    linear: nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """
    Compute fused weights W_new, b_new for a single RMSNorm + Linear pair.

    RMSNorm: output = x / rms(x) * gamma, where rms(x) = sqrt(mean(x^2) + eps).
    There is no mean subtraction and typically no bias.

    The fused forward computes: (x / rms(x)) @ W_new.T + b_new  where
        W_new = W * gamma   (element-wise broadcast over in_features, fp32-safe)
        b_new = b           (no beta term since RMSNorm has no bias)

    Args:
        rms_norm: RMSNorm module with weight (gamma), no bias
        linear: Linear module with weight W [out, h] and optional bias b [out]

    Returns:
        W_new: [out, h] fused weight (original dtype)
        b_new: [out] fused bias or None
        h: hidden dimension
        eps: RMSNorm epsilon
    """
    gamma = rms_norm.weight.data    # [h]
    W = linear.weight.data          # [out, h]
    orig_dtype = W.dtype
    h = gamma.shape[0]
    eps = rms_norm.eps if hasattr(rms_norm, "eps") else rms_norm.variance_epsilon

    # W_new = W * gamma (element-wise broadcast over in_features). fp32-safe:
    # compute in float32 then cast back. No centering (RMSNorm has no mean sub).
    W_new = (W.float() * gamma.float()).to(orig_dtype)

    b_new = linear.bias.data.clone() if linear.bias is not None else None

    return W_new, b_new, h, eps


def compute_fused_weights_rmsnorm_combined(
    rms_norm,
    linears: list[nn.Linear],
) -> tuple[torch.Tensor, torch.Tensor, list[int], int, float]:
    """
    Fuse one shared RMSNorm into several Linears and concatenate them.

    Concatenates the gamma-absorbed weight matrices along dim=0 so a single
    matmul replaces multiple separate projections (e.g. Q/K/V).

    Args:
        rms_norm: RMSNorm module with weight (gamma)
        linears: list of Linear modules sharing this norm

    Returns:
        W_combined: [sum(out_dims), h] fused weight (original dtype)
        b_combined: [sum(out_dims)] fused bias or None
        split_sizes: list of output dims per linear, for torch.split
        h: hidden dimension
        eps: RMSNorm epsilon
    """
    gamma = rms_norm.weight.data    # [h]
    h = gamma.shape[0]
    eps = rms_norm.eps if hasattr(rms_norm, "eps") else rms_norm.variance_epsilon
    orig_dtype = linears[0].weight.data.dtype
    gamma_f = gamma.float()

    W_parts = []
    b_parts = []
    split_sizes = []
    any_bias = any(lin.bias is not None for lin in linears)

    for linear in linears:
        W = linear.weight.data          # [out_i, h]
        # fp32-safe element-wise scale, no centering
        W_parts.append((W.float() * gamma_f).to(orig_dtype))
        split_sizes.append(W.size(0))
        if any_bias:
            if linear.bias is not None:
                b_parts.append(linear.bias.data.float())
            else:
                b_parts.append(
                    torch.zeros(W.size(0), device=W.device, dtype=torch.float32)
                )

    W_combined = torch.cat(W_parts, dim=0).contiguous()      # [sum(out_dims), h]
    b_combined = (
        torch.cat(b_parts, dim=0).to(orig_dtype).contiguous() if any_bias else None
    )

    return W_combined, b_combined, split_sizes, h, eps


# ---------------------------------------------------------------------------
# Qwen3 / Qwen3-MoE
# ---------------------------------------------------------------------------

def transform_qwen3_layer(decoder_layer) -> dict:
    """
    Compute fused combined weights for a Qwen3 / Qwen3-MoE decoder layer.

    Only fuses attention QKV:
        input_layernorm -> [self_attn.q_proj, self_attn.k_proj, self_attn.v_proj]

    The MoE MLP is NOT fused.  Qwen3-MoE routes tokens through a sparse set of
    expert FFNs after the post_attention_layernorm.  Because the router sits
    between the norm output and the experts, there is no single linear layer to
    absorb the norm into.

    Qwen3 also applies per-head QK norms (self_attn.q_norm / self_attn.k_norm)
    AFTER the projections.  These operate on the projected output, not on the
    residual stream, so they are independent of this fusion and left untouched.

    Args:
        decoder_layer: a Qwen3DecoderLayer / Qwen3MoeDecoderLayer instance

    Returns:
        dict with key "attn_qkv" mapping to
        (W_combined, b_combined, split_sizes, h, eps)
    """
    attn = decoder_layer.self_attn
    norm = decoder_layer.input_layernorm

    qkv_linears = [attn.q_proj, attn.k_proj, attn.v_proj]
    return {"attn_qkv": compute_fused_weights_rmsnorm_combined(norm, qkv_linears)}


def restore_qkv_from_combined(
    W_combined: torch.Tensor,
    split_sizes: list[int],
    gamma: torch.Tensor,
) -> list[torch.Tensor]:
    """
    Invert the QKV fusion: split the combined weight and divide gamma back out.

    Used by the correctness tests to round-trip
    ``compute_fused_weights_rmsnorm_combined``.  Returns the recovered
    [W_q, W_k, W_v] in fp32 (the caller may cast back to the original dtype).

    Args:
        W_combined: [sum(split_sizes), h] fused weight
        split_sizes: per-projection out_features in [q, k, v] order
        gamma: the RMSNorm gamma that was absorbed (shape [h])

    Returns:
        [W_q, W_k, W_v]  where each = W_combined_part / gamma
        (gamma broadcast over the in_features dim)
    """
    if sum(split_sizes) != W_combined.shape[0]:
        raise ValueError(
            f"split_sizes sum {sum(split_sizes)} != W_combined rows "
            f"{W_combined.shape[0]}"
        )

    gamma_f = gamma.float()
    parts = torch.split(W_combined.float(), split_sizes, dim=0)
    return [part / gamma_f for part in parts]
