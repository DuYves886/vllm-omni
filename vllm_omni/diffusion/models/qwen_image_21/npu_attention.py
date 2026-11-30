# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from functools import cache

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl, _maybe_reshape_attn_mask
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload_strategy
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)
CACHED_FIA = "qwen21_cached_fia"


def cached_fia_enabled() -> bool:
    config = get_current_diffusion_config_or_none()
    if config is None:
        return False
    enabled = config.extras.get(CACHED_FIA, False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{CACHED_FIA} must be a boolean")
    if not enabled or not current_omni_platform.is_npu():
        return False
    parallel = config.parallel_config
    return (
        config.enforce_eager
        and config.diffusion_attention_schedule is None
        and config.diffusion_kv_cache_dtype in (None, "auto", "float")
        and config.diffusion_kv_mode == DiffusionKVCacheMode.DENSE_LEGACY
        and parallel.ulysses_degree == 2
        and parallel.ulysses_mode == "strict"
        and parallel.tensor_parallel_size == 1
        and parallel.ring_degree == 1
        and parallel.allgather_degree == 1
        and parallel.cfg_parallel_size == 1
        and not parallel.use_hsdp
        and not parallel.ulysses_overlap_chunks
    )


@cache
def _fia_scale_arg() -> str | None:
    # torch_npu registers FIA with either spelling depending on the installed version.
    op = getattr(torch.ops.npu, "npu_fused_infer_attention_score", None)
    if op is not None:
        args = {arg.name for arg in op.default._schema.arguments}
        for name in ("scale", "scale_value"):
            if name in args:
                logger.info("Using Qwen-Image-2.1 cached FIA for eligible Ulysses SP2 attention calls.")
                return name
    logger.warning_once("Qwen-Image-2.1 cached FIA is unavailable in this torch_npu build. Using SDPA.")
    return None


def _npu_fusion_attention(query, key, value, attn_metadata, softmax_scale, inner_precise: int):
    """BSND FlashAttention via torch_npu. True in the source mask means keep."""
    import torch_npu

    if query.shape[2] != key.shape[2]:
        raise RuntimeError(f"fusion attention expects equal heads, got {query.shape[2]} and {key.shape[2]}")
    atten_mask = None
    sparse_mode = 0
    source = attn_metadata.attn_mask if attn_metadata is not None else None
    if source is not None:
        keep = _maybe_reshape_attn_mask(query, key, source, mask_mode="full_qk")
        if keep is None:
            keep = source
        atten_mask = (~keep.to(device=query.device, dtype=torch.bool)).contiguous()
        sparse_mode = 1
    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        head_num=query.shape[2],
        input_layout="BSND",
        atten_mask=atten_mask,
        scale=float(softmax_scale),
        keep_prob=1.0,
        inner_precise=inner_precise,
        sparse_mode=sparse_mode,
    )[0]


class QwenImage21SDPAImpl(SDPAImpl):
    """Model-local NPU defaults, inside shared Attention parallel dispatch."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args: object,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            softmax_scale,
            causal,
            num_kv_heads,
            prefix,
            backend_kwargs,
            **extra_impl_args,
        )
        config = get_current_diffusion_config_or_none()
        self.auto_npu_fusion = (
            config is not None
            and config.enforce_eager
            and config.parallel_config.tensor_parallel_size == 1
            and config.parallel_config.sequence_parallel_size == 1
            and resolve_offload_strategy(config) == OffloadStrategy.NONE
        )

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is not None
            and attn_metadata.extra.get(CACHED_FIA)
            and attn_metadata.attn_mask is None
            and attn_metadata.packed_padding is None
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.ndim == key.ndim == 4
            and query.shape[0] == key.shape[0] == 1
            and query.shape[2:] == key.shape[2:] == (16, 128)
            and key.shape == value.shape
            and 0 < query.shape[1] < key.shape[1]
            and not self.causal
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            scale_arg = _fia_scale_arg()
            if scale_arg is not None:
                # Ulysses has already exchanged the target and prepended the local prefix heads.
                return torch.ops.npu.npu_fused_infer_attention_score.default(
                    query.contiguous(),
                    key.contiguous(),
                    value.contiguous(),
                    num_heads=16,
                    num_key_value_heads=16,
                    input_layout="BSND",
                    sparse_mode=0,
                    inner_precise=0,
                    **{scale_arg: self.softmax_scale},
                )[0]
        if (
            self.auto_npu_fusion
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape[0] == 1
            and query.shape[2] == key.shape[2] == value.shape[2]
            and attn_metadata is None
            and not self.causal
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return _npu_fusion_attention(
                query,
                key,
                value,
                None,
                self.softmax_scale,
                int(os.environ.get("QWEN21_FUSION_PRECISE", "0")),
            )
        return super().forward_npu(query, key, value, attn_metadata)
