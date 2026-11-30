# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.qwen_image_21 import npu_attention

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["on", "off", "sp1", "sp4", "compile", "tp", "uaa", "overlap", "string"])
def test_cached_fia_opt_in(case, monkeypatch):
    monkeypatch.setattr(npu_attention.current_omni_platform, "is_npu", lambda: True)
    parallel = DiffusionParallelConfig(
        ulysses_degree={"sp1": 1, "sp4": 4}.get(case, 2), tensor_parallel_size=2 if case == "tp" else 1
    )
    if case == "uaa":
        parallel.ulysses_mode = "advanced_uaa"
    if case == "overlap":
        parallel.ulysses_overlap_chunks = 2
    config = OmniDiffusionConfig(enforce_eager=case != "compile", parallel_config=parallel)
    if case != "off":
        config.extras[npu_attention.CACHED_FIA] = "false" if case == "string" else True
    with set_current_diffusion_config(config):
        if case == "string":
            with pytest.raises(ValueError, match="must be a boolean"):
                npu_attention.cached_fia_enabled()
        else:
            assert npu_attention.cached_fia_enabled() is (case == "on")


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["cached", "disabled", "uncond", "masked", "prefill"])
def test_transformer_marks_only_opted_in_conditional_decode(monkeypatch, case):
    from vllm_omni.diffusion.models.qwen_image_21 import qwen_image_21_transformer as transformer

    class RecordingAttention(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.attention = npu_attention.QwenImage21SDPAImpl(2, 32, 32**-0.5)
            self.metadata = None

        def forward(self, q, k, v, metadata):
            self.metadata = metadata
            return q

    monkeypatch.setattr("vllm.distributed.parallel_state.get_tp_group", lambda: Mock(rank_in_group=0, world_size=1))
    monkeypatch.setattr(transformer, "Attention", RecordingAttention)
    monkeypatch.setattr(transformer, "cached_fia_enabled", lambda: case != "disabled")
    layer = transformer.QwenImage21Attention(dim=64, heads=2, dim_head=32)
    # The vLLM loader normally prepares the projection kernels after reading weights.
    for linear in (layer.to_qkv, layer.to_out):
        linear.quant_method.process_weights_after_loading(linear)
    branch = "uncond" if case == "uncond" else "cond"
    prefix = torch.zeros(1, 3, 2, 32)
    cache = {branch: {"key": prefix, "value": prefix}}
    meta = AttentionMetadata(attn_mask=torch.ones(1, 5, dtype=torch.bool)) if case == "masked" else None
    freqs = torch.ones(2, 16, dtype=torch.complex64)
    with torch.inference_mode():
        layer(
            torch.zeros(1, 2, 64),
            freqs,
            attn_metadata=meta,
            kv_cache=cache,
            cache_branch=branch,
            cache_write_len=1 if case == "prefill" else None,
            sp_prefix_len=1 if case == "prefill" else 0,
            sp_decode=case != "prefill",
        )
    actual = layer.attn.metadata
    assert bool(actual.extra.get(npu_attention.CACHED_FIA)) is (case == "cached")
    assert actual.joint_query.shape[1] == (1 if case == "prefill" else 0)


@pytest.mark.cpu
@pytest.mark.parametrize("case", ["cached", "prefill", "masked", "uncached", "batch", "fp32", "grad", "missing_op"])
def test_cached_fia_local_dispatch(monkeypatch, case):
    heads, dim = 16, 128
    q = torch.zeros(
        2 if case == "batch" else 1, 5, heads, dim, dtype=torch.float32 if case == "fp32" else torch.bfloat16
    )
    k = q if case == "uncached" else q.repeat(1, 2, 1, 1)
    meta = AttentionMetadata(extra={npu_attention.CACHED_FIA: True})
    if case == "masked":
        meta.attn_mask = torch.ones(q.shape[1], k.shape[1], dtype=torch.bool)
    if case == "prefill":
        meta = AttentionMetadata()
    fallback = Mock(return_value=q)
    op = Mock()
    op.default.return_value = (q, torch.empty(0))
    monkeypatch.setattr(torch.ops.npu, "npu_fused_infer_attention_score", op, raising=False)
    monkeypatch.setattr(npu_attention, "_fia_scale_arg", lambda: None if case == "missing_op" else "scale")
    monkeypatch.setattr(SDPAImpl, "forward_npu", fallback)
    impl = npu_attention.QwenImage21SDPAImpl(32, dim, dim**-0.5)
    with torch.set_grad_enabled(case == "grad"):
        assert impl.forward_npu(q, k, k, meta) is q
    if case == "cached":
        op.default.assert_called_once_with(
            q,
            k,
            k,
            num_heads=heads,
            num_key_value_heads=heads,
            input_layout="BSND",
            sparse_mode=0,
            inner_precise=0,
            scale=dim**-0.5,
        )
        fallback.assert_not_called()
    else:
        fallback.assert_called_once()
        op.default.assert_not_called()


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_cached_fia_matches_dense_reference():
    pytest.importorskip("torch_npu")
    assert npu_attention._fia_scale_arg() is not None
    torch.manual_seed(42)
    with torch.inference_mode():
        q = torch.randn(1, 64, 16, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn(1, 81, 16, 128, device="npu", dtype=q.dtype)
        v = torch.randn_like(k)
        metadata = AttentionMetadata(extra={npu_attention.CACHED_FIA: True})
        impl = npu_attention.QwenImage21SDPAImpl(32, 128, 128**-0.5)
        out = impl.forward_npu(q, k, v, metadata)
        qh, kh, vh = (x.cpu().float().transpose(1, 2) for x in (q, k, v))
        expected = ((qh @ kh.transpose(-1, -2)) * impl.softmax_scale).softmax(-1) @ vh
        torch.testing.assert_close(out.cpu().float(), expected.transpose(1, 2), rtol=0.02, atol=0.01)
