"""Numerical and CUDA graph coverage of SDSA's token-sparse MQA core."""

import pytest
import torch

from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="token-sparse MQA requires SM10x",
)


@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("interleaved", [False, True])
@torch.inference_mode()
def test_token_sparse_mqa_reference_and_graph(top_k, dtype, interleaved):
    torch.manual_seed(42)
    rows, heads, dim, pool_size = 5, 4, 256, top_k * 3
    q = torch.randn(rows, heads, dim, device="cuda").to(dtype)
    pool = torch.randn(pool_size, 2, 1, 1, dim, device="cuda").to(dtype)
    k, v = pool.unbind(1)
    if not interleaved:
        k, v = k.contiguous(), v.contiguous()
    lengths = torch.tensor(
        [1, 17, 129, top_k - 3, top_k], device="cuda", dtype=torch.int32
    )
    # K and V have independent indices. Padding is deliberately invalid.
    indices = (
        torch.stack(
            [torch.randperm(pool_size, device="cuda")[:top_k] for _ in range(rows * 2)]
        )
        .reshape(rows, 2, top_k)
        .int()
    )
    indices.masked_fill_(
        torch.arange(top_k, device="cuda")[None, None] >= lengths[:, None, None], -1
    )
    out = torch.empty(q.shape, device="cuda", dtype=torch.bfloat16)
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        rows, heads, torch.cuda.get_device_properties(0).multi_processor_count
    )
    counters = torch.zeros(counter_bytes, dtype=torch.uint8, device="cuda")

    def run():
        return trtllm_batch_decode_with_kv_cache(
            q,
            (k, v),
            workspace,
            indices,
            lengths,
            top_k,
            bmm1_scale=dim**-0.5,
            bmm2_scale=1.0,
            out=out,
            backend="trtllm-gen",
            uses_shared_paged_kv_idx=False,
            multi_ctas_kv_counter_buffer=counters,
            sparse_top_k=top_k,
        )

    def check():
        expected = torch.stack(
            [
                (
                    (q[row].float() @ k.float()[indices[row, 0, :length], 0, 0].T)
                    * dim**-0.5
                ).softmax(-1)
                @ v.float()[indices[row, 1, :length], 0, 0]
                for row, length in enumerate(lengths.tolist())
            ]
        )
        torch.testing.assert_close(
            out.float(),
            expected,
            rtol=0.04,
            atol=0.03 if dtype == torch.float8_e4m3fn else 0.008,
        )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Replay must use changed device inputs, not captured selection values.
    q.copy_(-q.float())
    indices[:2, :, :1].add_(1).remainder_(pool_size)
    out.fill_(float("nan"))
    graph.replay()
    check()


@pytest.mark.parametrize(
    "extra",
    [
        {"sparse_top_k": -4},
        {"q_len_per_req": 2},
        {"uses_shared_paged_kv_idx": True},
        {"bf16q_fp8kv_transform_mode": "separate_kv"},
        {"cp_world": 2},
        {"causal_seqlens_kv_global": torch.tensor([1], dtype=torch.int32)},
    ],
)
def test_token_sparse_rejects_incompatible_modes(extra):
    query = torch.empty(1, 4, 256, device="cuda", dtype=torch.bfloat16)
    cache = torch.empty(4, 2, 1, 1, 256, device="cuda", dtype=query.dtype)
    kwargs = dict(
        sparse_top_k=512, uses_shared_paged_kv_idx=False, backend="trtllm-gen"
    )
    kwargs.update(extra)
    with pytest.raises(ValueError, match="sparse_top_k"):
        trtllm_batch_decode_with_kv_cache(
            query,
            cache,
            torch.empty(0, device="cuda", dtype=torch.uint8),
            torch.zeros(1, 2, 512, device="cuda", dtype=torch.int32),
            torch.ones(1, device="cuda", dtype=torch.int32),
            512,
            **kwargs,
        )
