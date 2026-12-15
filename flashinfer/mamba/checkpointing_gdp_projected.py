# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Native GDP replay with bounded post-convolution input history."""

import torch

from ..api_logging import flashinfer_api
from ..trace.templates.checkpointing_gdp import (
    projected_gdp_trace,
    projected_gdp_materialize_trace,
    projected_gdp_grouped_materialize_trace,
)
from .checkpointing_gdp import _module, _tensor


def _run_projected(
    state: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    decay_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    out: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    cu: torch.Tensor | None,
    dst: torch.Tensor | None,
    history_slots: torch.Tensor | None,
    logical_window: int,
    pad: int,
    n: int,
    capacity: int,
    tokens: int,
    commit_first_token: bool,
) -> None:
    _module(n, capacity, tokens).projected(
        state,
        key_cache,
        value_cache,
        decay_cache,
        beta_cache,
        starts,
        counts,
        slots,
        q,
        k,
        v,
        a,
        b,
        out,
        A_log,
        dt_bias,
        cu,
        dst,
        history_slots,
        logical_window,
        pad,
        commit_first_token,
    )


_projected_op = torch.library.custom_op(
    "flashinfer::checkpointing_gdp_projected",
    _run_projected,
    mutates_args=(
        "state",
        "key_cache",
        "value_cache",
        "decay_cache",
        "beta_cache",
        "out",
    ),
)


@torch.library.register_fake("flashinfer::checkpointing_gdp_projected")
def _projected_fake(*args, **kwargs):
    pass


def _validate(state, caches, starts, counts, slots, history_slots, materialize):
    if not state.is_cuda or state.ndim != 4 or state.shape[-2:] != (64, 128):
        raise ValueError("GDP requires CUDA FP32 state [pool,heads,64,128]")
    pool, h = state.shape[:2]
    if len(caches) != 4 or slots.ndim != 1 or slots.numel() == 0:
        raise ValueError("GDP requires four replay caches and a nonempty batch")
    kc, vc, gc, bc = caches
    if kc.ndim != 5:
        raise ValueError("key cache must be [history_pool,heads,ring,householder,128]")
    hist, _, ring, n, _ = kc.shape
    if hist <= 0 or ring <= 0 or not 1 <= n <= 4:
        raise ValueError("Invalid GDP history dimensions")
    if vc.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("value_cache must contain BF16 raw V or FP32 corrections")
    device = state.device
    _tensor(state, "state", (pool, h, 64, 128), torch.float32, device, 3)
    for value, name, shape, dtype in (
        (kc, "key_cache", (hist, h, ring, n, 128), torch.bfloat16),
        (vc, "value_cache", (hist, h, ring, n, 64), vc.dtype),
        (gc, "decay_cache", (hist, h, ring), torch.float32),
        (bc, "beta_cache", (hist, h, ring, n), torch.float32),
    ):
        _tensor(value, name, shape, dtype, device, len(shape) - 1)
    if history_slots is None:
        if hist != pool:
            raise ValueError("A separate history pool requires history_slot_indices")
    else:
        _tensor(history_slots, "history_slot_indices", (pool,), torch.int32, device)
    batch = slots.numel()
    _tensor(slots, "state_batch_indices", (batch,), torch.int32, device)
    rows = batch if materialize else pool
    _tensor(starts, "ring_start", (rows,), torch.int32, device)
    _tensor(counts, "accepted counts", (rows,), torch.int32, device)
    return batch, h, n, ring


@flashinfer_api(trace=projected_gdp_trace)
@torch.no_grad()
def checkpointing_gdp_projected(
    state,
    caches,
    ring_start,
    prev_num_accepted_tokens,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    state_batch_indices,
    out,
    *,
    logical_window=16,
    max_query_len=1,
    cu_seqlens=None,
    history_slot_indices=None,
    pad_slot_id=-1,
    commit_first_token=False,
):
    """Replay accepted GDP inputs, then verify a tentative token window.

    Current q/k/v are post-convolution BF16, with unnormalized keys/queries.
    Shapes are [B,T,H,128], [B,T,N,H,128], [B,T,N,H,64]. With int32 cu_seqlens
    [B+1], their leading dimensions are [1,total_tokens] and max_query_len
    bounds each row. a/b are BF16 decay/update logits; apply the model's decay
    clamp to a before this call, as for CAKE. A_log/dt_bias are FP32 [H].

    BF16 value history stores raw V. FP32 value history stores the exact
    correction ``beta * (V - state @ normalized_K)`` computed at verification,
    using state after decay and any preceding Householder updates.
    Replay then skips state-key dot products and applies identical FP32 FMAs.
    This requires unchanged FP32 canonical state and keys until history retires;
    bootstrap/refit must reset history counts. Rejected suffixes are never read.
    The value-cache dtype selects the representation for all calls.

    Caches are (K,V or correction,decay,beta), in head-major shapes [P,H,R,N,128],
    [P,H,R,N,64], [P,H,R], [P,H,R,N]. K is raw BF16; gates are FP32.
    R >= logical_window + T; logical windows zero and one are supported.
    With an int32 [state_pool] history_slot_indices map, P only needs to cover
    live requests. Canonical state and cached prefixes remain in the separate
    FP32 state pool [state_pool,H,64,128]. Padding and zero-length rows skip.

    Cursors are caller-owned: on count+query_length>logical_window, the kernel
    commits only old accepted history, and the caller advances start by count
    and sets count=accepted after sampling. Otherwise add accepted to count.
    With commit_first_token=True (window 0 only), the first current token
    is also committed. The caller must guarantee at least one accepted token
    per nonempty row, advance start by count+1, and set count=accepted-1.
    Empty/padded rows leave their state and cursors unchanged.
    Rejected tokens are overwritten next time. One CTA owns each request/head;
    its history reads finish before any potentially overlapping window writes.
    """
    batch, h, n, ring = _validate(
        state,
        caches,
        ring_start,
        prev_num_accepted_tokens,
        state_batch_indices,
        history_slot_indices,
        False,
    )
    if commit_first_token and logical_window != 0:
        raise ValueError("first-token commit requires logical_window=0")
    tokens = max_query_len if cu_seqlens is not None else q.size(1)
    if (
        not 1 <= tokens <= 16
        or not 0 <= logical_window <= 16
        or ring < logical_window + tokens
    ):
        raise ValueError("Require T in [1,16], window in [0,16], ring >= window+T")
    leading = (1, q.size(1)) if cu_seqlens is not None else (batch, tokens)
    device = state.device
    if cu_seqlens is not None:
        _tensor(cu_seqlens, "cu_seqlens", (batch + 1,), torch.int32, device)
    for value, name, tail in (
        (q, "q", (h, 128)),
        (k, "k", (n, h, 128)),
        (v, "v", (n, h, 64)),
        (a, "a", (h,)),
        (b, "b", (n, h)),
    ):
        _tensor(value, name, leading + tail, torch.bfloat16, device, len(tail))
    _tensor(out, "out", leading + (h, 64), torch.bfloat16, device)
    _tensor(A_log, "A_log", (h,), torch.float32, device)
    _tensor(dt_bias, "dt_bias", (h,), torch.float32, device)
    run = _projected_op if torch.compiler.is_compiling() else _run_projected
    run(
        state,
        *caches,
        ring_start,
        prev_num_accepted_tokens,
        state_batch_indices,
        q,
        k,
        v,
        a,
        b,
        out,
        A_log,
        dt_bias,
        cu_seqlens,
        None,
        history_slot_indices,
        logical_window,
        pad_slot_id,
        n,
        max(logical_window, tokens),
        tokens,
        commit_first_token,
    )
    return out


@flashinfer_api(trace=projected_gdp_materialize_trace)
@torch.no_grad()
def gdp_replayssm_materialize_projected(
    state,
    caches,
    src_slots,
    dst_slots,
    ring_start,
    replay_prefix_len,
    *,
    history_slot_indices=None,
    pad_slot_id=-1,
):
    """Publish accepted GDP prefixes; cached destinations require no history.

    Metadata is int32 [B]; negative prefix lengths or padded slots are skipped.
    A zero length copies canonical state. Destinations must be unique and may
    alias their own source, never another row's source. The caller copies
    convolution context separately and resets destination cursors to zero.
    """
    batch, _, n, ring = _validate(
        state,
        caches,
        ring_start,
        replay_prefix_len,
        src_slots,
        history_slot_indices,
        True,
    )
    _tensor(dst_slots, "dst_slots", (batch,), torch.int32, state.device)
    run = _projected_op if torch.compiler.is_compiling() else _run_projected
    run(
        state,
        *caches,
        ring_start,
        replay_prefix_len,
        src_slots,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dst_slots,
        history_slot_indices,
        min(ring, 16),
        pad_slot_id,
        n,
        min(ring, 16),
        1,
        False,
    )


def _run_projected_grouped(
    pointers: torch.Tensor,
    slot_strides: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    active_request_indices: torch.Tensor,
    history_slot_indices: torch.Tensor | None,
    dependency_inputs: list[torch.Tensor],
    dependency_outputs: list[torch.Tensor],
    num_heads: int,
    num_householder: int,
    ring_buffer_len: int,
    state_pool_size: int,
    history_pool_size: int,
    pad_slot_id: int,
) -> None:
    _module(num_householder, min(ring_buffer_len, 16), 1).projected_grouped(
        pointers,
        slot_strides,
        src_slots,
        dst_slots,
        ring_start,
        replay_prefix_len,
        active_request_indices,
        history_slot_indices,
        num_heads,
        ring_buffer_len,
        state_pool_size,
        history_pool_size,
        pad_slot_id,
        dependency_inputs[1].dtype == torch.float32,
    )


_projected_grouped_op = torch.library.custom_op(
    "flashinfer::gdp_replayssm_materialize_projected_grouped",
    _run_projected_grouped,
    mutates_args=("dependency_outputs",),
)


@torch.library.register_fake("flashinfer::gdp_replayssm_materialize_projected_grouped")
def _projected_grouped_fake(*args, **kwargs):
    pass


@flashinfer_api(trace=projected_gdp_grouped_materialize_trace)
@torch.no_grad()
def gdp_replayssm_materialize_projected_grouped(
    pointers,
    slot_strides,
    src_slots,
    dst_slots,
    ring_start,
    replay_prefix_len,
    active_request_indices,
    *,
    num_heads,
    num_householder,
    ring_buffer_len,
    state_pool_size,
    history_pool_size,
    dependency_inputs,
    dependency_outputs,
    history_slot_indices=None,
    pad_slot_id=-1,
):
    """Publish GDP prefixes across layers using a compacted request plan.

    Like Mamba2 materialization, pointer tables keep each layer's storage in
    place. ``pointers`` and ``slot_strides`` are contiguous CUDA int64 [L,5]
    tables; columns are FP32 state, BF16 K, BF16 V (or FP32 correction),
    FP32 decay and FP32 beta. All layers must use the same value-history dtype.
    Strides count elements per outer slot. Inner layouts match
    :func:`gdp_replayssm_materialize_projected`; all layers share dimensions
    and one physical-to-history map. Backing allocations must remain alive.

    CUDA int32 src/dst tables are [L,B], dense within rows, with optional row
    padding. Starts/counts and active indices are contiguous int32 [B]. Active
    indices contain unique physical request rows followed by -1; inactive or
    stale plan rows are never consumed. The caller slices all plans to the
    current batch, not the largest previously executed batch. Destinations
    must be unique within a layer and cannot alias another row's source.

    ``dependency_outputs`` contains L state tensors. ``dependency_inputs``
    contains the four history tensors per layer, in layer-major column order.
    These anchors expose indirect reads/writes to torch.compile and tracing.
    Only canonical state is modified; callers own convolution/cursor updates.
    """
    if not pointers.is_cuda or pointers.ndim != 2 or pointers.shape[1] != 5:
        raise ValueError("pointers must be CUDA int64 [layers,5]")
    if src_slots.ndim != 2:
        raise ValueError("src_slots must have shape [layers,batch]")
    layers, batch = pointers.shape[0], src_slots.shape[1]
    if (
        layers < 1
        or min(num_heads, ring_buffer_len, state_pool_size, history_pool_size) < 1
    ):
        raise ValueError("GDP materialization dimensions must be positive")
    if not 1 <= num_householder <= 4 or ring_buffer_len > 32:
        raise ValueError("Require Householder count in [1,4] and ring length <= 32")
    device = pointers.device
    _tensor(pointers, "pointers", (layers, 5), torch.int64, device)
    _tensor(slot_strides, "slot_strides", (layers, 5), torch.int64, device)
    for value, name in ((src_slots, "src_slots"), (dst_slots, "dst_slots")):
        _tensor(value, name, (layers, batch), torch.int32, device, 1)
    for value, name in (
        (ring_start, "ring_start"),
        (replay_prefix_len, "replay_prefix_len"),
        (active_request_indices, "active_request_indices"),
    ):
        _tensor(value, name, (batch,), torch.int32, device)
    if history_slot_indices is None:
        if history_pool_size != state_pool_size:
            raise ValueError("A separate history pool requires history_slot_indices")
    else:
        _tensor(
            history_slot_indices,
            "history_slot_indices",
            (state_pool_size,),
            torch.int32,
            device,
        )
    if len(dependency_outputs) != layers or len(dependency_inputs) != layers * 4:
        raise ValueError(
            "Provide one state and four history dependency tensors per layer"
        )
    value_dtype = dependency_inputs[1].dtype
    if value_dtype not in (torch.bfloat16, torch.float32) or any(
        dependency_inputs[layer * 4 + 1].dtype != value_dtype for layer in range(layers)
    ):
        raise ValueError("All GDP layers must share a BF16 or FP32 value-history dtype")
    if any(
        value.device != device for value in (*dependency_inputs, *dependency_outputs)
    ):
        raise ValueError("All dependency tensors must be on the pointer table's device")
    if batch == 0:
        return
    run = (
        _projected_grouped_op
        if torch.compiler.is_compiling()
        else _run_projected_grouped
    )
    run(
        pointers,
        slot_strides,
        src_slots,
        dst_slots,
        ring_start,
        replay_prefix_len,
        active_request_indices,
        history_slot_indices,
        dependency_inputs,
        dependency_outputs,
        num_heads,
        num_householder,
        ring_buffer_len,
        state_pool_size,
        history_pool_size,
        pad_slot_id,
    )
