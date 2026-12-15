# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""GDP ReplaySSM caching only the layer's BF16 projection inputs.

Uses the same caller-owned ring metadata and early-flush contract as
``checkpointing_ssu``. New-token projection and causal convolution remain in
the model, as they do for Mamba2. Only historical K/V and gates are recomputed.
"""

import functools

import torch

from ..api_logging import flashinfer_api
from ..jit.mamba.checkpointing_gdp import gen_checkpointing_gdp_module
from ..trace.templates.checkpointing_gdp import (
    checkpointing_gdp_trace,
    gdp_replayssm_materialize_trace,
)


@functools.cache
def _module(n: int, window: int, tokens: int):
    return gen_checkpointing_gdp_module(n, window, tokens).build_and_load()


def _prepare(
    hidden_cache: torch.Tensor,
    ring_start: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    hidden: torch.Tensor | None,
    gathered: torch.Tensor,
    cu: torch.Tensor | None,
    materialize: bool,
    pad: int,
    n: int,
    window: int,
    tokens: int,
    history_slot_indices: torch.Tensor | None,
) -> None:
    _module(n, window, tokens).prepare(
        hidden_cache,
        ring_start,
        counts,
        slots,
        hidden,
        gathered,
        cu,
        materialize,
        pad,
        history_slot_indices,
    )


# The shared utils.register_custom_op is intentionally a no-op in this
# checkout. Use real ops only while compiling; eager/graph capture keeps the
# low-overhead direct native call used by checkpointing_ssu.
_prepare_op = torch.library.custom_op(
    "flashinfer::checkpointing_gdp_prepare",
    _prepare,
    mutates_args=("hidden_cache", "gathered"),
)


@torch.library.register_fake("flashinfer::checkpointing_gdp_prepare")
def _prepare_fake(
    hidden_cache: torch.Tensor,
    ring_start: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    hidden: torch.Tensor | None,
    gathered: torch.Tensor,
    cu: torch.Tensor | None,
    materialize: bool,
    pad: int,
    n: int,
    window: int,
    tokens: int,
    history_slot_indices: torch.Tensor | None,
) -> None:
    pass


def _run(
    state: torch.Tensor,
    hidden_cache: torch.Tensor,
    ring_start: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    gathered: torch.Tensor,
    projected_kv: torch.Tensor,
    projected_ab: torch.Tensor,
    convolved: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    out: torch.Tensor | None,
    cu: torch.Tensor | None,
    dst: torch.Tensor | None,
    clamp: float,
    pad: int,
    n: int,
    window: int,
    tokens: int,
    logical_window: int,
    history_slot_indices: torch.Tensor | None,
    canonical_context: torch.Tensor | None,
) -> None:
    _module(n, window, tokens).run(
        state,
        hidden_cache,
        ring_start,
        counts,
        slots,
        gathered,
        projected_kv,
        projected_ab,
        convolved,
        conv_weight,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        out,
        cu,
        dst,
        clamp,
        pad,
        logical_window,
        history_slot_indices,
        canonical_context,
    )


_run_op = torch.library.custom_op(
    "flashinfer::checkpointing_gdp_run",
    _run,
    mutates_args=("state", "hidden_cache", "convolved", "out", "canonical_context"),
)


@torch.library.register_fake("flashinfer::checkpointing_gdp_run")
def _run_fake(
    state: torch.Tensor,
    hidden_cache: torch.Tensor,
    ring_start: torch.Tensor,
    counts: torch.Tensor,
    slots: torch.Tensor,
    gathered: torch.Tensor,
    projected_kv: torch.Tensor,
    projected_ab: torch.Tensor,
    convolved: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    out: torch.Tensor | None,
    cu: torch.Tensor | None,
    dst: torch.Tensor | None,
    clamp: float,
    pad: int,
    n: int,
    window: int,
    tokens: int,
    logical_window: int,
    history_slot_indices: torch.Tensor | None,
    canonical_context: torch.Tensor | None,
) -> None:
    pass


def allocate_checkpointing_gdp_scratch(
    batch_size: int,
    hidden_size: int,
    num_heads: int,
    num_householder: int = 3,
    max_window: int = 16,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate batch-sized scratch, never one projected cache per physical slot.

    Returns gathered hidden inputs, projected V/K, projected beta/decay logits,
    and convolved V/K. All are BF16. Allocate before CUDA graph capture.
    Scratch cannot be shared by simultaneous calls on different streams.
    """
    if min(batch_size, hidden_size, num_heads) <= 0:
        raise ValueError("batch_size, hidden_size, and num_heads must be positive")
    if not 1 <= num_householder <= 4 or not 1 <= max_window <= 16:
        raise ValueError("require num_householder in [1, 4], max_window in [1, 16]")
    kv = num_householder * num_heads * 192
    ab = (num_householder + 1) * num_heads
    shapes = (
        (batch_size, max_window + 3, hidden_size),
        (batch_size, max_window + 3, kv),
        (batch_size, max_window + 3, ab),
        (batch_size, max_window, kv),
    )
    return tuple(torch.empty(s, dtype=torch.bfloat16, device=device) for s in shapes)


def _tensor(x, name, shape, dtype, device, inner_ndim=None):
    if x.shape != shape or x.dtype != dtype or x.device != device:
        raise ValueError(
            f"{name} must have shape {shape}, dtype {dtype}, device {device}"
        )
    if inner_ndim is None:
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    else:
        stride = 1
        for dim in range(x.ndim - 1, x.ndim - inner_ndim - 1, -1):
            if x.stride(dim) != stride:
                raise ValueError(
                    f"{name} must have dense inner {inner_ndim} dimensions"
                )
            stride *= x.size(dim)
        if x.stride(0) < stride:
            raise ValueError(f"{name} has overlapping rows")


def _validate_common(
    state,
    hidden_cache,
    starts,
    counts,
    slots,
    weight,
    conv_weight,
    A_log,
    dt_bias,
    scratch,
    n,
    materialize,
    history_slot_indices,
):
    if state.ndim != 4 or state.shape[-2:] != (64, 128) or not state.is_cuda:
        raise ValueError("state must be a CUDA FP32 [pool, heads, 64, 128] tensor")
    pool, heads = state.shape[:2]
    device = state.device
    if pool <= 0 or heads <= 0 or slots.ndim != 1 or slots.numel() == 0:
        raise ValueError("pool, heads, and batch must be positive")
    if hidden_cache.ndim != 3 or len(scratch) != 4:
        raise ValueError(
            "hidden_cache must be [pool, ring_len, hidden_size]; scratch needs four tensors"
        )
    if not 1 <= n <= 4:
        raise ValueError("num_householder must be in [1, 4]")
    batch, d = slots.numel(), hidden_cache.size(2)
    window = scratch[0].size(1) - 3
    tokens = hidden_cache.size(1) - window - 3
    if not 1 <= tokens <= window <= 16 or d <= 0:
        raise ValueError("require 1 <= T <= window <= 16 and ring_len = window + T + 3")
    kv, ab, gate = n * heads * 192, (n + 1) * heads, heads * 64
    projection = gate + kv + heads * 128 + ab
    _tensor(state, "state", (pool, heads, 64, 128), torch.float32, device, 3)
    history_pool = pool
    if history_slot_indices is not None:
        _tensor(
            history_slot_indices, "history_slot_indices", (pool,), torch.int32, device
        )
        history_pool = hidden_cache.size(0)
        if history_pool <= 0:
            raise ValueError("history pool must have at least one slot")
    _tensor(
        hidden_cache,
        "hidden_cache",
        (history_pool, window + tokens + 3, d),
        torch.bfloat16,
        device,
        2,
    )
    size = batch if materialize else pool
    _tensor(starts, "ring_start", (size,), torch.int32, device)
    _tensor(counts, "accepted counts", (size,), torch.int32, device)
    _tensor(slots, "state_batch_indices", (batch,), torch.int32, device)
    _tensor(weight, "in_proj_weight", (projection, d), torch.bfloat16, device)
    _tensor(conv_weight, "conv_weight", (kv + heads * 128, 4), torch.bfloat16, device)
    _tensor(A_log, "A_log", (heads,), torch.float32, device)
    _tensor(dt_bias, "dt_bias", (heads,), torch.float32, device)
    for x, name, shape in zip(
        scratch,
        ("hidden", "kv", "ab", "conv"),
        (
            (batch, window + 3, d),
            (batch, window + 3, kv),
            (batch, window + 3, ab),
            (batch, window, kv),
        ),
        strict=True,
    ):
        _tensor(x, f"scratch.{name}", shape, torch.bfloat16, device)
    return batch, heads, window, tokens


def _project(gathered, weight, projected_kv, projected_ab, heads, n):
    # Views of the checkpoint's packed weight, without a second weight copy.
    # Q and output-gate rows are never projected for historical tokens.
    gate, kv = heads * 64, n * heads * 192
    x = gathered.view(-1, gathered.size(-1))
    torch.mm(x, weight[gate : gate + kv].t(), out=projected_kv.view(-1, kv))
    ab = (n + 1) * heads
    torch.mm(x, weight[-ab:].t(), out=projected_ab.view(-1, ab))


@flashinfer_api(trace=checkpointing_gdp_trace)
@torch.no_grad()
def checkpointing_gdp(
    state: torch.Tensor,
    hidden_cache: torch.Tensor,
    ring_start: torch.Tensor,
    prev_num_accepted_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    in_proj_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    out: torch.Tensor,
    state_batch_indices: torch.Tensor,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    num_householder: int = 3,
    g_clamp_value: float | None = 20.0,
    pad_slot_id: int = -1,
    cu_seqlens: torch.Tensor | None = None,
    logical_window: int | None = None,
    history_slot_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native GDP ReplaySSM with an input-hidden-state ring.

    ``state`` is FP32 ``[pool,H,64,128]``. ``hidden_cache`` is BF16
    ``[pool,R,D]`` with R = max(logical_window, T) + T + 3. Like ``checkpointing_ssu``,
    per-slot int32 ``ring_start`` points to the oldest replay token and
    ``prev_num_accepted_tokens`` is the accepted count since the canonical
    checkpoint. The three preceding ring rows hold convolution left context.
    Initialize an empty sequence's state/history/metadata to zero. Importing a
    prefill checkpoint also requires its last three layer-input hidden states
    in ``hidden_cache[slot, -3:]`` (left-pad with zeros for a shorter prefix).

    ``hidden_states`` is the exact BF16 input of this layer's projection, shape
    ``[B,T,D]``. Current ``q/k/v`` are already convolved BF16 tensors of shapes
    ``[B,T,H,128]``, ``[B,T,N,H,128]``, ``[B,T,N,H,64]``; a/b are BF16
    projection logits ``[B,T,H]`` / ``[B,T,N,H]``. Q/K are not L2 normalized.
    A_log/dt_bias are FP32 [H]. Clamp (including BF16 rounding) is applied to
    both historical and current a; already-clamped current a is accepted.
    The packed weight order is NT4's [gate,V,K,Q,beta,decay], without bias.
    ``conv_weight`` is BF16 [N*H*192+H*128,4], also without bias, followed by SiLU.

    With ``cu_seqlens`` (int32 [B+1]), inputs have leading [1,total_tokens]
    instead of [B,T]. T, inferred from ring/scratch sizes, bounds each length.
    Indices are int32; padded slots and zero-length rows preserve their output.
    Slots in a call must be unique. Counts must be in [0,max(logical_window,T)].
    ``logical_window`` defaults to the scratch history capacity. Values 0 or 1
    flush accepted history every verification step while still retaining up to
    T tentative inputs for rejection. Allocate scratch with max(window,T).

    The kernel appends every tentative hidden input and publishes only the
    accepted old history when count + query_len > logical_window. It DOES NOT
    update cursors. After deciding acceptance, the caller must perform exactly
    Mamba2's update: on flush start=(start+old_count)%R, count=accepted;
    otherwise count=old_count+accepted. Rejected history is overwritten next
    time. Materialization must use these updated cursors.

    With ``history_slot_indices`` (int32 [pool]), canonical states and histories
    use separate pools. The map assigns each live state a slot in hidden_cache;
    cached checkpoints need no history allocation. Negative history entries
    are inactive. The caller owns lifetime and migration of these assignments.

    Scratch is batch-sized and caller-owned (see allocator); no K/V/gate replay
    pool is retained. The model's ordinary convolution cache remains external.
    Warm this shape before CUDA graph capture. Changing projection GEMM shapes
    can change BF16 rounding; this API does not promise bitwise model parity.
    """
    batch, heads, window, tokens = _validate_common(
        state,
        hidden_cache,
        ring_start,
        prev_num_accepted_tokens,
        state_batch_indices,
        in_proj_weight,
        conv_weight,
        A_log,
        dt_bias,
        scratch,
        num_householder,
        False,
        history_slot_indices,
    )
    logical_window = window if logical_window is None else logical_window
    if not 0 <= logical_window <= window:
        raise ValueError("logical_window must be between zero and scratch capacity")
    device = state.device
    if cu_seqlens is not None:
        _tensor(cu_seqlens, "cu_seqlens", (batch + 1,), torch.int32, device)
        leading = (1, hidden_states.size(1))
    else:
        leading = (batch, tokens)
    for x, name, tail in (
        (hidden_states, "hidden_states", (hidden_cache.size(2),)),
        (q, "q", (heads, 128)),
        (k, "k", (num_householder, heads, 128)),
        (v, "v", (num_householder, heads, 64)),
        (a, "a", (heads,)),
        (b, "b", (num_householder, heads)),
    ):
        _tensor(x, name, leading + tail, torch.bfloat16, device, len(tail))
    _tensor(out, "out", leading + (heads, 64), torch.bfloat16, device)
    clamp = 0.0 if g_clamp_value is None else float(g_clamp_value)
    if g_clamp_value is not None and not clamp > 0:
        raise ValueError("g_clamp_value must be positive or None")
    gathered, kv, ab, conv = scratch
    prepare = _prepare_op if torch.compiler.is_compiling() else _prepare
    run = _run_op if torch.compiler.is_compiling() else _run
    prepare(
        hidden_cache,
        ring_start,
        prev_num_accepted_tokens,
        state_batch_indices,
        hidden_states,
        gathered,
        cu_seqlens,
        False,
        pad_slot_id,
        num_householder,
        window,
        tokens,
        history_slot_indices,
    )
    _project(gathered, in_proj_weight, kv, ab, heads, num_householder)
    run(
        state,
        hidden_cache,
        ring_start,
        prev_num_accepted_tokens,
        state_batch_indices,
        gathered,
        kv,
        ab,
        conv,
        conv_weight,
        A_log,
        dt_bias,
        q,
        k,
        v,
        a,
        b,
        out,
        cu_seqlens,
        None,
        clamp,
        pad_slot_id,
        num_householder,
        window,
        tokens,
        logical_window,
        history_slot_indices,
        None,
    )
    return out


@flashinfer_api(trace=gdp_replayssm_materialize_trace)
@torch.no_grad()
def gdp_replayssm_materialize(
    state: torch.Tensor,
    hidden_cache: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    in_proj_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    num_householder: int = 3,
    g_clamp_value: float | None = 20.0,
    pad_slot_id: int = -1,
    history_slot_indices: torch.Tensor | None = None,
    canonical_context: torch.Tensor | None = None,
) -> None:
    """Materialize GDP prefix states, following ``replayssm_materialize``.

    Metadata is batch-sized here: src_slots/dst_slots/ring_start/prefix_len
    are int32 [B]. Negative prefix lengths or padded slots skip the row. Zero
    length copies the canonical state exactly. A destination may equal its
    source; otherwise no destination may alias another row's source, and
    destinations must be unique. Source-only slots are unchanged.

    In addition to FP32 state, publishes the preceding three hidden inputs at
    destination ring positions [-3:]. The caller resets destination cursors
    to start=0,count=0 after completion and copies ordinary convolution state
    separately, exactly as for Mamba2 prefix checkpoints. This function never
    changes ring metadata. Pool slots may have padding between them.

    For separate history pools, pass ``history_slot_indices`` and
    ``canonical_context`` (BF16 [state_pool,3,D]). Context is then written
    directly to the canonical destination; it needs no destination history slot.
    """
    batch, heads, window, tokens = _validate_common(
        state,
        hidden_cache,
        ring_start,
        replay_prefix_len,
        src_slots,
        in_proj_weight,
        conv_weight,
        A_log,
        dt_bias,
        scratch,
        num_householder,
        True,
        history_slot_indices,
    )
    _tensor(dst_slots, "dst_slots", (batch,), torch.int32, state.device)
    if canonical_context is not None:
        _tensor(
            canonical_context,
            "canonical_context",
            (state.size(0), 3, hidden_cache.size(2)),
            torch.bfloat16,
            state.device,
            2,
        )
    clamp = 0.0 if g_clamp_value is None else float(g_clamp_value)
    if g_clamp_value is not None and not clamp > 0:
        raise ValueError("g_clamp_value must be positive or None")
    gathered, kv, ab, conv = scratch
    prepare = _prepare_op if torch.compiler.is_compiling() else _prepare
    run = _run_op if torch.compiler.is_compiling() else _run
    prepare(
        hidden_cache,
        ring_start,
        replay_prefix_len,
        src_slots,
        None,
        gathered,
        None,
        True,
        pad_slot_id,
        num_householder,
        window,
        tokens,
        history_slot_indices,
    )
    _project(gathered, in_proj_weight, kv, ab, heads, num_householder)
    run(
        state,
        hidden_cache,
        ring_start,
        replay_prefix_len,
        src_slots,
        gathered,
        kv,
        ab,
        conv,
        conv_weight,
        A_log,
        dt_bias,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        dst_slots,
        clamp,
        pad_slot_id,
        num_householder,
        window,
        tokens,
        window,
        history_slot_indices,
        canonical_context,
    )
