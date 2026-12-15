# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Hidden-input GDP replay against independent projection/conv/recurrence."""

import math

import pytest
import torch
import torch.nn.functional as F
from flashinfer.mamba.checkpointing_gdp import (
    allocate_checkpointing_gdp_scratch,
    checkpointing_gdp,
    gdp_replayssm_materialize,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def inputs(context, hidden, weight, conv, heads, n):
    """Ordinary model path: one full projection, FP32 convolution, BF16 SiLU."""
    projected = F.linear(torch.cat((context, hidden), dim=1), weight)
    gate, kv, qdim = heads * 64, n * heads * 192, heads * 128
    raw = projected[..., gate : gate + kv + qdim].transpose(1, 2).float()
    mixed = F.silu(F.conv1d(raw, conv.float().unsqueeze(1), groups=kv + qdim)).to(
        torch.bfloat16
    )
    mixed = mixed.transpose(1, 2).contiguous()
    batch, tokens = hidden.shape[:2]
    v, k, q = mixed.split([n * heads * 64, n * heads * 128, heads * 128], dim=-1)
    ab = projected[:, 3:, -(n + 1) * heads :]
    return (
        q.reshape(batch, tokens, heads, 128),
        k.reshape(batch, tokens, n, heads, 128),
        v.reshape(batch, tokens, n, heads, 64),
        ab[..., n * heads :],
        ab[..., : n * heads].reshape(batch, tokens, n, heads),
    )


def clamped(a, alog, bias, clamp):
    if clamp is None:
        return a
    upper = (
        torch.log(
            torch.expm1(clamp * torch.exp(-alog)).clamp_min(
                torch.finfo(torch.float32).tiny
            )
        )
        - bias
    )
    return torch.minimum(a.float(), upper).to(a.dtype)


def reference(state, q, k, v, a, b, alog, bias, clamp):
    s = state.clone()
    q = (
        q.float()
        * torch.rsqrt(q.float().square().sum(-1, keepdim=True) + 1e-6)
        / math.sqrt(128)
    )
    k = k.float() * torch.rsqrt(k.float().square().sum(-1, keepdim=True) + 1e-6)
    decay = torch.exp(
        -torch.exp(alog) * F.softplus(clamped(a, alog, bias, clamp).float() + bias)
    )
    beta = b.float().sigmoid()
    outputs, states = [], []
    for token in range(q.size(1)):
        s = s * decay[:, token, :, None, None]
        for hh in range(k.size(2)):
            key = k[:, token, hh]
            residual = v[:, token, hh].float() - (s * key.unsqueeze(-2)).sum(-1)
            s = s + (beta[:, token, hh, :, None] * residual).unsqueeze(
                -1
            ) * key.unsqueeze(-2)
        outputs.append((s * q[:, token].unsqueeze(-2)).sum(-1).to(torch.bfloat16))
        states.append(s.clone())
    return torch.stack(outputs, dim=1), torch.stack(states, dim=1)


def setup(n=3, window=16, tokens=8, heads=2, d=64, batch=2, pool=6):
    torch.manual_seed(17)
    device = torch.device("cuda")
    bf16 = {"device": device, "dtype": torch.bfloat16}
    kv, ab = n * heads * 192, (n + 1) * heads
    weight = (
        torch.randn(heads * 64 + kv + heads * 128 + ab, d, device=device) / math.sqrt(d)
    ).to(torch.bfloat16)
    conv = (torch.randn(kv + heads * 128, 4, device=device) * 0.3).to(torch.bfloat16)
    state = torch.randn(pool, heads, 64, 128, device=device) * 0.01
    cache = torch.zeros(pool, window + tokens + 3, d, **bf16)
    starts = torch.zeros(pool, device=device, dtype=torch.int32)
    counts = torch.zeros_like(starts)
    slots = torch.tensor([2, 0, -1][:batch], device=device, dtype=torch.int32)
    alog = torch.full((heads,), -3.0, device=device)
    bias = torch.full((heads,), -1.0, device=device)
    scratch = allocate_checkpointing_gdp_scratch(
        batch, d, heads, n, window, device=device
    )
    return state, cache, starts, counts, slots, weight, conv, alog, bias, scratch


@pytest.mark.parametrize(
    "n,window,tokens",
    [
        (1, 8, 1),
        (2, 8, 8),
        (3, 8, 8),
        (3, 16, 1),
        (3, 16, 8),
        (4, 16, 8),
        (3, 0, 1),
        (3, 1, 1),
        (3, 0, 8),
        (3, 1, 8),
    ],
)
@pytest.mark.parametrize("clamp", [None, 0.05])
def test_rejection_wrap_and_materialize(n, window, tokens, clamp):
    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup(
        n, max(window, tokens), tokens
    )
    before_unowned = state[1].clone()
    context = cache.new_zeros(2, 3, 64)
    expected_state = state[slots.long()].clone()
    total = [0, 0]
    ring_len = cache.size(1)
    for step in range(40):
        hidden = torch.randn(2, tokens, 64, device="cuda", dtype=torch.bfloat16)
        q, k, v, a, b = inputs(context, hidden, weight, conv, 2, n)
        expected, states = reference(expected_state, q, k, v, a, b, alog, bias, clamp)
        old_starts, old_counts = starts.clone(), counts.clone()
        old_state = state.clone()
        out = torch.empty_like(expected)
        checkpointing_gdp(
            state,
            cache,
            starts,
            counts,
            hidden,
            q,
            k,
            v,
            a,
            b,
            alog,
            bias,
            weight,
            conv,
            out,
            slots,
            scratch,
            num_householder=n,
            g_clamp_value=clamp,
            logical_window=window,
        )
        torch.testing.assert_close(
            out.float(), expected.float(), atol=0.004, rtol=0.025
        )
        torch.testing.assert_close(starts, old_starts, rtol=0, atol=0)
        torch.testing.assert_close(counts, old_counts, rtol=0, atol=0)
        for row, slot in enumerate(slots.tolist()):
            count = int(old_counts[slot])
            flushed = count + tokens > window
            if flushed:
                torch.testing.assert_close(
                    state[slot], expected_state[row], atol=0.004, rtol=0.025
                )
            else:
                torch.testing.assert_close(state[slot], old_state[slot], atol=0, rtol=0)
            accepted = (step * 3 + row) % (tokens + 1)
            if accepted:
                expected_state[row] = states[row, accepted - 1]
                context[row] = torch.cat((context[row], hidden[row, :accepted]))[-3:]
                total[row] += accepted
            if flushed:
                starts[slot] = (old_starts[slot] + count) % ring_len
                counts[slot] = accepted
            else:
                counts[slot] = count + accepted
        if step % 7 == 6:
            dst = torch.tensor([3, 4], device="cuda", dtype=torch.int32)
            source_before = state[slots.long()].clone()
            gdp_replayssm_materialize(
                state,
                cache,
                slots,
                dst,
                starts[slots.long()].contiguous(),
                counts[slots.long()].contiguous(),
                weight,
                conv,
                alog,
                bias,
                scratch,
                num_householder=n,
                g_clamp_value=clamp,
            )
            torch.testing.assert_close(
                state[dst.long()], expected_state, atol=0.004, rtol=0.025
            )
            torch.testing.assert_close(cache[dst.long(), -3:], context, atol=0, rtol=0)
            torch.testing.assert_close(
                state[slots.long()], source_before, atol=0, rtol=0
            )
            # Resume from the prefix checkpoint in its new physical slots.
            slots.copy_(dst)
            starts[dst.long()] = 0
            counts[dst.long()] = 0
        if step % 7 == 0 and step:
            # Move live state/history/cursors, as the Mamba2 slot migration does.
            dst = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
            state[dst.long()] = state[slots.long()].clone()
            cache[dst.long()] = cache[slots.long()].clone()
            starts[dst.long()] = starts[slots.long()].clone()
            counts[dst.long()] = counts[slots.long()].clone()
            slots.copy_(dst)
    assert min(total) > ring_len // 2
    torch.testing.assert_close(state[1], before_unowned, rtol=0, atol=0)


def test_ragged_padded_zero_length_and_graph():
    n, tokens = 3, 8
    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup(
        batch=3
    )
    slots.copy_(torch.tensor([2, -1, 0], device="cuda", dtype=torch.int32))
    context = cache.new_zeros(3, 3, 64)
    hidden = torch.randn(3, tokens, 64, device="cuda", dtype=torch.bfloat16)
    q, k, v, a, b = inputs(context, hidden, weight, conv, 2, n)
    lengths = [5, 3, 0]
    cu = torch.tensor([0, 5, 8, 8], device="cuda", dtype=torch.int32)
    packed = [
        torch.cat([x[i, : lengths[i]] for i in range(3)])[None].contiguous()
        for x in (hidden, q, k, v, a, b)
    ]
    out = cache.new_full((1, 8, 2, 64), 7)

    def run():
        return checkpointing_gdp(
            state,
            cache,
            starts,
            counts,
            *packed,
            alog,
            bias,
            weight,
            conv,
            out,
            slots,
            scratch,
            cu_seqlens=cu,
        )

    expected, _ = reference(
        state[2:3],
        q[0:1, :5],
        k[0:1, :5],
        v[0:1, :5],
        a[0:1, :5],
        b[0:1, :5],
        alog,
        bias,
        20.0,
    )
    run()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.fill_(7)
    graph.replay()
    torch.testing.assert_close(
        out[:, :5].float(), expected.float(), atol=0.004, rtol=0.025
    )
    assert torch.all(out[:, 5:] == 7)
    assert torch.count_nonzero(cache[0]) == 0
    # Graph metadata is read at replay, not captured as stale host values.
    starts[2], counts[2] = 0, 3
    next_context = hidden[0:1, :3]
    next_hidden = hidden[0:1, :5].clone()
    next_inputs = inputs(next_context, next_hidden, weight, conv, 2, n)
    for dst, src in zip(packed, (next_hidden,) + next_inputs, strict=True):
        dst[:, :5].copy_(src)
    _, old_states = reference(
        state[2:3],
        q[0:1, :3],
        k[0:1, :3],
        v[0:1, :3],
        a[0:1, :3],
        b[0:1, :3],
        alog,
        bias,
        20.0,
    )
    expected, _ = reference(old_states[:, -1], *next_inputs, alog, bias, 20.0)
    graph.replay()
    torch.testing.assert_close(
        out[:, :5].float(), expected.float(), atol=0.004, rtol=0.025
    )


def test_nt4_shape_and_cake_parity(record_property):
    from flashinfer import cake_gated_delta_product_mtp

    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup(
        heads=40,
        d=5632,
        batch=1,
    )
    context = cache.new_zeros(1, 3, 5632)
    ref_state = state.clone()
    max_error = 0.0
    for _ in range(4):
        hidden = torch.randn(1, 8, 5632, device="cuda", dtype=torch.bfloat16)
        q, k, v, a, b = inputs(context, hidden, weight, conv, 40, 3)
        native, _ = cake_gated_delta_product_mtp(
            q, k, v, ref_state, slots, alog, clamped(a, alog, bias, 20.0), bias, b
        )
        out = torch.empty_like(native)
        checkpointing_gdp(
            state,
            cache,
            starts,
            counts,
            hidden,
            q,
            k,
            v,
            a,
            b,
            alog,
            bias,
            weight,
            conv,
            out,
            slots,
            scratch,
        )
        torch.testing.assert_close(out.float(), native.float(), atol=0.004, rtol=0.025)
        max_error = max(max_error, (out.float() - native.float()).abs().max().item())
        old = int(counts[2])
        if old + 8 > 16:
            starts[2] = (starts[2] + old) % cache.size(1)
            counts[2] = 8
        else:
            counts[2] += 8
        context = hidden[:, -3:].clone()
    gdp_replayssm_materialize(
        state,
        cache,
        slots,
        slots,
        starts[slots.long()].contiguous(),
        counts[slots.long()].contiguous(),
        weight,
        conv,
        alog,
        bias,
        scratch,
    )
    torch.testing.assert_close(state[2], ref_state[2], atol=0.004, rtol=0.025)
    record_property("max_output_abs_error", max_error)
    record_property(
        "state_relative_l2",
        ((state[2] - ref_state[2]).norm() / ref_state[2].norm()).item(),
    )


def test_materialize_zero_negative_and_padded_slots():
    state, cache, _, _, _, weight, conv, alog, bias, scratch = setup(batch=3)
    cache.normal_()
    src = torch.tensor([2, 0, -1], device="cuda", dtype=torch.int32)
    dst = torch.tensor([3, 4, 5], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([0, -1, 4], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([5, 0, 0], device="cuda", dtype=torch.int32)
    old_state, old_cache = state.clone(), cache.clone()
    gdp_replayssm_materialize(
        state, cache, src, dst, offsets, lengths, weight, conv, alog, bias, scratch
    )
    torch.testing.assert_close(state[3], old_state[2], atol=0, rtol=0)
    torch.testing.assert_close(cache[3, -3:], old_cache[2, 2:5], atol=0, rtol=0)
    torch.testing.assert_close(state[4:], old_state[4:], atol=0, rtol=0)
    torch.testing.assert_close(cache[4:], old_cache[4:], atol=0, rtol=0)


def test_long_history_native_cake_with_rejection_and_padded_pools():
    from flashinfer import cake_gated_delta_product_mtp

    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup()
    # Exercise slot strides rather than assuming a dense physical block pool.
    padded_state = state.new_zeros(state.size(0) * (state[0].numel() + 128))
    state_view = padded_state.as_strided(
        state.shape, (state[0].numel() + 128, 8192, 128, 1)
    )
    state_view.copy_(state)
    state = state_view
    padded_cache = cache.new_zeros(cache.size(0) * (cache[0].numel() + 32))
    cache = padded_cache.as_strided(cache.shape, (cache[0].numel() + 32, 64, 1))
    ref = torch.zeros(2 + 2 * 8, 2, 64, 128, device="cuda")
    ref[:2] = state[slots.long()]
    ref_slots = torch.arange(2, dtype=torch.int32, device="cuda")
    scatter = torch.arange(2, 18, dtype=torch.int32, device="cuda").reshape(2, 8)
    context = cache.new_zeros(2, 3, 64)
    out = cache.new_empty(2, 8, 2, 64)
    accepted_total = 0
    for step in range(1024):
        hidden = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
        q, k, v, a, b = inputs(context, hidden, weight, conv, 2, 3)
        native, _ = cake_gated_delta_product_mtp(
            q,
            k,
            v,
            ref,
            ref_slots,
            alog,
            clamped(a, alog, bias, 20.0),
            bias,
            b,
            ssm_state_indices=scatter,
            disable_state_update=False,
        )
        checkpointing_gdp(
            state,
            cache,
            starts,
            counts,
            hidden,
            q,
            k,
            v,
            a,
            b,
            alog,
            bias,
            weight,
            conv,
            out,
            slots,
            scratch,
        )
        torch.testing.assert_close(out.float(), native.float(), atol=0.004, rtol=0.025)
        for row, slot in enumerate((2, 0)):
            accepted = (step * 3 + row) % 9
            accepted_total += accepted
            if accepted:
                ref[row].copy_(ref[int(scatter[row, accepted - 1])])
                context[row] = torch.cat((context[row], hidden[row, :accepted]))[-3:]
            count = int(counts[slot])
            if count + 8 > 16:
                starts[slot] = (starts[slot] + count) % cache.size(1)
                counts[slot] = accepted
            else:
                counts[slot] += accepted
    assert accepted_total > 6000


def test_trace_includes_hidden_cache_and_projection_scratch():
    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup()
    hidden = cache.new_zeros(2, 8, 64)
    q, k, v, a, b = inputs(cache.new_zeros(2, 3, 64), hidden, weight, conv, 2, 3)
    trace = checkpointing_gdp.fi_trace(
        state=state,
        hidden_cache=cache,
        ring_start=starts,
        prev_num_accepted_tokens=counts,
        hidden_states=hidden,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=alog,
        dt_bias=bias,
        in_proj_weight=weight,
        conv_weight=conv,
        out=cache.new_empty(2, 8, 2, 64),
        state_batch_indices=slots,
        scratch=scratch,
    )
    assert "hidden_cache" in trace["inputs"]
    assert "projected_kv" in trace["inputs"]
    gdp_replayssm_materialize.fi_trace(
        state=state,
        hidden_cache=cache,
        src_slots=slots,
        dst_slots=slots,
        ring_start=starts[:2],
        replay_prefix_len=counts[:2],
        in_proj_weight=weight,
        conv_weight=conv,
        A_log=alog,
        dt_bias=bias,
        scratch=scratch,
    )


def test_reject_invalid_contract_without_launch():
    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup()
    with pytest.raises(ValueError, match="ring_len"):
        gdp_replayssm_materialize(
            state,
            cache[:, :18],
            slots,
            slots,
            starts[:2],
            counts[:2],
            weight,
            conv,
            alog,
            bias,
            scratch,
        )
    with pytest.raises(ValueError, match="dtype"):
        gdp_replayssm_materialize(
            state,
            cache,
            slots.long(),
            slots,
            starts[:2],
            counts[:2],
            weight,
            conv,
            alog,
            bias,
            scratch,
        )


def test_compile_fullgraph():
    state, cache, starts, counts, slots, weight, conv, alog, bias, scratch = setup()
    hidden = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
    q, k, v, a, b = inputs(cache.new_zeros(2, 3, 64), hidden, weight, conv, 2, 3)
    expected, _ = reference(state[slots.long()], q, k, v, a, b, alog, bias, 20.0)
    out = torch.empty_like(expected)
    compiled = torch.compile(checkpointing_gdp, fullgraph=True)
    compiled(
        state,
        cache,
        starts,
        counts,
        hidden,
        q,
        k,
        v,
        a,
        b,
        alog,
        bias,
        weight,
        conv,
        out,
        slots,
        scratch,
    )
    torch.testing.assert_close(out.float(), expected.float(), atol=0.004, rtol=0.025)


def test_partial_prefix_materialization_after_wrap_and_resume():
    state, cache, starts, counts, _, weight, conv, alog, bias, scratch = setup(batch=3)
    src = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    dst = torch.tensor([3, 4, 5], device="cuda", dtype=torch.int32)
    prefix = torch.tensor([1, 7, 16], device="cuda", dtype=torch.int32)
    context = torch.randn(3, 3, 64, device="cuda", dtype=torch.bfloat16)
    history = torch.randn(3, 16, 64, device="cuda", dtype=torch.bfloat16)
    combined = torch.cat((context, history), dim=1)
    q, k, v, a, b = inputs(context, history, weight, conv, 2, 3)
    _, states = reference(state[:3], q, k, v, a, b, alog, bias, 20.0)
    offsets = torch.tensor([25, 23, 0], device="cuda", dtype=torch.int32)
    for row in range(3):
        positions = (offsets[row] - 3 + torch.arange(19, device="cuda")) % cache.size(1)
        cache[row, positions.long()] = combined[row]
    gdp_replayssm_materialize(
        state, cache, src, dst, offsets, prefix, weight, conv, alog, bias, scratch
    )
    expected_state = torch.stack([states[i, int(prefix[i]) - 1] for i in range(3)])
    torch.testing.assert_close(state[3:], expected_state, atol=0.004, rtol=0.025)
    next_context = torch.stack(
        [combined[i, int(prefix[i]) : int(prefix[i]) + 3] for i in range(3)]
    )
    torch.testing.assert_close(cache[3:, -3:], next_context, atol=0, rtol=0)
    hidden = torch.randn(3, 8, 64, device="cuda", dtype=torch.bfloat16)
    q, k, v, a, b = inputs(next_context, hidden, weight, conv, 2, 3)
    expected, _ = reference(expected_state, q, k, v, a, b, alog, bias, 20.0)
    out = torch.empty_like(expected)
    checkpointing_gdp(
        state,
        cache,
        starts,
        counts,
        hidden,
        q,
        k,
        v,
        a,
        b,
        alog,
        bias,
        weight,
        conv,
        out,
        dst,
        scratch,
    )
    torch.testing.assert_close(out.float(), expected.float(), atol=0.004, rtol=0.025)


@pytest.mark.parametrize("window", [0, 1, 16])
def test_separate_live_history_pool_and_canonical_prefix_import(window):
    """Canonical cached slots need no history; live migration preserves rollback."""
    state, _, starts, counts, _, weight, conv, alog, bias, scratch = setup(
        n=3, window=max(window, 8), tokens=8, pool=64
    )
    ring = torch.zeros(2, max(window, 8) + 11, 64, device="cuda", dtype=torch.bfloat16)
    mapping = torch.full((64,), -1, device="cuda", dtype=torch.int32)
    slots = torch.tensor([37, 51], device="cuda", dtype=torch.int32)
    mapping[slots.long()] = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    context = ring.new_zeros(2, 3, 64)
    canonical_context = ring.new_full((64, 3, 64), 7)
    expected_state = state[slots.long()].clone()
    untouched = state[12].clone()
    for step in range(12):
        hidden = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
        q, k, v, a, b = inputs(context, hidden, weight, conv, 2, 3)
        expected, states = reference(expected_state, q, k, v, a, b, alog, bias, 0.05)
        out = torch.empty_like(expected)
        checkpointing_gdp(
            state,
            ring,
            starts,
            counts,
            hidden,
            q,
            k,
            v,
            a,
            b,
            alog,
            bias,
            weight,
            conv,
            out,
            slots,
            scratch,
            num_householder=3,
            g_clamp_value=0.05,
            logical_window=window,
            history_slot_indices=mapping,
        )
        torch.testing.assert_close(out, expected, atol=0.004, rtol=0.025)
        for row, slot in enumerate(slots.tolist()):
            accepted = [1, 8, 3, 5][(step + row) % 4]
            expected_state[row] = states[row, accepted - 1]
            context[row] = torch.cat((context[row], hidden[row, :accepted]))[-3:]
            count = int(counts[slot])
            if count + 8 > window:
                starts[slot] = (starts[slot] + count) % ring.size(1)
                counts[slot] = accepted
            else:
                counts[slot] += accepted
        # Publish into physical cache slots with no history allocation.
        dst = torch.tensor([20, 21], device="cuda", dtype=torch.int32)
        gdp_replayssm_materialize(
            state,
            ring,
            slots,
            dst,
            starts[slots.long()].contiguous(),
            counts[slots.long()].contiguous(),
            weight,
            conv,
            alog,
            bias,
            scratch,
            num_householder=3,
            g_clamp_value=0.05,
            history_slot_indices=mapping,
            canonical_context=canonical_context,
        )
        torch.testing.assert_close(
            state[dst.long()], expected_state, atol=0.004, rtol=0.025
        )
        torch.testing.assert_close(
            canonical_context[dst.long()], context, atol=0, rtol=0
        )
        assert torch.all(mapping[dst.long()] == -1)
        if step % 3 == 2:
            # Resume the canonical prefix in different physical slots. Reuse
            # only these requests' two live history slots, independent of length.
            live = torch.tensor([30, 31], device="cuda", dtype=torch.int32)
            state[live.long()] = state[dst.long()]
            mapping[slots.long()] = -1
            mapping[live.long()] = torch.tensor(
                [1, 0], device="cuda", dtype=torch.int32
            )
            slots.copy_(live)
            ring.fill_(float("nan"))
            ring[mapping[live.long()].long(), -3:] = canonical_context[dst.long()]
            starts[live.long()] = 0
            counts[live.long()] = 0
    torch.testing.assert_close(state[12], untouched, atol=0, rtol=0)


@pytest.mark.parametrize(
    "n,window,commit_first",
    [
        (n, w, False)
        for n, w in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 8), (3, 16), (4, 16)]
    ]
    + [(n, 0, True) for n in (1, 2, 3, 4)],
)
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float32])
def test_projected_history_rejection_wrap_and_prefix(
    n, window, commit_first, capture, value_dtype
):
    from flashinfer.mamba import (
        checkpointing_gdp_projected,
        gdp_replayssm_materialize_projected,
    )

    state, _, starts, counts, slots, weight, conv, alog, bias, _ = setup(
        n=n, window=max(window, 8), tokens=8, pool=32
    )
    h, t, batch = 2, 8, 2
    bf = dict(device="cuda", dtype=torch.bfloat16)
    ring = window + t
    caches = (
        torch.zeros(batch, h, ring, n, 128, **bf),
        torch.zeros(batch, h, ring, n, 64, device="cuda", dtype=value_dtype),
        torch.ones(batch, h, ring, device="cuda"),
        torch.zeros(batch, h, ring, n, device="cuda"),
    )
    mapping = torch.full_like(starts, -1)
    mapping[slots.long()] = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    q = torch.zeros(batch, t, h, 128, **bf)
    k = torch.zeros(batch, t, n, h, 128, **bf)
    v = torch.zeros(batch, t, n, h, 64, **bf)
    a = torch.zeros(batch, t, h, **bf)
    b = torch.zeros(batch, t, n, h, **bf)
    out = torch.empty(batch, t, h, 64, **bf)
    context = torch.zeros(batch, 3, 64, **bf)
    expected_state = state[slots.long()].clone()
    untouched = state[12].clone()

    def run():
        checkpointing_gdp_projected(
            state,
            caches,
            starts,
            counts,
            q,
            k,
            v,
            a,
            b,
            alog,
            bias,
            slots,
            out,
            logical_window=window,
            commit_first_token=commit_first,
            history_slot_indices=mapping,
        )

    run()
    graph = None
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    # Warmup/capture may commit the first dummy token; restore the oracle input.
    state[slots.long()] = expected_state
    for step in range(80):
        hidden = torch.randn(batch, t, 64, **bf)
        current = list(inputs(context, hidden, weight, conv, h, n))
        current[3] = clamped(current[3], alog, bias, 0.05)
        for target, source in zip((q, k, v, a, b), current, strict=True):
            target.copy_(source)
        expected, states = reference(expected_state, q, k, v, a, b, alog, bias, None)
        if graph is None:
            run()
        else:
            graph.replay()
        torch.testing.assert_close(out, expected, atol=0.004, rtol=0.025)
        for row, slot in enumerate(slots.tolist()):
            accepted = (step * 3 + row) % (t + 1)
            if commit_first:
                accepted = max(accepted, 1)
            if accepted:
                expected_state[row] = states[row, accepted - 1]
                context[row] = torch.cat((context[row], hidden[row, :accepted]))[-3:]
            count = int(counts[slot])
            if count + t > window:
                starts[slot] = (starts[slot] + count + int(commit_first)) % ring
                counts[slot] = accepted - int(commit_first)
            else:
                counts[slot] += accepted
        if step % 5 == 4:
            dst = torch.tensor([20, 21], device="cuda", dtype=torch.int32)
            gdp_replayssm_materialize_projected(
                state,
                caches,
                slots,
                dst,
                starts[slots.long()].contiguous(),
                counts[slots.long()].contiguous(),
                history_slot_indices=mapping,
            )
            torch.testing.assert_close(
                state[dst.long()], expected_state, atol=0.004, rtol=0.025
            )
            # Bootstrap canonical prefixes into existing live owners. Old ring
            # data is intentionally poisoned and must not enter the recurrence.
            state[slots.long()] = state[dst.long()]
            starts[slots.long()] = 0
            counts[slots.long()] = 0
            for cache in caches:
                cache.fill_(float("nan"))
    torch.testing.assert_close(state[12], untouched, atol=0, rtol=0)


@pytest.mark.parametrize("n,ring", [(1, 8), (3, 8), (3, 24), (4, 8)])
@pytest.mark.parametrize(
    "pooled,capture", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("value_dtype", [torch.bfloat16, torch.float32])
def test_projected_group_materialization_matches_layers_and_ignores_stale_rows(
    n, ring, pooled, capture, value_dtype
):
    """Grouped publication preserves per-layer state arithmetic and plan liveness."""
    from flashinfer.mamba import (
        gdp_replayssm_materialize_projected,
        gdp_replayssm_materialize_projected_grouped,
    )

    torch.manual_seed(194)
    layers, batch, pool, heads = 3, 5, 12, 2
    history_pool = batch if pooled else pool

    def padded(shape, dtype):
        width = math.prod(shape[1:])
        return torch.randn(shape[0], width + 16, device="cuda", dtype=dtype)[
            :, :width
        ].view(shape)

    states = [padded((pool, heads, 64, 128), torch.float32) for _ in range(layers)]
    for state in states:
        state.mul_(0.01)
    histories = [
        (
            padded((history_pool, heads, ring, n, 128), torch.bfloat16),
            padded((history_pool, heads, ring, n, 64), value_dtype),
            padded((history_pool, heads, ring), torch.float32).sigmoid(),
            padded((history_pool, heads, ring, n), torch.float32).sigmoid(),
        )
        for _ in range(layers)
    ]
    source_storage = torch.full(
        (layers, batch + 3), -1, device="cuda", dtype=torch.int32
    )
    destination_storage = torch.full_like(source_storage, -1)
    src, dst = source_storage[:, :batch], destination_storage[:, :batch]
    src[:] = torch.tensor([1, 2, 3, 4, 5], device="cuda", dtype=torch.int32)
    dst[:] = torch.tensor([6, 7, 8, 4, 10], device="cuda", dtype=torch.int32)
    starts = torch.tensor(
        [ring - 1, 0, 3, ring - 2, 5], device="cuda", dtype=torch.int32
    )
    counts = torch.tensor(
        [0, -1, min(16, ring), 3, 8], device="cuda", dtype=torch.int32
    )
    active = torch.tensor([3, 0, 2, -1, -1], device="cuda", dtype=torch.int32)
    mapping = None
    if pooled:
        mapping = torch.full((pool,), -1, device="cuda", dtype=torch.int32)
        mapping[src[0].long()] = torch.arange(batch, device="cuda", dtype=torch.int32)
    initial = [state.clone() for state in states]
    masked_counts = counts.clone()
    masked_counts[-1] = -1  # A stale positive plan lies outside the active list.
    for layer in range(layers):
        gdp_replayssm_materialize_projected(
            states[layer],
            histories[layer],
            src[layer],
            dst[layer],
            starts,
            masked_counts,
            history_slot_indices=mapping,
        )
    expected = [state.clone() for state in states]
    for state, saved in zip(states, initial, strict=True):
        state.copy_(saved)
    backings = [
        (state, *history) for state, history in zip(states, histories, strict=True)
    ]
    pointers = torch.tensor(
        [[x.data_ptr() for x in row] for row in backings],
        device="cuda",
        dtype=torch.int64,
    )
    strides = torch.tensor(
        [[x.stride(0) for x in row] for row in backings],
        device="cuda",
        dtype=torch.int64,
    )
    kwargs = dict(
        num_heads=heads,
        num_householder=n,
        ring_buffer_len=ring,
        state_pool_size=pool,
        history_pool_size=history_pool,
        history_slot_indices=mapping,
        dependency_outputs=states,
        dependency_inputs=[x for history in histories for x in history],
    )

    def run():
        gdp_replayssm_materialize_projected_grouped(
            pointers, strides, src, dst, starts, counts, active, **kwargs
        )

    run()
    graph = None
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for state, saved in zip(states, initial, strict=True):
            state.copy_(saved)
        graph.replay()
    for state, reference in zip(states, expected, strict=True):
        torch.testing.assert_close(state, reference, rtol=0, atol=0)
    # An empty active plan cannot replay the preceding batch's valid metadata.
    active.fill_(-1)
    if graph is None:
        run()
    else:
        graph.replay()
    for state, reference in zip(states, expected, strict=True):
        torch.testing.assert_close(state, reference, rtol=0, atol=0)
    if pooled and capture and n == 3 and ring == 8:
        for state, saved in zip(states, initial, strict=True):
            state.copy_(saved)
        active.copy_(torch.tensor([3, 0, 2, -1, -1], device="cuda", dtype=torch.int32))
        torch.compile(run, backend="eager", fullgraph=True)()
        for state, reference in zip(states, expected, strict=True):
            torch.testing.assert_close(state, reference, rtol=0, atol=0)
    trace = gdp_replayssm_materialize_projected_grouped.fi_trace(
        pointers=pointers,
        slot_strides=strides,
        src_slots=src,
        dst_slots=dst,
        ring_start=starts,
        replay_prefix_len=counts,
        active_request_indices=active,
        **kwargs,
    )
    assert "state_2" in trace["outputs"]
    assert trace["inputs"]["value_0"]["dtype"] == (
        "float32" if value_dtype == torch.float32 else "bfloat16"
    )
    mixed = list(kwargs["dependency_inputs"])
    mixed[1] = mixed[1].to(
        torch.bfloat16 if value_dtype == torch.float32 else torch.float32
    )
    with pytest.raises(ValueError, match="share a BF16 or FP32"):
        gdp_replayssm_materialize_projected_grouped(
            pointers,
            strides,
            src,
            dst,
            starts,
            counts,
            active,
            **(kwargs | {"dependency_inputs": mixed}),
        )


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_projected_correction_history_is_bitwise_equal(n):
    """FP32 cached corrections retain the raw-V recurrence through ragged reuse."""
    from flashinfer.mamba import (
        checkpointing_gdp_projected,
        gdp_replayssm_materialize_projected,
    )

    torch.manual_seed(372 + n)
    pool, batch, h, ring = 18, 8, 2, 8
    bf = dict(device="cuda", dtype=torch.bfloat16)
    state = torch.randn(pool, h, 64, 128, device="cuda") * 0.01
    states = [state.clone(), state.clone()]
    histories = [
        (
            torch.zeros(batch, h, ring, n, 128, **bf),
            torch.zeros(batch, h, ring, n, 64, device="cuda", dtype=dtype),
            torch.zeros(batch, h, ring, device="cuda"),
            torch.zeros(batch, h, ring, n, device="cuda"),
        )
        for dtype in (torch.bfloat16, torch.float32)
    ]
    starts = torch.zeros(pool, device="cuda", dtype=torch.int32)
    counts = torch.zeros_like(starts)
    mapping = torch.full_like(starts, -1)
    mapping[1 : batch + 1] = torch.arange(batch, device="cuda", dtype=torch.int32)
    alog = torch.full((h,), -3.0, device="cuda")
    bias = torch.full((h,), -1.0, device="cuda")
    all_slots = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    for step in range(256):
        rows = 5 if step % 5 == 0 else batch
        slots = (torch.randperm(batch, device="cuda")[:rows] + 1).to(torch.int32)
        lengths = torch.tensor(
            [(step + i * 3) % 9 for i in range(rows)], device="cuda", dtype=torch.int32
        )
        if step % 7 == 0:
            slots[-1] = -1
        cu = torch.cat((lengths.new_zeros(1), lengths.cumsum(0).to(torch.int32)))
        total = int(lengths.sum())
        q = torch.randn(1, total, h, 128, **bf)
        k = torch.randn(1, total, n, h, 128, **bf)
        v = torch.randn(1, total, n, h, 64, **bf)
        a = torch.randn(1, total, h, **bf)
        b = torch.randn(1, total, n, h, **bf)
        outputs = [torch.full((1, total, h, 64), 123.0, **bf) for _ in states]
        for state, caches, out in zip(states, histories, outputs, strict=True):
            checkpointing_gdp_projected(
                state,
                caches,
                starts,
                counts,
                q,
                k,
                v,
                a,
                b,
                alog,
                bias,
                slots,
                out,
                logical_window=0,
                max_query_len=8,
                cu_seqlens=cu,
                history_slot_indices=mapping,
                commit_first_token=True,
            )
        accepted = torch.minimum(
            lengths,
            torch.tensor(
                [1 + (step * 3 + i) % 8 for i in range(rows)],
                device="cuda",
                dtype=torch.int32,
            ),
        )
        live = (slots > 0) & (lengths > 0)
        indices = slots[live].long()
        starts[indices] = (starts[indices] + counts[indices] + 1) % ring
        counts[indices] = accepted[live] - 1
        for state, caches in zip(states, histories, strict=True):
            gdp_replayssm_materialize_projected(
                state,
                caches,
                all_slots,
                all_slots + batch,
                starts[all_slots.long()],
                counts[all_slots.long()],
                history_slot_indices=mapping,
            )
        torch.testing.assert_close(
            outputs[0].view(torch.int16), outputs[1].view(torch.int16), rtol=0, atol=0
        )
        torch.testing.assert_close(
            states[0].view(torch.int32), states[1].view(torch.int32), rtol=0, atol=0
        )
        if step % 17 == 16:
            # Prefix bootstrap/request reuse must retire every old correction.
            for state, caches in zip(states, histories, strict=True):
                state[all_slots.long()] = state[(all_slots + batch).long()]
                for cache in caches:
                    cache.fill_(float("nan"))
            starts.zero_()
            counts.zero_()
