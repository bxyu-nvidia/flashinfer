# SPDX-License-Identifier: Apache-2.0
"""NT4 GDP-only timing; ordinary new-token projection/convolution excluded equally.

Example: python benchmarks/bench_checkpointing_gdp.py --batches 32,128,256 --output result.json
Uses FlashInfer's CUPTI timer with graph replay and CUDA-event fallback.
Numerical checks live in tests/mamba/test_checkpointing_gdp.py.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
from flashinfer.cake_gdp import cake_gated_delta_product_mtp
from flashinfer.mamba.checkpointing_gdp import (
    allocate_checkpointing_gdp_scratch,
    checkpointing_gdp,
    gdp_replayssm_materialize,
)
from flashinfer.mamba.checkpointing_gdp_projected import (
    checkpointing_gdp_projected,
    gdp_replayssm_materialize_projected,
)
from flashinfer.testing import bench_gpu_time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", default="8,32,128,256")
    parser.add_argument("--windows", default="0,1,8,16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda")
    h, n, d, t = 40, 3, 5632, 8
    bf = dict(device=device, dtype=torch.bfloat16)
    weight = (
        torch.randn(h * 64 + n * h * 192 + h * 128 + (n + 1) * h, d, device=device)
        / d**0.5
    ).bfloat16()
    conv = (torch.randn(n * h * 192 + h * 128, 4, device=device) * 0.3).bfloat16()
    alog = torch.full((h,), -3.0, device=device)
    bias = torch.full((h,), -1.0, device=device)
    records = []
    meta = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        heads=h,
        householder=n,
        hidden_size=d,
        key_dim=128,
        value_dim=64,
        verification_tokens=t,
        timing="FlashInfer bench_gpu_time: CUPTI preferred, graph replay, warm L2",
        dry_run_iters=5,
        repeat_iters=30,
    )

    def time_case(name, fn, **case):
        fn()
        times = bench_gpu_time(
            fn,
            enable_cupti=True,
            use_cuda_graph=True,
            dry_run_iters=5,
            repeat_iters=30,
            cold_l2_cache=False,
        )
        row = dict(
            name=name,
            median_ms=statistics.median(times),
            stdev_ms=statistics.pstdev(times),
            **case,
        )
        records.append(row)
        print(json.dumps(row), flush=True)
        args.output.write_text(
            json.dumps(dict(metadata=meta, results=records), indent=2) + "\n"
        )

    for batch in map(int, args.batches.split(",")):
        q = torch.randn(batch, t, h, 128, **bf)
        k = torch.randn(batch, t, n, h, 128, **bf)
        v = torch.randn(batch, t, n, h, 64, **bf)
        a = torch.randn(batch, t, h, **bf)
        b = torch.randn(batch, t, n, h, **bf)
        out = torch.empty(batch, t, h, 64, **bf)
        initial = torch.arange(batch, device=device, dtype=torch.int32) * (t + 1)
        snapshots = initial[:, None] + torch.arange(
            1, t + 1, device=device, dtype=torch.int32
        )
        baseline_state = torch.randn(batch * (t + 1), h, 64, 128, device=device) * 0.01

        def baseline():
            cake_gated_delta_product_mtp(
                q,
                k,
                v,
                baseline_state,
                initial,
                alog,
                a,
                bias,
                b,
                output=out,
                ssm_state_indices=snapshots,
                disable_state_update=False,
            )

        time_case("cake_mtp_snapshots", baseline, batch=batch)
        baseline_state = None
        hidden = torch.randn(batch, t, d, **bf)
        state = torch.randn(batch * 3 + 1, h, 64, 128, device=device) * 0.01
        starts = torch.zeros(state.size(0), device=device, dtype=torch.int32)
        counts = torch.zeros_like(starts)
        slots = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
        dst = slots + batch
        mapping = torch.full_like(starts, -1)
        mapping[slots.long()] = torch.arange(batch, device=device, dtype=torch.int32)
        context = torch.zeros(state.size(0), 3, d, **bf)
        for window in map(int, args.windows.split(",")):
            capacity = max(window, t)
            projected_rings = (
                torch.randn(batch, h, window + t, n, 128, **bf),
                torch.randn(batch, h, window + t, n, 64, **bf),
                torch.rand(batch, h, window + t, device=device) * 0.1 + 0.9,
                torch.rand(batch, h, window + t, n, device=device),
            )
            starts.zero_()
            counts[slots.long()] = 3

            def projected_replay():
                checkpointing_gdp_projected(
                    state,
                    projected_rings,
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
                    max_query_len=t,
                    history_slot_indices=mapping,
                )

            time_case(
                "projected_replay",
                projected_replay,
                batch=batch,
                window=window,
                accepted_history=3,
            )
            projected_start = torch.zeros(batch, device=device, dtype=torch.int32)
            projected_count = torch.full_like(projected_start, -1)
            for active in sorted({0, 1, min(16, batch), batch}):
                projected_count.fill_(-1)
                projected_count[:active] = 3

                def projected_materialize():
                    gdp_replayssm_materialize_projected(
                        state,
                        projected_rings,
                        slots,
                        dst,
                        projected_start,
                        projected_count,
                        history_slot_indices=mapping,
                    )

                time_case(
                    "projected_materialize",
                    projected_materialize,
                    batch=batch,
                    window=window,
                    active_prefixes=active,
                )
            projected_rings = None
            ring = torch.randn(batch, capacity + t + 3, d, **bf)
            scratch = allocate_checkpointing_gdp_scratch(
                batch, d, h, n, capacity, device=device
            )
            starts.zero_()
            counts[slots.long()] = min(3, capacity)

            def replay():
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
                    logical_window=window,
                    history_slot_indices=mapping,
                    g_clamp_value=20.0,
                )

            time_case(
                "hidden_replay", replay, batch=batch, window=window, accepted_history=3
            )
            plan_start = torch.zeros(batch, device=device, dtype=torch.int32)
            plan_count = torch.full_like(plan_start, -1)
            for active in sorted({0, 1, min(16, batch), batch}):
                plan_count.fill_(-1)
                plan_count[:active] = 3

                def materialize():
                    gdp_replayssm_materialize(
                        state,
                        ring,
                        slots,
                        dst,
                        plan_start,
                        plan_count,
                        weight,
                        conv,
                        alog,
                        bias,
                        scratch,
                        history_slot_indices=mapping,
                        canonical_context=context,
                    )

                time_case(
                    "hidden_materialize",
                    materialize,
                    batch=batch,
                    window=window,
                    active_prefixes=active,
                )
            ring = scratch = None
        state = starts = counts = context = q = k = v = a = b = out = hidden = None


if __name__ == "__main__":
    main()
