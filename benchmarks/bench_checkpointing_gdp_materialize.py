# SPDX-License-Identifier: Apache-2.0
"""GDP prefix-publication GPU and host cost on sparse active-request plans.

Example: python benchmarks/bench_checkpointing_gdp_materialize.py --output timings.json
Reports per-layer calls, one grouped call, and physical groups of ten layers.
Correctness is covered by tests/mamba/test_checkpointing_gdp.py.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from flashinfer.mamba import (
    gdp_replayssm_materialize_projected,
    gdp_replayssm_materialize_projected_grouped,
)
from flashinfer.testing import bench_gpu_time


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", default="1,10,40")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.manual_seed(42)
    records = []
    batch, heads, n, ring = args.batch_size, 40, 3, 8
    device = torch.device("cuda")
    slots = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    dst = slots + batch
    starts = torch.zeros(batch, device=device, dtype=torch.int32)
    counts = torch.full_like(starts, -1)
    active_indices = torch.full_like(starts, -1)
    mapping = torch.full((batch * 2 + 1,), -1, device=device, dtype=torch.int32)
    mapping[slots.long()] = torch.arange(batch, device=device, dtype=torch.int32)
    states, histories = [], []
    for layers in sorted(map(int, args.layers.split(","))):
        while len(states) < layers:
            states.append(
                torch.randn(batch * 2 + 1, heads, 64, 128, device=device) * 0.01
            )
            histories.append(
                (
                    torch.randn(
                        batch, heads, ring, n, 128, device=device, dtype=torch.bfloat16
                    ),
                    torch.randn(
                        batch, heads, ring, n, 64, device=device, dtype=torch.bfloat16
                    ),
                    torch.full((batch, heads, ring), 0.98, device=device),
                    torch.full((batch, heads, ring, n), 0.2, device=device),
                )
            )
        rows = [
            (state, *history) for state, history in zip(states, histories, strict=True)
        ]
        pointers = torch.tensor(
            [[x.data_ptr() for x in row] for row in rows],
            device=device,
            dtype=torch.int64,
        )
        strides = torch.tensor(
            [[x.stride(0) for x in row] for row in rows],
            device=device,
            dtype=torch.int64,
        )
        sources = slots[None].expand(layers, -1).contiguous()
        destinations = dst[None].expand(layers, -1).contiguous()
        dependencies = [x for history in histories for x in history]

        def per_layer():
            for state, history in zip(states, histories, strict=True):
                gdp_replayssm_materialize_projected(
                    state,
                    history,
                    slots,
                    dst,
                    starts,
                    counts,
                    history_slot_indices=mapping,
                )

        def grouped(group_size):
            for first in range(0, layers, group_size):
                end = min(first + group_size, layers)
                gdp_replayssm_materialize_projected_grouped(
                    pointers[first:end],
                    strides[first:end],
                    sources[first:end],
                    destinations[first:end],
                    starts,
                    counts,
                    active_indices,
                    num_heads=heads,
                    num_householder=n,
                    ring_buffer_len=ring,
                    state_pool_size=batch * 2 + 1,
                    history_pool_size=batch,
                    history_slot_indices=mapping,
                    dependency_outputs=states[first:end],
                    dependency_inputs=dependencies[first * 4 : end * 4],
                )

        methods = {"per_layer": per_layer, "grouped": lambda: grouped(layers)}
        if layers > 10:
            methods["groups_of_ten"] = lambda: grouped(10)
        for active in sorted({0, 1, min(8, batch)}):
            counts.fill_(-1)
            counts[:active] = 3
            active_indices.fill_(-1)
            active_indices[:active] = torch.arange(
                active, device=device, dtype=torch.int32
            )
            for name, function in methods.items():
                function()
                times = bench_gpu_time(
                    function,
                    enable_cupti=True,
                    use_cuda_graph=True,
                    dry_run_iters=5,
                    repeat_iters=30,
                    cold_l2_cache=False,
                )
                torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(30):
                    function()
                torch.cuda.synchronize()
                row = {
                    "method": name,
                    "layers": layers,
                    "batch": batch,
                    "active": active,
                    "gpu_median_ms": statistics.median(times),
                    "wall_ms": (time.perf_counter() - started) * 1000 / 30,
                }
                records.append(row)
                print(json.dumps(row), flush=True)
                args.output.write_text(
                    json.dumps(
                        {
                            "gpu": torch.cuda.get_device_name(),
                            "heads": heads,
                            "householder": n,
                            "ring": ring,
                            "timing": "bench_gpu_time, CUDA graph replay, warm L2; wall time includes Python",
                            "results": records,
                        },
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
