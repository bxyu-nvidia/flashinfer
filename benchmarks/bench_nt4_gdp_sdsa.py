# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Synthetic NT4 kernel timings; no model checkpoint is opened.

Run with the serving interpreter, for example:
  python benchmarks/bench_nt4_gdp_sdsa.py --output nt4-kernels.json
Numerical regression coverage lives in tests/gdp, tests/gdn and tests/sdsa.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch

from flashinfer import cake_gated_delta_product_mtp, chunk_gated_delta_product
from flashinfer.sdsa import indexer_scores
from flashinfer.testing import bench_gpu_time


def runners():
    device = "cuda"
    torch.manual_seed(17)
    batch, tokens, householder, heads, key_dim, value_dim = 2, 6, 3, 40, 128, 64
    q = torch.randn(batch, tokens, heads, key_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(
        batch, tokens, householder, heads, key_dim, device=device, dtype=q.dtype
    )
    v = torch.randn(
        batch, tokens, householder, heads, value_dim, device=device, dtype=q.dtype
    )
    pool = torch.zeros(batch, heads, value_dim, key_dim, device=device)
    slots = torch.arange(batch, device=device, dtype=torch.int32)
    a_log = torch.full((heads,), -2.0, device=device)
    a = torch.zeros(batch, tokens, heads, device=device, dtype=q.dtype)
    b = torch.zeros(batch, tokens, householder, heads, device=device, dtype=q.dtype)
    bias = torch.zeros(heads, device=device)
    output = torch.empty(batch, tokens, heads, value_dim, device=device, dtype=q.dtype)

    def decode():
        cake_gated_delta_product_mtp(
            q,
            k,
            v,
            pool,
            slots,
            a_log,
            a,
            bias,
            b,
            output=output,
            disable_state_update=True,
        )

    length = 256
    pq = torch.nn.functional.normalize(
        torch.randn(batch * length, heads, key_dim, device=device), dim=-1
    ).to(q.dtype)
    pk = torch.nn.functional.normalize(
        torch.randn(batch * length * householder, heads, key_dim, device=device), dim=-1
    ).to(q.dtype)
    pv = torch.randn(
        batch * length * householder, heads, value_dim, device=device, dtype=q.dtype
    )
    gate = torch.full((batch * length, heads), 0.9, device=device)
    beta = torch.full((batch * length * householder, heads), 0.5, device=device)
    offsets = torch.arange(
        0, (batch + 1) * length, length, device=device, dtype=torch.int32
    )
    pout = torch.empty(batch * length, heads, value_dim, device=device, dtype=q.dtype)
    final = torch.empty_like(pool)

    def prefill():
        chunk_gated_delta_product(
            pq,
            pk,
            pv,
            gate,
            beta,
            householder,
            initial_state=pool,
            output_final_state=True,
            cu_seqlens=offsets,
            output=pout,
            output_state=final,
        )

    rows, context, pages = 6, 4096, 64
    query = torch.randn(rows, key_dim, device=device, dtype=q.dtype)
    keys = torch.randn(pages, 64, key_dim, device=device, dtype=q.dtype)
    table = torch.arange(pages, device=device, dtype=torch.int32).view(1, pages)
    lengths = torch.tensor([context], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    scores = torch.empty(rows, context, device=device)

    def indexer():
        indexer_scores(query, keys, table, lengths, requests=requests, scores=scores)

    return {
        "gdp_mtp": (
            decode,
            {
                "B": batch,
                "T": tokens,
                "N": householder,
                "H": heads,
                "K": key_dim,
                "V": value_dim,
            },
        ),
        "gdp_prefill": (
            prefill,
            {
                "B": batch,
                "T": length,
                "N": householder,
                "H": heads,
                "K": key_dim,
                "V": value_dim,
            },
        ),
        "sdsa_bf16_indexer": (
            indexer,
            {"rows": rows, "context": context, "dim": key_dim},
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "timings": {},
    }
    for name, (run, shape) in runners().items():
        run()
        samples = bench_gpu_time(
            run,
            dry_run_iters=5,
            repeat_iters=args.iterations,
            use_cuda_graph=True,
            cold_l2_cache=False,
        )
        report["timings"][name] = {
            "shape": shape,
            "median_us": statistics.median(samples) * 1000,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
