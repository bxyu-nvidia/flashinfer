# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Gather physical NVFP4 K/V slots into normalized FP8 attention rows."""

import triton
import triton.language as tl


@triton.jit
def gather_kernel(
    K,
    V,
    KS,
    VS,
    Slots,
    Lengths,
    Out,
    Tables,
    PAGE_STRIDE,
    SF_PAGE_STRIDE,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    TOP_K: tl.constexpr,
    SLOT_ROW,
    SLOT_SIDE,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * 16 + tl.arange(0, 16)
    dim = tl.arange(0, triton.next_power_of_2(DIM))
    length = tl.load(Lengths + row)
    local = row * TOP_K + column
    for side in tl.static_range(2):
        data = K if side == 0 else V
        scales = KS if side == 0 else VS
        slot = tl.load(
            Slots + row * SLOT_ROW + side * SLOT_SIDE + column,
            mask=(column < TOP_K) & (column < length),
            other=-1,
        ).to(tl.int64)
        live = (slot >= 0) & (column < length) & (column < TOP_K)
        page = tl.maximum(slot, 0) // PAGE
        token = tl.maximum(slot, 0) % PAGE
        packed = tl.load(
            data
            + page[:, None] * PAGE_STRIDE
            + token[:, None] * (DIM // 2)
            + dim[None, :] // 2,
            mask=live[:, None] & (dim[None, :] < DIM),
            other=0,
        ).to(tl.int32)
        code = (packed >> (4 * (dim[None, :] % 2))) & 15
        magnitude = code & 7
        value = tl.where(
            magnitude < 4,
            magnitude.to(tl.float32) * 0.5,
            tl.where(magnitude < 6, magnitude - 2, (magnitude - 4) * 2),
        )
        value = tl.where((code & 8) != 0, -value, value)
        sf_dim = dim[None, :] // 16
        if side == 0:
            sf_offset = token[:, None] * (DIM // 16) + sf_dim
        else:
            # HND V scales transpose four tokens and four scale groups.
            groups: tl.constexpr = DIM // 64
            sf_offset = (
                (token[:, None] // 4 * 4 + sf_dim // groups) * (DIM // 16)
                + sf_dim % groups * 4
                + token[:, None] % 4
            )
        sf = tl.load(
            scales + page[:, None] * SF_PAGE_STRIDE + sf_offset,
            mask=live[:, None] & (dim[None, :] < DIM),
            other=0.0,
        ).to(tl.float32)
        # Restore the factor of six in the caller's attention BMM scales.
        # This keeps E2M1 * E4M3's normalized range representable in E4M3.
        normalized = value * sf / 6.0
        tl.store(
            Out + local[:, None] * (2 * DIM) + side * DIM + dim[None, :],
            normalized,
            mask=(column[:, None] < TOP_K) & (dim[None, :] < DIM),
        )
        tl.store(
            Tables + (row * 2 + side) * TOP_K + column,
            local.to(tl.int32),
            mask=column < TOP_K,
        )
