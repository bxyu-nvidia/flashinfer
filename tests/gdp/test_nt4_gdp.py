# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""NT4's asymmetric GDP state and trace contract."""

import pytest
import torch

from flashinfer import chunk_gated_delta_product
from flashinfer.trace.templates.gdp import gdp_prefill_trace
from tests.gdn.test_helpers.cudnn_linear_attention import (
    assert_rel_close,
    requires_cudnn_linear_attention,
)


@pytest.mark.parametrize("pooled", [False, True])
def test_nt4_trace_keeps_key_and_value_dimensions_distinct(pooled):
    template = gdp_prefill_trace(state_indices=object() if pooled else None)
    inputs = template.init(
        total_seq_len=6,
        num_seqs=2,
        num_householder=3,
        num_q_heads=2,
        num_k_heads=2,
        num_v_heads=2,
        head_size=128,
        value_size=64,
        device="cpu",
    )
    definition = chunk_gated_delta_product.fi_trace(**inputs)
    assert definition["axes"]["head_size"]["value"] == 128
    assert definition["axes"]["value_size"]["value"] == 64
    assert inputs["v"].shape[-1] == 64
    assert definition["outputs"]["output"]["shape"][-1] == "value_size"
    if pooled:
        assert inputs["initial_state"].shape == (2, 2, 64, 128)


@requires_cudnn_linear_attention
@pytest.mark.parametrize("pooled", [False, True])
def test_nt4_prefill_matches_recurrence_with_asymmetric_fp32_state(pooled):
    template = gdp_prefill_trace(state_indices=object() if pooled else None)
    inputs = template.init(
        total_seq_len=13,
        num_seqs=2,
        num_householder=3,
        num_q_heads=40,
        num_k_heads=40,
        num_v_heads=40,
        head_size=128,
        value_size=64,
        device="cuda",
    )
    if not pooled:
        inputs["initial_state"] = torch.randn(2, 40, 64, 128, device="cuda") * 0.1
        inputs["output_final_state"] = True
    reference_args = {
        key: inputs.get(key)
        for key in (
            "q",
            "k",
            "v",
            "g",
            "beta",
            "initial_state",
            "cu_seqlens",
            "scale",
            "num_householder",
        )
    }
    if pooled:
        reference_args.update(
            state_indices=inputs["state_indices"],
            output_state=inputs["output_state"].clone(),
            output_final_state=True,
        )
    expected, expected_state = template.reference(**reference_args)
    actual, state = chunk_gated_delta_product(**inputs)
    assert state.dtype == torch.float32 and state.shape == (2, 40, 64, 128)
    assert_rel_close("NT4 prefill", actual, expected, 0.02)
    assert_rel_close("NT4 state", state, expected_state, 0.02)
