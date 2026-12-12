# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Trace descriptions for hidden-input GDP ReplaySSM."""

from ..template import Const, Scalar, Tensor, TraceTemplate, Var


def checkpointing_gdp_trace(*, cu_seqlens=None, **_):
    axes = {
        "batch": Var(),
        "input_batch": Var(),
        "tokens": Var(),
        "pool": Var(),
        "history_pool": Var(),
        "heads": Const(abbrev="h"),
        "hidden_dim": Const(abbrev="d"),
        "householder": Const(abbrev="n"),
        "key_dim": Const(abbrev="k"),
        "value_dim": Const(abbrev="v"),
        "ring": Var(),
        "window": Var(),
        "context_window": Var(),
        "projection": Var(),
        "kv_dim": Var(),
        "ab_dim": Var(),
        "conv_dim": Var(),
        "conv_width": Var(),
        "batch_plus_one": Var(),
    }
    inputs = {
        "state": Tensor(["pool", "heads", "value_dim", "key_dim"]),
        "hidden_cache": Tensor(["history_pool", "ring", "hidden_dim"]),
        "ring_start": Tensor(["pool"]),
        "prev_num_accepted_tokens": Tensor(["pool"]),
        "hidden_states": Tensor(["input_batch", "tokens", "hidden_dim"]),
        "q": Tensor(["input_batch", "tokens", "heads", "key_dim"]),
        "k": Tensor(["input_batch", "tokens", "householder", "heads", "key_dim"]),
        "v": Tensor(["input_batch", "tokens", "householder", "heads", "value_dim"]),
        "a": Tensor(["input_batch", "tokens", "heads"]),
        "b": Tensor(["input_batch", "tokens", "householder", "heads"]),
        "A_log": Tensor(["heads"]),
        "dt_bias": Tensor(["heads"]),
        "in_proj_weight": Tensor(["projection", "hidden_dim"]),
        "conv_weight": Tensor(["conv_dim", "conv_width"]),
        "state_batch_indices": Tensor(["batch"]),
        "gathered_hidden": Tensor(
            ["batch", "context_window", "hidden_dim"], param="scratch", tuple_idx=0
        ),
        "projected_kv": Tensor(
            ["batch", "context_window", "kv_dim"], param="scratch", tuple_idx=1
        ),
        "projected_ab": Tensor(
            ["batch", "context_window", "ab_dim"], param="scratch", tuple_idx=2
        ),
        "convolved_kv": Tensor(
            ["batch", "window", "kv_dim"], param="scratch", tuple_idx=3
        ),
        "num_householder": Scalar("int32"),
        "g_clamp_value": Scalar("float32", optional=True),
        "pad_slot_id": Scalar("int32"),
        "logical_window": Scalar("int32", optional=True),
        "history_slot_indices": Tensor(["pool"], optional=True),
    }
    if cu_seqlens is not None:
        inputs["cu_seqlens"] = Tensor(["batch_plus_one"])
    else:
        axes.pop("batch_plus_one")
    return TraceTemplate(
        op_type="gdp",
        name_prefix="checkpointing_gdp"
        if cu_seqlens is None
        else "checkpointing_gdp_varlen",
        description="GDP replay with BF16 hidden-input history and caller-owned ring cursors.",
        axes=axes,
        inputs=inputs,
        outputs={
            "out": Tensor(
                ["input_batch", "tokens", "heads", "value_dim"], dtype_from="q"
            )
        },
        constraints=["key_dim == 128", "value_dim == 64", "conv_width == 4"],
        tags=["stage:decode", "cache:hidden_inputs"],
    )


def gdp_replayssm_materialize_trace(**_):
    template = checkpointing_gdp_trace()
    # Materialization takes batch metadata and produces state/context in place.
    inputs = {
        name: desc
        for name, desc in template.inputs.items()
        if name
        not in {
            "hidden_states",
            "q",
            "k",
            "v",
            "a",
            "b",
            "state_batch_indices",
            "ring_start",
            "prev_num_accepted_tokens",
            "logical_window",
        }
    }
    inputs.update(
        {
            "src_slots": Tensor(["batch"]),
            "dst_slots": Tensor(["batch"]),
            "ring_start": Tensor(["batch"]),
            "replay_prefix_len": Tensor(["batch"]),
            "canonical_context": Tensor(
                ["pool", "conv_context", "hidden_dim"], optional=True
            ),
        }
    )
    axes = {
        name: axis
        for name, axis in template.axes.items()
        if name not in {"input_batch", "tokens", "householder"}
    }
    axes["conv_context"] = Const(value=3, abbrev="")
    return TraceTemplate(
        op_type="gdp",
        name_prefix="gdp_replayssm_materialize",
        description="Publish an FP32 GDP prefix state and its hidden-input convolution context.",
        axes=axes,
        inputs=inputs,
        outputs={
            "state": Tensor(["pool", "heads", "value_dim", "key_dim"], dtype="float32"),
            "hidden_cache": Tensor(
                ["history_pool", "ring", "hidden_dim"], dtype="bfloat16"
            ),
        },
        constraints=template.constraints,
        tags=["stage:materialize", "cache:hidden_inputs"],
    )


checkpointing_gdp_trace.templates = [  # type: ignore[attr-defined]
    checkpointing_gdp_trace(),
    checkpointing_gdp_trace(cu_seqlens=object()),
]
gdp_replayssm_materialize_trace.templates = [  # type: ignore[attr-defined]
    gdp_replayssm_materialize_trace(),
]


def projected_gdp_trace(*, materialize=False, cu_seqlens=None, **_):
    axes = {
        "pool": Var(),
        "history_pool": Var(),
        "batch": Var(),
        "ring": Var(),
        "heads": Const(abbrev="h"),
        "householder": Const(abbrev="n"),
        "key_dim": Const(abbrev="k"),
        "value_dim": Const(abbrev="v"),
    }
    inputs = {
        "state": Tensor(["pool", "heads", "value_dim", "key_dim"]),
        "key_cache": Tensor(
            ["history_pool", "heads", "ring", "householder", "key_dim"],
            param="caches",
            tuple_idx=0,
        ),
        "value_cache": Tensor(
            ["history_pool", "heads", "ring", "householder", "value_dim"],
            param="caches",
            tuple_idx=1,
        ),
        "decay_cache": Tensor(
            ["history_pool", "heads", "ring"], param="caches", tuple_idx=2
        ),
        "beta_cache": Tensor(
            ["history_pool", "heads", "ring", "householder"],
            param="caches",
            tuple_idx=3,
        ),
        "history_slot_indices": Tensor(["pool"], optional=True),
        "pad_slot_id": Scalar("int32"),
    }
    if materialize:
        inputs.update(
            {
                "src_slots": Tensor(["batch"]),
                "dst_slots": Tensor(["batch"]),
                "ring_start": Tensor(["batch"]),
                "replay_prefix_len": Tensor(["batch"]),
            }
        )
        outputs = {
            "state": Tensor(["pool", "heads", "value_dim", "key_dim"], dtype="float32")
        }
    else:
        axes.update({"input_batch": Var(), "tokens": Var()})
        inputs.update(
            {
                "ring_start": Tensor(["pool"]),
                "prev_num_accepted_tokens": Tensor(["pool"]),
                "state_batch_indices": Tensor(["batch"]),
                "q": Tensor(["input_batch", "tokens", "heads", "key_dim"]),
                "k": Tensor(
                    ["input_batch", "tokens", "householder", "heads", "key_dim"]
                ),
                "v": Tensor(
                    ["input_batch", "tokens", "householder", "heads", "value_dim"]
                ),
                "a": Tensor(["input_batch", "tokens", "heads"]),
                "b": Tensor(["input_batch", "tokens", "householder", "heads"]),
                "A_log": Tensor(["heads"]),
                "dt_bias": Tensor(["heads"]),
                "logical_window": Scalar("int32"),
                "max_query_len": Scalar("int32"),
                "commit_first_token": Scalar("bool"),
            }
        )
        if cu_seqlens is not None:
            axes["batch_plus_one"] = Var()
            inputs["cu_seqlens"] = Tensor(["batch_plus_one"])
        outputs = {
            "out": Tensor(
                ["input_batch", "tokens", "heads", "value_dim"], dtype_from="q"
            )
        }
    return TraceTemplate(
        op_type="gdp",
        name_prefix="gdp_replayssm_materialize_projected"
        if materialize
        else "checkpointing_gdp_projected_varlen"
        if cu_seqlens is not None
        else "checkpointing_gdp_projected",
        description="GDP replay with bounded BF16 K, BF16 V or FP32 correction, and FP32 gate history.",
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=["key_dim == 128", "value_dim == 64"],
        tags=[
            "stage:materialize" if materialize else "stage:decode",
            "cache:projected_inputs",
        ],
    )


def projected_gdp_materialize_trace(**_):
    return projected_gdp_trace(materialize=True)


projected_gdp_trace.templates = [
    projected_gdp_trace(),
    projected_gdp_trace(cu_seqlens=object()),
]
projected_gdp_materialize_trace.templates = [projected_gdp_materialize_trace()]


def projected_gdp_grouped_materialize_trace(*, dependency_outputs=None, **_):
    axes = {
        "layers": Var(),
        "columns": Const(),
        "batch": Var(),
        "pool": Var(),
        "history_pool": Var(),
        "heads": Const(abbrev="h"),
        "ring": Var(),
        "householder": Const(abbrev="n"),
        "key_dim": Const(abbrev="k"),
        "value_dim": Const(abbrev="v"),
    }
    inputs = {
        "pointers": Tensor(["layers", "columns"]),
        "slot_strides": Tensor(["layers", "columns"]),
        "src_slots": Tensor(["layers", "batch"]),
        "dst_slots": Tensor(["layers", "batch"]),
        "ring_start": Tensor(["batch"]),
        "replay_prefix_len": Tensor(["batch"]),
        "active_request_indices": Tensor(["batch"]),
        "history_slot_indices": Tensor(["pool"], optional=True),
        **{
            name: Scalar("int32")
            for name in (
                "num_heads",
                "num_householder",
                "ring_buffer_len",
                "state_pool_size",
                "history_pool_size",
                "pad_slot_id",
            )
        },
    }
    outputs = {}
    for layer in range(max(1, len(dependency_outputs or []))):
        name = f"state_{layer}"
        shape = ["pool", "heads", "value_dim", "key_dim"]
        inputs[name] = Tensor(shape, param="dependency_outputs", tuple_idx=layer)
        outputs[name] = Tensor(shape, dtype="float32")
        for column, (kind, shape) in enumerate(
            (
                ("key", ["history_pool", "heads", "ring", "householder", "key_dim"]),
                (
                    "value",
                    ["history_pool", "heads", "ring", "householder", "value_dim"],
                ),
                ("decay", ["history_pool", "heads", "ring"]),
                ("beta", ["history_pool", "heads", "ring", "householder"]),
            )
        ):
            inputs[f"{kind}_{layer}"] = Tensor(
                shape, param="dependency_inputs", tuple_idx=layer * 4 + column
            )
    return TraceTemplate(
        op_type="gdp",
        name_prefix="gdp_replayssm_materialize_projected_grouped",
        description="Publish canonical GDP states across layers using compacted active requests.",
        axes=axes,
        inputs=inputs,
        outputs=outputs,
        constraints=["columns == 5", "key_dim == 128", "value_dim == 64"],
        tags=["stage:materialize", "cache:projected_inputs"],
    )


projected_gdp_grouped_materialize_trace.templates = [
    projected_gdp_grouped_materialize_trace()
]
