# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prims-TS BF16 MoE public API and custom-op registration."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from functools import lru_cache
from threading import Lock
from typing import List, Optional, Union

import torch

from flashinfer.api_logging import flashinfer_api
from flashinfer.autotuner import AutoTuner, TuningConfig
from flashinfer.fused_moe.shared.inputs import (
    MoeRunnerInputs,
    RoutingInputMode,
    alloc_trtllm_moe_output,
    unpack_trtllm_moe_output,
)
from flashinfer.fused_moe.shared.validation import (
    validate_bf16_gemm1_activation_params as _validate_bf16_gemm1_activation_params,
)
from flashinfer.prims_ts.moe.runner import PrimsTsBf16MoERunner
from flashinfer.prims_ts.moe.support import (
    _check_prims_ts_bf16_call,
    _prepare_prims_ts_bf16_tactic,
)
from flashinfer.tllm_enums import ActivationType, WeightLayout
from flashinfer.trace.templates.moe import (
    trtllm_bf16_moe_trace,
    trtllm_bf16_routed_moe_trace,
)
from flashinfer.utils import (
    check_shape_dtype_device,
    device_support_pdl,
    register_custom_op,
    register_fake_op,
)


_BF16_TUNING_CONFIG_CACHE: OrderedDict[tuple, TuningConfig] = OrderedDict()
_BF16_TUNING_CONFIG_CACHE_LOCK = Lock()
_BF16_TUNING_CONFIG_CACHE_SIZE = 256


@lru_cache(maxsize=64)
def _empty_routing_placeholder(
    device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    # Callers pass hidden_states.device, which includes the CUDA device index.
    # These tensors have no elements and are only read as absent-route markers.
    return torch.empty(0, dtype=dtype, device=device)


def _get_bf16_tuning_config(
    runner: PrimsTsBf16MoERunner,
    inputs: MoeRunnerInputs,
    *,
    tune_max_num_tokens: int,
    routing_input_mode: RoutingInputMode,
) -> TuningConfig:
    # BF16 setup supplies no scale, LoRA, or per-token-scale tensors. Its tuning
    # layout depends on input presence, not token count, tensor addresses or
    # device. Initializers capture expert count/routing mode, never live inputs.
    key = (
        runner.num_experts,
        runner.hidden_size,
        routing_input_mode,
        tune_max_num_tokens,
        tuple(getattr(inputs, name) is not None for name in MoeRunnerInputs._FIELDS),
    )
    with _BF16_TUNING_CONFIG_CACHE_LOCK:
        config = _BF16_TUNING_CONFIG_CACHE.get(key)
        if config is not None:
            _BF16_TUNING_CONFIG_CACHE.move_to_end(key)
    if config is None:
        config = runner._make_tuning_config(
            inputs,
            tune_max_num_tokens=tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
            use_cuda_graph=True,
            use_cold_l2_cache=True,
        )
        with _BF16_TUNING_CONFIG_CACHE_LOCK:
            config = _BF16_TUNING_CONFIG_CACHE.setdefault(key, config)
            _BF16_TUNING_CONFIG_CACHE.move_to_end(key)
            if len(_BF16_TUNING_CONFIG_CACHE) > _BF16_TUNING_CONFIG_CACHE_SIZE:
                _BF16_TUNING_CONFIG_CACHE.popitem(last=False)
    # Preserve per-call mutable records while reusing buckets and callbacks.
    result = copy(config)
    result.dynamic_tensor_specs = tuple(
        copy(spec) for spec in config.dynamic_tensor_specs
    )
    return result


def _get_moe_op():
    from flashinfer.fused_moe.trtllm_gen_routing import get_trtllm_gen_routing_module

    return get_trtllm_gen_routing_module().moe_op


@register_custom_op(
    "flashinfer::prims_ts_bf16_moe",
    mutates_args=("routing_replay_out",),
)
def prims_ts_bf16_moe_op(
    routing_logits: Optional[torch.Tensor],
    routing_bias: Optional[torch.Tensor],
    topk_ids: Optional[torch.Tensor],
    expert_weights: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm1_lora_delta: Optional[torch.Tensor],
    num_experts: int,
    top_k: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: Optional[float],
    routing_method_type: int,
    use_shuffled_weight: bool,
    weight_layout: int,
    do_finalize: bool = True,
    enable_pdl: Optional[bool] = None,
    tune_max_num_tokens: int = 8192,
    activation_type: int = ActivationType.Swiglu.value,
    norm_topk_prob: bool = True,
    routing_replay_out: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[torch.Tensor] = None,
    gemm1_beta: Optional[torch.Tensor] = None,
    gemm1_clamp_limit: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    resident_gemm1_weights: Optional[torch.Tensor] = None,
    resident_gemm2_weights: Optional[torch.Tensor] = None,
    resident_expert_offset: int = 0,
) -> List[torch.Tensor]:
    with torch.cuda.nvtx.range("prims_ts/setup"):
        assert routing_logits is not None or topk_ids is not None, (
            "either routing_logits or topk_ids must be provided"
        )
        if gemm1_lora_delta is not None:
            raise NotImplementedError(
                "Prims-TS BF16 MoE does not support gemm1_lora_delta"
            )

        _validate_bf16_gemm1_activation_params(
            activation_type,
            gemm1_alpha,
            gemm1_beta,
            gemm1_clamp_limit,
            local_num_experts,
            hidden_states.device,
        )
        if enable_pdl is None:
            enable_pdl = device_support_pdl(hidden_states.device)

        num_tokens = hidden_states.shape[0]
        hidden_size = hidden_states.shape[-1]
        if output is None:
            output = alloc_trtllm_moe_output(
                num_tokens, hidden_size, do_finalize, hidden_states.device
            )
        elif do_finalize:
            check_shape_dtype_device(
                output,
                (num_tokens, hidden_size),
                torch.bfloat16,
                hidden_states.device,
                "output",
            )

        if routing_logits is not None:
            topk_ids = _empty_routing_placeholder(hidden_states.device, torch.int32)
            expert_weights = _empty_routing_placeholder(
                hidden_states.device, routing_logits.dtype
            )
        else:
            assert topk_ids is not None
            if topk_ids.dtype != torch.int32:
                raise ValueError(
                    "topk_ids must be int32 for Prims-TS BF16 precomputed routing"
                )
            expert_weights = (
                expert_weights
                if expert_weights is not None
                else _empty_routing_placeholder(hidden_states.device, torch.bfloat16)
            )
        routing_input_mode = (
            RoutingInputMode.FromLogits
            if routing_logits is not None
            else (
                RoutingInputMode.UnpackedPrecomputed
                if expert_weights.numel() > 0
                else RoutingInputMode.PackedPrecomputed
            )
        )

        resident_count = 0
        if (resident_gemm1_weights is None) != (resident_gemm2_weights is None):
            raise ValueError("Both resident expert projections must be supplied")
        if resident_gemm1_weights is not None:
            if int(weight_layout) != int(WeightLayout.BlockMajorK):
                raise ValueError("Resident expert weights require BlockMajorK storage")
            resident_count = resident_gemm1_weights.shape[0]
            if (
                resident_expert_offset < 0
                or resident_count <= 0
                or resident_expert_offset + resident_count > local_num_experts
            ):
                raise ValueError(
                    "Resident expert range is outside the execution weights"
                )
            for resident, full in (
                (resident_gemm1_weights, gemm1_weights),
                (resident_gemm2_weights, gemm2_weights),
            ):
                if (
                    resident.dtype != full.dtype
                    or resident.device != full.device
                    or not resident.is_contiguous()
                    or tuple(resident.shape) != (resident_count, *full.shape[1:])
                ):
                    raise ValueError(
                        "Resident weights must match the packed expert layout"
                    )

        moe_op = _get_moe_op()
        moe_runner = PrimsTsBf16MoERunner(
            moe_op,
            top_k=top_k,
            num_local_experts=local_num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation_type,
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=weight_layout,
            num_experts=num_experts,
        )
        moe_inputs = MoeRunnerInputs(
            output=output,
            routing_logits=routing_logits,
            topk_ids=topk_ids,
            expert_weights=expert_weights,
            hidden_states=hidden_states,
            hidden_states_scale=None,
            gemm1_lora_delta=None,
            per_token_scale=None,
        )
        tuning_config = _get_bf16_tuning_config(
            moe_runner,
            moe_inputs,
            tune_max_num_tokens=tune_max_num_tokens,
            routing_input_mode=routing_input_mode,
        )

        common_kwargs = dict(
            resident_gemm1_weights=resident_gemm1_weights,
            resident_gemm2_weights=resident_gemm2_weights,
            resident_expert_offset=resident_expert_offset,
            resident_expert_count=resident_count,
            routing_bias=routing_bias,
            gemm1_weights=gemm1_weights,
            gemm2_weights=gemm2_weights,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            num_experts=num_experts,
            n_group=n_group,
            topk_group=topk_group,
            local_expert_offset=local_expert_offset,
            local_num_experts=local_num_experts,
            routed_scaling_factor=routed_scaling_factor,
            routing_method_type=routing_method_type,
            use_shuffled_weight=use_shuffled_weight,
            weight_layout=weight_layout,
            do_finalize=do_finalize,
            enable_pdl=enable_pdl,
            activation_type=activation_type,
            norm_topk_prob=norm_topk_prob,
            routing_replay_out=routing_replay_out,
        )
        moe_runner.set_cache_key_static_extras(**common_kwargs)
    with torch.cuda.nvtx.range("prims_ts/pre_tune_support_check"):
        ok, reason = _check_prims_ts_bf16_call(moe_runner, moe_inputs, **common_kwargs)
        if not ok:
            raise RuntimeError(
                f"Config not supported by Prims-TS BF16 kernel ({reason})"
            )
        try:
            pair = _prepare_prims_ts_bf16_tactic(
                moe_runner, moe_inputs, [-1, -1], **common_kwargs
            )
        except Exception as exc:
            raise RuntimeError(
                f"Config not supported by Prims-TS BF16 kernel ({exc})"
            ) from exc

    with torch.cuda.nvtx.range("prims_ts/tactic_selection"):
        _, tactic = AutoTuner.get().choose_one(
            "flashinfer::prims_ts_bf16_moe",
            [moe_runner],
            tuning_config,
            moe_inputs.to_list(),
            **common_kwargs,
        )

    with torch.cuda.nvtx.range("prims_ts/post_tune_support_check"):
        # The unchanged default already passed validation before tuning. An
        # explicit selected tactic must be checked against the current tensors.
        selected_tactic = [-1, -1] if tactic == -1 else tactic
        if tuple(selected_tactic) != (-1, -1):
            try:
                pair = _prepare_prims_ts_bf16_tactic(
                    moe_runner, moe_inputs, selected_tactic, **common_kwargs
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Config not supported by Prims-TS BF16 kernel ({exc})"
                ) from exc

    with torch.cuda.nvtx.range("prims_ts/forward"):
        intermediate_output = moe_runner._forward_prepared(
            moe_inputs, pair, **common_kwargs
        )
    with torch.cuda.nvtx.range("prims_ts/output_unpack"):
        return unpack_trtllm_moe_output(intermediate_output, output, do_finalize, None)


@register_fake_op("flashinfer::prims_ts_bf16_moe")
def _fake_prims_ts_bf16_moe(
    routing_logits: Optional[torch.Tensor],
    routing_bias: Optional[torch.Tensor],
    topk_ids: Optional[torch.Tensor],
    expert_weights: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm2_weights: torch.Tensor,
    gemm1_lora_delta: Optional[torch.Tensor],
    num_experts: int,
    top_k: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: Optional[float],
    routing_method_type: int,
    use_shuffled_weight: bool,
    weight_layout: int,
    do_finalize: bool = True,
    enable_pdl: Optional[bool] = None,
    tune_max_num_tokens: int = 8192,
    activation_type: int = ActivationType.Swiglu.value,
    norm_topk_prob: bool = True,
    routing_replay_out: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[torch.Tensor] = None,
    gemm1_beta: Optional[torch.Tensor] = None,
    gemm1_clamp_limit: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    resident_gemm1_weights: Optional[torch.Tensor] = None,
    resident_gemm2_weights: Optional[torch.Tensor] = None,
    resident_expert_offset: int = 0,
) -> List[torch.Tensor]:
    del (
        resident_gemm1_weights,
        resident_gemm2_weights,
        resident_expert_offset,
        routing_bias,
        topk_ids,
        expert_weights,
        gemm1_weights,
        gemm2_weights,
        gemm1_lora_delta,
        num_experts,
        top_k,
        n_group,
        topk_group,
        intermediate_size,
        local_expert_offset,
        local_num_experts,
        routed_scaling_factor,
        routing_method_type,
        use_shuffled_weight,
        weight_layout,
        enable_pdl,
        tune_max_num_tokens,
        activation_type,
        norm_topk_prob,
        routing_replay_out,
        gemm1_alpha,
        gemm1_beta,
        gemm1_clamp_limit,
    )
    seq_len = hidden_states.shape[0]
    hidden_size = hidden_states.shape[1]
    out = (
        output
        if output is not None
        else hidden_states.new_empty(seq_len, hidden_size, dtype=torch.bfloat16)
    )
    return [out] if do_finalize else [out, hidden_states.new_empty(0)]


@flashinfer_api(trace=trtllm_bf16_moe_trace)
def prims_ts_bf16_moe(
    routing_logits: torch.Tensor,
    routing_bias: Optional[torch.Tensor],
    hidden_states: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm2_weights: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: Optional[float] = None,
    routing_method_type: int = 0,
    use_shuffled_weight: bool = True,
    weight_layout: int = WeightLayout.MajorK,
    do_finalize: bool = True,
    enable_pdl: bool = True,
    tune_max_num_tokens: int = 8192,
    activation_type: int = ActivationType.Swiglu.value,
    norm_topk_prob: bool = True,
    routing_replay_out: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[torch.Tensor] = None,
    gemm1_beta: Optional[torch.Tensor] = None,
    gemm1_clamp_limit: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    resident_gemm1_weights: Optional[torch.Tensor] = None,
    resident_gemm2_weights: Optional[torch.Tensor] = None,
    resident_expert_offset: int = 0,
) -> Union[List[torch.Tensor], torch.Tensor]:
    r"""BF16 MoE using the Prims-TS batched GEMM backend on SM100.

    Same arguments and return value as :func:`~flashinfer.fused_moe.trtllm_bf16_moe`.

    Parameters
    ----------
    routing_logits : torch.Tensor
        ``[seq_len, num_experts]`` routing logits.
    routing_bias : Optional[torch.Tensor]
        Optional ``[num_experts]`` routing bias.
    hidden_states : torch.Tensor
        ``[seq_len, hidden_size]`` BF16 activations.
    gemm1_weights : torch.Tensor
        First-layer expert weights.
    gemm2_weights : torch.Tensor
        Second-layer expert weights.
    num_experts : int
        Total number of experts.
    top_k : int
        Experts selected per token.
    n_group : Optional[int]
        Number of expert groups (DeepSeek-style routing).
    topk_group : Optional[int]
        Groups considered for top-k routing.
    intermediate_size : int
        Intermediate (FFN) width.
    local_expert_offset : int
        Global offset of the first local expert.
    local_num_experts : int
        Number of experts resident on this device.
    routed_scaling_factor : Optional[float]
        Optional routing scale.
    routing_method_type : int
        Routing method selector (default ``0``).
    use_shuffled_weight : bool
        Whether weights use the shuffled MajorK layout (default ``True``).
    weight_layout : int
        Weight layout enum value (default ``MajorK``).
    do_finalize : bool
        If ``True``, return the finalized MoE output.
    enable_pdl : bool
        Enable Programmatic Dependent Launch when supported.
    tune_max_num_tokens : int
        Autotune token-bucket upper bound (default ``8192``).
    activation_type : int
        Activation enum value (default Swiglu).
    norm_topk_prob : bool
        Normalize top-k routing probabilities.
    routing_replay_out : Optional[torch.Tensor]
        Optional buffer that captures selected expert IDs.
    gemm1_alpha : Optional[torch.Tensor]
        Optional per-expert SwiGLU alpha.
    gemm1_beta : Optional[torch.Tensor]
        Optional per-expert SwiGLU beta.
    gemm1_clamp_limit : Optional[torch.Tensor]
        Required for ``ActivationType.Relu2Clamp`` (NT4). Positive entries
        soft-clamp FC1 with ``c * tanh(x / c)``; zero disables the clamp.
        NT4 applies ReLU² and routing weights before FC2 with BF16 rounding;
        unfinalized outputs carry unit weights. Alpha/beta and bias are unsupported.
        Optional per-expert clamp limit.
    output : Optional[torch.Tensor]
        Optional in-place ``[seq_len, hidden_size]`` output.
    resident_gemm1_weights, resident_gemm2_weights : Optional[torch.Tensor]
        Packed resident expert shards. When supplied, their expert range is read
        directly; the corresponding full-weight buffer regions are not accessed.
    resident_expert_offset : int
        Start of the resident shard relative to the execution weight tensors.

    Returns
    -------
    torch.Tensor or List[torch.Tensor]
        Same return contract as :func:`~flashinfer.fused_moe.trtllm_bf16_moe`.
    """

    result = prims_ts_bf16_moe_op(
        routing_logits=routing_logits,
        routing_bias=routing_bias,
        topk_ids=None,
        expert_weights=None,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        gemm1_lora_delta=None,
        num_experts=num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        use_shuffled_weight=use_shuffled_weight,
        weight_layout=weight_layout,
        do_finalize=do_finalize,
        enable_pdl=enable_pdl,
        tune_max_num_tokens=tune_max_num_tokens,
        activation_type=activation_type,
        norm_topk_prob=norm_topk_prob,
        routing_replay_out=routing_replay_out,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        output=output,
        resident_gemm1_weights=resident_gemm1_weights,
        resident_gemm2_weights=resident_gemm2_weights,
        resident_expert_offset=resident_expert_offset,
    )
    return result[0] if do_finalize and len(result) == 1 else result


@flashinfer_api(trace=trtllm_bf16_routed_moe_trace)
def prims_ts_bf16_routed_moe(
    topk_ids: Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]],
    hidden_states: torch.Tensor,
    gemm1_weights: torch.Tensor,
    gemm2_weights: torch.Tensor,
    num_experts: int,
    top_k: int,
    n_group: Optional[int],
    topk_group: Optional[int],
    intermediate_size: int,
    local_expert_offset: int,
    local_num_experts: int,
    routed_scaling_factor: Optional[float] = None,
    routing_method_type: int = 0,
    use_shuffled_weight: bool = True,
    weight_layout: int = WeightLayout.MajorK,
    do_finalize: bool = True,
    enable_pdl: bool = True,
    gemm1_lora_delta: Optional[torch.Tensor] = None,
    tune_max_num_tokens: int = 8192,
    activation_type: int = ActivationType.Swiglu.value,
    routing_replay_out: Optional[torch.Tensor] = None,
    gemm1_alpha: Optional[torch.Tensor] = None,
    gemm1_beta: Optional[torch.Tensor] = None,
    gemm1_clamp_limit: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    resident_gemm1_weights: Optional[torch.Tensor] = None,
    resident_gemm2_weights: Optional[torch.Tensor] = None,
    resident_expert_offset: int = 0,
) -> Union[List[torch.Tensor], torch.Tensor]:
    r"""BF16 Prims-TS MoE with precomputed packed or unpacked routing.

    Same arguments and return value as
    :func:`~flashinfer.fused_moe.trtllm_bf16_routed_moe`.

    Parameters
    ----------
    topk_ids : torch.Tensor or tuple[torch.Tensor, torch.Tensor]
        Packed ``(expert_id, weight)`` tensor or unpacked
        ``(topk_ids, topk_weights)`` pair.
    hidden_states : torch.Tensor
        ``[seq_len, hidden_size]`` BF16 activations.
    gemm1_weights : torch.Tensor
        First-layer expert weights.
    gemm2_weights : torch.Tensor
        Second-layer expert weights.
    num_experts : int
        Total number of experts.
    top_k : int
        Experts selected per token.
    n_group : Optional[int]
        Number of expert groups.
    topk_group : Optional[int]
        Groups considered for top-k routing.
    intermediate_size : int
        Intermediate (FFN) width.
    local_expert_offset : int
        Global offset of the first local expert.
    local_num_experts : int
        Number of experts resident on this device.
    routed_scaling_factor : Optional[float]
        Optional routing scale.
    routing_method_type : int
        Routing method selector (default ``0``).
    use_shuffled_weight : bool
        Whether weights use the shuffled MajorK layout (default ``True``).
    weight_layout : int
        Weight layout enum value (default ``MajorK``).
    do_finalize : bool
        If ``True``, return the finalized MoE output.
    enable_pdl : bool
        Enable Programmatic Dependent Launch when supported.
    gemm1_lora_delta : Optional[torch.Tensor]
        Optional MoE LoRA delta applied before the gated activation.
    tune_max_num_tokens : int
        Autotune token-bucket upper bound (default ``8192``).
    activation_type : int
        Activation enum value (default Swiglu).
    routing_replay_out : Optional[torch.Tensor]
        Optional buffer that captures selected expert IDs.
    gemm1_alpha : Optional[torch.Tensor]
        Optional per-expert SwiGLU alpha.
    gemm1_beta : Optional[torch.Tensor]
        Optional per-expert SwiGLU beta.
    gemm1_clamp_limit : Optional[torch.Tensor]
        Required for ``ActivationType.Relu2Clamp`` (NT4). Positive entries
        soft-clamp FC1 with ``c * tanh(x / c)``; zero disables the clamp.
        NT4 applies ReLU² and routing weights before FC2 with BF16 rounding;
        unfinalized outputs carry unit weights. Alpha/beta and bias are unsupported.
        Optional per-expert clamp limit.
    output : Optional[torch.Tensor]
        Optional in-place ``[seq_len, hidden_size]`` output.
    resident_gemm1_weights, resident_gemm2_weights : Optional[torch.Tensor]
        Packed resident expert shards. When supplied, their expert range is read
        directly; the corresponding full-weight buffer regions are not accessed.
    resident_expert_offset : int
        Start of the resident shard relative to the execution weight tensors.

    Returns
    -------
    torch.Tensor or List[torch.Tensor]
        Same return contract as
        :func:`~flashinfer.fused_moe.trtllm_bf16_routed_moe`.
    """

    if isinstance(topk_ids, tuple):
        topk_ids_tensor, expert_weights = topk_ids
    else:
        topk_ids_tensor = topk_ids
        expert_weights = None

    result = prims_ts_bf16_moe_op(
        routing_logits=None,
        routing_bias=None,
        topk_ids=topk_ids_tensor,
        expert_weights=expert_weights,
        hidden_states=hidden_states,
        gemm1_weights=gemm1_weights,
        gemm2_weights=gemm2_weights,
        gemm1_lora_delta=gemm1_lora_delta,
        num_experts=num_experts,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        intermediate_size=intermediate_size,
        local_expert_offset=local_expert_offset,
        local_num_experts=local_num_experts,
        routed_scaling_factor=routed_scaling_factor,
        routing_method_type=routing_method_type,
        use_shuffled_weight=use_shuffled_weight,
        weight_layout=weight_layout,
        do_finalize=do_finalize,
        enable_pdl=enable_pdl,
        tune_max_num_tokens=tune_max_num_tokens,
        activation_type=activation_type,
        norm_topk_prob=True,
        routing_replay_out=routing_replay_out,
        gemm1_alpha=gemm1_alpha,
        gemm1_beta=gemm1_beta,
        gemm1_clamp_limit=gemm1_clamp_limit,
        output=output,
        resident_gemm1_weights=resident_gemm1_weights,
        resident_gemm2_weights=resident_gemm2_weights,
        resident_expert_offset=resident_expert_offset,
    )
    return result[0] if do_finalize and gemm1_lora_delta is None else result
