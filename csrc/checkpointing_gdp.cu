/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 by FlashInfer team.
 */
#include <flashinfer/exception.h>

#include <flashinfer/mamba/kernel_checkpointing_gdp.cuh>
#include <flashinfer/mamba/kernel_checkpointing_gdp_projected.cuh>

#include "checkpointing_gdp_config.inc"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
namespace flashinfer::mamba::checkpointing_gdp {

Params common(TensorView cache, TensorView starts, TensorView counts, TensorView slots,
              TensorView gathered, Optional<TensorView> cu, bool materialize, int64_t pad,
              Optional<TensorView> history_slots) {
  Params p{};
  p.hidden_cache = static_cast<nv_bfloat16*>(cache.data_ptr());
  p.ring_start = static_cast<const int32_t*>(starts.data_ptr());
  p.counts = static_cast<const int32_t*>(counts.data_ptr());
  p.slots = static_cast<const int32_t*>(slots.data_ptr());
  p.gathered_hidden = static_cast<nv_bfloat16*>(gathered.data_ptr());
  p.cu_seqlens = cu.has_value() ? static_cast<const int32_t*>(cu.value().data_ptr()) : nullptr;
  p.batch = slots.size(0);
  p.history_slots = history_slots.has_value()
                        ? static_cast<const int32_t*>(history_slots.value().data_ptr())
                        : nullptr;
  p.pool_size = history_slots.has_value() ? history_slots.value().size(0) : cache.size(0);
  p.history_pool_size = cache.size(0);
  p.hidden_dim = cache.size(2);
  p.ring_len = cache.size(1);
  p.cache_stride = cache.stride(0);
  p.materialize = materialize;
  p.pad_slot_id = pad;
  FLASHINFER_CHECK(p.ring_len == MAX_WINDOW + NPREDICTED + CONV_CONTEXT,
                   "hidden ring must include the replay, speculative, and convolution windows");
  return p;
}

void prepare(TensorView cache, TensorView starts, TensorView counts, TensorView slots,
             Optional<TensorView> hidden, TensorView gathered, Optional<TensorView> cu,
             bool materialize, int64_t pad, Optional<TensorView> history_slots) {
  auto p = common(cache, starts, counts, slots, gathered, cu, materialize, pad, history_slots);
  if (hidden.has_value()) {
    auto h = hidden.value();
    p.hidden = static_cast<const nv_bfloat16*>(h.data_ptr());
    p.hidden_sb = h.stride(0);
    p.hidden_st = h.stride(1);
  }
  ffi::CUDADeviceGuard guard(cache.device().device_id);
  auto stream = get_stream(cache.device());
  int64_t elements = int64_t(MAX_WINDOW + CONV_CONTEXT) * p.hidden_dim;
  gather_append<MAX_WINDOW, NPREDICTED, CONV_CONTEXT>
      <<<dim3((elements + 255) / 256, p.batch), 256, 0, stream>>>(p);
  FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess, "GDP history gather launch failed");
}

void run(TensorView state, TensorView cache, TensorView starts, TensorView counts, TensorView slots,
         TensorView gathered, TensorView projected_kv, TensorView projected_ab,
         TensorView convolved, TensorView conv_weight, TensorView A_log, TensorView dt_bias,
         Optional<TensorView> q, Optional<TensorView> k, Optional<TensorView> v,
         Optional<TensorView> a, Optional<TensorView> b, Optional<TensorView> out,
         Optional<TensorView> cu, Optional<TensorView> dst_slots, double clamp, int64_t pad,
         int64_t logical_window, Optional<TensorView> history_slots,
         Optional<TensorView> canonical_context) {
  auto p =
      common(cache, starts, counts, slots, gathered, cu, dst_slots.has_value(), pad, history_slots);
  p.state = static_cast<float*>(state.data_ptr());
  if (canonical_context.has_value()) {
    p.canonical_context = static_cast<nv_bfloat16*>(canonical_context.value().data_ptr());
    p.context_stride = canonical_context.value().stride(0);
  }
  p.state_stride = state.stride(0);
  p.heads = state.size(1);
  p.projected_kv = static_cast<const nv_bfloat16*>(projected_kv.data_ptr());
  p.projected_ab = static_cast<const nv_bfloat16*>(projected_ab.data_ptr());
  p.convolved_kv = static_cast<nv_bfloat16*>(convolved.data_ptr());
  p.conv_weight = static_cast<const nv_bfloat16*>(conv_weight.data_ptr());
  p.A_log = static_cast<const float*>(A_log.data_ptr());
  p.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
  p.clamp = clamp;
  FLASHINFER_CHECK(logical_window >= 0 && logical_window <= MAX_WINDOW,
                   "invalid GDP logical replay window");
  p.logical_window = logical_window;
  if (p.materialize) {
    p.dst_slots = static_cast<const int32_t*>(dst_slots.value().data_ptr());
  } else {
    p.q = static_cast<const nv_bfloat16*>(q.value().data_ptr());
    p.k = static_cast<const nv_bfloat16*>(k.value().data_ptr());
    p.v = static_cast<const nv_bfloat16*>(v.value().data_ptr());
    p.a = static_cast<const nv_bfloat16*>(a.value().data_ptr());
    p.b = static_cast<const nv_bfloat16*>(b.value().data_ptr());
    p.out = static_cast<nv_bfloat16*>(out.value().data_ptr());
    p.q_sb = q.value().stride(0);
    p.q_st = q.value().stride(1);
    p.k_sb = k.value().stride(0);
    p.k_st = k.value().stride(1);
    p.v_sb = v.value().stride(0);
    p.v_st = v.value().stride(1);
    p.a_sb = a.value().stride(0);
    p.a_st = a.value().stride(1);
    p.b_sb = b.value().stride(0);
    p.b_st = b.value().stride(1);
  }
  ffi::CUDADeviceGuard guard(state.device().device_id);
  auto stream = get_stream(state.device());
  int64_t elements = int64_t(MAX_WINDOW) * NUM_HOUSEHOLDER * p.heads * (64 + 128);
  convolve_history<NUM_HOUSEHOLDER, MAX_WINDOW, CONV_CONTEXT>
      <<<dim3((elements + 255) / 256, p.batch), 256, 0, stream>>>(p);
  FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess, "GDP history convolution launch failed");
  replay<NUM_HOUSEHOLDER, MAX_WINDOW, NPREDICTED, CONV_CONTEXT>
      <<<dim3(p.batch, p.heads), 128, 0, stream>>>(p);
  FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess, "GDP replay launch failed");
  if (p.materialize) {
    int64_t context_elements = int64_t(CONV_CONTEXT) * p.hidden_dim;
    materialize_context<MAX_WINDOW, CONV_CONTEXT>
        <<<dim3((context_elements + 255) / 256, p.batch), 256, 0, stream>>>(p);
    FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess,
                     "GDP context materialization launch failed");
  }
}
}  // namespace flashinfer::mamba::checkpointing_gdp

namespace flashinfer::mamba::checkpointing_gdp {
void projected(TensorView state, TensorView key_cache, TensorView value_cache,
               TensorView decay_cache, TensorView beta_cache, TensorView starts, TensorView counts,
               TensorView slots, Optional<TensorView> q, Optional<TensorView> k,
               Optional<TensorView> v, Optional<TensorView> a, Optional<TensorView> b,
               Optional<TensorView> out, Optional<TensorView> A_log, Optional<TensorView> dt_bias,
               Optional<TensorView> cu, Optional<TensorView> dst_slots,
               Optional<TensorView> history_slots, int64_t logical_window, int64_t pad,
               bool commit_first_token) {
  ProjectedParams p{};
  p.state = static_cast<float*>(state.data_ptr());
  p.state_stride = state.stride(0);
  p.pool_size = state.size(0);
  p.heads = state.size(1);
  p.history_pool_size = key_cache.size(0);
  p.ring_len = key_cache.size(2);
  p.batch = slots.size(0);
  p.key_cache = static_cast<nv_bfloat16*>(key_cache.data_ptr());
  p.value_cache = value_cache.data_ptr();
  p.decay_cache = static_cast<float*>(decay_cache.data_ptr());
  p.beta_cache = static_cast<float*>(beta_cache.data_ptr());
  p.key_stride = key_cache.stride(0);
  p.value_stride = value_cache.stride(0);
  p.decay_stride = decay_cache.stride(0);
  p.beta_stride = beta_cache.stride(0);
  p.ring_start = static_cast<const int32_t*>(starts.data_ptr());
  p.counts = static_cast<const int32_t*>(counts.data_ptr());
  p.slots = static_cast<const int32_t*>(slots.data_ptr());
  p.history_slots = history_slots.has_value()
                        ? static_cast<const int32_t*>(history_slots.value().data_ptr())
                        : nullptr;
  p.cu_seqlens = cu.has_value() ? static_cast<const int32_t*>(cu.value().data_ptr()) : nullptr;
  p.logical_window = logical_window;
  p.pad_slot_id = pad;
  p.materialize = dst_slots.has_value();
  if (p.materialize) {
    p.dst_slots = static_cast<const int32_t*>(dst_slots.value().data_ptr());
  } else {
    p.q = static_cast<const nv_bfloat16*>(q.value().data_ptr());
    p.k = static_cast<const nv_bfloat16*>(k.value().data_ptr());
    p.v = static_cast<const nv_bfloat16*>(v.value().data_ptr());
    p.a = static_cast<const nv_bfloat16*>(a.value().data_ptr());
    p.b = static_cast<const nv_bfloat16*>(b.value().data_ptr());
    p.out = static_cast<nv_bfloat16*>(out.value().data_ptr());
    p.A_log = static_cast<const float*>(A_log.value().data_ptr());
    p.dt_bias = static_cast<const float*>(dt_bias.value().data_ptr());
    p.q_sb = q.value().stride(0);
    p.q_st = q.value().stride(1);
    p.k_sb = k.value().stride(0);
    p.k_st = k.value().stride(1);
    p.v_sb = v.value().stride(0);
    p.v_st = v.value().stride(1);
    p.a_sb = a.value().stride(0);
    p.a_st = a.value().stride(1);
    p.b_sb = b.value().stride(0);
    p.b_st = b.value().stride(1);
  }
  ffi::CUDADeviceGuard guard(state.device().device_id);
  auto stream = get_stream(state.device());
  FLASHINFER_CHECK(!commit_first_token || (!p.materialize && logical_window == 0),
                   "first-token commit requires a zero-window verification call");
  const auto dtype = value_cache.dtype();
  const bool cache_delta = dtype.code == kDLFloat && dtype.bits == 32;
  FLASHINFER_CHECK(
      dtype.lanes == 1 && (cache_delta || (dtype.code == kDLBfloat && dtype.bits == 16)),
      "GDP value history must contain BF16 raw V or FP32 corrections");
  if (cache_delta) {
    if (commit_first_token) {
      replay_projected<NUM_HOUSEHOLDER, MAX_WINDOW, NPREDICTED, true, true>
          <<<dim3(p.batch, p.heads), 128, 0, stream>>>(p);
    } else {
      replay_projected<NUM_HOUSEHOLDER, MAX_WINDOW, NPREDICTED, false, true>
          <<<dim3(p.batch, p.heads), 128, 0, stream>>>(p);
    }
  } else {
    if (commit_first_token) {
      replay_projected<NUM_HOUSEHOLDER, MAX_WINDOW, NPREDICTED, true>
          <<<dim3(p.batch, p.heads), 128, 0, stream>>>(p);
    } else {
      replay_projected<NUM_HOUSEHOLDER, MAX_WINDOW, NPREDICTED>
          <<<dim3(p.batch, p.heads), 128, 0, stream>>>(p);
    }
  }
  FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess, "GDP projected replay launch failed");
}
}  // namespace flashinfer::mamba::checkpointing_gdp

namespace flashinfer::mamba::checkpointing_gdp {
void projected_grouped(TensorView pointers, TensorView slot_strides, TensorView src_slots,
                       TensorView dst_slots, TensorView starts, TensorView counts,
                       TensorView active_requests, Optional<TensorView> history_slots,
                       int64_t heads, int64_t ring_len, int64_t state_pool_size,
                       int64_t history_pool_size, int64_t pad, bool cache_delta) {
  ProjectedGroupParams group{};
  auto& p = group.base;
  p.materialize = true;
  p.batch = src_slots.size(1);
  p.heads = heads;
  p.ring_len = ring_len;
  p.pool_size = state_pool_size;
  p.history_pool_size = history_pool_size;
  p.logical_window = MAX_WINDOW;
  p.pad_slot_id = pad;
  p.slots = static_cast<const int32_t*>(src_slots.data_ptr());
  p.dst_slots = static_cast<const int32_t*>(dst_slots.data_ptr());
  p.ring_start = static_cast<const int32_t*>(starts.data_ptr());
  p.counts = static_cast<const int32_t*>(counts.data_ptr());
  p.history_slots = history_slots.has_value()
                        ? static_cast<const int32_t*>(history_slots.value().data_ptr())
                        : nullptr;
  group.pointers = static_cast<const int64_t*>(pointers.data_ptr());
  group.slot_strides = static_cast<const int64_t*>(slot_strides.data_ptr());
  group.active_request_indices = static_cast<const int32_t*>(active_requests.data_ptr());
  group.src_layer_stride = src_slots.stride(0);
  group.dst_layer_stride = dst_slots.stride(0);
  group.layers = pointers.size(0);
  if (p.batch == 0 || group.layers == 0) return;
  ffi::CUDADeviceGuard guard(pointers.device().device_id);
  auto stream = get_stream(pointers.device());
  int sms;
  FLASHINFER_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                          pointers.device().device_id) == cudaSuccess,
                   "Could not query the GPU's SM count");
  int64_t work = int64_t(p.batch) * group.layers * p.heads;
  int blocks = work < sms * 4 ? work : sms * 4;
  if (cache_delta) {
    materialize_projected_group<NUM_HOUSEHOLDER, MAX_WINDOW, true>
        <<<blocks, 128, 0, stream>>>(group);
  } else {
    materialize_projected_group<NUM_HOUSEHOLDER, MAX_WINDOW><<<blocks, 128, 0, stream>>>(group);
  }
  FLASHINFER_CHECK(cudaGetLastError() == cudaSuccess, "GDP grouped materialization launch failed");
}
}  // namespace flashinfer::mamba::checkpointing_gdp
