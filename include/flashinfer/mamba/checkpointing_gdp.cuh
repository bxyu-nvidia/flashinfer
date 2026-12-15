/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 by FlashInfer team.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace flashinfer::mamba::checkpointing_gdp {

// Like checkpointing_ssu, the scheduler owns ring_start and accepted counts.
// A ring row is the input of the layer's projection, not the model embedding.
struct Params {
  float* state;
  nv_bfloat16* hidden_cache;
  const nv_bfloat16 *hidden, *projected_kv, *projected_ab, *conv_weight;
  nv_bfloat16 *gathered_hidden, *convolved_kv, *out, *canonical_context;
  const nv_bfloat16 *q, *k, *v, *a, *b;
  const float *A_log, *dt_bias;
  const int32_t *ring_start, *counts, *slots, *dst_slots, *cu_seqlens, *history_slots;
  int batch, heads, hidden_dim, ring_len, pool_size, pad_slot_id, logical_window;
  int history_pool_size;
  int64_t state_stride, cache_stride, context_stride;
  int64_t hidden_sb, hidden_st, q_sb, q_st, k_sb, k_st, v_sb, v_st;
  int64_t a_sb, a_st, b_sb, b_st;
  float clamp;
  bool materialize;
};

}  // namespace flashinfer::mamba::checkpointing_gdp
