/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 by FlashInfer team.
 */
#pragma once

#include "checkpointing_gdp.cuh"

namespace flashinfer::mamba::checkpointing_gdp {

__device__ __forceinline__ float group_sum(float x) {
  for (int offset = 4; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset);
  return x;
}

__device__ __forceinline__ bool valid_slot(const Params& p, int slot) {
  return slot != p.pad_slot_id && slot >= 0 && slot < p.pool_size;
}

__device__ __forceinline__ int history_slot(const Params& p, int slot) {
  return p.history_slots ? p.history_slots[slot] : slot;
}

__device__ __forceinline__ bool valid_history(const Params& p, int slot) {
  if (!valid_slot(p, slot)) return false;
  int history = history_slot(p, slot);
  return history >= 0 && history < p.history_pool_size;
}

template <int T>
__device__ __forceinline__ int query_len(const Params& p, int row) {
  return p.cu_seqlens ? p.cu_seqlens[row + 1] - p.cu_seqlens[row] : T;
}

__device__ __forceinline__ int64_t token_base(const Params& p, int row, int64_t sb, int64_t st) {
  return p.cu_seqlens ? int64_t(p.cu_seqlens[row]) * st : int64_t(row) * sb;
}

// Gather before the projection GEMMs. The C preceding rows supply convolution
// context. R = W + T + C keeps those reads disjoint from tentative appends,
// including a full ring wrap. No cursor updates happen here.
template <int W, int T, int C>
__global__ void gather_append(Params p) {
  int row = blockIdx.y;
  int slot = p.slots[row];
  bool valid = valid_history(p, slot);
  int history = valid ? history_slot(p, slot) : 0;
  int count = valid ? p.counts[p.materialize ? row : slot] : -1;
  int start = valid ? p.ring_start[p.materialize ? row : slot] : 0;
  valid = valid && count >= 0 && count <= W && start >= 0 && start < p.ring_len;
  int seq_len = p.materialize ? 0 : query_len<T>(p, row);
  valid = valid && seq_len >= 0 && seq_len <= T;
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < int64_t(W + C) * p.hidden_dim) {
    int token = i / p.hidden_dim, dim = i % p.hidden_dim;
    nv_bfloat16 x = __float2bfloat16(0.f);
    if (valid && token < count + C) {
      int ring = (start + p.ring_len - C + token) % p.ring_len;
      x = p.hidden_cache[int64_t(history) * p.cache_stride + int64_t(ring) * p.hidden_dim + dim];
    }
    p.gathered_hidden[int64_t(row) * (W + C) * p.hidden_dim + i] = x;
  }
  if (!p.materialize && valid && i < int64_t(seq_len) * p.hidden_dim) {
    int token = i / p.hidden_dim, dim = i % p.hidden_dim;
    int ring = (start + count + token) % p.ring_len;
    int64_t src = token_base(p, row, p.hidden_sb, p.hidden_st) + int64_t(token) * p.hidden_st + dim;
    p.hidden_cache[int64_t(history) * p.cache_stride + int64_t(ring) * p.hidden_dim + dim] =
        p.hidden[src];
  }
}

template <int N, int W, int C>
__global__ void convolve_history(Params p) {
  int row = blockIdx.y;
  int kv_dim = N * p.heads * (64 + 128);
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(W) * kv_dim) return;
  int token = i / kv_dim, channel = i % kv_dim;
  int slot = p.slots[row];
  int count = valid_history(p, slot) ? p.counts[p.materialize ? row : slot] : -1;
  float sum = 0.f;
  if (token < count && count <= W) {
    for (int j = 0; j <= C; ++j) {
      float x =
          __bfloat162float(p.projected_kv[(int64_t(row) * (W + C) + token + j) * kv_dim + channel]);
      float weight = __bfloat162float(p.conv_weight[channel * (C + 1) + j]);
      sum = fmaf(x, weight, sum);
    }
    sum = sum / (1.f + expf(-sum));
  }
  // Match the model: convolution/SiLU rounds to BF16 before key normalization.
  p.convolved_kv[int64_t(row) * W * kv_dim + i] = __float2bfloat16(sum);
}

__device__ __forceinline__ float decay(nv_bfloat16 input, float alog, float bias, float clamp) {
  float a = __bfloat162float(input);
  if (clamp > 0.f) {
    float bound = logf(fmaxf(expm1f(clamp * expf(-alog)), 1.17549435e-38f)) - bias;
    a = __bfloat162float(__float2bfloat16(fminf(a, bound)));
  }
  float x = a + bias;
  float dt = x > 20.f ? x : log1pf(expf(x));
  return expf(-expf(alog) * dt);
}

// Eight lanes cooperate on four value rows, each holding 16 key columns.
// This is CAKE's state partition: four reductions per Householder instead of
// sixteen full-warp reductions. The canonical state and feedback stay FP32.
template <int N>
__device__ __forceinline__ void update(float (&s)[4][16], const nv_bfloat16* keys,
                                       const nv_bfloat16* values, const nv_bfloat16* betas,
                                       int heads, int head, float alpha) {
  int lane = threadIdx.x % 8, group = threadIdx.x / 8;
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int j = 0; j < 16; ++j) s[r][j] *= alpha;
#pragma unroll
  for (int hh = 0; hh < N; ++hh) {
    float key[16], norm = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      key[j] = __bfloat162float(keys[(hh * heads + head) * 128 + (j / 4) * 32 + lane * 4 + j % 4]);
      norm = fmaf(key[j], key[j], norm);
    }
    norm = rsqrtf(group_sum(norm) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 16; ++j) key[j] *= norm;
    float beta = 1.f / (1.f + expf(-__bfloat162float(betas[hh * heads + head])));
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) dot = fmaf(s[r][j], key[j], dot);
      dot = group_sum(dot);
      float val = __bfloat162float(values[(hh * heads + head) * 64 + group * 4 + r]);
      float error = beta * (val - dot);
#pragma unroll
      for (int j = 0; j < 16; ++j) s[r][j] = fmaf(error, key[j], s[r][j]);
    }
  }
}

template <int N, int W, int T, int C>
__global__ __launch_bounds__(128, 3) void replay(Params p) {
  int row = blockIdx.x, head = blockIdx.y;
  int slot = p.slots[row];
  if (!valid_history(p, slot)) return;
  int count = p.counts[p.materialize ? row : slot];
  int dst = p.materialize ? p.dst_slots[row] : slot;
  if (count < 0 || count > W || !valid_slot(p, dst)) return;
  int seq_len = p.materialize ? 0 : query_len<T>(p, row);
  if ((!p.materialize && seq_len == 0) || seq_len < 0 || seq_len > T) return;
  int lane = threadIdx.x % 8, group = threadIdx.x / 8;
  float s[4][16];
  int64_t base = int64_t(slot) * p.state_stride + int64_t(head) * 64 * 128;
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int j = 0; j < 16; ++j)
      s[r][j] = p.state[base + (group * 4 + r) * 128 + (j / 4) * 32 + lane * 4 + j % 4];
  float alog = p.A_log[head], bias = p.dt_bias[head];
  int kv_dim = N * p.heads * (64 + 128), ab_dim = (N + 1) * p.heads;
  for (int t = 0; t < count; ++t) {
    auto* vk = p.convolved_kv + (int64_t(row) * W + t) * kv_dim;
    auto* ab = p.projected_ab + (int64_t(row) * (W + C) + C + t) * ab_dim;
    float alpha = decay(ab[N * p.heads + head], alog, bias, p.clamp);
    update<N>(s, vk + N * p.heads * 64, vk, ab, p.heads, head, alpha);
  }
  // Exactly checkpointing_ssu's early-flush rule. Never publish tentative
  // token state. The caller advances cursors only after acceptance is known.
  if (p.materialize || count + seq_len > p.logical_window) {
    int64_t dst_base = int64_t(dst) * p.state_stride + int64_t(head) * 64 * 128;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int j = 0; j < 16; ++j)
        p.state[dst_base + (group * 4 + r) * 128 + (j / 4) * 32 + lane * 4 + j % 4] = s[r][j];
  }
  if (p.materialize) return;
  int64_t qb = token_base(p, row, p.q_sb, p.q_st);
  int64_t kb = token_base(p, row, p.k_sb, p.k_st);
  int64_t vb = token_base(p, row, p.v_sb, p.v_st);
  int64_t ab = token_base(p, row, p.a_sb, p.a_st);
  int64_t bb = token_base(p, row, p.b_sb, p.b_st);
  int64_t ob = p.cu_seqlens ? p.cu_seqlens[row] : int64_t(row) * T;
  for (int t = 0; t < seq_len; ++t) {
    float alpha = decay(p.a[ab + t * p.a_st + head], alog, bias, p.clamp);
    update<N>(s, p.k + kb + t * p.k_st, p.v + vb + t * p.v_st, p.b + bb + t * p.b_st, p.heads, head,
              alpha);
    float query[16], norm = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      query[j] =
          __bfloat162float(p.q[qb + t * p.q_st + head * 128 + (j / 4) * 32 + lane * 4 + j % 4]);
      norm = fmaf(query[j], query[j], norm);
    }
    norm = rsqrtf(group_sum(norm) + 1e-6f) * 0.08838834764831845f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float value = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) value = fmaf(s[r][j], query[j] * norm, value);
      value = group_sum(value);
      if (lane == 0)
        p.out[((ob + t) * p.heads + head) * 64 + group * 4 + r] = __float2bfloat16(value);
    }
  }
}

// Materialized checkpoints also need the preceding layer inputs. Gathered
// scratch makes in-place materialization safe even when the ring wraps.
template <int W, int C>
__global__ void materialize_context(Params p) {
  int row = blockIdx.y;
  int count = p.counts[row], src = p.slots[row], dst = p.dst_slots[row];
  if (count < 0 || count > W || !valid_history(p, src) || !valid_slot(p, dst)) return;
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(C) * p.hidden_dim) return;
  auto value = p.gathered_hidden[(int64_t(row) * (W + C) + count) * p.hidden_dim + i];
  if (p.canonical_context) {
    p.canonical_context[int64_t(dst) * p.context_stride + i] = value;
  } else if (valid_history(p, dst)) {
    int history = history_slot(p, dst);
    p.hidden_cache[int64_t(history) * p.cache_stride + int64_t(p.ring_len - C) * p.hidden_dim + i] =
        value;
  }
}

}  // namespace flashinfer::mamba::checkpointing_gdp
