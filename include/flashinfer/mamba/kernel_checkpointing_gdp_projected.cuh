/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 by FlashInfer team.
 */
#pragma once

#include "kernel_checkpointing_gdp.cuh"

namespace flashinfer::mamba::checkpointing_gdp {

struct ProjectedParams : Params {
  nv_bfloat16* key_cache;
  // BF16 stores raw V; FP32 stores the correction computed during verification.
  void* value_cache;
  float *decay_cache, *beta_cache;
  int64_t key_stride, value_stride, decay_stride, beta_stride;
};

__device__ __forceinline__ float2 replay_mul2(float2 a, float b) {
#if __CUDA_ARCH__ >= 1000
  float2 result, scale = make_float2(b, b);
  asm("mul.rn.ftz.f32x2 %0, %1, %2;"
      : "=l"(*reinterpret_cast<unsigned long long*>(&result))
      : "l"(*reinterpret_cast<unsigned long long*>(&a)),
        "l"(*reinterpret_cast<unsigned long long*>(&scale)));
  return result;
#else
  return make_float2(a.x * b, a.y * b);
#endif
}

__device__ __forceinline__ float2 replay_fma2(float2 a, float2 b, float2 c) {
#if __CUDA_ARCH__ >= 1000
  float2 result;
  asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
      : "=l"(*reinterpret_cast<unsigned long long*>(&result))
      : "l"(*reinterpret_cast<unsigned long long*>(&a)),
        "l"(*reinterpret_cast<unsigned long long*>(&b)),
        "l"(*reinterpret_cast<unsigned long long*>(&c)));
  return result;
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float replay_warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffff, value, offset);
  return value;
}

template <int N, int W, int T>
struct ProjectedShared {
  float keys[W * N][128];
  float values[W * N][64];
  float beta[W * N];
  float alpha[W];
  float query[T][128];
};

// Each warp normalizes a complete key once, shared by all 64 value rows.
template <int N, int W, int T, bool HISTORY, bool CACHE_DELTA>
__device__ __forceinline__ void load_projected(ProjectedParams p, ProjectedShared<N, W, T>& shared,
                                               int row, int head, int history, int start, int count,
                                               int length) {
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int64_t kb = HISTORY ? 0 : token_base(p, row, p.k_sb, p.k_st);
  int64_t vb = HISTORY ? 0 : token_base(p, row, p.v_sb, p.v_st);
  int64_t ab = HISTORY ? 0 : token_base(p, row, p.a_sb, p.a_st);
  int64_t bb = HISTORY ? 0 : token_base(p, row, p.b_sb, p.b_st);
  for (int item = warp; item < length * N; item += 4) {
    int t = item / N, hh = item % N;
    int ring = (start + (HISTORY ? t : count + t)) % p.ring_len;
    int64_t cache_item = (int64_t(head) * p.ring_len + ring) * N + hh;
    const nv_bfloat16* key = HISTORY
                                 ? p.key_cache + int64_t(history) * p.key_stride + cache_item * 128
                                 : p.k + kb + t * p.k_st + (hh * p.heads + head) * 128;
    uint2 packed = *reinterpret_cast<const uint2*>(key + lane * 4);
    nv_bfloat16* raw = reinterpret_cast<nv_bfloat16*>(&packed);
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(raw[j]);
    float norm = x[0] * x[0] + x[1] * x[1];
    norm = fmaf(x[2], x[2], norm);
    norm = fmaf(x[3], x[3], norm);
    norm = rsqrtf(replay_warp_sum(norm) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) shared.keys[item][lane * 4 + j] = x[j] * norm;
    nv_bfloat162 raw_value;
    float2 value;
    if constexpr (HISTORY && CACHE_DELTA) {
      value = *reinterpret_cast<const float2*>(static_cast<const float*>(p.value_cache) +
                                               int64_t(history) * p.value_stride + cache_item * 64 +
                                               lane * 2);
    } else {
      const nv_bfloat16* val = HISTORY ? static_cast<const nv_bfloat16*>(p.value_cache) +
                                             int64_t(history) * p.value_stride + cache_item * 64
                                       : p.v + vb + t * p.v_st + (hh * p.heads + head) * 64;
      raw_value = *reinterpret_cast<const nv_bfloat162*>(val + lane * 2);
      value = __bfloat1622float2(raw_value);
    }
    *reinterpret_cast<float2*>(&shared.values[item][lane * 2]) = value;
    if (!HISTORY) {
      *reinterpret_cast<uint2*>(p.key_cache + int64_t(history) * p.key_stride + cache_item * 128 +
                                lane * 4) = packed;
      if constexpr (!CACHE_DELTA)
        *reinterpret_cast<nv_bfloat162*>(static_cast<nv_bfloat16*>(p.value_cache) +
                                         int64_t(history) * p.value_stride + cache_item * 64 +
                                         lane * 2) = raw_value;
    }
    if (lane == 0) {
      float beta =
          HISTORY
              ? p.beta_cache[int64_t(history) * p.beta_stride + cache_item]
              : 1.f / (1.f + expf(-__bfloat162float(p.b[bb + t * p.b_st + hh * p.heads + head])));
      shared.beta[item] = beta;
      if (!HISTORY) p.beta_cache[int64_t(history) * p.beta_stride + cache_item] = beta;
      if (hh == 0) {
        int64_t index = int64_t(history) * p.decay_stride + head * p.ring_len + ring;
        float alpha = HISTORY
                          ? p.decay_cache[index]
                          : decay(p.a[ab + t * p.a_st + head], p.A_log[head], p.dt_bias[head], 0.f);
        shared.alpha[t] = alpha;
        if (!HISTORY) p.decay_cache[index] = alpha;
      }
    }
  }
  if (!HISTORY) {
    int64_t qb = token_base(p, row, p.q_sb, p.q_st);
    for (int t = warp; t < length; t += 4) {
      float x[4], norm = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(p.q[qb + t * p.q_st + head * 128 + lane * 4 + j]);
        norm = fmaf(x[j], x[j], norm);
      }
      norm = rsqrtf(replay_warp_sum(norm) + 1e-6f) * 0.08838834764831845f;
#pragma unroll
      for (int j = 0; j < 4; ++j) shared.query[t][lane * 4 + j] = x[j] * norm;
    }
  }
}

template <int N, int W, int T, bool HISTORY, bool CACHE_DELTA>
__device__ __forceinline__ void update_projected_shared(float2 (&state)[4][8],
                                                        const ProjectedShared<N, W, T>& shared,
                                                        int t, float* delta_out) {
  int lane = threadIdx.x % 8, group = threadIdx.x / 8;
  float alpha = shared.alpha[t];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) state[r][j] = replay_mul2(state[r][j], alpha);
#pragma unroll
  for (int hh = 0; hh < N; ++hh) {
    float2 key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      key[j] = *reinterpret_cast<const float2*>(
          &shared.keys[t * N + hh][(j / 2) * 32 + lane * 4 + (j % 2) * 2]);
    float beta = shared.beta[t * N + hh];
    float errors[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float error;
      if constexpr (HISTORY && CACHE_DELTA) {
        // The accepted prefix reconstructs exactly the verification state.
        // Reuse its FP32 correction, retaining identical outer-product FMAs.
        error = shared.values[t * N + hh][group * 4 + r];
      } else {
        float2 dot = make_float2(0.f, 0.f);
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = replay_fma2(state[r][j], key[j], dot);
        error = beta * (shared.values[t * N + hh][group * 4 + r] - group_sum(dot.x + dot.y));
        if constexpr (CACHE_DELTA) errors[r] = error;
      }
      float2 err = make_float2(error, error);
#pragma unroll
      for (int j = 0; j < 8; ++j) state[r][j] = replay_fma2(err, key[j], state[r][j]);
    }
    if constexpr (!HISTORY && CACHE_DELTA) {
      if (lane == 0)
        *reinterpret_cast<float4*>(delta_out + hh * 64 + group * 4) =
            make_float4(errors[0], errors[1], errors[2], errors[3]);
    }
  }
}

template <int N, int W, int T, bool COMMIT_FIRST = false, bool CACHE_DELTA = false>
__device__ __forceinline__ void replay_projected_body(ProjectedParams p, int row, int head,
                                                      ProjectedShared<N, W, T>& shared) {
  int slot = p.slots[row];
  if (!valid_history(p, slot)) return;
  int history = history_slot(p, slot);
  int count = p.counts[p.materialize ? row : slot];
  int start = p.ring_start[p.materialize ? row : slot];
  int dst = p.materialize ? p.dst_slots[row] : slot;
  if (count < 0 || count > W || !valid_slot(p, dst) || start < 0 || start >= p.ring_len) return;
  int length = p.materialize ? 0 : query_len<T>(p, row);
  if ((!p.materialize && length == 0) || length < 0 || length > T) return;
  int lane = threadIdx.x % 8, group = threadIdx.x / 8;
  load_projected<N, W, T, true, CACHE_DELTA>(p, shared, row, head, history, start, count, count);
  float2 state[4][8];
  int64_t base = int64_t(slot) * p.state_stride + int64_t(head) * 64 * 128;
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4 value = *reinterpret_cast<const float4*>(p.state + base + (group * 4 + r) * 128 +
                                                      j * 32 + lane * 4);
      state[r][j * 2] = make_float2(value.x, value.y);
      state[r][j * 2 + 1] = make_float2(value.z, value.w);
    }
  __syncthreads();
  for (int t = 0; t < count; ++t)
    update_projected_shared<N, W, T, true, CACHE_DELTA>(state, shared, t, nullptr);
  if (p.materialize || (!COMMIT_FIRST && count + length > p.logical_window)) {
    int64_t dest = int64_t(dst) * p.state_stride + int64_t(head) * 64 * 128;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        *reinterpret_cast<float4*>(p.state + dest + (group * 4 + r) * 128 + j * 32 + lane * 4) =
            make_float4(state[r][j * 2].x, state[r][j * 2].y, state[r][j * 2 + 1].x,
                        state[r][j * 2 + 1].y);
  }
  if (p.materialize) return;
  // Complete history reads before current-token writes can wrap the same ring.
  __syncthreads();
  load_projected<N, W, T, false, CACHE_DELTA>(p, shared, row, head, history, start, count, length);
  __syncthreads();
  int64_t ob = p.cu_seqlens ? p.cu_seqlens[row] : int64_t(row) * T;
  for (int t = 0; t < length; ++t) {
    float* delta_out = nullptr;
    if constexpr (CACHE_DELTA)
      delta_out = static_cast<float*>(p.value_cache) + int64_t(history) * p.value_stride +
                  ((int64_t(head) * p.ring_len + (start + count + t) % p.ring_len) * N) * 64;
    update_projected_shared<N, W, T, false, CACHE_DELTA>(state, shared, t, delta_out);
    if (COMMIT_FIRST && t == 0) {
      int64_t dest = int64_t(dst) * p.state_stride + int64_t(head) * 64 * 128;
#pragma unroll
      for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          *reinterpret_cast<float4*>(p.state + dest + (group * 4 + r) * 128 + j * 32 + lane * 4) =
              make_float4(state[r][j * 2].x, state[r][j * 2].y, state[r][j * 2 + 1].x,
                          state[r][j * 2 + 1].y);
    }
    float2 query[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      query[j] =
          *reinterpret_cast<const float2*>(&shared.query[t][(j / 2) * 32 + lane * 4 + (j % 2) * 2]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float2 dot = make_float2(0.f, 0.f);
#pragma unroll
      for (int j = 0; j < 8; ++j) dot = replay_fma2(state[r][j], query[j], dot);
      float value = group_sum(dot.x + dot.y);
      if (lane == 0)
        p.out[((ob + t) * p.heads + head) * 64 + group * 4 + r] = __float2bfloat16(value);
    }
  }
}

template <int N, int W, int T, bool COMMIT_FIRST = false, bool CACHE_DELTA = false>
__global__ __launch_bounds__(128, 4) void replay_projected(ProjectedParams p) {
  __shared__ ProjectedShared<N, W, T> shared;
  replay_projected_body<N, W, T, COMMIT_FIRST, CACHE_DELTA>(p, blockIdx.x, blockIdx.y, shared);
}

struct ProjectedGroupParams {
  ProjectedParams base;
  // Per-layer columns: canonical state, K, V, decay, beta.
  const int64_t *pointers, *slot_strides;
  const int32_t* active_request_indices;
  int64_t src_layer_stride, dst_layer_stride;
  int layers;
};

// Like Mamba2 materialization, a bounded CTA pool walks compacted requests.
// An empty plan exits without launching a separate kernel for every layer.
template <int N, int W, bool CACHE_DELTA = false>
__global__ __launch_bounds__(128, 4) void materialize_projected_group(ProjectedGroupParams group) {
  __shared__ ProjectedShared<N, W, 1> shared;
  int64_t total = int64_t(group.base.batch) * group.layers * group.base.heads;
  for (int64_t work = blockIdx.x; work < total; work += gridDim.x) {
    int head = work % group.base.heads;
    int64_t request_layer = work / group.base.heads;
    int layer = request_layer % group.layers;
    int row = group.active_request_indices[request_layer / group.layers];
    if (row < 0) break;
    if (row >= group.base.batch) return;
    ProjectedParams p = group.base;
    const int64_t* pointers = group.pointers + layer * 5;
    const int64_t* strides = group.slot_strides + layer * 5;
    p.state = reinterpret_cast<float*>(pointers[0]);
    p.key_cache = reinterpret_cast<nv_bfloat16*>(pointers[1]);
    p.value_cache = reinterpret_cast<void*>(pointers[2]);
    p.decay_cache = reinterpret_cast<float*>(pointers[3]);
    p.beta_cache = reinterpret_cast<float*>(pointers[4]);
    p.state_stride = strides[0];
    p.key_stride = strides[1];
    p.value_stride = strides[2];
    p.decay_stride = strides[3];
    p.beta_stride = strides[4];
    p.slots += layer * group.src_layer_stride;
    p.dst_slots += layer * group.dst_layer_stride;
    replay_projected_body<N, W, 1, false, CACHE_DELTA>(p, row, head, shared);
    __syncthreads();
  }
}
}  // namespace flashinfer::mamba::checkpointing_gdp
