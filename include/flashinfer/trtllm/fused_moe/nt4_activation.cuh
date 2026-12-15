/*
 * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace flashinfer {

// Preserve the packed FP4 values and FP8 block scales exactly while expanding
// token rows into expert order. The pinned cubins provide a non-routed identity
// GEMM, so NT4 performs this permutation explicitly before FC1.
static __global__ void nt4_permute_nvfp4_kernel(uint8_t const* input, uint8_t const* input_sf,
                                                float const* token_scales,
                                                int32_t const* expanded_to_permuted,
                                                uint8_t* output, uint8_t* output_sf,
                                                float* output_token_scales, int64_t assignments,
                                                int32_t top_k, int32_t hidden, int32_t sf_rows) {
  int32_t const sf_cols = hidden / 16;
  for (int64_t assignment = blockIdx.x; assignment < assignments; assignment += gridDim.x) {
    int32_t const row = expanded_to_permuted[assignment];
    if (row < 0) continue;
    int64_t const token = assignment / top_k;
    for (int32_t col = threadIdx.x; col < hidden / 2; col += blockDim.x) {
      output[static_cast<int64_t>(row) * (hidden / 2) + col] = input[token * (hidden / 2) + col];
    }
    for (int32_t col = threadIdx.x; col < sf_cols; col += blockDim.x) {
      int64_t offset = static_cast<int64_t>(row) * sf_cols + col;
      if (sf_rows != 0) {
        int32_t const inner_row = sf_rows == 128 ? (row % 32) * 4 + (row % 128) / 32 : row % 8;
        offset =
            (static_cast<int64_t>(row / sf_rows) * ((sf_cols + 3) / 4) + col / 4) * sf_rows * 4 +
            inner_row * 4 + col % 4;
      }
      output_sf[offset] = input_sf[token * sf_cols + col];
    }
    if (threadIdx.x == 0) output_token_scales[row] = token_scales[token];
  }
}

inline void launch_nt4_permute_nvfp4(void const* input, void const* input_sf,
                                     void const* token_scales, int32_t const* expanded_to_permuted,
                                     void* output, void* output_sf, void* output_token_scales,
                                     int64_t assignments, int32_t top_k, int32_t hidden,
                                     int32_t sf_rows, cudaStream_t stream) {
  if (assignments == 0) return;
  int32_t const blocks = assignments < 65535 ? static_cast<int32_t>(assignments) : 65535;
  nt4_permute_nvfp4_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<uint8_t const*>(input), static_cast<uint8_t const*>(input_sf),
      static_cast<float const*>(token_scales), expanded_to_permuted, static_cast<uint8_t*>(output),
      static_cast<uint8_t*>(output_sf), static_cast<float*>(output_token_scales), assignments,
      top_k, hidden, sf_rows);
}

// The identity FC1 cubins consume expert-ordered rows for BF16 as well.
static __global__ void nt4_permute_bf16_kernel(__nv_bfloat16 const* input,
                                               int32_t const* expanded_to_permuted,
                                               __nv_bfloat16* output, int64_t assignments,
                                               int32_t top_k, int32_t hidden) {
  for (int64_t assignment = blockIdx.x; assignment < assignments; assignment += gridDim.x) {
    int32_t const row = expanded_to_permuted[assignment];
    if (row < 0) continue;
    int64_t const token = assignment / top_k;
    for (int32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
      output[static_cast<int64_t>(row) * hidden + col] = input[token * hidden + col];
    }
  }
}

inline void launch_nt4_permute_bf16(void const* input, int32_t const* expanded_to_permuted,
                                    void* output, int64_t assignments, int32_t top_k,
                                    int32_t hidden, cudaStream_t stream) {
  if (assignments == 0) return;
  int32_t const blocks = assignments < 65535 ? static_cast<int32_t>(assignments) : 65535;
  nt4_permute_bf16_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<__nv_bfloat16 const*>(input), expanded_to_permuted,
      static_cast<__nv_bfloat16*>(output), assignments, top_k, hidden);
}

// FC1 has already rounded its dequantized output to BF16. Keep the NT4
// clamp, square and routing multiplication separated by the same BF16 casts.
template <typename Weight>
__global__ void nt4_relu2_route_kernel(__nv_bfloat16* values, Weight const* weights,
                                       int32_t const* expanded_to_permuted,
                                       int32_t const* tile_experts, float const* clamps,
                                       int64_t assignments, int32_t width, int32_t tile_n) {
  for (int64_t assignment = blockIdx.x; assignment < assignments; assignment += gridDim.x) {
    int32_t const row = expanded_to_permuted[assignment];
    if (row < 0) continue;
    int32_t const expert = tile_experts[row / tile_n];
    float const clamp = clamps[expert];
    float const weight = static_cast<float>(weights[assignment]);
    for (int32_t col = threadIdx.x; col < width; col += blockDim.x) {
      int64_t const offset = static_cast<int64_t>(row) * width + col;
      float value = __bfloat162float(values[offset]);
      if (clamp > 0.f) {
        value = __bfloat162float(__float2bfloat16_rn(clamp * tanhf(value / clamp)));
      }
      value = fmaxf(value, 0.f);
      value = __bfloat162float(__float2bfloat16_rn(value * value));
      values[offset] = __float2bfloat16_rn(value * weight);
    }
  }
}

inline void launch_nt4_relu2_route(void* values, void const* weights, bool weights_fp32,
                                   int32_t const* expanded_to_permuted, int32_t const* tile_experts,
                                   float const* clamps, int64_t assignments, int32_t width,
                                   int32_t tile_n, cudaStream_t stream) {
  if (assignments == 0) return;
  int32_t const blocks = assignments < 65535 ? static_cast<int32_t>(assignments) : 65535;
  auto* data = static_cast<__nv_bfloat16*>(values);
  if (weights_fp32) {
    nt4_relu2_route_kernel<<<blocks, 256, 0, stream>>>(data, static_cast<float const*>(weights),
                                                       expanded_to_permuted, tile_experts, clamps,
                                                       assignments, width, tile_n);
  } else {
    nt4_relu2_route_kernel<<<blocks, 256, 0, stream>>>(
        data, static_cast<__nv_bfloat16 const*>(weights), expanded_to_permuted, tile_experts,
        clamps, assignments, width, tile_n);
  }
}

}  // namespace flashinfer
