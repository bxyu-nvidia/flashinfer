/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 by FlashInfer team.
 */
#include "tvm_ffi_utils.h"
using tvm::ffi::Optional;
namespace flashinfer::mamba::checkpointing_gdp {
void prepare(TensorView, TensorView, TensorView, TensorView, Optional<TensorView>, TensorView,
             Optional<TensorView>, bool, int64_t, Optional<TensorView>);
void run(TensorView, TensorView, TensorView, TensorView, TensorView, TensorView, TensorView,
         TensorView, TensorView, TensorView, TensorView, TensorView, Optional<TensorView>,
         Optional<TensorView>, Optional<TensorView>, Optional<TensorView>, Optional<TensorView>,
         Optional<TensorView>, Optional<TensorView>, Optional<TensorView>, double, int64_t, int64_t,
         Optional<TensorView>, Optional<TensorView>);
void projected(TensorView, TensorView, TensorView, TensorView, TensorView, TensorView, TensorView,
               TensorView, Optional<TensorView>, Optional<TensorView>, Optional<TensorView>,
               Optional<TensorView>, Optional<TensorView>, Optional<TensorView>,
               Optional<TensorView>, Optional<TensorView>, Optional<TensorView>,
               Optional<TensorView>, Optional<TensorView>, int64_t, int64_t, bool);
void projected_grouped(TensorView, TensorView, TensorView, TensorView, TensorView, TensorView,
                       TensorView, Optional<TensorView>, int64_t, int64_t, int64_t, int64_t,
                       int64_t, bool);
}  // namespace flashinfer::mamba::checkpointing_gdp
TVM_FFI_DLL_EXPORT_TYPED_FUNC(prepare, flashinfer::mamba::checkpointing_gdp::prepare);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, flashinfer::mamba::checkpointing_gdp::run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(projected, flashinfer::mamba::checkpointing_gdp::projected);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(projected_grouped,
                              flashinfer::mamba::checkpointing_gdp::projected_grouped);
