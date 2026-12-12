# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Native GDP hidden-input ReplaySSM, following checkpointing_ssu's JIT layout."""

import jinja2

from ...compilation_context import CompilationContext
from .. import env as jit_env
from ..core import JitSpec, gen_jit_spec
from ..utils import write_if_different


def gen_checkpointing_gdp_module(
    num_householder: int, max_window: int, npredicted: int
) -> JitSpec:
    if not 1 <= num_householder <= 4:
        raise ValueError("num_householder must be in [1, 4]")
    if not 1 <= npredicted <= max_window <= 16:
        raise ValueError("require 1 <= npredicted <= max_window <= 16")
    uri = (
        f"checkpointing_gdp_bf16_f32_v9_n{num_householder}_w{max_window}_t{npredicted}"
    )
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    template = (
        jit_env.FLASHINFER_CSRC_DIR / "checkpointing_gdp_customize_config.jinja"
    ).read_text()
    write_if_different(
        directory / "checkpointing_gdp_config.inc",
        jinja2.Template(template).render(
            num_householder=num_householder,
            max_window=max_window,
            npredicted=npredicted,
        ),
    )
    sources = []
    for name in ("checkpointing_gdp.cu", "checkpointing_gdp_jit_binding.cu"):
        dst = directory / name
        write_if_different(dst, (jit_env.FLASHINFER_CSRC_DIR / name).read_text())
        sources.append(dst)
    return gen_jit_spec(
        uri,
        sources,
        extra_cuda_cflags=CompilationContext().get_nvcc_flags_list(
            supported_major_versions=[8, 9, 10, 11, 12]
        ),
    )
