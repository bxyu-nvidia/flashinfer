# GDP ReplaySSM with hidden-input history

`flashinfer.mamba.checkpointing_gdp` follows Mamba2's `checkpointing_ssu`
implementation pattern: framework-independent CUDA in
`include/flashinfer/mamba/kernel_checkpointing_gdp.cuh` (parameters in
`checkpointing_gdp.cuh`), TVM-FFI launchers/bindings in
`csrc/checkpointing_gdp*`, a JIT generator in `flashinfer/jit/mamba`, and
caller-owned state, ring metadata, output, and scratch.

The replay cache stores the exact BF16 input of **this GDP layer's input
projection**, not the model embedding or a previous layer's residual. Two
BF16 GEMMs reconstruct historical V/K and beta/decay logits. The native kernel
recomputes width-4 causal convolution and SiLU, rounds their result to BF16,
and applies GDP's FP32 decay, normalized keys, and sequential Householder
updates. Q and the output gate are not reprojected for historical tokens.
The weight slices are views of the existing packed NT4 weight, not copies.

GDP's recurrence is different from Mamba2's scalar-decay additive update, so
the new kernel uses its own FP32 delta-rule feedback rather than substituting
Mamba2's recurrence. This first implementation prioritizes correct replay
semantics; it is not a tensor-core optimization of the GDP recurrence.

## Contract shared with Mamba2

Let `W` be the logical window, `T` the maximum current verification length,
`p` the accepted history count, and `s` the first live history position.

- `state[slot]` is the FP32 canonical state before that accepted history.
- The caller owns per-slot int32 `ring_start=s` and
  `prev_num_accepted_tokens=p`.
- The kernel reconstructs the `p` accepted tokens, then evaluates the current
  query window. It writes the reconstructed canonical state only when
  `p + query_len > W`; tentative token states are never published.
- All current hidden inputs are appended at `(s+p+i) % R`. Once sampling has
  decided `accepted`, the caller advances `s=(s+p)%R, p=accepted` on flush,
  otherwise `p=p+accepted`. Rejected entries are overwritten by the next call.
- Ragged requests use int32 `cu_seqlens` with packed `[1,total_tokens,...]`
  tensors, just like `checkpointing_ssu`. Padding and empty rows leave output
  and state unchanged. Slots must be unique within a call.

The hidden ring has `R = max(W, T) + T + 3` rows. The three rows preceding `s` provide
the convolution context for the first replayed token. Retaining Mamba2's
append-before-cursor-update semantics requires these rows to remain disjoint
from the tentative append region; this version deliberately does not use the
more aggressive 24-row/changed-write-order proposal.

Current-token projection, convolution, convolution-state rollback, output
gating, and output projection remain in the model's ordinary path, exactly as
they do around the Mamba2 ReplaySSM API. Pass the raw current layer input and
the resulting convolved, unnormalized Q/K/V plus BF16 gate logits to
`checkpointing_gdp`. The API handles the decay-logit clamp and its BF16 rounding
for both current and historical tokens. Passing already-clamped current decay
logits is also supported.

## Allocation and use

```python
from flashinfer.mamba import (
    allocate_checkpointing_gdp_scratch,
    checkpointing_gdp,
    gdp_replayssm_materialize,
)

# NT4 TP1: heads=40, hidden_dim=5632, N=3, W=16, MTP7 means T=8.
history = torch.zeros(pool_size, 27, 5632, dtype=torch.bfloat16, device="cuda")
starts = torch.zeros(pool_size, dtype=torch.int32, device="cuda")
counts = torch.zeros_like(starts)
scratch = allocate_checkpointing_gdp_scratch(
    batch_size, 5632, 40, num_householder=3, max_window=16, device="cuda"
)
checkpointing_gdp(
    state, history, starts, counts, layer_input, q, k, v, a, b,
    A_log, dt_bias, in_proj_weight, conv_weight, out, slots, scratch,
)
# Apply the scheduler's accepted-count/cursor update described above.
```

Weights follow NT4's `[output_gate, V, K, Q, beta_logits, decay_logits]`
packing. Projection and convolution have no bias; convolution weights have
shape `[N*H*192 + H*128, 4]`. Current tensors may have strided batch/token
dimensions with dense head dimensions. State/history may have padding between
physical slots. All pointer arithmetic involving slot strides is 64-bit.

Scratch and `out` must be allocated before graph capture. Warm the shape
eagerly first. Scratch is per active batch, not per physical cache slot;
reuse it across layers executed sequentially on the same stream. Do not share
it across concurrent calls on different streams. Historical GEMMs use the
fixed `W+3` rows, including zero padding when the live history is shorter,
so the present implementation pays for the maximum history shape each call.

## Prefix checkpoints and slot migration

For a fresh sequence, zero canonical state, history, and cursors. When importing
a prefill checkpoint, store its last three **layer-input hidden states** in
`history[slot,-3:]`, left-padding with zeros for a shorter prompt, and set the
cursors to zero. The model's ordinary convolution state must also be imported.

`gdp_replayssm_materialize` takes batch-sized source/destination slots,
ring starts, and replay-prefix lengths. It publishes the FP32 state and the
preceding three hidden inputs into the destination, then the caller resets
destination cursors to zero. Negative prefix lengths and padded slots skip;
zero prefix length copies the state exactly. In-place materialization is
supported, but cross-row source/destination aliasing is not. Moving a live
request copies the state, the entire hidden ring, and its two cursors.

## Memory and limits

For one TP1 NT4 GDP layer and physical slot, W16/T8:

| Persistent replay tensor | Shape | Dtype | Size |
|---|---|---|---:|
| Layer-input history, including convolution context | `[27,5632]` | BF16 | 297 KiB |

This replaces 1,095 KiB of K/V/decay/beta history (72.9% less). The FP32
canonical state, ordinary convolution cache, and attention KV are unchanged.
Batch scratch adds about 1.75 MiB per active row and can be reused sequentially
across layers. The scheduler's decision to allocate history for all physical
slots versus only live states is outside this kernel.

Supported: BF16 inputs/weights, FP32 `[H,64,128]` state, equal Q/K/V head
counts, 1–4 Householder updates, width-4 SiLU convolution, and
`1 <= T <= 16` and `0 <= W <= 16`. The scratch capacity is `max(W, T)`. This is an inference API, without autograd. Reprojection
with a different GEMM shape can change BF16 rounding; bitwise equivalence is
not promised. Weights must remain fixed while a cached state/history is live;
clear or rebuild both after a weight refit. Full-model serving integration
and end-to-end accuracy/throughput require separate validation.

Correctness tests: `pytest tests/mamba/test_checkpointing_gdp.py`.

## Bounded history and projected-input variant

Both APIs accept `history_slot_indices`, an int32 physical-slot-to-history-slot
map. Canonical GDP/conv checkpoints stay indexed by the physical cache; history
is allocated only for live requests. A cached prefix does not own a ring. Hidden
materialization can write the last three hidden inputs directly to the physical
`canonical_context` tensor, so importing a checkpoint needs no remote history.

`checkpointing_gdp_projected` and `gdp_replayssm_materialize_projected` offer a
post-convolution alternative. They cache raw BF16 K/V plus FP32 decay/beta,
avoiding historical projection GEMMs. Their native kernel preloads accepted
history before writing the next window; this allows `R = W + T`, including W0.
Current-token decay logits must already have the model's clamp applied. Windows
are ragged via `cu_seqlens`, and metadata remains caller-owned as above.

For TP1 NT4, MTP7, W0, 40 GDP layers, and 256 live requests:

| History variant | Per-layer/request | Total live history per GPU |
|---|---:|---:|
| Hidden inputs `[19,5632]`, BF16 | 209 KiB | 2.041 GiB |
| K/V `[40,8,3,128/64]`, BF16; gates FP32 | 365 KiB | 3.564 GiB |

These totals do not grow with attention context or cached-prefix count. The two
cursors and lookup map still cost 12 bytes per physical slot per cache group.
Canonical state, convolution context, and attention KV are additional storage.

The local vLLM align-mode integration owns a fixed pool of `max_num_seqs` history
slots, preserves ownership through scheduling pauses/reordering, and releases
it on finish/preemption. `--use-replayssm --replayssm-buffer-len 0` selects the
projected-input native path by default. `VLLM_GDP_REPLAY_HIDDEN_INPUTS=1` selects
hidden-input replay. These options must agree across PD participants; canonical
checkpoints transfer, while histories and ownership maps remain engine-local.

Microbenchmarks: `python benchmarks/bench_checkpointing_gdp.py --output result.json`.
Full-model accuracy, end-to-end throughput, and usable capacity remain separate
validation requirements; kernel parity alone does not establish them.


### Grouped projected-state publication

`gdp_replayssm_materialize_projected_grouped` uses the same native GDP recurrence
as per-layer publication, with a bounded CTA pool across layers and compacted
active request indices, following Mamba2's materializer. A negative active index
terminates the plan; callers pass only current request rows. Pointer and slot-stride
tables preserve each layer's allocation and row padding. State/history dependency
tensors expose indirect memory accesses to PyTorch compilation and tracing.

`benchmarks/bench_checkpointing_gdp_materialize.py` compares per-layer calls, one
grouped call, and groups of ten layers, reporting both CUDA-event/CUPTI time and
Python-inclusive wall time. Empty plans and sparse publication are included.
