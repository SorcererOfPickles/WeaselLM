# Causal Linear Attention (`Attention.mechanism='linear'`)

Status: **SUPPORTED** (`weasellm.registry.capabilities`, status flipped from
`EXPERIMENTAL` after the acceptance tests below existed and passed).  The L3
`SDPA_Core` exposes the same mechanism.

## What it computes

For a single head, with the feature map `φ(x) = elu(x) + 1`:

```
num_i = φ(q_i) · Σ_{j≤i} φ(k_j) v_jᵀ
den_i = φ(q_i) · Σ_{j≤i} φ(k_j)
out_i = num_i / (den_i + 1e-6)
```

No softmax, no score matrix; the causal prefix is the only dependency.  `Attention`
applies its normal Q/K/V/O projections, optional QK-Norm, RoPE and value-residual
first, then expands GQA K/V heads (`repeat_interleave`) and calls the kernel;
`SDPA_Core` calls exactly the same function.

## Algorithm: chunked scan

The prefix sums are never materialised (that would be `S × D × Dv`).  The sequence is
processed in blocks of `C` (default 64, `weasellm.registry.capabilities.LINEAR_ATTN_CHUNK`):

1. **intra-chunk** — `φ(q_c) φ(k_c)ᵀ` is a `C × C` matrix, masked with `torch.tril`, then
   multiplied by `v_c`; the masked denominator is its row sum;
2. **inter-chunk** — a running `D × Dv` state `Σ φ(k) vᵀ` and a `D`-vector normaliser
   `Σ φ(k)` are carried from block to block and read by the next block's queries.

Memory is therefore `O(D²)` for the state plus `O(S · Dv)` for the output — there is no
`O(S · D²)` cumulative tensor and no `S × S` matrix.  For a sequence shorter than the
requested block the effective block is `S // 2`, so even then the largest score matrix
is strictly smaller than `S × S` (for `S > 1`).

The scan accumulates in **fp32** for every input dtype: the normaliser is a sum of
`φ(k) ≥ 0` over the whole prefix and overflows fp16 (ceiling 65,504).  fp32/bf16/fp16
inputs only change the projection matmuls and the stored tensors; the output is cast
back to the input dtype.  Every operation is differentiable (verified below).

## Measured accuracy vs. an independent naive reference

The reference (`tests/test_linear_attention.py::_naive_causal_linear_attention` and
`scripts/gpu_linear_attention_check.py::naive`) uses explicit one-token-at-a-time prefix
sums — no chunking, no mask — so it shares no code with the kernel.

| Platform | dtype | max abs output error | max abs gradient error |
|---|---|---|---|
| CPU (torch 2.15.0+cpu) | fp32 | **3.58e-7** | **4.77e-7** |
| RTX 4070 (sm_89) | fp32 | 3.58e-7 | 7.15e-7 |
| RTX 4070 (sm_89) | bf16 | 4.63e-3 | 8.82e-3 |
| RTX 4070 (sm_89) | fp16 | 6.87e-4 | 1.13e-3 |
| V100 (sm_70) | fp32 | 3.58e-7 | 7.15e-7 |
| V100 (sm_70) | bf16 | 4.63e-3 | 8.82e-3 |
| V100 (sm_70) | fp16 | 6.87e-4 | 1.13e-3 |

(fp32 is within the accepted `≤ 1e-5`; the bf16/fp16 numbers are input-quantisation
error, not scan error — the arithmetic itself runs in fp32.)

Raw GPU data: [`docs/GPU_LINEAR_ATTENTION.json`](GPU_LINEAR_ATTENTION.json)
(`torch 2.14.1+cu126`, CUDA 12.6).

## Causality, prefix consistency, non-divisible lengths, memory

| Property | Result |
|---|---|
| Future-token perturbation (change token 20 of 40) | outputs `0..19` differ by **exactly 0.0**; the perturbed position changes |
| Prefix consistency (`S=39` vs the first 39 of `S=64`) | `≤ 1e-5` |
| Non-divisible `S=17` with `C=8` | `≤ 1e-5` vs the naive reference; the short final block is neither dropped nor padded |
| `S < C` (`1,2,3,7,63,64,65`) | `≤ 1e-5` vs the naive reference |
| No `S × S` allocation | a `TorchDispatchMode` records every ATen output shape for `S=128/256/512`: no shape has both trailing dims equal to `S` |
| Allocation growth | largest single allocation = `B·H·S·Dv`, exactly 2× per 2× `S` (8,192 → 16,384 → 32,768 elements); peak live bytes grow linearly (0.094 → 0.156 → 0.281 MB) |
| GPU peak memory (`B=1,H=2,D=32`) | 17.57 → 17.97 → 18.75 MB at `S=256/512/1024`; the context is ~17.2 MB, the sequence-dependent part is exactly linear (Δ = 0.39 MB per 256 tokens at the first step, 0.79 MB at the second) |

## Registry / inspector / L3 / ledger / FLOPs

* **Registry**: `Attention.mechanism` and `SDPA_Core.mechanism` are closed sets
  (`sdpa`, `linear`); unknown mechanisms are `NOT_IMPLEMENTED` and refused by the
  compiler, the exported runtime and the GUI.
* **Inspector**: the mechanism is a picker (`标准 Softmax` / `线性注意力（ELU+1 分块扫描）`);
  a L2 detail card shows `mechanism:mask_type` and the L3 canvas badges the atomic
  `SDPA_Core` with `LINEAR ATTN`.
* **L3 derivation**: converting a `mechanism='linear'` Attention produces an
  `SDPA_Core(mechanism='linear', mask_type='causal')` node (and refuses a cross-attention
  conversion, which the mechanism cannot express).
* **Ledger**: the parameter count is unchanged (the mechanism owns no extra weights);
  a linear module is marked `flops=estimated` with the basis attached.
* **FLOPs estimator assumption**: per token, `2 × attn_params` (projections) +
  `4 × dim × head_dim` (read + write of the `D × Dv` state, twice per head) +
  `2 × 64 × dim` (intra-chunk triangle upper bound).  The quadratic
  `4 × dim × max_seq_len` term is **not** counted; `FLOPS_BASIS` records this wording.
  Softmax attention keeps the quadratic term, which is why the same estimator reports
  a much larger number for `sdpa` at long context.

## Legacy `mask_type='linear_attn'`

It was never a mask; before the mechanism existed it fell through to a non-causal full
attention.  It is **not** reinterpreted silently:

* loading a `.loom` / JSON blueprint (GUI load, `export_blueprint`) rewrites it to
  `mechanism='linear'` + `mask_type='causal'` and emits a `warn` diagnostic naming the
  node, the old value and the replacement;
* the caller's blueprint is not mutated (the migration runs on a copy); the GUI upgrades
  its in-memory project and reports it in the system log, so a save persists it;
* analysis of a raw legacy blueprint (e.g. `resolve_blueprint` + `generate_pytorch`, or
  the compiler linter) is **not** migrated: it reports the loud error;
* a raw value that bypasses the loader (e.g. injected straight into `generate_pytorch`)
  is still refused by the capability registry with the replacement in the message, and
  the exported module raises `ValueError` from `Attention.__init__`.

## Combinations that are refused (not silently degraded)

`mechanism='linear'` is a causal prefix scan.  The following combinations are refused
with the parameter, the value, the supported value and the reason:

| Parameter | Must be | Why |
|---|---|---|
| `mask_type` | `causal` | a sliding window or a bidirectional sum is a different operator |
| `attn_mode` | `self` | cross attention has no shared position axis for a prefix scan |
| `attn_softcap` | `0` | soft-capping is a softmax logit transform; linear attention has no logits |

`SDPA_Core` also requires `q_len == kv_len` at run time (same reason).

## Verified / unverified

**Verified**

* CPU fp32/bf16/fp16 forward + backward; fp32 accuracy `≤ 1e-5` vs the naive reference;
* RTX 4070 (sm_89) and V100 (sm_70): fp32, bf16 and fp16 forward + backward were
  executed by `scripts/gpu_linear_attention_check.py`; all finite, errors in the table
  above.  Note that bf16 *tensors* executed on sm_70 in this torch build (2.14.1+cu126)
  even though the Wind Tunnel's dtype policy still refuses bf16 on pre-Ampere hardware
  and falls back to fp16 — the kernel itself did not error;
* GQA (4 query / 2 KV heads) through the exported `Attention` module;
* the normal export and the Wind-Tunnel proxy use the byte-identical kernel (a test
  compares the extracted source), and `bench.py --dry-run` runs the linear proxy.

**Unverified** (do not claim these)

* sm_75 (Turing), sm_80 (Ampere), sm_90 (Hopper) and Blackwell GPUs;
* Apple MPS and CPU architectures other than x86-64;
* fp8 / quantised variants of the mechanism (not implemented);
* sequences longer than 4096 tokens, and `D` larger than the tested 512;
* training convergence / quality of a linear-attention model (the tests prove the
  operator and its gradients, not that the architecture trains better).
