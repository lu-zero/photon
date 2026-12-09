# Nefon (PHOTON v3 prefill adapter) review

Upstream: <https://github.com/catonooka/nefon>
Reviewed at: `19af3c8` (2026-12-07)
License: MIT for the repository and the `nefon/` engine.

Companion artifacts:
[catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold)
(Apache-2.0 model card) contains only the two sidecar adapters, not the base
weights:

- `photon_qwen4_adapter_v3.hfp` (112 MiB) - PHOTON v3, `HFP5`, post-L2, `C=8`
- `dfly2_qwen4_130m.hfd` (116 MiB) - DFly2 speculative draft head

This is a read-level review of the README, `nefon/include/photon_adapter.cuh`,
the adapter loader and the PHOTON kernels in
`nefon/csrc/photon/post_l2_chunker.cu`. I did not audit every CUDA kernel or
run the engine: it needs an NVIDIA GPU, CUDA and the 30 GB base model.

## What it is

`nefon-serve` is a standalone C++20/CUDA EXL3 4-bit serving engine for
Qwen4-35B-A3B on one 24 GB GPU. It exposes OpenAI and Anthropic HTTP APIs and
has optional PHOTON v3 prefill compression and DFly2 speculative decoding.

The PHOTON part is a **prefill-compression adapter** layered onto an existing
hybrid model. It is not a conversion of the model into a PHOTON hierarchy, and
it is not the same architecture as our `photon-lm`.

## The PHOTON v3 adapter

The adapter is applied **after Layer 2**. Layers 0-2 run at exact 1x; the
adapter compresses the L3..L39 prefill path.

### 1. Post-L2 chunker (`C=8`)

- Collapses four post-L2 streams into one `h_bar^(2)` hidden stream.
- Keeps `h_bar^(2)` as the exact 1x lexical/engram stream for skip-KV.
- Produces a coarse stream with content-gated attention pooling and a
  per-stream SwiGLU/SiLU bottleneck residual refinement
  (`2048 -> 512 -> 2048`).
- If the gate/refine MLPs are zero, it falls back to a fused RMS-preserving
  pool.

### 2. GDN coarse jump-step gates

For each Gated DeltaNet layer and value head, the adapter carries:

- `log_decay_mult`,
- `beta_bias`,
- `v_scale`,
- a closed-form multi-step Delta-rule exponent `c_eff`.

This lets the recurrent state advance across a compressed 8-token chunk
instead of replaying every token.

### 3. QSA skip-KV MLPs

For each of the 10 QSA layers:

```text
RMSNorm(h_bar^(2)) -> 2048 -> 1024 (SiLU) -> 1152
1152 = dK_raw(512) | dV(512) | dIdxK_raw(128)
```

The residual is added to the coarse K/V/indexer state before exact k-norm and
position-`t` NEOX RoPE. The HFP5 path also has a 4-tap causal depthwise conv,
intra-chunk mean differential, phase-r norm bias and causal left-chunk
interpolation weights.

### 4. Mode A and Mode B

- **Mode A:** writes exact-position KV from the coarse state plus skip-KV
  residual. This is the high-recall path.
- **Mode B / RecGen:** compacts every 8 exact KV slots into one summary slot,
  freeing 87.5% of the KV space for much longer contexts.

### 5. Tiered KV

Exact QSA KV can spill from VRAM into a host-DRAM pool of 2 MB huge pages,
mapped for zero-copy GPU access. The model card claims 454K exact Mode-A
tokens in VRAM and 2.3M+ with the Tier-2 spillover.

## File map

| Path | Contents |
| --- | --- |
| `nefon/include/photon_adapter.cuh` | adapter format, weights, Mode A/B hooks, Tier-2 pool |
| `nefon/csrc/photon/post_l2_chunker.cu` | `.hfp` loader, chunker, skip-KV, Mode B kernels |
| `nefon/csrc/attention/qsa_paged_int8.cu` | QSA paged KV and coarse hook integration |
| `nefon/csrc/attention/gated_deltanet_verify.cu` | recurrent verify path |
| `nefon/csrc/attention/tier2_cold_kv.cu` | host-DRAM cold KV mapping |
| `nefon/csrc/runtime/engine.cu` | serving engine |
| `nefon/include/engine.hpp` | engine configuration |
| `nefon/csrc/server/http_server.cpp` | OpenAI/Anthropic APIs |

## Reported results

The model card reports, on one RTX 3090:

- 16K prefill: ~8.7K tok/s (2.5x exact), tail cosine 0.87-0.90, KL 0.11-0.17
- 32K prefill: ~10.8K tok/s (3.2x)
- 128K prefill: ~14.0K tok/s (4.2x), 6/6 needle recall
- 18K dense code review: 4/4 bugs found

These are self-reported and not reproduced here.

## Relevance to our work

Useful ideas:

- split exact early layers from compressed later layers,
- keep a high-recall exact stream beside a compressed coarse stream,
- separate Mode A (exact KV) from Mode B (RecGen compaction),
- parameterize recurrent-state jumps instead of replaying every token,
- package compression as a sidecar adapter with an explicit binary header,
- treat host DRAM as a KV tier for long contexts.

Not applicable:

- it is a prefill adapter for a specific Qwen4 EXL3 serving engine, not a
  hierarchical language model,
- it does not map Qwen weights into PHOTON's encoder/decoder,
- it says nothing about our warm-start fidelity or Theta's weight-space model,
- it cannot run on this host (no NVIDIA GPU/CUDA).

## Licensing and IP

The Nefon code is MIT. The sidecar adapters are Apache-2.0 per their model
card; the base Qwen4 weights and EXL3 quantization retain their own terms. The
README credits the PHOTON authors as inspiration, but the paper's patent and
trademark scope is a separate question - the same caution recorded for
`photon2` applies here.
