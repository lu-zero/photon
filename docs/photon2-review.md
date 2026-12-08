# photon2 (IPC-PHOTON v1) review

Upstream: <https://github.com/wrong-nebula/photon2>
Reviewed at: `928241e`, updated to `a1d97d9` (ABI v1.1 KV codecs)
License: Apache-2.0 for original code and documentation. The `NOTICE` file
explicitly excludes third-party patents, trademarks, model weights and
codebases, and flags possible Fujitsu PHOTON patent scope plus noncommercial
community reconstructions. Read the `NOTICE` before reuse.

This is a read-level review. I read the README, SPEC, NOTICE, CHANGELOG, the
core Python modules listed below, the C ABI header, the C kernel entry points,
the Hugging Face hook structure and the test inventory. I did not run their
test suite or reproduce their benchmarks, and I did not audit every line of the
96 KB `torch_engine.py` or the C++ adapters.

## What it is

`photon2` is an inference-time KV cache and prefix-caching engine, not a
hierarchical PHOTON language model. It implements `IPC-PHOTON v1`: a canonical
prompt layout, a three-tier radix cache, copy-on-write per-query restoration,
a portable native ABI, and a local/cloud routing layer. The PHOTON name is used
for the hierarchical KV compression ideas, not for the model architecture we
implement.

Its five layers:

1. **Canonical 4-zone prefix** - model config, tool/control plane,
   append-only context, volatile query tail.
2. **3-tier implicit radix cache** - compressed KV in VRAM, evicted summaries
   and recurrent milestones in host RAM, exact quantized raw blocks on NVMe.
3. **Fork-on-query** - a request-local copy-on-write scratchpad that restores
   only the raw evidence blocks a query needs.
4. **Portable ABI and `.photon` v2 manifest** - C11 ABI, PyTorch/HF hooks,
   llama.cpp/GGML adapter.
5. **Hybrid cloud-local routing** - one prefix contract for local workers and
   a Gemini-style cloud endpoint.

## Code map

| Path | Responsibility |
| --- | --- |
| `src/photon2/types.py` | dataclasses for config, compiled prompts/blocks, telemetry and results |
| `src/photon2/prefix_compiler.py` | 4-zone serialization, left-aligned block hashing, cache-bust audit, append-only evidence ledger |
| `src/photon2/radix_cache.py` | immutable radix nodes, VRAM/RAM/SSD tiers, manifests, prefix match/commit, fork-on-query scratchpads |
| `src/photon2/semigroup.py` | associative KV summaries, exact mass, causal Welford DC snapshots, convex-hull zero-breaker guard, FPS k-means |
| `src/photon2/k8v4.py` | Tier 2 KV codecs (`k8v4`, Signed-FWHT `k8v4_fwht_v`, `k4v4_kvlinc`, `k4v4_fwht_lut`), Pre-RoPE storage, NVMe content-addressed store, AES-GCM, TTL/ZDR |
| `src/photon2/recurrent.py` | recurrent/DeltaNet milestone packing and seekable restore |
| `src/photon2/byte_engram.py` | incremental 64-bit UTF-8 byte-engram index and 4-stage evidence retrieval |
| `src/photon2/torch_engine.py` | non-destructive HF attention/recurrent proxies, prefill/decode, layer tiering |
| `src/photon2/native.py`, `csrc/photon2_core.c`, `include/photon2_cache_abi.h` | ctypes bindings and the C11 ABI v1.1 kernel surface (codecs included) |
| `src/photon2/router.py`, `backends.py`, `server.py`, `cli.py`, `dashboard.py` | hybrid routing, backends, HTTP/SSE gateway, CLI, telemetry |
| `cpp/` | llama.cpp/GGML adapter, hook, tests and upstream patch |

## Implementation notes worth studying

### Prefix canonicalization

`CanonicalPrefixCompiler` serializes requests strictly from most static to
most volatile: Zone 1 config, Zone 2 tools, Zone 3 system/documents/history,
Zone 4 schema/metadata/query. Blocks are left-aligned from token offset 0 and
hashed with a rolling BLAKE2b over `(previous_hash, zone, packed_tokens)`.
The trailing remainder always sits at the end, so appending text does not
shift earlier block boundaries.

It also audits cache-busting inputs (timestamps, UUIDs, request ids in the
system instruction), warns when tool order changes, and provides an
`AppendOnlyEvidenceLedger` that never rewrites already committed evidence.

### Radix cache and fork-on-query

`ImplicitRadixCache` stores immutable `RadixPrefixNode`s keyed by rolling hash.
Each node carries:

- a compressed leaf summary and optional FPS centroids,
- a causal DC snapshot,
- a parent-linked byte-engram index,
- a `k8v4` key for the exact raw block,
- an optional recurrent milestone,
- its tier and timestamps.

Lookup respects the trailing recompute window, the minimum cache floor and
RAM TTL, verifies SSD backing without decrypting unpromoted blocks, and
promotes the matched chain back to VRAM.

Commit walks the left-aligned blocks, reuses existing nodes, compresses new
leaves, quantizes exact raw KV to `k8v4`, updates the engram overlay, and
persists a manifest. Fork-on-query never mutates the matched prefix: it creates
a scratchpad, retrieves evidence, promotes only selected raw blocks, and folds
the remaining background with inclusion-exclusion so promoted blocks are not
double-counted. Sink blocks and the right neighbor of top evidence can be
pinned to protect attention sinks and BPE boundary spans.

### Compression math

The semigroup summary is deliberately a convex combination of raw keys. That
gives the zero-breaker guarantee: for every query `q`,
`<q, k_summary> <= max_i <q, k_i>`, so a compressed background slot cannot
outscore every raw key it represents. Mass is tracked explicitly and applied as
a log-mass attention bias. Causal Welford snapshots make branching suffixes
deterministic. FPS L2 k-means adds multiple centroids, and the softmax-pool
path entropy-matches the effective mass to the exact log-sum-exp partition.

### Quantization and storage

The baseline `k8v4` uses per-group symmetric INT8 keys and packed INT4 values.
Keys keep more precision because attention dot products and RoPE phase are
sensitive; values tolerate INT4. Pre-RoPE storage makes document blocks
reusable at any target offset. The NVMe store is content-addressed, bounded by
byte LRU and TTL, optionally AES-256-GCM encrypted, and has a strict RAM-only
ZDR mode.

ABI v1.1 adds three codecs:

- **`k8v4_fwht_v`** (the new radix-cache default): a deterministic orthogonal
  Signed Walsh-Hadamard pre-rotation on values, then a 16-level
  `N(0,1)` Lloyd-Max 4-bit LUT with one FP16 RMS scale per token. It keeps INT8
  keys, stores values in fewer bytes than `k8v4`, and reads legacy v1 files.
- **`k4v4_fwht_lut`**: 4-bit keys and values with the Hadamard/LUT path.
- **`k4v4_kvlinc`**: per-channel asymmetric 4-bit keys *without* Hadamard on K,
  plus the FWHT/LUT value path, following the KVLinC idea. This reportedly
  gives much lower KL than naive Hadamard-on-keys at similar size.

The container has a v2 magic while still accepting the legacy v1 payload. The
C11 ABI exposes FWHT, INT8 key quant/dequant, 4-bit Lloyd-Max LUT
quant/dequant and per-channel 4-bit K quant/dequant; the C++17 llama.cpp/GGML
adapter is wired to the same codec enum.

### Recurrent states and HF hooks

`pack_recurrent_milestone` serializes per-layer `(recurrent_state, conv_state)`
into a flat payload that survives restart in the radix tensor manifest.
`attach_photon2` replaces HF attention and Gated DeltaNet modules with proxies,
freezes the base weights, records a weight fingerprint, and `detach_photon2`
restores the original modules. This is a clean non-destructive-hook pattern.

### Native layer

The C11 header defines cache lifecycle, radix lookup, scratchpad fork/promote,
KV codecs, RoPE, semigroup compact/merge, zero-breaker audit and hashing. ABI
v1.1 adds Signed-FWHT, 4-bit Lloyd-Max LUT and per-channel 4-bit K kernels.

The actual C implementations of the codec math, RoPE, semigroup, audit and
hash are real. The cache/radix/scratchpad functions in `csrc/photon2_core.c`
are still skeletal after the v1.1 update: `p2_radix_match` returns a miss and
the scratchpad promote just counts blocks. The working radix implementation is
the Python one. That is worth knowing before treating the C ABI as a complete
portable runtime.

## Verification and claims

The README at `a1d97d9` claims `60` Python/PyTorch/HF tests and `11` C++17
CTest suites; the v0.1.0 changelog recorded `52/52` and `9/9` before the ABI
v1.1 codec work. Test names cover
left-aligned prefix stability, deferred-tool ordering, cache-bust auditing,
append-only evidence, tier eviction plus zero contamination, Pre-RoPE reuse,
sink pinning, semigroup associativity/mass/zero-breaker, DC branch stability,
FPS outlier isolation, `k8v4` accuracy, AES-GCM/LRU/TTL/ZDR, restart
persistence, parallel fan-out, recurrent milestone parity, byte-engram
retrieval and router privacy.

The headline benchmark claims (roughly 300x VRAM reduction, 56x TTFT
improvement at 32K on a T4, 5/5 needles, 50-59% fewer promoted layer blocks)
are plausible for this design but were not independently reproduced here.

The ABI v1.1 README adds codec A/B claims: `k8v4_fwht_v` lowers value MSE and
restore KL versus `k8v4`, and `k4v4_kvlinc` cuts SSD bytes by about 33.7%
versus `k8v4` while beating Hadamard-on-keys by large KL margins. Those are
also self-reported and not reproduced here.

## Assessment

Strengths:

- precise invariants rather than vague "compression": mass conservation,
  convex-hull bounds, deterministic DC snapshots, inclusion-exclusion;
- immutable shared prefixes and copy-on-write query overlays;
- real tiering with persistence, encryption and ZDR;
- a clean HF hook/detach pattern;
- tests aimed at the actual failure modes (contamination, cache bust, branch
  drift, zero-breaker spikes, restart parity);
- a useful separation between research math, native kernels and serving.

Limits:

- it solves KV caching/serving, not the PHOTON hierarchy or training;
- the C cache ABI is not yet a full implementation;
- the benchmark claims are self-reported;
- the surface is large (PyTorch hooks, C11, C++/GGML, HTTP gateway, Gemini
  routing), so integration cost is high;
- the `.photon` v2 manifest is unrelated to our `PHOTONB1` bundle;
- the NOTICE carries real patent/third-party licensing caveats.

## Relevance to our work

What is conceptually useful:

- left-aligned block hashing and an append-only evidence ledger if we ever
  cache prompt prefixes;
- the zero-breaker convex-combination invariant if we compress PHOTON KV;
- recurrent milestone checkpoints if we support hybrid recurrent layers;
- fork-on-query isolation for parallel chunk decoding;
- the non-destructive HF proxy/detach pattern for wrapping real models.

What is not applicable:

- it is not a PHOTON model implementation, so it says nothing about our
  encoder/decoder fidelity or Qwen warm start;
- its `.photon` format must not be confused with ours;
- its Gemini gateway is a serving concern, not a model concern.

## Next reading

- `torch_engine.py` prefill/decode paths and the KVA split-prefill implementation.
- `server.py` request/streaming contract.
- `cpp/llama_photon2_hook.cpp`, the GGML adapter and the ABI v1.1 codec wiring.
- `scripts/eval_kv_codec_ab.py` for the codec A/B protocol.
- `tests/test_torch_engine.py` for the HF invariance checks.
