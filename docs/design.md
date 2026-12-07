# PHOTON draft: design notes

Status: draft, milestones M0-M4 complete (forward pass, schedules, KV cache,
GGUF converter), plus grouped-query attention, partial RoPE and an approximate
Qwen3.5 hierarchical warm start.
Paper: *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and
Memory-Efficient Language Generation*, Ichikawa et al., ACL 2026,
pp. 38365-38383, <https://aclanthology.org/2026.acl-long.1778/>.

These notes are the implementation contract for this workspace. The paper is
the source of truth for the architecture; where the paper is underspecified we
record the choice we made in [Decisions](#decisions-and-open-questions).

## 1. Goal and non-goals

Goal: a small, readable, testable Rust reference implementation of PHOTON that
can later be scaled or ported to the CubeCL/Burn inference stack in
`../burn-vllm`.

In scope for the draft:

- exact chunking/index bookkeeping,
- the hierarchical encoder (chunker + context encoder),
- the hierarchical decoder (converter + bounded local causal decoder),
- the recursive consistency loss,
- HierGen and RecGen generation schedules,
- shape/causality/consistency tests,
- a GGUF import path using the vendored `crates/model-loader`.

Not in scope yet: large-scale training, tokenizer, serving, quantization,
multi-query batching, performance tuning.

## 2. Notation

| Symbol | Meaning |
| --- | --- |
| `T` | input sequence length in tokens |
| `L` | number of hierarchy levels |
| `C_l` | chunk length at level `l` (in level-`l-1` units) |
| `Ĉ_l` | cumulative compression, `Ĉ_l = C_1 * ... * C_l` (in tokens) |
| `M_l` | number of units at level `l`; `M_0 = T`, `M_l = M_{l-1} / C_l` |
| `D_l` | hidden dimension at level `l` |
| `R_l` | number of conditioning vectors produced by the converter at level `l` |
| `X^(l)` | contextualized states at level `l`, encoder side |
| `A^(l)` | chunk summaries fed to the context encoder at level `l` |
| `U^(l)` | converter outputs conditioning the decoder at level `l` |
| `X̂^(l)` | top-down reconstruction at level `l` |
| `KV^(L)` | top-level KV cache (the only global cache during RecGen) |

Level `l` has `M_l` contiguous chunks and `I_g^(l)` denotes the set of
level-`l-1` indices in chunk `g`:
`I_g^(l) = {(g-1) C_l + i | i in [1, C_l]}`.
The sets partition `[M_{l-1}]`. We require `T` to be divisible by `Ĉ_L`, as the
paper does.

## 3. Architecture

### 3.1 Hierarchical encoder (bottom-up)

At level `l = 1..L`:

1. **Context chunker** `C^(l)` maps each chunk of `C_l` level-`l-1` states to one
   chunk summary:

   ```text
   A^(l)_g = C^(l)( X^(l-1)_{I_g^(l)} ),   A^(l) ∈ R^{M_l × D_l}
   ```

   The paper supports concatenation followed by a linear projection (or a 1-D
   convolution). The 600M table uses plain concatenation at level 1
   (`D_1 = C_1 * D_0`) and a linear projection at level 2.

2. **Context encoder** `F^(l)` contextualizes the summaries with a causal
   Transformer over the `M_l` chunk-level positions:

   ```text
   X^(l) = F^(l)( A^(l) ),   X^(l) ∈ R^{M_l × D_l}
   ```

   This is where global context lives: attention cost is `O(M_l^2)` instead of
   `O(T^2)`.

Level 0 is the token embedding `X^(0) ∈ R^{T × D_0}`.

### 3.2 Hierarchical decoder (top-down)

At level `l = L..1` the decoder inverts one encoder stage:

```text
X̂^(l-1) = D^(l)( X̂^(l) ) = G^(l)( U^(l)( X̂^(l) ) )
```

1. **Context converter** `U^(l)` expands one level-`l` latent into `R_l`
   conditioning vectors. Causality requires the converter for chunk `g` to see
   only the *previous* latent:

   ```text
   U^(l)_{g-1} = U^(l)( X̂^(l)_{g-1} ),   U^(l)_{g-1} ∈ R^{R_l × D_{l-1}}
   ```

   with a learned start latent `X̂^(l)_0`. In the implementation this is a linear
   map `D_l -> R_l * D_{l-1}` followed by a reshape.

2. **Local context decoder** `G^(l)` reconstructs the `C_l` fine states inside
   chunk `g`, conditioned on the converter prefix and the previously decoded
   states of the same chunk:

   ```text
   X̂^(l-1)_{I_g^(l); j} = G^(l)( U^(l)_{g-1}, X̂^(l-1)_{I_g^(l); <j} )
   ```

   `G^(l)` is a causal Transformer over the concatenated sequence
   `[U^(l)_{g-1}; X̂^(l-1)_{I_g^(l); <j}]` with a standard causal mask. Position
   `j` attends to at most `R_l` prefix vectors plus `j-1` chunk positions, so the
   span is `R_l + C_l`, independent of `T`. Chunks are mutually independent and
   can be decoded in parallel.

The full model is

```text
X̂^(0) = D^(1) ∘ ... ∘ D^(L) ∘ E^(L) ∘ ... ∘ E^(1)( X^(0) )
logits = LMHead( X̂^(0) )
```

so PHOTON remains a standard decoder-only language model at the output.

### 3.3 Loss

```text
L = L_token + β * L_rec
L_rec = Σ_l Σ_g D( X̂^(l-1)_{I_g^(l)}, X^(l-1)_{I_g^(l)} )
```

`L_token` is next-token cross-entropy from `X̂^(0)`; `D` is cosine distance
(`1 - cosine similarity`), averaged over positions; `β` is a scalar. The
recursive term forces the top-down path to reproduce the bottom-up summaries,
which is what makes RecGen a valid substitute for re-encoding.

## 4. Generation

### 4.1 HierGen (encoder-consistent)

One-time hierarchical prefill, then per meta-context (a meta-context is
`B = Ĉ_L` tokens, one top-level step):

1. run the top-down decoders conditioned on the current top-level state to
   sample the next `B` tokens,
2. re-encode those tokens bottom-up to obtain the next top-level summary,
3. append it to the top-level stream.

All encoder levels must stay resident and advance, so global KV traffic is
`Σ_l O((T/Ĉ_l)^2)`.

### 4.2 RecGen (recursive)

After prefill, keep only `KV^(L)` and discard the encoder-side caches of levels
`1..L-1`. At each meta-context step:

1. run the top-down decoders; also collect the bottleneck reconstruction
   `X̂^(L-1)`,
2. summarize it with the *same* top-level chunker,
   `Â^(L) = C^(L)( X̂^(L-1) )`,
3. advance the top-level stream with `Â^(L)`.

RecGen is exactly equivalent to HierGen in distribution if the bottleneck is
recursively consistent, `X̂^(L-1) = X^(L-1)`; then `Â^(L) = A^(L)` and both
procedures perform the same top-level updates. The recursive loss is what
pushes the model toward this condition. RecGen reduces global KV size from
`Σ_l O(T/Ĉ_l)` to `O(T/Ĉ_L)`, global KV reads to `O((T/Ĉ_L)^2)`, and halves the
GPU-resident model footprint (encoder levels are dropped during decode).

Local decoder KV is always bounded by `O(R_l + C_l)` per chunk, so the token
path is linear in `T` and parallel across chunks.

## 5. Reported results (for orientation, not reproduction targets)

- LLaMA-style models at 600M/900M/1.2B, two levels with `C_1 = C_2 = 4`,
  context 2048, Pile, Llama tokenizer (32k).
- Up to ~10^3x throughput-per-memory (TPM) over a vanilla Transformer at
  comparable quality; the PF/DE regimes are 2048-in/128-out and 128-in/2048-out.
- RecGen over HierGen (600M): ~2.2x PF throughput, ~2.3x DE throughput,
  ~1.9x DE memory reduction, ~4.5x DE TPM.
- Chunk ablation `(2,2)` vs `(4,4)`: WikiText PPL 24.28 vs 29.91 and zero-shot
  accuracy 52.01 vs 48.72, at a large TPM cost (175.45 vs 1262.58 PF).
- `β ≈ 0.3` gave the best zero-shot accuracy in their sweep.

## 6. Draft implementation plan

Backend: `burn-tensor = "=0.23.0-pre.3"` (the latest Burn 0.23 pre-release
line, same CubeCL/Burn family as `../burn-vllm`), using the runtime-`Device`
tensor API. The default feature is the pure-Rust `flex` CPU backend; the CubeCL
runtimes are opt-in (`cpu`, `cuda`, `wgpu`). `cpu` is the CubeCL CPU runtime,
which links LLVM through `cubecl-llvm`; on this host the installed TraceL LLVM
static libraries lack the native-target entry points, so CubeCL CPU binaries
do not link here. `../burn-vllm` does not hit this: its default features are
CUDA/wgpu, and its CPU-side work uses hand-written NEON/AVX2 kernels
(`src/vec.rs`) rather than the CubeCL LLVM JIT. Tests therefore run on `flex`,
which exercises the same tensor-level model code. `test_device()` in `lib.rs`
picks `cpu` when that feature is on and `flex` otherwise.

Workspace layout:

```text
photon/
├── docs/design.md            # this file
├── crates/
│   ├── photon-core/          # config, indexing, model, loss, generation, bundles
│   ├── photon-cli/           # tiny demo binary
│   └── photon-convert/       # GGUF -> PHOTON bundle converter
└── Cargo.toml
```

`photon-core` modules:

- `config`: validated `PhotonConfig`/`LevelConfig`.
- `index`: chunk index sets, `M_l`, `Ĉ_l`, divisibility checks.
- `attention`: multi-head causal attention and masks.
- `block`: pre-norm Transformer block (RMSNorm, RoPE, SwiGLU FFN).
- `encoder`: context chunker and context encoder.
- `decoder`: context converter and local context decoder.
- `model`: `Photon` assembly and forward pass returning logits plus the
  per-level reconstructions needed by the recursive loss.
- `loss`: token CE and recursive (cosine) loss.
- `generate`: HierGen/RecGen reference schedules.

Milestones:

- **M0** - workspace, these notes, config/indexing with unit tests.
- **M1** - forward pass (encoder + decoder) on a tiny config, mask/causality
  tests, recursive loss. No training loop.
- **M2** - greedy generation for HierGen and RecGen, equivalence property test
  under exact recursive consistency.
- **M3** - KV cache for the top-level encoder and local decoders; cached decode
  must match full recompute. Optional `(2,2)` config for quality-oriented runs.
- **M4** - GGUF converter (see section 8).

Deliberate simplifications for M1:

- batch size 1; shapes are `[seq, dim]`,
- per-chunk local decoding is a loop (semantics first; batching is a perf task),
- greedy sampling only,
- no dropout, no training loop; weights are initialized randomly or imported.

Performance direction: like `../burn-vllm`'s CPU path, the eventual hot path is
hand-written SIMD (NEON/AVX2) kernels over the hierarchical streams; the draft
stays at the tensor level so the semantics are testable first.

## 7. Testing strategy

- Index sets partition `[M_{l-1}]`; `M_l * Ĉ_l == T`.
- Shape checks at every level and inside the converter/local decoder.
- Causal mask is lower triangular; local attention is block-diagonal across
  chunks.
- Causality by perturbation: changing token `t` must not change any output at
  position `< t`.
- Chunk independence: decoding chunk `g` with other chunks perturbed must not
  change chunk `g`.
- Recursive loss is zero for identical tensors and matches a manual cosine
  computation.
- Schedule equivalence: with a mock decoder that is exactly consistent
  (`X̂^(L-1) = X^(L-1)`), RecGen and HierGen produce identical top-level
  streams. This tests the schedule, not the model.
- M3: cached decode equals full recompute token for token.

## 8. GGUF converter

`crates/model-loader` is a backend-neutral mmap GGUF v2/v3 loader with GGML
block-layout validation and f32 dequantization (`Gguf`, `TensorInfo`,
`TensorSession`), vendored from `burn-vllm` under MIT. It has no Burn
dependency, so `photon-convert` reuses it directly.

Implemented:

- `photon-convert inspect <file.gguf>` prints the version, architecture,
  metadata and tensor inventory (logical row-major shapes, dtype, bytes).
- `photon-convert convert <file.gguf> <out.json|out.photon>` reads a PHOTON
  GGUF and writes a `PhotonBundle` (config + dense f32 tensors) as JSON or as
  the compact `PHOTONB1` binary format; `photon-convert bundle <file>` prints
  a bundle summary.
- `photon_core::bundle` defines the canonical tensor names and the
  strict/lenient `Photon::from_bundle` / `apply_bundle` loaders. The binary
  format is a length-prefixed container (magic, config JSON, tensor records),
  not a format prescribed by the paper.
- Dense decoder GGUFs (`llama`, `qwen35`) are imported partially: the token
  embedding is copied and the tied or explicit output head is transposed to
  `[d_model, vocab]`. GGUF tokenizer metadata is exported next to the bundle.
- `qwen35` can additionally warm-start a complete PHOTON bundle. Its
  hierarchical blocks reuse Qwen full-attention layers: RMSNorm scales and the
  SwiGLU FFN map directly (the FFN is zero-padded, preserving its function),
  while attention keeps Qwen's grouped-query layout and partial RoPE (the
  interleaved q/gate projection contributes only its q half). Chunkers average
  their chunk, converters copy the latent into each prefix slot, and decoder
  output projections start as identity. This is an initialization, not a
  trained PHOTON checkpoint.
- The round-trip test builds a tiny PHOTON GGUF in memory, converts it, checks
  every tensor, loads it into a `Photon`, and re-exports an identical bundle.
- Real-weight smoke tests with `Qwen3.5-0.8B-Q4_K_M.gguf`: the embedding/head
  only bundle is 1.9 GB (2 imported tensors, 319 skipped); the warm-started
  bundle is 2.3 GB with all 65 PHOTON tensors (283 source tensors skipped) and
  loads strictly in the bundle runner for a 16-token forward pass.

The PHOTON GGUF schema:

- `general.architecture = "photon"`,
- `photon.{vocab_size,d_model,max_seq_len,recursive_weight,norm_eps,level_count}`
  and per level `photon.level.{l}.{chunk_len,hidden,heads,kv_heads,head_dim,
  rope_dim,converter_rank,encoder_layers,decoder_layers,ffn_mult,chunker,
  rope_theta}` (`kv_heads`, `head_dim` and `rope_dim` are optional),
- tensor names from `photon_core::bundle::names` (`token_embd.weight`,
  `lm_head.*`, `level.{l}.enc.*`, `level.{l}.dec.*`).

Not yet done: using every source layer (the warm start maps four Qwen
full-attention layers), QK normalization, and support for further GGUF
architectures beyond `photon`, `llama` and `qwen35`.

## 9. Decisions and open questions

Decisions made in this draft:

- **Backend.** Burn 0.23 pre-release (`burn-tensor = "=0.23.0-pre.3"`), the same
  CubeCL/Burn family as `burn-vllm`. Default runtime is the pure-Rust `flex`
  backend; CubeCL CPU/CUDA/WGPU are feature flags. Model code uses `Tensor<D>`
  and the runtime `Device`, no backend type parameter.
- **Single token embedding.** `D_0` is the embedding width and every
  reconstruction target at level `l` has dimension `D_{l-1}`. This keeps the
  recursive loss well-defined at every level.
- **Converter conditioning.** Chunk `g` uses the previous level-`l` latent
  (shifted stream with a learned start), as in the text.
- **Contiguous chunks.** `I_g^(l)` are contiguous blocks; no padding inside a
  chunk.
- **Optional GQA and partial RoPE.** `LevelConfig` can override `kv_heads`,
  `head_dim` and `rope_dim` for importing real decoders. Their defaults
  reproduce the paper's uniform multi-head attention and full-width RoPE.

Open questions from the paper:

- Table 16 lists two token embedders (d=416 for the encoder, d=1664 for the
  decoder) and converter parameter counts that imply `R_l = 2`; with a 416-dim
  level-0 state the level-1 recursive loss would not type-check. Section 2 does
  not explain this. We follow Section 2's aligned formulation.
- Positional encoding is only implied ("LLaMA architecture"); we use RoPE in
  both the global encoder and the local decoder.
- The paper does not say whether `G^(l)` has an output projection back to
  `D_{l-1}`; we use an explicit linear output projection.
- Meta-context initialization and exact sampling details are not specified; we
  define them explicitly in `generate`.

## 10. References

- Ichikawa, Takagi, Nakagawa, Kanazawa, Sakai. *PHOTON: Hierarchical
  Autoregressive Modeling for Lightspeed and Memory-Efficient Language
  Generation.* ACL 2026. <https://aclanthology.org/2026.acl-long.1778/>
- Ho et al. *Block Transformer: Global-to-Local Language Modeling for Fast
  Inference.* NeurIPS 2024.
- Touvron et al. *LLaMA: Open and Efficient Foundation Language Models.* 2023.
