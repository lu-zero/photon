# Experiments

Incidental experiments that are not part of the core PHOTON reference
implementation. They should not be cited as evidence for quality or efficiency
unless the measurement is recorded here.

## Qwen3.5 warm start

Status: parked. The converter can initialize a complete PHOTON hierarchy from
a Qwen3.5 GGUF, but the result is not a faithful conversion.

### Motivation

The converter had no real PHOTON checkpoint to test against. The question was
whether a dense decoder's Transformer weights could populate PHOTON's
hierarchical encoder/decoder well enough to run and compare, without training.

### Setup

- Source: `Qwen3.5-0.8B-Q4_K_M.gguf`.
- PHOTON levels match the source width (1024) so Qwen blocks can be reused.
- Four Qwen full-attention layers feed the four PHOTON blocks. Encoder levels
  take the earliest layers; decoders take the latest ones top-down.
- RMSNorm and SwiGLU weights map directly; the 3584-wide FFN is zero-padded to
  4096, which preserves its function.
- Attention keeps Qwen's GQA layout and partial RoPE. The interleaved q/gate
  projection contributes only its q half.
- Chunkers average their chunk, converters copy the latent into each prefix
  slot, start latents use the mean embedding, and decoder output projections
  start as identity.
- Qwen's q/k normalization and attention gate are not represented yet.

Convert:

```sh
cargo run -p photon-convert -- convert \
  Qwen3.5-0.8B-Q4_K_M.gguf qwen35-0.8b.photon
```

### Results

The comparison used the prompt `The quick brown fox jumps over the lazy dog.`
Token ids: `760 3841 13477 37550 33075 888 279 15217 5388 13`.
PHOTON pads to 16 tokens. Internal row `t` predicts token `t`, so the
next-token logits after the 10-token prompt are row 10, not row 9. The earlier
row-9 numbers (0.141 and 0.282) were misaligned and are discarded; see
[paper-fidelity.md](paper-fidelity.md).

| Run | Row | Cosine | MSE | Top-1 | Top-5 overlap |
| --- | ---: | ---: | ---: | --- | --- |
| Qwen prefix 10 vs PHOTON | 10 | 0.629 | 12.47 | disagree (198 vs 13) | 0/5 |
| Qwen prefix 10 vs no-hierarchy bigram | n/a | 0.808 | n/a | disagree | n/a |

The per-prefix diagonal (`PHOTON row t` against `Qwen prefix t`) ranges from
about -0.69 to +0.68 with no consistent match.

Other checks:

- Token embeddings are bit-exact against Qwen's `token_embd.weight`.
- Mapped RMSNorm/FFN tensors are bit-exact. The layer-order change is a
  heuristic; the earlier cosine that seemed to validate it was misaligned.
- GQA head repetition and partial RoPE pass independent reference tests.
- `Xhat^0` rows have cosine near 0.02-0.14 with token embeddings and norms
  5-14, so the hierarchy output is not in the embedding space that PHOTON's
  recursive objective expects.

The Qwen oracle came from llama.cpp on CPU. The dense Qwen path in burn-vllm
could not execute on this host's CubeCL CPU runtime (`qmatmul` failed LLVM
verification), so that runtime was not used for the comparison.

Follow-up diagnostics at the aligned row 10:

| Variant | Cosine | Top-1 | Top-5 overlap |
| --- | ---: | --- | --- |
| Warm start | 0.629 | disagree | 0/5 |
| Oracle converter prefix | 0.599 | disagree | 1/5 |
| Exact QK RMSNorm + sigmoid gate | 0.620 | disagree | 1/5 |
| No-hierarchy bigram | 0.808 | disagree | n/a |

Neither a perfect prefix nor the exact attention features improves the aligned
cosine. QK norm and gate are still correct additions, but they are not the
bottleneck. The remaining gap is in how the dense blocks are placed into the
hierarchy and local decoder, not in a single missing operation or converter
calibration.

### Interpretation

The warm start preserves exact pieces but does not preserve the model. The
main mismatches are architectural: PHOTON's local decoder reconstructs
embedding-space states from a converter prefix, while a Qwen block emits a
residual hidden state that expects Qwen's final norm and output head. The
converter/prefix is also untrained. The correctly aligned next-token cosine
(0.63) is below the no-hierarchy bigram baseline (0.81), with no top-5 overlap.
That is consistent with a weak initialization, not with a conversion.

### Follow-ups

- Keep the internal reconstruction logits clearly separated from the shifted
  public API.
- MRoPE sections are a no-op for text-only positions; revisit only for
  multimodal inputs.
- Exploit head and FFN-neuron permutation symmetries before copying weights.
- Closed-form converter calibration is lower priority after the oracle-prefix
  result; try it only if a different prompt set changes that conclusion.
- Consider staged distillation or training. Weight transfer alone is not a
  quality path.

## Related MIT implementations

README-level review on 2026-12-07. All three ship the standard MIT text with no
additional restrictions, but they are independent projects with their own
provenance; read them for ideas, do not paste their code in.

- **nj-1015/OpenPHOTON** is the most relevant. It keeps Qwen3-0.6B's 28
  layers verbatim, split 7/7/7/7 across `enc1 -> enc2 -> dec2 -> dec1`, keeps
  the embedding, final norm and tied head, and attaches mean-initialized
  chunkers plus replicate-initialized converters. S0 is a bypass golden test
  (`C=R=1`) that should reduce to stock Qwen. S1 matches pooled teacher
  hidden states for each decoupled group with relative MSE. S2 runs the
  composed student and adds two reconstruction cosines. S3 switches to
  logit/KL distillation. The reported teacher-gap is 33.3x (S1) -> 20.5x
  (S2) -> ~7x (S3), so weight mapping alone is insufficient and even staged
  distillation leaves a large quality gap. Caveat: its local decoder packs
  `[prefix; children]` and takes the last C outputs, so child j sees its own
  teacher input; `verify-photon`'s shifted input is closer to the paper's
  autoregressive definition.
- **arumada-5u/verify-photon** is the best paper-alignment checklist. It is an
  HF Transformers-compatible implementation that documents where the paper is
  ambiguous: `R_l = 2` is inferred from the appendix parameter counts, the
  paper uses "HierGen" in two non-equivalent senses, and public logits must
  follow the shifted causal-LM contract even though internal states follow the
  reconstruction convention. Its tiny-scale result has PHOTON at 2.09x the
  vanilla perplexity under the paper's parameterization (single seed), which is
  a useful counterweight to efficiency claims.
- **Kewton/photon-mlx** is mostly an MLX-based multi-turn RAG application
  (RepoRAG) with a PHOTON-style hierarchical working memory. It is less useful
  for the Qwen conversion question than the other two.

The immediate use of these references is a paper-fidelity checklist, not a new
weight-mapping trick: fix the logits shift contract and the `R_l` choice first,
then run the oracle-prefix bound, then decide whether staged distillation is
worth it.
