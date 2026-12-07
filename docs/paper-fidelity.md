# Paper fidelity notes

This is a comparison between our draft and the independent
[verify-photon](https://github.com/arumada-5u/verify-photon) reading of the
PHOTON paper (MIT, reviewed at `fdcd225`). It is a checklist, not an
authority: where the paper is silent, both implementations are making choices.
Items marked "paper-silent" are not bugs.

## Summary

| Area | Paper / verification reading | Our draft | Action |
| --- | --- | --- | --- |
| Public logits | Internal `recon_state[t]` predicts token `t` from `<t`; the public HF contract shifts by one: `logits[:, t]` predicts `t+1`, with the final position computed as the first step of the next chunk | `Photon::forward` returns internal rows; `Photon::next_token_logits` implements the shifted contract | Done. Keep the two APIs clearly named |
| Converter rank `R_l` | ACL Table 16 parameter counts uniquely imply `R_l = 2` | Configurable; `paper_600m` uses 2, the Qwen warm start used 4 | Done for the paper preset; the override stays for experiments |
| Token embedders | 600M paper preset has separate encoder/decoder embedders (416 vs 1664); latent levels share a width | Optional `decoder_d_model`; a decoder-side embedder is created only when the widths differ | Done. The level-1 recursive target is the decoder token state |
| Chunker | Level 1 is parameter-free concatenation; projected chunkers are RMSNorm over the concatenation plus a biased linear | Level 1 is concatenation; level 2 is RMSNorm plus linear | Done |
| QK norm / gate | Per-head RMSNorm on q/k before RoPE; sigmoid gate on the attention context before the output projection | Optional `qk_norm` and `attn_gate`; Qwen tensors map into them | Done. Measured 0.620 vs 0.629 baseline, so they are not the bottleneck |
| Local decoder input | `[prefix; shifted teacher states (C-1)]`; attention span `R + C - 1` | Same: `[prefix; shifted teacher states (C-1)]` | Done |
| Attention span | `R_l + C_l - 1` | `R_l + C_l - 1` | Done; design notes corrected |
| HierGen | The paper uses "HierGen" in two non-equivalent senses: encoder-consistent re-encoding, and Definition B.2 (fix one top state, decode a meta-context, then re-encode) | `Hierarchical` and `HierarchicalAppend` implement both | Done |
| Recursive weight | Main paper runs use `alpha = 0.0`; the ablation finds about 0.3 best | `PhotonConfig::new` defaults to 0.0 | Done; 0.3 remains available for the ablation |
| FFN width | Explicit width (4096/4608/5120), not a ratio rule | `ffn_width` overrides `ffn_mult * hidden` | Done |
| Normalization placement | Paper-silent; verify-photon keeps it configurable | Pre-norm blocks, no norm in the chunker | Paper-silent. Record the choice; do not present it as paper-defined |
| Converter parent | The converter is conditioned on the previous parent latent, chained through decoder-side reconstructions | Same | No action |
| Recursive loss | Per-level cosine distance, summed over levels | Same | No action |
| Local attention | Chunks are folded into the batch; cross-chunk attention is structurally impossible | Same | No action |

## Logits alignment

This is the one item that changed an experiment result. Our internal rows follow
the reconstruction convention:

```text
recon_state[t] = prediction of token t from tokens < t
```

The public causal-LM contract is:

```text
logits[:, t] = P(token t+1 | tokens <= t)
```

For a prompt of `T` tokens, the next-token logits are therefore internal row
`T` (the first position after the prompt), not row `T-1`. Our earlier Qwen
comparison used row 9 for a 10-token prompt and was off by one.

Corrected comparison on `Qwen3.5-0.8B-Q4_K_M` with prompt
`The quick brown fox jumps over the lazy dog.` (10 tokens):

| Comparison | Row | Cosine | Top-1 | Top-5 overlap |
| --- | ---: | ---: | --- | --- |
| Qwen prefix 10 vs PHOTON | 10 | 0.629 | disagree (198 vs 13) | 0/5 |
| Qwen prefix 10 vs no-hierarchy bigram | n/a | 0.808 | disagree | n/a |

The per-prefix diagonal (`PHOTON row t` against `Qwen prefix t`) ranges from
roughly -0.69 to +0.68, with no consistent match. The earlier row-9 numbers
(0.141 before the layer reorder, 0.282 after) are misaligned and should not be
cited. The layer-order change is a heuristic, not a validated improvement.

## What already matches

- contiguous chunk sets and cumulative compression,
- the right shift with a learned start latent,
- converter parents chained through decoder reconstructions,
- per-level cosine consistency loss,
- block-diagonal local attention with chunk folding,
- cached decode matching full recompute in our tests,
- independent GQA and partial-RoPE reference tests.

## Next actions

1. Keep `forward` (reconstruction convention) and `next_token_logits` (public
   contract) clearly separated in docs and tests.
2. Re-run the paper preset end-to-end when there is a real PHOTON checkpoint
   or a distillation run. Config validation alone is not a quality result.
