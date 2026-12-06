# photon

A draft Rust reference implementation of **PHOTON** (*Parallel Hierarchical
Operation for TOp-down Networks*), a hierarchical autoregressive language
model that replaces horizontal token-by-token scanning with vertical,
multi-resolution context scanning.

Paper: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for
Lightspeed and Memory-Efficient Language Generation*, ACL 2026, pp. 38365-38383,
<https://aclanthology.org/2026.acl-long.1778/>.

## Layout

```text
docs/design.md        architecture notes, decisions and milestones
crates/photon-core    config, chunking, encoder/decoder, losses, generation, bundles
crates/photon-cli     tiny demo binary
crates/photon-convert GGUF -> PHOTON bundle converter
```

## Status

Draft, milestone M4: hierarchical forward pass, local causal decoding, the
recursive consistency loss, both generation schedules, KV-cached decoding of
the top-level encoder and local decoders, and a GGUF converter built on
`../burn-vllm/crates/model-loader`.

## Build and test

The default feature is Burn's pure-Rust `flex` CPU backend, so everything runs
without a GPU or LLVM:

```sh
cargo test
cargo run -p photon-cli
```

CubeCL runtimes are opt-in: `--features cpu` (CubeCL CPU), `--features cuda`,
`--features wgpu`. On this host the CubeCL CPU runtime does not link because the
installed LLVM static libraries lack native-target symbols; `../burn-vllm` is
unaffected since its default build is CUDA/wgpu. Burn is on the latest
`0.23.0-pre` line.

## Roadmap

- ~~M2: greedy HierGen/RecGen schedules and schedule-equivalence tests~~
- ~~M3: KV cache for the top-level encoder and local decoders~~
- ~~M4: GGUF converter built on `../burn-vllm/crates/model-loader`~~

See `docs/design.md` for details.
