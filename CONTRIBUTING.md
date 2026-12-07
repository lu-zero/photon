# Contributing to photon

This page covers the build, the tests, the crate layout and the converter.
`AGENTS.md` has the rules we follow when an agent helps with the code; you do
not need it just to build.

## Getting set up

- Rust 1.95 or newer (`rust-version` in the workspace manifest).
- No GPU is needed. The default feature is Burn's pure-Rust `flex` CPU
  backend, so the build does not need CUDA, WGPU or a system LLVM.
- On aarch64, Burn's `gemm-f16` dependency needs the `fp16` target feature. If
  your CPU supports it, build with
  `RUSTFLAGS='-C target-feature=+fp16'`.
- `Cargo.lock` is committed.

## Layout

```text
docs/design.md        architecture notes, decisions and open questions
crates/model-loader   vendored GGUF/GGML loader (MIT, from burn-vllm)
crates/photon-core    model, layers, losses, schedules, generation, bundles
crates/photon-cli     tiny demo binary
crates/photon-convert GGUF -> PHOTON bundle converter
```

## How the crates fit together

`photon-core` is the reference model. `config` validates the hierarchy;
`index` owns chunk sets and cumulative compression; `attention`, `block`,
`encoder` and `decoder` implement the Transformer pieces; `model` assembles the
forward pass; `loss` has token cross-entropy and the recursive cosine term;
`generate` drives HierGen and RecGen; `bundle` is the named weight interchange
format.

`photon-convert` reads GGUF metadata and tensors through `model-loader`, builds
a `PhotonConfig`, and writes a `PhotonBundle`. PHOTON GGUFs convert completely.
LLaMA-family and Qwen3.5 GGUFs import the embedding and output head; Qwen3.5
also gets a warm-started hierarchy.

`model-loader` is vendored from
[burn-vllm](https://github.com/theoparis/burn-vllm) under MIT. Keep it
standalone and keep its provenance note current if you update it.

## Backends and features

`flex` is the default and works everywhere. `cpu` enables the CubeCL CPU
runtime, and `cuda`/`wgpu` enable those runtimes. CubeCL CPU can fail to link
against some LLVM installations; that is an environment issue, not a reason to
change the model code.

```sh
cargo test --workspace
cargo run -p photon-cli
```

## The pre-commit gate

Run all three before committing:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The GitHub Actions workflow runs the same commands. If you change a feature
matrix, test it explicitly with `--no-default-features` or the relevant
`--features` combination.

## Converter and bundles

```sh
cargo run -p photon-convert -- inspect model.gguf
cargo run -p photon-convert -- convert model.gguf model.photon
cargo run -p photon-convert -- bundle model.photon
```

`convert` writes JSON when the output ends in `.json` and `PHOTONB1` otherwise.
The tokenizer export is written next to the bundle as
`<output>.tokenizer.json`.

If you change the bundle schema or the binary layout, update
`photon-core/src/bundle.rs`, the round-trip tests, the converter tests and
`docs/design.md` together. Old bundles are not guaranteed to survive a format
change, but the `PHOTONB1` magic and version behavior must stay explicit.

## Warm start and comparisons

The Qwen3.5 warm start is an initialization, not a trained conversion. It maps
the embedding and tied head exactly, maps Qwen RMSNorm/SwiGLU weights where the
shapes allow, and adapts attention to PHOTON's GQA/partial-RoPE layout.
Chunkers, converters and output projections use structured initializers.

If you change the mapping, record a comparison: token ids, the PHOTON row being
compared, cosine, MSE, top-1 agreement and top-k overlap. Do not claim quality
or efficiency from a warm start alone.

## Licensing

This workspace is MIT OR Apache-2.0. By contributing you agree that your work
may be distributed under those terms. `crates/model-loader` remains MIT with
its original copyright notice.

Do not copy code from any PHOTON implementation that carries a different or
restrictive license. Independent reimplementation from the paper is the point.

## Commits and pull requests

- Keep `master` linear: rebase or cherry-pick, no merge commits.
- Use an imperative subject with a scope, for example
  `fix(convert): reject truncated bundles`.
- Put the reason and measured effects in the body, not in code comments.
- Agent-assisted commits end with `Assisted-by: <agent>:<model>`.

## Reporting a bug

Include the model or bundle path (or a small fixture), the exact command, the
token ids if the bug is numerical, expected versus actual output, and the full
error. For shape or loading bugs, `cargo run -p photon-convert -- bundle` and
the relevant `inspect` output help.
