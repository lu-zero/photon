//! Generation schedules for PHOTON.
//!
//! Two schedules are described in the paper:
//!
//! - [`GenerationMode::Hierarchical`] (HierGen): after each meta-context is
//!   sampled, the new tokens are re-encoded bottom-up to refresh every
//!   encoder-side state.
//! - [`GenerationMode::Recursive`] (RecGen): only the top-level encoder cache
//!   is kept; the next top-level input is summarized from the decoder-side
//!   bottleneck reconstruction with the top-level chunker.
//!
//! The reference implementation in this crate recomputes the top-level context
//! encoder each step instead of streaming a KV cache. Correctness first; the
//! cached schedule is milestone M3 in `docs/design.md`.

use burn_tensor::{Int, Tensor};

use crate::model::Photon;

/// Which decoding schedule to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationMode {
    /// Bottom-up re-encoding after every meta-context.
    Hierarchical,
    /// Top-level-only state, updated from the decoder bottleneck.
    Recursive,
}

/// Greedy sampling knobs.
#[derive(Debug, Clone, Copy)]
pub struct GenerateConfig {
    /// How many new tokens to produce (rounded up to whole meta-contexts).
    pub max_new_tokens: usize,
    /// Schedule to follow.
    pub mode: GenerationMode,
}

impl GenerateConfig {
    /// Greedy hierarchical generation of `max_new_tokens`.
    pub fn hierarchical(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            mode: GenerationMode::Hierarchical,
        }
    }

    /// Greedy recursive generation of `max_new_tokens`.
    pub fn recursive(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            mode: GenerationMode::Recursive,
        }
    }
}

/// Decoder-side state that survives across meta-context steps.
struct GenerationState {
    /// Schedule in use.
    mode: GenerationMode,
    /// Last level-`l` latent, index `l-1` (converter conditioning).
    prev_latents: Vec<Tensor<1>>,
    /// Top-level context-encoder inputs `A^(L)`.
    top_inputs: Tensor<2>,
    /// Top-level context-encoder outputs `X^(L)`.
    top_states: Tensor<2>,
}

impl Photon {
    /// Greedy generation. The prompt length must be a multiple of the
    /// meta-context length `Ĉ_L`; the output length is the prompt plus whole
    /// meta-contexts until at least `max_new_tokens` were produced.
    pub fn generate_greedy(
        &self,
        prompt: Tensor<1, Int>,
        cfg: GenerateConfig,
    ) -> Tensor<1, Int> {
        let levels = self.config.levels();
        let batch = self.config.cumulative_chunk(levels);
        let prompt_len = prompt.dims()[0];
        assert!(
            prompt_len > 0 && prompt_len % batch == 0,
            "prompt length {prompt_len} must be a non-zero multiple of the meta-context length {batch}"
        );

        let mut tokens: Vec<i32> = prompt.into_data().try_to_vec().unwrap();
        let out = self.forward(Tensor::<1, Int>::from_ints(tokens.as_slice(), &self.device));
        let mut state = GenerationState {
            mode: cfg.mode,
            prev_latents: (1..=levels)
                .map(|l| {
                    let units = out.encoder_states[l].dims()[0];
                    out.encoder_states[l]
                        .clone()
                        .narrow(0, units - 1, 1)
                        .squeeze_dim::<1>(0)
                })
                .collect(),
            top_inputs: self.encoder[levels - 1].chunker.forward(
                out.encoder_states[levels - 1].clone(),
                self.config.levels[levels - 1].chunk_len,
                self.config.levels[levels - 1].hidden,
            ),
            top_states: out.encoder_states[levels].clone(),
        };

        let steps = cfg.max_new_tokens.div_ceil(batch);
        for _ in 0..steps {
            self.generate_meta_context(&mut state, &mut tokens);
        }

        Tensor::<1, Int>::from_ints(tokens.as_slice(), &self.device)
    }

    /// One meta-context step: decode `B` tokens, then refresh the top stream.
    fn generate_meta_context(&self, state: &mut GenerationState, tokens: &mut Vec<i32>) {
        let levels = self.config.levels();
        let top_units = state.top_states.dims()[0];
        let mut latents = state.top_states.clone().narrow(0, top_units - 1, 1);

        let mut bottleneck = None;
        for l in (1..=levels).rev() {
            latents = self.decode_level(l, latents, state, tokens);
            if l == levels {
                bottleneck = Some(latents.clone());
            }
        }

        match state.mode {
            GenerationMode::Hierarchical => {
                let out = self.forward(Tensor::<1, Int>::from_ints(
                    tokens.as_slice(),
                    &self.device,
                ));
                let levels = self.config.levels();
                for l in 1..=levels {
                    let units = out.encoder_states[l].dims()[0];
                    state.prev_latents[l - 1] = out.encoder_states[l]
                        .clone()
                        .narrow(0, units - 1, 1)
                        .squeeze_dim::<1>(0);
                }
                state.top_inputs = self.encoder[levels - 1].chunker.forward(
                    out.encoder_states[levels - 1].clone(),
                    self.config.levels[levels - 1].chunk_len,
                    self.config.levels[levels - 1].hidden,
                );
                state.top_states = out.encoder_states[levels].clone();
            }
            GenerationMode::Recursive => {
                let summary = self.encoder[levels - 1].chunker.forward(
                    bottleneck.expect("top level produced a bottleneck"),
                    self.config.levels[levels - 1].chunk_len,
                    self.config.levels[levels - 1].hidden,
                );
                state.top_inputs = Tensor::cat(vec![state.top_inputs.clone(), summary], 0);
                state.top_states = crate::block::run_blocks(
                    &self.encoder[levels - 1].blocks,
                    state.top_inputs.clone(),
                    &self.encoder[levels - 1].rope,
                    0,
                );
            }
        }
    }

    /// Expand `[M_l, D_l]` latents into `[M_l * C_l, D_{l-1}]` states.
    fn decode_level(
        &self,
        l: usize,
        inputs: Tensor<2>,
        state: &mut GenerationState,
        tokens: &mut Vec<i32>,
    ) -> Tensor<2> {
        let cfg = &self.config.levels[l - 1];
        let units = inputs.dims()[0];
        let mut produced: Vec<Tensor<1>> = Vec::new();
        for g in 0..units {
            let prev = if g == 0 {
                state.prev_latents[l - 1].clone()
            } else {
                inputs.clone().narrow(0, g - 1, 1).squeeze_dim::<1>(0)
            };
            let prefix = self.decoder[l - 1]
                .converter
                .forward(prev.unsqueeze_dim::<2>(0))
                .squeeze_dim::<2>(0);
            let mut decoded: Vec<Tensor<1>> = Vec::new();
            for _ in 0..cfg.chunk_len {
                let next = self.decoder[l - 1].local.step(&prefix, &decoded);
                if l == 1 {
                    let logits = self
                        .lm_head
                        .forward(next.clone().unsqueeze_dim::<2>(0));
                    let token = logits.argmax(1).squeeze_dim::<1>(1);
                    tokens.push(token.into_scalar::<i32>());
                }
                decoded.push(next);
            }
            produced.extend(decoded);
        }
        state.prev_latents[l - 1] = inputs
            .narrow(0, units - 1, 1)
            .squeeze_dim::<1>(0);
        Tensor::stack(produced, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PhotonConfig;

    fn run(mode: GenerationMode) -> Vec<i32> {
        let device = crate::test_device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = Tensor::<1, Int>::from_ints([1i32, 2, 3, 4], &device);
        let cfg = GenerateConfig {
            max_new_tokens: 4,
            mode,
        };
        model
            .generate_greedy(prompt, cfg)
            .into_data()
            .try_to_vec::<i32>()
            .unwrap()
    }

    #[test]
    fn both_schedules_extend_the_prompt() {
        for mode in [GenerationMode::Hierarchical, GenerationMode::Recursive] {
            let out = run(mode);
            assert_eq!(out.len(), 8, "{mode:?}: {out:?}");
        }
    }
}
