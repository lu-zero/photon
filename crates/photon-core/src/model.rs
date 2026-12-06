//! PHOTON model assembly and forward pass.

use burn_tensor::{Device, Distribution, Int, Tensor};

use crate::{
    config::PhotonConfig,
    decoder::DecoderLevel,
    encoder::EncoderLevel,
    index::Hierarchy,
    layers::Linear,
};

/// Optional outputs of a forward pass.
#[derive(Debug)]
pub struct PhotonOutput {
    /// Token logits `[T, vocab]`.
    pub logits: Tensor<2>,
    /// `X̂^(l-1)` for `l = 1..=L`, finest first: index 0 is `X̂^(0)`.
    pub reconstructions: Vec<Tensor<2>>,
    /// `X^(l)` for `l = 0..=L`: index 0 is the token embedding.
    pub encoder_states: Vec<Tensor<2>>,
    /// Level bookkeeping for this sequence length.
    pub hierarchy: Hierarchy,
}

/// The full hierarchical autoregressive model.
#[derive(Debug, Clone)]
pub struct Photon {
    pub config: PhotonConfig,
    pub device: Device,
    /// Token embedding `[vocab, D_0]`.
    pub embed: Tensor<2>,
    /// Encoder levels, level 1 first.
    pub encoder: Vec<EncoderLevel>,
    /// Decoder levels, level 1 first.
    pub decoder: Vec<DecoderLevel>,
    /// Output head `D_0 -> vocab`.
    pub lm_head: Linear,
    /// Learned start latent `X̂^(l)_0` per level, `[D_l]`.
    pub start_latents: Vec<Tensor<1>>,
}

impl Photon {
    /// Build a randomly initialized model.
    ///
    /// # Panics
    /// Panics if the configuration is invalid.
    pub fn new(config: PhotonConfig, device: &Device) -> Self {
        if let Err(err) = config.validate() {
            panic!("invalid PHOTON config: {err}");
        }
        let levels = config.levels();
        let embed = Tensor::<2>::random(
            [config.vocab, config.d_model],
            Distribution::Normal(0.0, 0.02),
            device,
        );
        let encoder = (1..=levels)
            .map(|l| {
                let max_units = config.max_seq_len / config.cumulative_chunk(l - 1);
                EncoderLevel::new(
                    &config.levels[l - 1],
                    config.input_hidden(l),
                    max_units,
                    config.norm_eps,
                    device,
                )
            })
            .collect();
        let decoder = (1..=levels)
            .map(|l| {
                let cfg = &config.levels[l - 1];
                let max_seq = cfg.converter_rank + cfg.chunk_len;
                DecoderLevel::new(
                    cfg,
                    config.input_hidden(l),
                    max_seq,
                    config.norm_eps,
                    device,
                )
            })
            .collect();
        let lm_head = Linear::new(config.d_model, config.vocab, device);
        let start_latents = config
            .levels
            .iter()
            .map(|level| {
                Tensor::<1>::random(
                    [level.hidden],
                    Distribution::Normal(0.0, 0.02),
                    device,
                )
            })
            .collect();
        Self {
            config,
            device: device.clone(),
            embed,
            encoder,
            decoder,
            lm_head,
            start_latents,
        }
    }

    /// Chunk lengths, bottom first.
    pub fn chunk_lens(&self) -> Vec<usize> {
        self.config.levels.iter().map(|l| l.chunk_len).collect()
    }

    /// Run the full encoder/decoder hierarchy on `[T]` token ids.
    pub fn forward(&self, tokens: Tensor<1, Int>) -> PhotonOutput {
        let seq_len = tokens.dims()[0];
        let hierarchy = Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let x0 = self.embed.clone().select(0, tokens);
        let mut encoder_states = vec![x0];
        for (i, level) in self.encoder.iter().enumerate() {
            let x = level.forward(encoder_states[i].clone());
            encoder_states.push(x);
        }

        let levels = self.config.levels();
        let mut x_hat = encoder_states[levels].clone();
        let mut reconstructions = vec![None; levels];
        for l in (1..=levels).rev() {
            let units = hierarchy.units(l);
            let prev = shift_right(x_hat, &self.start_latents[l - 1], units);
            let target = encoder_states[l - 1].clone();
            x_hat = self.decoder[l - 1].forward_teacher(prev, target);
            reconstructions[l - 1] = Some(x_hat.clone());
        }

        let logits = self.lm_head.forward(x_hat);
        PhotonOutput {
            logits,
            reconstructions: reconstructions.into_iter().map(Option::unwrap).collect(),
            encoder_states,
            hierarchy,
        }
    }

    /// Token logits only.
    pub fn logits(&self, tokens: Tensor<1, Int>) -> Tensor<2> {
        self.forward(tokens).logits
    }
}

/// Shift a level-`l` stream right by one, prepending the learned start latent.
fn shift_right(x: Tensor<2>, start: &Tensor<1>, units: usize) -> Tensor<2> {
    assert_eq!(x.dims()[0], units);
    let start = start.clone().unsqueeze_dim::<2>(0);
    if units == 1 {
        return start;
    }
    let rest = x.narrow(0, 0, units - 1);
    Tensor::cat(vec![start, rest], 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Device {
        crate::test_device()
    }

    fn tokens(t: usize, vocab: usize, device: &Device) -> Tensor<1, Int> {
        let ids: Vec<i32> = (0..t).map(|i| (i % vocab) as i32).collect();
        Tensor::<1, Int>::from_ints(ids.as_slice(), device)
    }

    #[test]
    fn forward_shapes() {
        let device = device();
        let config = PhotonConfig::tiny();
        let model = Photon::new(config, &device);
        let out = model.forward(tokens(8, 64, &device));
        assert_eq!(out.logits.dims(), [8, 64]);
        assert_eq!(out.encoder_states[0].dims(), [8, 8]);
        assert_eq!(out.encoder_states[1].dims(), [4, 16]);
        assert_eq!(out.encoder_states[2].dims(), [2, 16]);
        assert_eq!(out.reconstructions[0].dims(), [8, 8]);
        assert_eq!(out.reconstructions[1].dims(), [4, 16]);
        assert_eq!(out.hierarchy.units(2), 2);
    }

    #[test]
    fn forward_is_causal_across_chunks() {
        let device = device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let base: Vec<i32> = (0..8).map(|i| i as i32).collect();
        let mut changed = base.clone();
        changed[5] += 7;

        let a = model
            .forward(Tensor::<1, Int>::from_ints(base.as_slice(), &device))
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = model
            .forward(Tensor::<1, Int>::from_ints(changed.as_slice(), &device))
            .logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let vocab = 64;
        for pos in 0..5 {
            for d in 0..vocab {
                let i = pos * vocab + d;
                assert!(
                    (a[i] - b[i]).abs() < 1e-5,
                    "token 5 changed logits at position {pos}"
                );
            }
        }
    }
}
