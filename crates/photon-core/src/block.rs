//! Pre-norm Transformer block shared by the context encoder and local decoder.

use burn_tensor::{Device, Tensor};

use crate::{
    attention::MultiHeadAttention,
    layers::{FeedForward, RmsNorm, RotaryEmbedding},
};

/// A LLaMA-style pre-norm block: attention then SwiGLU feed-forward.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn_norm: RmsNorm,
    pub attn: MultiHeadAttention,
    pub ffn_norm: RmsNorm,
    pub ffn: FeedForward,
}

impl TransformerBlock {
    /// Build a block of width `dim`.
    pub fn new(
        dim: usize,
        heads: usize,
        ffn_hidden: usize,
        eps: f64,
        device: &Device,
    ) -> Self {
        Self {
            attn_norm: RmsNorm::new(dim, eps, device),
            attn: MultiHeadAttention::new(dim, heads, device),
            ffn_norm: RmsNorm::new(dim, eps, device),
            ffn: FeedForward::new(dim, ffn_hidden, device),
        }
    }

    /// Apply the block. Attention is causal over `[seq, dim]`.
    pub fn forward(
        &self,
        x: Tensor<2>,
        rope: &RotaryEmbedding,
        rope_offset: usize,
    ) -> Tensor<2> {
        let attn = self.attn.forward(self.attn_norm.forward(x.clone()), rope, rope_offset);
        let x = x.add(attn);
        let ffn = self.ffn.forward(self.ffn_norm.forward(x.clone()));
        x.add(ffn)
    }
}

/// Run a stack of blocks.
pub fn run_blocks(
    blocks: &[TransformerBlock],
    x: Tensor<2>,
    rope: &RotaryEmbedding,
    rope_offset: usize,
) -> Tensor<2> {
    let mut x = x;
    for block in blocks {
        x = block.forward(x, rope, rope_offset);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_preserves_shape() {
        let device = crate::test_device();
        let block = TransformerBlock::new(8, 2, 16, 1e-5, &device);
        let rope = RotaryEmbedding::new(4, 8, 10_000.0, &device);
        let x = Tensor::<2>::zeros([3, 8], &device);
        assert_eq!(block.forward(x, &rope, 0).dims(), [3, 8]);
    }
}
