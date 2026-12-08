//! Chunk bookkeeping for a fixed sequence length.
//!
//! Level `l` (1-based) partitions the `M_{l-1}` units of level `l-1` into
//! `M_l = M_{l-1} / C_l` contiguous chunks. Level 0 is the token sequence.

use std::ops::Range;

use crate::config::ConfigError;

/// Precomputed level sizes for one sequence length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hierarchy {
    seq_len: usize,
    chunk_lens: Vec<usize>,
    /// `cumulative[l]` is `Ĉ_l`; `cumulative[0] = 1`.
    cumulative: Vec<usize>,
    /// `units[l]` is `M_l`; `units[0] = T`.
    units: Vec<usize>,
}

impl Hierarchy {
    /// Build the hierarchy. Fails unless `seq_len` is divisible by `Ĉ_L`.
    pub fn new(seq_len: usize, chunk_lens: &[usize]) -> Result<Self, ConfigError> {
        if seq_len == 0 {
            return Err(ConfigError("seq_len must be non-zero".into()));
        }
        if chunk_lens.is_empty() {
            return Err(ConfigError("at least one level is required".into()));
        }
        let mut cumulative = vec![1usize];
        let mut units = vec![seq_len];
        for (i, &c) in chunk_lens.iter().enumerate() {
            if c == 0 {
                return Err(ConfigError(format!("level {}: chunk_len is zero", i + 1)));
            }
            let last = *cumulative.last().unwrap();
            let total = last
                .checked_mul(c)
                .ok_or_else(|| ConfigError("compression overflows usize".into()))?;
            let prev_units = *units.last().unwrap();
            if prev_units % c != 0 {
                return Err(ConfigError(format!(
                    "seq_len {seq_len} is not divisible by the level-{} chunk length {c}",
                    i + 1
                )));
            }
            cumulative.push(total);
            units.push(prev_units / c);
        }
        Ok(Self {
            seq_len,
            chunk_lens: chunk_lens.to_vec(),
            cumulative,
            units,
        })
    }

    /// Token sequence length `T`.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Number of levels `L`.
    pub fn levels(&self) -> usize {
        self.chunk_lens.len()
    }

    /// `C_l` for a 1-based level.
    pub fn chunk_len(&self, level: usize) -> usize {
        self.chunk_lens[level - 1]
    }

    /// `Ĉ_l` for a 1-based level (`Ĉ_0 = 1`).
    pub fn cumulative(&self, level: usize) -> usize {
        self.cumulative[level]
    }

    /// `M_l` for a 0-based level count (`M_0 = T`).
    pub fn units(&self, level: usize) -> usize {
        self.units[level]
    }

    /// The level-`l-1` index range covered by chunk `chunk` at level `l`.
    pub fn chunk_range(&self, level: usize, chunk: usize) -> Range<usize> {
        assert!((1..=self.levels()).contains(&level), "level out of range");
        assert!(chunk < self.units(level), "chunk out of range");
        let c = self.chunk_len(level);
        chunk * c..(chunk + 1) * c
    }

    /// All level-`l-1` indices covered by chunk `chunk` at level `l`.
    pub fn chunk_indices(&self, level: usize, chunk: usize) -> Vec<usize> {
        self.chunk_range(level, chunk).collect()
    }

    /// The level-`l` chunk that contains a level-`l-1` index.
    pub fn chunk_of(&self, level: usize, fine_index: usize) -> usize {
        assert!(fine_index < self.units(level - 1), "index out of range");
        fine_index / self.chunk_len(level)
    }

    /// Meta-context length in tokens, `B = Ĉ_L`.
    pub fn meta_context_len(&self) -> usize {
        self.cumulative(self.levels())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_partition() {
        let h = Hierarchy::new(16, &[2, 2, 2]).unwrap();
        assert_eq!(h.units(0), 16);
        assert_eq!(h.units(1), 8);
        assert_eq!(h.units(2), 4);
        assert_eq!(h.units(3), 2);
        assert_eq!(h.cumulative(3), 8);
        assert_eq!(h.meta_context_len(), 8);

        for level in 1..=3 {
            let mut seen = Vec::new();
            for g in 0..h.units(level) {
                let idx = h.chunk_indices(level, g);
                assert_eq!(idx.len(), h.chunk_len(level));
                for i in &idx {
                    assert_eq!(h.chunk_of(level, *i), g);
                }
                seen.extend(idx);
            }
            assert_eq!(seen, (0..h.units(level - 1)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn rejects_indivisible() {
        assert!(Hierarchy::new(10, &[4]).is_err());
        assert!(Hierarchy::new(0, &[2]).is_err());
        assert!(Hierarchy::new(8, &[]).is_err());
    }
}
