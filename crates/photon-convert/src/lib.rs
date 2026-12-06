//! Tiny GGUF -> PHOTON converter built on `model-loader` from `burn-vllm`.
//!
//! The PHOTON GGUF schema is defined in [`schema`]: `general.architecture` is
//! `"photon"`, the model configuration lives in `photon.*` metadata, and every
//! tensor uses the canonical names from `photon_core::bundle::names`.
//!
//! The converter is read-only and produces a [`PhotonBundle`]: a config plus
//! dense `f32` tensors. Writing a compact binary format and a tokenizer are
//! follow-ups.

use std::collections::BTreeMap;

use anyhow::{Context, bail, ensure};
use model_loader::{Gguf, Value};
use photon_core::{
    LevelConfig, PhotonConfig,
    bundle::{PhotonBundle, TensorEntry},
    config::ChunkerKind,
};

/// Metadata and tensor naming for the PHOTON GGUF schema.
pub mod schema {
    /// `general.architecture`.
    pub const ARCHITECTURE: &str = "general.architecture";
    /// Architecture value written by PHOTON exporters.
    pub const ARCH: &str = "photon";
    /// Vocabulary size.
    pub const VOCAB: &str = "photon.vocab_size";
    /// Token embedding width `D_0`.
    pub const D_MODEL: &str = "photon.d_model";
    /// Maximum token context.
    pub const MAX_SEQ_LEN: &str = "photon.max_seq_len";
    /// Recursive loss weight `beta`.
    pub const RECURSIVE_WEIGHT: &str = "photon.recursive_weight";
    /// RMSNorm epsilon.
    pub const NORM_EPS: &str = "photon.norm_eps";
    /// Number of hierarchy levels `L`.
    pub const LEVEL_COUNT: &str = "photon.level_count";

    /// Metadata key for a per-level field, e.g. `photon.level.1.hidden`.
    pub fn level(level: usize, field: &str) -> String {
        format!("photon.level.{level}.{field}")
    }

    /// All per-level field names.
    pub const LEVEL_FIELDS: &[&str] = &[
        "chunk_len",
        "hidden",
        "heads",
        "converter_rank",
        "encoder_layers",
        "decoder_layers",
        "ffn_mult",
        "chunker",
        "rope_theta",
    ];
}

/// Human-readable inventory of a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufSummary {
    /// GGUF format version.
    pub version: u32,
    /// Declared architecture, if any.
    pub architecture: Option<String>,
    /// Metadata, sorted by key.
    pub metadata: Vec<(String, String)>,
    /// Tensors, sorted by name: `(name, logical shape, dtype, bytes)`.
    pub tensors: Vec<(String, Vec<usize>, String, usize)>,
}

impl GgufSummary {
    /// Collect the summary from a parsed file.
    pub fn from_gguf(gguf: &Gguf) -> Self {
        let architecture = gguf.architecture().ok().map(str::to_string);
        let mut metadata: Vec<(String, String)> = gguf
            .meta
            .iter()
            .map(|(k, v)| (k.clone(), format_value(v)))
            .collect();
        metadata.sort_by(|a, b| a.0.cmp(&b.0));
        let mut tensors: Vec<(String, Vec<usize>, String, usize)> = gguf
            .tensors
            .iter()
            .map(|(name, info)| {
                (
                    name.clone(),
                    logical_shape(&info.dims),
                    info.ty.as_str().to_string(),
                    info.nbytes,
                )
            })
            .collect();
        tensors.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            version: gguf.version(),
            architecture,
            metadata,
            tensors,
        }
    }

    /// Render as plain text for the CLI.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("GGUF v{}\n", self.version));
        out.push_str(&format!(
            "architecture: {}\n",
            self.architecture.as_deref().unwrap_or("<none>")
        ));
        out.push_str(&format!("metadata ({} entries):\n", self.metadata.len()));
        for (k, v) in &self.metadata {
            out.push_str(&format!("  {k} = {v}\n"));
        }
        out.push_str(&format!("tensors ({} entries):\n", self.tensors.len()));
        for (name, shape, dtype, bytes) in &self.tensors {
            let elems: usize = shape.iter().product();
            out.push_str(&format!(
                "  {name}: {shape:?} {dtype} ({elems} elements, {bytes} bytes)\n"
            ));
        }
        out
    }
}

fn format_value(value: &Value) -> String {
    match value {
        Value::U8(v) => v.to_string(),
        Value::I8(v) => v.to_string(),
        Value::U16(v) => v.to_string(),
        Value::I16(v) => v.to_string(),
        Value::U32(v) => v.to_string(),
        Value::I32(v) => v.to_string(),
        Value::U64(v) => v.to_string(),
        Value::I64(v) => v.to_string(),
        Value::F32(v) => v.to_string(),
        Value::F64(v) => v.to_string(),
        Value::Bool(v) => v.to_string(),
        Value::Str(v) => format!("\"{v}\""),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().take(8).map(format_value).collect();
            let suffix = if items.len() > 8 { ", ..." } else { "" };
            format!("[{}{}]", inner.join(", "), suffix)
        }
    }
}

/// GGUF stores `dims[0]` contiguous; logical row-major shape is the reverse.
pub fn logical_shape(dims: &[u64]) -> Vec<usize> {
    dims.iter().rev().map(|d| *d as usize).collect()
}

/// Read a [`PhotonConfig`] from `photon.*` metadata.
pub fn config_from_gguf(gguf: &Gguf) -> anyhow::Result<PhotonConfig> {
    let architecture = gguf
        .architecture()
        .context("GGUF has no general.architecture")?;
    ensure!(
        architecture == schema::ARCH,
        "unsupported architecture {architecture:?}; expected {:?}",
        schema::ARCH
    );

    let level_count = gguf
        .meta_usize(schema::LEVEL_COUNT)
        .context("reading photon.level_count")?;
    ensure!(level_count > 0, "photon.level_count must be non-zero");

    let mut levels = Vec::with_capacity(level_count);
    for l in 1..=level_count {
        let field = |name: &str| schema::level(l, name);
        let chunker = match gguf.meta_str(&field("chunker"))? {
            "concat" => ChunkerKind::Concat,
            "linear" => ChunkerKind::Linear,
            other => bail!("level {l}: unknown chunker {other:?}"),
        };
        let mut level = LevelConfig::new(
            gguf.meta_usize(&field("chunk_len"))?,
            gguf.meta_usize(&field("hidden"))?,
            gguf.meta_usize(&field("heads"))?,
            gguf.meta_usize(&field("converter_rank"))?,
            chunker,
        );
        level.encoder_layers = gguf.meta_usize(&field("encoder_layers"))?;
        level.decoder_layers = gguf.meta_usize(&field("decoder_layers"))?;
        level.ffn_mult = gguf.meta_usize(&field("ffn_mult"))?;
        level.rope_theta = gguf.meta_f64(&field("rope_theta"))? as f32;
        levels.push(level);
    }

    let config = PhotonConfig {
        vocab: gguf.meta_usize(schema::VOCAB)?,
        d_model: gguf.meta_usize(schema::D_MODEL)?,
        max_seq_len: gguf.meta_usize(schema::MAX_SEQ_LEN)?,
        levels,
        recursive_weight: gguf.meta_f64(schema::RECURSIVE_WEIGHT)?,
        norm_eps: gguf.meta_f64(schema::NORM_EPS)?,
    };
    config.validate()?;
    Ok(config)
}

/// Read every tensor of a PHOTON GGUF into a bundle.
pub fn bundle_from_gguf(gguf: &Gguf) -> anyhow::Result<PhotonBundle> {
    let config = config_from_gguf(gguf)?;
    let mut tensors = BTreeMap::new();
    for (name, info) in &gguf.tensors {
        let data = gguf
            .dequant_tensor(info)
            .with_context(|| format!("dequantizing tensor {name}"))?;
        let shape = logical_shape(&info.dims);
        let numel: usize = shape.iter().product();
        ensure!(
            data.len() == numel,
            "tensor {name}: {} values for {numel} elements",
            data.len()
        );
        tensors.insert(name.clone(), TensorEntry { shape, data });
    }
    Ok(PhotonBundle { config, tensors })
}

/// Serialize a bundle to JSON.
pub fn bundle_to_json(bundle: &PhotonBundle) -> anyhow::Result<String> {
    Ok(serde_json::to_string(bundle)?)
}

/// Parse a bundle from JSON.
pub fn bundle_from_json(json: &str) -> anyhow::Result<PhotonBundle> {
    Ok(serde_json::from_str(json)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use photon_core::{Photon, bundle::names};
    use burn_tensor::Device;

    // --- minimal GGUF v3 writer for fixtures -----------------------------

    struct GgufBuilder {
        meta: Vec<(Vec<u8>, u32, Vec<u8>)>,
        tensors: Vec<(Vec<u8>, Vec<u64>, u32, u64, Vec<u8>)>,
        alignment: usize,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                meta: Vec::new(),
                tensors: Vec::new(),
                alignment: 32,
            }
        }

        fn push_str(buf: &mut Vec<u8>, s: &[u8]) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s);
        }

        fn meta_str(&mut self, key: &str, value: &str) {
            let mut payload = Vec::new();
            Self::push_str(&mut payload, value.as_bytes());
            self.meta.push((key.as_bytes().to_vec(), 8, payload));
        }

        fn meta_u32(&mut self, key: &str, value: u32) {
            self.meta
                .push((key.as_bytes().to_vec(), 4, value.to_le_bytes().to_vec()));
        }

        fn meta_f32(&mut self, key: &str, value: f32) {
            self.meta
                .push((key.as_bytes().to_vec(), 6, value.to_le_bytes().to_vec()));
        }

        fn meta_f64(&mut self, key: &str, value: f64) {
            self.meta
                .push((key.as_bytes().to_vec(), 12, value.to_le_bytes().to_vec()));
        }

        fn tensor_f32(&mut self, name: &str, logical_shape: &[usize], data: &[f32]) {
            let dims: Vec<u64> = logical_shape.iter().rev().map(|d| *d as u64).collect();
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let align = self.alignment;
            let offset = self
                .tensors
                .last()
                .map(|(_, _, _, off, prev)| {
                    let end = (*off as usize) + prev.len();
                    let rem = end % align;
                    (if rem == 0 { end } else { end + (align - rem) }) as u64
                })
                .unwrap_or(0);
            self.tensors
                .push((name.as_bytes().to_vec(), dims, 0, offset, bytes));
        }

        fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
            for (k, tag, payload) in &self.meta {
                Self::push_str(&mut out, k);
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(payload);
            }
            for (name, dims, ty, off, _) in &self.tensors {
                Self::push_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            let align = self.alignment;
            let data_start = out.len().div_ceil(align) * align;
            out.resize(data_start, 0);
            for (_, _, _, off, data) in self.tensors {
                let start = data_start + off as usize;
                if start + data.len() > out.len() {
                    out.resize(start + data.len(), 0);
                }
                out[start..start + data.len()].copy_from_slice(&data);
            }
            out
        }
    }

    fn write_config_meta(b: &mut GgufBuilder, config: &PhotonConfig) {
        b.meta_str(schema::ARCHITECTURE, schema::ARCH);
        b.meta_u32(schema::VOCAB, config.vocab as u32);
        b.meta_u32(schema::D_MODEL, config.d_model as u32);
        b.meta_u32(schema::MAX_SEQ_LEN, config.max_seq_len as u32);
        b.meta_f64(schema::RECURSIVE_WEIGHT, config.recursive_weight);
        b.meta_f64(schema::NORM_EPS, config.norm_eps);
        b.meta_u32(schema::LEVEL_COUNT, config.levels.len() as u32);
        for (i, level) in config.levels.iter().enumerate() {
            let l = i + 1;
            let field = |name: &str| schema::level(l, name);
            b.meta_u32(&field("chunk_len"), level.chunk_len as u32);
            b.meta_u32(&field("hidden"), level.hidden as u32);
            b.meta_u32(&field("heads"), level.heads as u32);
            b.meta_u32(&field("converter_rank"), level.converter_rank as u32);
            b.meta_u32(&field("encoder_layers"), level.encoder_layers as u32);
            b.meta_u32(&field("decoder_layers"), level.decoder_layers as u32);
            b.meta_u32(&field("ffn_mult"), level.ffn_mult as u32);
            b.meta_str(
                &field("chunker"),
                match level.chunker {
                    ChunkerKind::Concat => "concat",
                    ChunkerKind::Linear => "linear",
                },
            );
            b.meta_f32(&field("rope_theta"), level.rope_theta);
        }
    }

    #[test]
    fn gguf_round_trips_into_photon() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let bundle = model.to_bundle();

        let mut builder = GgufBuilder::new();
        write_config_meta(&mut builder, &bundle.config);
        for (name, entry) in &bundle.tensors {
            builder.tensor_f32(name, &entry.shape, &entry.data);
        }
        let gguf = Gguf::from_bytes(builder.build()).unwrap();

        let summary = GgufSummary::from_gguf(&gguf);
        assert_eq!(summary.architecture.as_deref(), Some("photon"));
        assert_eq!(summary.tensors.len(), bundle.tensors.len());

        let converted = bundle_from_gguf(&gguf).unwrap();
        assert_eq!(converted.config, bundle.config);
        assert_eq!(converted.tensors.len(), bundle.tensors.len());
        for (name, entry) in &bundle.tensors {
            assert_eq!(converted.tensors.get(name), Some(entry), "tensor {name}");
        }

        let loaded = Photon::from_bundle(&converted, &device).unwrap();
        assert_eq!(loaded.to_bundle(), bundle);
    }

    #[test]
    fn json_bundle_round_trips() {
        let device = Device::flex();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        let json = bundle_to_json(&bundle).unwrap();
        let back = bundle_from_json(&json).unwrap();
        assert_eq!(bundle, back);
    }

    #[test]
    fn rejects_non_photon_architectures() {
        let mut builder = GgufBuilder::new();
        builder.meta_str(schema::ARCHITECTURE, "llama");
        let gguf = Gguf::from_bytes(builder.build()).unwrap();
        let err = bundle_from_gguf(&gguf).unwrap_err().to_string();
        assert!(err.contains("unsupported architecture"), "{err}");
    }

    #[test]
    fn tensor_names_follow_the_bundle_schema() {
        let device = Device::flex();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        assert!(bundle.tensors.contains_key(names::TOKEN_EMBED));
        assert!(bundle.tensors.contains_key(&(names::block(1, "enc", 0) + ".attn.qkv.weight")));
        assert!(bundle.tensors.contains_key(&names::dec_converter_weight(2)));
    }
}
