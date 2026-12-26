//! Pluggable async neural reranker interface, manifest loader, single-target Last-Wins
//! scheduler, strict Top-8 full-coverage-only pool enforcement, and `> 50 ms` latency guard.
//!
//! When disabled, unloaded, missing manifest, or auto-paused due to latency guard, the engine
//! falls back seamlessly to pure L1 first-pass decoding.

use crate::decoder::{apply_rerank_scores, RERANK_POOL_TOP_K};
use crate::engine::{CandidateBatch, CandidateItem, ImeCoreError, InputTarget, RerankCallback};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tract_onnx::prelude::{
    tvec, Datum, Framework, InferenceFact, InferenceModelExt, IntoRunnable, Tensor,
    TypedRunnableModel,
};

pub const DEFAULT_LATENCY_GUARD_MS: f64 = 50.0;
pub const MAX_RERANK_CACHE_ENTRIES: usize = 256;
pub const DEFAULT_RERANK_INPUT_DIM: usize = 5;
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 64;

/// Optional tokenizer metadata for character-level causal LM reranker manifests.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankTokenizerSpec {
    #[serde(rename = "type")]
    pub tokenizer_type: String,
    pub file: String,
    #[serde(default)]
    pub sha256: Option<String>,
    pub vocab_size: usize,
    pub pad_id: i64,
    pub unk_id: i64,
    pub bos_id: i64,
    pub eos_id: i64,
}

/// Manifest JSON schema for optional rerank model loading.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankModelManifest {
    pub schema_version: u32,
    pub model_id: String,
    #[serde(default)]
    pub runtime: Option<String>,
    #[serde(default, alias = "file")]
    pub onnx_model_file: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default = "default_input_dim")]
    pub input_dim: usize,
    #[serde(default)]
    pub tokenizer: Option<RerankTokenizerSpec>,
    #[serde(default = "default_max_context_tokens")]
    pub max_context_tokens: Option<usize>,
    #[serde(default = "default_gamma")]
    pub gamma_neural: f64,
    #[serde(default = "default_pool_size")]
    pub max_pool_size: usize,
    #[serde(default = "default_latency_guard")]
    pub latency_guard_ms: f64,
    #[serde(default)]
    pub candidate_biases: HashMap<String, f64>,
}

fn default_input_dim() -> usize {
    DEFAULT_RERANK_INPUT_DIM
}
fn default_max_context_tokens() -> Option<usize> {
    Some(DEFAULT_MAX_CONTEXT_TOKENS)
}
fn default_gamma() -> f64 {
    1.0
}
fn default_pool_size() -> usize {
    RERANK_POOL_TOP_K
}
fn default_latency_guard() -> f64 {
    DEFAULT_LATENCY_GUARD_MS
}

fn default_pad_id() -> i64 {
    0
}
fn default_unk_id() -> i64 {
    1
}
fn default_bos_id() -> i64 {
    2
}
fn default_eos_id() -> i64 {
    3
}
fn default_vocab_max_context_tokens() -> usize {
    DEFAULT_MAX_CONTEXT_TOKENS
}

fn resolve_manifest_rel_path(manifest_path: &Path, rel: &str) -> std::path::PathBuf {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        rel_path.to_path_buf()
    } else {
        manifest_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.join(rel_path))
            .unwrap_or_else(|| rel_path.to_path_buf())
    }
}

fn read_verified_file(path: &Path, expected_sha256: Option<&str>) -> Result<Vec<u8>, ImeCoreError> {
    if !path.is_file() {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    let bytes = std::fs::read(path).map_err(|_| ImeCoreError::ShardLoadFailed)?;
    if let Some(expected) = expected_sha256 {
        let trimmed = expected.trim();
        if !trimmed.is_empty() {
            let actual = sha256_hex_lower(&bytes);
            if actual != trimmed.to_ascii_lowercase() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
        }
    }
    Ok(bytes)
}

#[derive(Debug, Clone, Deserialize)]
struct CharVocabFile {
    #[allow(dead_code)]
    #[serde(default)]
    schema_version: Option<u32>,
    #[serde(default = "default_pad_id")]
    pad_id: i64,
    #[serde(default = "default_unk_id")]
    unk_id: i64,
    #[serde(default = "default_bos_id")]
    bos_id: i64,
    #[serde(default = "default_eos_id")]
    eos_id: i64,
    #[serde(default = "default_vocab_max_context_tokens")]
    max_context_tokens: usize,
    #[serde(default)]
    vocab_size: Option<usize>,
    tokens: Vec<String>,
}

/// Character-level vocabulary matching `colab-pipeline/03_rerank_train.py::CharVocab`.
///
/// Format: `[<bos>, ctx_tail..., cand_chars..., <eos>]`, right-padded with `<pad>` in batches.
#[derive(Debug, Clone)]
pub struct CharVocab {
    token_to_id: HashMap<char, i64>,
    vocab_size: usize,
    pub pad_id: i64,
    pub unk_id: i64,
    pub bos_id: i64,
    pub eos_id: i64,
    pub max_context_tokens: usize,
}

impl CharVocab {
    pub fn from_json_str(raw: &str, max_context_override: Option<usize>) -> Result<Self, ImeCoreError> {
        let parsed: CharVocabFile =
            serde_json::from_str(raw).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let vocab_size = parsed.tokens.len();
        if vocab_size < 4 {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        if let Some(declared) = parsed.vocab_size {
            if declared != vocab_size {
                return Err(ImeCoreError::ShardLoadFailed);
            }
        }
        let max_id = vocab_size as i64;
        for id in [parsed.pad_id, parsed.unk_id, parsed.bos_id, parsed.eos_id] {
            if id < 0 || id >= max_id {
                return Err(ImeCoreError::ShardLoadFailed);
            }
        }
        let max_context_tokens = max_context_override.unwrap_or(parsed.max_context_tokens);
        if max_context_tokens < 2 {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        for (idx, tok) in parsed.tokens.iter().enumerate().skip(4) {
            let mut chars = tok.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                token_to_id.entry(ch).or_insert(idx as i64);
            }
        }
        Ok(Self {
            token_to_id,
            vocab_size,
            pad_id: parsed.pad_id,
            unk_id: parsed.unk_id,
            bos_id: parsed.bos_id,
            eos_id: parsed.eos_id,
            max_context_tokens,
        })
    }

    pub fn from_file(
        path: &Path,
        expected_sha256: Option<&str>,
        max_context_override: Option<usize>,
    ) -> Result<Self, ImeCoreError> {
        let bytes = read_verified_file(path, expected_sha256)?;
        let raw = std::str::from_utf8(&bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Self::from_json_str(raw, max_context_override)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encodes `(text, prev_word)` identically to `03_rerank_train.py::CharVocab.encode_candidate`.
    pub fn encode_candidate(&self, text: &str, prev_word: Option<&str>) -> (Vec<i64>, Vec<i64>) {
        let max_body = self.max_context_tokens.saturating_sub(2).max(1);
        let ctx_limit = 8.min(max_body / 3);
        let mut combined: Vec<char> = Vec::new();
        if let Some(ctx) = prev_word {
            if !ctx.is_empty() && ctx_limit > 0 {
                let ctx_chars: Vec<char> = ctx.chars().collect();
                let start = ctx_chars.len().saturating_sub(ctx_limit);
                combined.extend_from_slice(&ctx_chars[start..]);
            }
        }
        combined.extend(text.chars());
        let body_start = combined.len().saturating_sub(max_body);
        let body = &combined[body_start..];

        let mut ids = Vec::with_capacity(body.len() + 2);
        ids.push(self.bos_id);
        for ch in body {
            ids.push(self.token_to_id.get(ch).copied().unwrap_or(self.unk_id));
        }
        ids.push(self.eos_id);
        let mask = vec![1i64; ids.len()];
        (ids, mask)
    }

    /// Right-pads a batch identically to `03_rerank_train.py::CharVocab.pad_batch`.
    /// Returns `(flat_ids, flat_mask, batch_size, seq_len)`.
    pub fn pad_batch(&self, encoded: &[(Vec<i64>, Vec<i64>)]) -> (Vec<i64>, Vec<i64>, usize, usize) {
        let bsz = encoded.len();
        let max_len = encoded
            .iter()
            .map(|(ids, _)| ids.len())
            .max()
            .unwrap_or(2)
            .max(2);
        let mut flat_ids = Vec::with_capacity(bsz * max_len);
        let mut flat_mask = Vec::with_capacity(bsz * max_len);
        for (ids, mask) in encoded {
            let pad_n = max_len.saturating_sub(ids.len());
            flat_ids.extend_from_slice(ids);
            flat_ids.extend(std::iter::repeat(self.pad_id).take(pad_n));
            flat_mask.extend_from_slice(mask);
            flat_mask.extend(std::iter::repeat(0i64).take(pad_n));
        }
        (flat_ids, flat_mask, bsz, max_len)
    }
}

fn sha256_hex_lower(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Deterministic feature extraction from a candidate item into an `f32` vector of length `input_dim`.
pub fn extract_rerank_features(
    cand: &CandidateItem,
    prev_word: Option<&str>,
    rank_idx: usize,
    pool_len: usize,
    input_dim: usize,
) -> Vec<f32> {
    let has_prev = prev_word.map(|p| !p.is_empty()).unwrap_or(false);
    let inv_rank = if pool_len <= 1 {
        1.0
    } else {
        1.0 - (rank_idx as f32 / (pool_len.saturating_sub(1) as f32))
    };
    let base = [
        cand.score / 10.0,
        cand.text.chars().count() as f32 / 12.0,
        cand.word_segments.len() as f32 / 12.0,
        if has_prev { 1.0 } else { 0.0 },
        inv_rank,
    ];
    let mut out = Vec::with_capacity(input_dim);
    for i in 0..input_dim {
        out.push(base.get(i).copied().unwrap_or(0.0));
    }
    out
}

/// Real on-device ONNX neural reranker powered by pure-Rust `tract-onnx`.
pub struct OnnxRerankBackend {
    runnable: Arc<TypedRunnableModel>,
    input_dim: usize,
    score_cache: Mutex<HashMap<Vec<u32>, f64>>,
    scratch_buf: Mutex<Vec<f32>>,
}

impl OnnxRerankBackend {
    /// Compiles an ONNX model from raw bytes with fixed input shape `[1, input_dim]` (f32).
    pub fn from_onnx_bytes(bytes: &[u8], input_dim: usize) -> Result<Self, ImeCoreError> {
        if bytes.is_empty() || input_dim == 0 {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let mut cursor = Cursor::new(bytes);
        let runnable = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|_| ImeCoreError::ShardLoadFailed)?
            .with_input_fact(
                0,
                InferenceFact::dt_shape(f32::datum_type(), tvec![1, input_dim]),
            )
            .map_err(|_| ImeCoreError::ShardLoadFailed)?
            .into_optimized()
            .map_err(|_| ImeCoreError::ShardLoadFailed)?
            .into_runnable()
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Ok(Self {
            runnable,
            input_dim,
            score_cache: Mutex::new(HashMap::new()),
            scratch_buf: Mutex::new(Vec::new()),
        })
    }

    /// Loads an ONNX model from disk, optionally verifying its SHA-256 hex digest first.
    pub fn from_onnx_file(
        path: &Path,
        input_dim: usize,
        expected_sha256: Option<&str>,
    ) -> Result<Self, ImeCoreError> {
        let bytes = read_verified_file(path, expected_sha256)?;
        Self::from_onnx_bytes(&bytes, input_dim)
    }

    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    pub fn cache_len(&self) -> usize {
        self.score_cache.lock().map(|c| c.len()).unwrap_or(0)
    }

    pub fn scratch_capacity(&self) -> usize {
        self.scratch_buf.lock().map(|b| b.capacity()).unwrap_or(0)
    }

    fn run_single_uncached(&self, features: &[f32]) -> Result<f64, ImeCoreError> {
        if features.len() != self.input_dim {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let input = Tensor::from_shape(&[1, self.input_dim], features)
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let outputs = self
            .runnable
            .run(tvec![input.into()])
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let out_tensor = outputs.first().ok_or(ImeCoreError::ShardLoadFailed)?;
        let view = out_tensor
            .to_plain_array_view::<f32>()
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let val = view
            .iter()
            .next()
            .copied()
            .ok_or(ImeCoreError::ShardLoadFailed)?;
        if !val.is_finite() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        Ok(val as f64)
    }

    /// Scores a single feature vector of length `input_dim`, using the bounded score cache.
    pub fn score_feature_vector(&self, features: &[f32]) -> Result<f64, ImeCoreError> {
        if features.len() != self.input_dim {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let key: Vec<u32> = features.iter().map(|v| v.to_bits()).collect();
        if let Ok(cache) = self.score_cache.lock() {
            if let Some(&cached) = cache.get(&key) {
                return Ok(cached);
            }
        }
        let score = self.run_single_uncached(features)?;
        if let Ok(mut cache) = self.score_cache.lock() {
            if cache.len() >= MAX_RERANK_CACHE_ENTRIES && !cache.contains_key(&key) {
                cache.clear();
            }
            cache.insert(key, score);
        }
        Ok(score)
    }

    /// Scores a batch of feature vectors sequentially using the reusable scratch buffer.
    pub fn score_feature_matrix(&self, rows: &[Vec<f32>]) -> Result<Vec<f64>, ImeCoreError> {
        let mut out = Vec::with_capacity(rows.len());
        let mut scratch = self.scratch_buf.lock().map_err(|_| ImeCoreError::ShardLoadFailed)?;
        for row in rows {
            if row.len() != self.input_dim {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            scratch.clear();
            scratch.extend_from_slice(row);
            let key: Vec<u32> = scratch.iter().map(|v| v.to_bits()).collect();
            let cached = self
                .score_cache
                .lock()
                .ok()
                .and_then(|c| c.get(&key).copied());
            let score = if let Some(s) = cached {
                s
            } else {
                let s = self.run_single_uncached(&scratch)?;
                if let Ok(mut cache) = self.score_cache.lock() {
                    if cache.len() >= MAX_RERANK_CACHE_ENTRIES && !cache.contains_key(&key) {
                        cache.clear();
                    }
                    cache.insert(key, s);
                }
                s
            };
            out.push(score);
        }
        Ok(out)
    }
}

impl RerankBackend for OnnxRerankBackend {
    fn score_candidates(
        &self,
        pool: &[CandidateItem],
        prev_word: Option<&str>,
    ) -> HashMap<u64, f64> {
        let mut out = HashMap::with_capacity(pool.len());
        let pool_len = pool.len();
        let Ok(mut scratch) = self.scratch_buf.lock() else {
            return out;
        };
        for (idx, cand) in pool.iter().enumerate() {
            let feats = extract_rerank_features(cand, prev_word, idx, pool_len, self.input_dim);
            scratch.clear();
            scratch.extend_from_slice(&feats);
            let key: Vec<u32> = scratch.iter().map(|v| v.to_bits()).collect();
            let cached = self
                .score_cache
                .lock()
                .ok()
                .and_then(|c| c.get(&key).copied());
            let score = if let Some(s) = cached {
                Ok(s)
            } else {
                let res = self.run_single_uncached(&scratch);
                if let Ok(s) = res {
                    if let Ok(mut cache) = self.score_cache.lock() {
                        if cache.len() >= MAX_RERANK_CACHE_ENTRIES && !cache.contains_key(&key) {
                            cache.clear();
                        }
                        cache.insert(key, s);
                    }
                }
                res
            };
            if let Ok(s) = score {
                out.insert(cand.candidate_id, s);
            }
        }
        out
    }

    fn release_cache(&self) {
        if let Ok(mut cache) = self.score_cache.lock() {
            cache.clear();
            cache.shrink_to_fit();
        }
        if let Ok(mut scratch) = self.scratch_buf.lock() {
            scratch.clear();
            scratch.shrink_to_fit();
        }
    }
}

/// Real on-device character-level causal LM ONNX reranker powered by pure-Rust `tract-onnx`.
///
/// Matches `colab-pipeline/03_rerank_train.py::CharCausalLMReranker`:
/// - Inputs: `input_ids: int64[batch, seq]`, `attention_mask: int64[batch, seq]`
/// - Output: `seq_logprob_ln: float32[batch]`
pub struct CharLmOnnxBackend {
    runnable: Arc<TypedRunnableModel>,
    vocab: Arc<CharVocab>,
    score_cache: Mutex<HashMap<Vec<i64>, f64>>,
}

impl CharLmOnnxBackend {
    fn compile_runnable(bytes: &[u8]) -> Result<Arc<TypedRunnableModel>, String> {
        if bytes.is_empty() {
            return Err("empty ONNX model bytes".to_string());
        }
        let mut cursor = Cursor::new(bytes);
        let model = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| format!("model_for_read: {e:#}"))?;
        let typed = model
            .into_optimized()
            .map_err(|e| format!("into_optimized: {e:#}"))?;
        typed
            .into_runnable()
            .map_err(|e| format!("into_runnable: {e:#}"))
    }

    /// Probes whether raw ONNX bytes can be parsed, optimized, and compiled by `tract-onnx`.
    pub fn diagnose_onnx_bytes(bytes: &[u8]) -> Result<(), String> {
        Self::compile_runnable(bytes).map(|_| ())
    }

    /// Compiles a dynamic-shape `[batch, seq]` Char-LM ONNX model from raw bytes.
    pub fn from_onnx_bytes(bytes: &[u8], vocab: Arc<CharVocab>) -> Result<Self, ImeCoreError> {
        let runnable = Self::compile_runnable(bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Ok(Self {
            runnable,
            vocab,
            score_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Same as `from_onnx_bytes`, returning a human-readable `tract-onnx` error chain on failure.
    pub fn from_onnx_bytes_with_detail(
        bytes: &[u8],
        vocab: Arc<CharVocab>,
    ) -> Result<Self, String> {
        let runnable = Self::compile_runnable(bytes)?;
        Ok(Self {
            runnable,
            vocab,
            score_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Loads a Char-LM ONNX model and its vocabulary file from disk with optional SHA-256 checks.
    pub fn from_files(
        model_path: &Path,
        model_sha256: Option<&str>,
        vocab_path: &Path,
        vocab_sha256: Option<&str>,
        max_context_tokens: Option<usize>,
    ) -> Result<Self, ImeCoreError> {
        let vocab = Arc::new(CharVocab::from_file(
            vocab_path,
            vocab_sha256,
            max_context_tokens,
        )?);
        let bytes = read_verified_file(model_path, model_sha256)?;
        Self::from_onnx_bytes(&bytes, vocab)
    }

    pub fn vocab(&self) -> &CharVocab {
        &self.vocab
    }

    pub fn cache_len(&self) -> usize {
        self.score_cache.lock().map(|c| c.len()).unwrap_or(0)
    }

    fn run_encoded_batch_uncached(
        &self,
        encoded: &[(Vec<i64>, Vec<i64>)],
    ) -> Result<Vec<f64>, ImeCoreError> {
        if encoded.is_empty() {
            return Ok(Vec::new());
        }
        let (flat_ids, flat_mask, bsz, seq_len) = self.vocab.pad_batch(encoded);
        let ids_tensor = Tensor::from_shape(&[bsz, seq_len], &flat_ids)
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let mask_tensor = Tensor::from_shape(&[bsz, seq_len], &flat_mask)
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let outputs = self
            .runnable
            .run(tvec![ids_tensor.into(), mask_tensor.into()])
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let out_tensor = outputs.first().ok_or(ImeCoreError::ShardLoadFailed)?;
        let view = out_tensor
            .to_plain_array_view::<f32>()
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let mut out = Vec::with_capacity(bsz);
        for &v in view.iter() {
            if !v.is_finite() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            out.push(v as f64);
        }
        if out.len() != bsz {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        Ok(out)
    }

    /// Scores a single `(text, prev_word)` pair via the bounded cache.
    pub fn score_text(&self, text: &str, prev_word: Option<&str>) -> Result<f64, ImeCoreError> {
        let enc = self.vocab.encode_candidate(text, prev_word);
        if let Ok(cache) = self.score_cache.lock() {
            if let Some(&cached) = cache.get(&enc.0) {
                return Ok(cached);
            }
        }
        let key = enc.0.clone();
        let score = self.run_encoded_batch_uncached(&[enc])?[0];
        if let Ok(mut cache) = self.score_cache.lock() {
            if cache.len() >= MAX_RERANK_CACHE_ENTRIES && !cache.contains_key(&key) {
                cache.clear();
            }
            cache.insert(key, score);
        }
        Ok(score)
    }

    /// Scores multiple `(text, prev_word)` pairs sequentially (batch=1 each), bypassing cache.
    pub fn score_texts_sequential_uncached(
        &self,
        items: &[(&str, Option<&str>)],
    ) -> Result<Vec<f64>, ImeCoreError> {
        let mut out = Vec::with_capacity(items.len());
        for &(text, prev_word) in items {
            let enc = self.vocab.encode_candidate(text, prev_word);
            out.push(self.run_encoded_batch_uncached(&[enc])?[0]);
        }
        Ok(out)
    }

    /// Scores multiple `(text, prev_word)` pairs in a single padded batch, bypassing cache.
    pub fn score_texts_batched_uncached(
        &self,
        items: &[(&str, Option<&str>)],
    ) -> Result<Vec<f64>, ImeCoreError> {
        let encoded: Vec<(Vec<i64>, Vec<i64>)> = items
            .iter()
            .map(|&(text, prev_word)| self.vocab.encode_candidate(text, prev_word))
            .collect();
        self.run_encoded_batch_uncached(&encoded)
    }
}

impl RerankBackend for CharLmOnnxBackend {
    fn score_candidates(
        &self,
        pool: &[CandidateItem],
        prev_word: Option<&str>,
    ) -> HashMap<u64, f64> {
        let mut out = HashMap::with_capacity(pool.len());
        if pool.is_empty() {
            return out;
        }
        let mut misses: Vec<(u64, (Vec<i64>, Vec<i64>))> = Vec::new();
        {
            let cache_guard = self.score_cache.lock().ok();
            for cand in pool {
                let enc = self.vocab.encode_candidate(&cand.text, prev_word);
                if let Some(score) = cache_guard
                    .as_ref()
                    .and_then(|c| c.get(&enc.0).copied())
                {
                    out.insert(cand.candidate_id, score);
                } else {
                    misses.push((cand.candidate_id, enc));
                }
            }
        }
        if misses.is_empty() {
            return out;
        }
        let batch_enc: Vec<(Vec<i64>, Vec<i64>)> =
            misses.iter().map(|(_, enc)| enc.clone()).collect();
        let Ok(scores) = self.run_encoded_batch_uncached(&batch_enc) else {
            return out;
        };
        if let Ok(mut cache) = self.score_cache.lock() {
            for ((cand_id, (ids, _)), score) in misses.into_iter().zip(scores.into_iter()) {
                if cache.len() >= MAX_RERANK_CACHE_ENTRIES && !cache.contains_key(&ids) {
                    cache.clear();
                }
                cache.insert(ids, score);
                out.insert(cand_id, score);
            }
        } else {
            for ((cand_id, _), score) in misses.into_iter().zip(scores.into_iter()) {
                out.insert(cand_id, score);
            }
        }
        out
    }

    fn release_cache(&self) {
        if let Ok(mut cache) = self.score_cache.lock() {
            cache.clear();
            cache.shrink_to_fit();
        }
    }
}

/// Pluggable reranker scoring backend (e.g. ONNX/MNN/NNAPI runtime or test double).
pub trait RerankBackend: Send + Sync {
    /// Scores the provided Top-K full-coverage candidate pool and returns `candidate_id -> neural_ln`.
    fn score_candidates(
        &self,
        pool: &[CandidateItem],
        prev_word: Option<&str>,
    ) -> HashMap<u64, f64>;

    /// Releases any recyclable inference caches/buffers.
    fn release_cache(&self) {}
}

/// Default manifest-driven lightweight backend.
pub struct ManifestRerankBackend {
    pub model_id: String,
    biases: HashMap<String, f64>,
}

impl ManifestRerankBackend {
    pub fn from_manifest(manifest: &RerankModelManifest) -> Self {
        Self {
            model_id: manifest.model_id.clone(),
            biases: manifest.candidate_biases.clone(),
        }
    }
}

impl RerankBackend for ManifestRerankBackend {
    fn score_candidates(
        &self,
        pool: &[CandidateItem],
        _prev_word: Option<&str>,
    ) -> HashMap<u64, f64> {
        let mut out = HashMap::with_capacity(pool.len());
        for cand in pool {
            let bias = self.biases.get(&cand.text).copied().unwrap_or(0.0);
            out.insert(cand.candidate_id, bias);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct RerankRequest {
    pub target: InputTarget,
    pub session_id: u64,
    pub input_rev: u64,
    pub prev_word: Option<String>,
    pub first_pass_batch: CandidateBatch,
}

/// Single-target Last-Wins async rerank scheduler with `> 50 ms` latency guard.
pub struct RerankScheduler {
    backend: Option<Arc<dyn RerankBackend>>,
    gamma_neural: f64,
    max_pool_size: usize,
    latency_guard_ms: f64,
    paused_for_latency: bool,
    last_latency_ms: f64,
    pending_by_target: HashMap<InputTarget, RerankRequest>,
}

impl Default for RerankScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl RerankScheduler {
    pub fn new() -> Self {
        Self {
            backend: None,
            gamma_neural: 1.0,
            max_pool_size: RERANK_POOL_TOP_K,
            latency_guard_ms: DEFAULT_LATENCY_GUARD_MS,
            paused_for_latency: false,
            last_latency_ms: 0.0,
            pending_by_target: HashMap::new(),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.backend.is_some()
    }

    pub fn is_paused_for_latency(&self) -> bool {
        self.paused_for_latency
    }

    pub fn last_latency_ms(&self) -> f64 {
        self.last_latency_ms
    }

    pub fn gamma_neural(&self) -> f64 {
        self.gamma_neural
    }

    pub fn load_from_manifest_path(&mut self, path: &Path) -> Result<(), ImeCoreError> {
        let raw = std::fs::read_to_string(path).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        let manifest: RerankModelManifest =
            serde_json::from_str(&raw).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        if manifest.schema_version != 1 || manifest.model_id.trim().is_empty() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let is_char_level = manifest
            .tokenizer
            .as_ref()
            .map(|t| t.tokenizer_type.as_str() == "char_level")
            .unwrap_or(false);
        let backend: Arc<dyn RerankBackend> = if is_char_level {
            let tok = manifest
                .tokenizer
                .as_ref()
                .ok_or(ImeCoreError::ShardLoadFailed)?;
            let model_file = manifest
                .onnx_model_file
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or(ImeCoreError::ShardLoadFailed)?;
            let tok_file = tok.file.trim();
            if tok_file.is_empty() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            let model_path = resolve_manifest_rel_path(path, model_file);
            let vocab_path = resolve_manifest_rel_path(path, tok_file);
            let char_lm = CharLmOnnxBackend::from_files(
                &model_path,
                manifest.sha256.as_deref(),
                &vocab_path,
                tok.sha256.as_deref(),
                manifest.max_context_tokens,
            )?;
            if tok.vocab_size > 0 && char_lm.vocab().vocab_size() != tok.vocab_size {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            if char_lm.vocab().pad_id != tok.pad_id
                || char_lm.vocab().unk_id != tok.unk_id
                || char_lm.vocab().bos_id != tok.bos_id
                || char_lm.vocab().eos_id != tok.eos_id
            {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            Arc::new(char_lm)
        } else if let Some(ref model_file) = manifest.onnx_model_file {
            if manifest.input_dim == 0 {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            let trimmed = model_file.trim();
            if trimmed.is_empty() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            let model_path = resolve_manifest_rel_path(path, trimmed);
            let onnx = OnnxRerankBackend::from_onnx_file(
                &model_path,
                manifest.input_dim,
                manifest.sha256.as_deref(),
            )?;
            Arc::new(onnx)
        } else {
            if manifest.input_dim == 0 {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            Arc::new(ManifestRerankBackend::from_manifest(&manifest))
        };
        self.backend = Some(backend);
        self.gamma_neural = manifest.gamma_neural;
        self.max_pool_size = manifest.max_pool_size.clamp(1, RERANK_POOL_TOP_K);
        self.latency_guard_ms = manifest.latency_guard_ms.max(1.0);
        self.paused_for_latency = false;
        self.last_latency_ms = 0.0;
        Ok(())
    }

    pub fn load_backend(
        &mut self,
        backend: Arc<dyn RerankBackend>,
        gamma_neural: f64,
        latency_guard_ms: f64,
    ) {
        self.backend = Some(backend);
        self.gamma_neural = gamma_neural;
        self.max_pool_size = RERANK_POOL_TOP_K;
        self.latency_guard_ms = latency_guard_ms.max(1.0);
        self.paused_for_latency = false;
        self.last_latency_ms = 0.0;
    }

    pub fn unload(&mut self) {
        if let Some(b) = self.backend.take() {
            b.release_cache();
        }
        self.pending_by_target.clear();
        self.paused_for_latency = false;
    }

    /// Handles system memory pressure notifications:
    /// - level 1: releases recyclable inference cache
    /// - level >= 2: releases cache, clears queue, and unloads rerank backend cleanly
    pub fn on_memory_pressure(&mut self, level: u8) {
        if level >= 2 {
            self.unload();
        } else if level == 1 {
            if let Some(b) = &self.backend {
                b.release_cache();
            }
        }
    }

    pub fn resume_from_latency_pause(&mut self) {
        self.paused_for_latency = false;
    }

    /// Enqueues a rerank request using strict Last-Wins per `InputTarget`.
    /// Newer requests for the same target overwrite older unexecuted ones.
    pub fn submit(&mut self, req: RerankRequest) {
        if self.backend.is_none() || self.paused_for_latency {
            return;
        }
        self.pending_by_target.insert(req.target, req);
    }

    pub fn cancel_target(&mut self, target: InputTarget) {
        self.pending_by_target.remove(&target);
    }

    pub fn pending_count(&self) -> usize {
        self.pending_by_target.len()
    }

    pub fn pending_input_rev(&self, target: InputTarget) -> Option<u64> {
        self.pending_by_target.get(&target).map(|r| r.input_rev)
    }

    /// Executes the latest pending rerank request for `target`, enforcing Top-8 pool isolation
    /// and the `> 50 ms` latency guard.
    ///
    /// Returns `Some(reranked_batch)` on success, or `None` when disabled/paused/empty/tripped.
    pub fn execute_next(
        &mut self,
        target: InputTarget,
        next_batch_id: u64,
        callback: Option<&dyn RerankCallback>,
    ) -> Option<CandidateBatch> {
        let req = self.pending_by_target.remove(&target)?;
        let backend = self.backend.as_ref()?.clone();
        if self.paused_for_latency {
            return None;
        }

        // Strict Top-8 full-coverage-only Chinese pool slice.
        let pool: Vec<CandidateItem> = req
            .first_pass_batch
            .items
            .iter()
            .filter(|c| c.is_full_coverage && !c.is_en_whitelist)
            .take(self.max_pool_size.min(RERANK_POOL_TOP_K))
            .cloned()
            .collect();
        if pool.is_empty() {
            return None;
        }

        let t0 = Instant::now();
        let scores = backend.score_candidates(&pool, req.prev_word.as_deref());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_latency_ms = elapsed_ms;

        if elapsed_ms > self.latency_guard_ms {
            // Latency guard tripped: pause rerank, release recyclable cache, fall back to first-pass.
            self.paused_for_latency = true;
            backend.release_cache();
            self.pending_by_target.clear();
            return None;
        }

        let items = apply_rerank_scores(&req.first_pass_batch.items, &scores, self.gamma_neural);
        let default_candidate_id = items
            .iter()
            .find(|c| c.is_full_coverage && !c.is_en_whitelist)
            .map(|c| c.candidate_id);

        let reranked = CandidateBatch {
            batch_id: next_batch_id,
            is_reranked: true,
            default_candidate_id,
            items,
            ..req.first_pass_batch
        };
        if let Some(cb) = callback {
            cb.on_rerank_batch(reranked.clone());
        }
        Some(reranked)
    }
}
