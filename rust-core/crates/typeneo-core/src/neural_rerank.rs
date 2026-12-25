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
fn default_gamma() -> f64 {
    1.0
}
fn default_pool_size() -> usize {
    RERANK_POOL_TOP_K
}
fn default_latency_guard() -> f64 {
    DEFAULT_LATENCY_GUARD_MS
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
        if manifest.schema_version != 1
            || manifest.model_id.trim().is_empty()
            || manifest.input_dim == 0
        {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let backend: Arc<dyn RerankBackend> = if let Some(ref model_file) = manifest.onnx_model_file
        {
            let trimmed = model_file.trim();
            if trimmed.is_empty() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            let rel_path = Path::new(trimmed);
            let model_path = if rel_path.is_absolute() {
                rel_path.to_path_buf()
            } else {
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|p| p.join(rel_path))
                    .unwrap_or_else(|| rel_path.to_path_buf())
            };
            let onnx = OnnxRerankBackend::from_onnx_file(
                &model_path,
                manifest.input_dim,
                manifest.sha256.as_deref(),
            )?;
            Arc::new(onnx)
        } else {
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
