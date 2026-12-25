//! Pluggable async neural reranker interface, manifest loader, single-target Last-Wins
//! scheduler, strict Top-8 full-coverage-only pool enforcement, and `> 50 ms` latency guard.
//!
//! When disabled, unloaded, missing manifest, or auto-paused due to latency guard, the engine
//! falls back seamlessly to pure L1 first-pass decoding.

use crate::decoder::{apply_rerank_scores, RERANK_POOL_TOP_K};
use crate::engine::{CandidateBatch, CandidateItem, ImeCoreError, InputTarget, RerankCallback};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const DEFAULT_LATENCY_GUARD_MS: f64 = 50.0;

/// Manifest JSON schema for optional rerank model loading.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankModelManifest {
    pub schema_version: u32,
    pub model_id: String,
    #[serde(default = "default_gamma")]
    pub gamma_neural: f64,
    #[serde(default = "default_pool_size")]
    pub max_pool_size: usize,
    #[serde(default = "default_latency_guard")]
    pub latency_guard_ms: f64,
    #[serde(default)]
    pub candidate_biases: HashMap<String, f64>,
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
        let backend = Arc::new(ManifestRerankBackend::from_manifest(&manifest));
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
