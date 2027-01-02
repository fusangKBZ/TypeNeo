//! Pluggable async neural reranker interface, manifest loader, single-target Last-Wins
//! scheduler, strict Top-8 full-coverage-only pool enforcement, and `> 50 ms` latency guard.
//!
//! When disabled, unloaded, missing manifest, or auto-paused due to latency guard, the engine
//! falls back seamlessly to pure L1 first-pass decoding.

use crate::decoder::{apply_fusion_rerank_scores, apply_rerank_scores, ScoreBreakdown, RERANK_POOL_TOP_K};
use crate::engine::{CandidateBatch, CandidateItem, ImeCoreError, InputTarget, RerankCallback};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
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
pub const MAX_CHAR_LM_UNCOND_CACHE_ENTRIES: usize = 192;
pub const MAX_CHAR_LM_COND_CACHE_ENTRIES: usize = 128;
pub const DEFAULT_RERANK_INPUT_DIM: usize = 5;
pub const DEFAULT_MAX_CONTEXT_TOKENS: usize = 64;
pub const DEFAULT_MAX_PREV_CTX_CHARS: usize = 8;
pub const P35_FEATURE_COUNT: usize = 15;
pub const NO_HOPE_L1_MARGIN: f64 = 8.0;
pub const NO_HOPE_L1_MIN_KEEP: usize = 4;
pub const NO_HOPE_COND_MARGIN: f64 = 6.0;
pub const NO_HOPE_COND_MIN_KEEP: usize = 3;
pub const RERANK_STATS_WINDOW: usize = 50;

/// Zero-privacy snapshot of rerank scheduler execution telemetry (never contains user text).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankStatsSnapshot {
    pub calls: u64,
    pub applied: u64,
    pub guard_tripped: u64,
    pub p50_ms: f64,
    pub p95_ms: f64,
}

#[derive(Default)]
struct RerankStatsInner {
    calls: u64,
    applied: u64,
    guard_tripped: u64,
    window_ms: VecDeque<f64>,
}

/// Thread-safe zero-privacy latency and outcome tracker for neural rerank calls.
#[derive(Default)]
pub struct RerankStats {
    inner: Mutex<RerankStatsInner>,
}

impl RerankStats {
    pub fn new() -> Self {
        Self::default()
    }

    fn quantile(sorted: &[f64], q: f64) -> f64 {
        if sorted.is_empty() {
            return 0.0;
        }
        let pos = ((sorted.len() - 1) as f64 * q).round() as usize;
        sorted[pos.min(sorted.len() - 1)]
    }

    fn snapshot_locked(inner: &RerankStatsInner) -> RerankStatsSnapshot {
        let mut sorted: Vec<f64> = inner.window_ms.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        RerankStatsSnapshot {
            calls: inner.calls,
            applied: inner.applied,
            guard_tripped: inner.guard_tripped,
            p50_ms: Self::quantile(&sorted, 0.50),
            p95_ms: Self::quantile(&sorted, 0.95),
        }
    }

    /// Records one rerank call. Returns `Some(snapshot)` on the first 3 calls and every 50 calls.
    pub fn record(
        &self,
        applied: bool,
        guard_tripped: bool,
        elapsed_ms: f64,
    ) -> Option<RerankStatsSnapshot> {
        let mut inner = self.inner.lock().ok()?;
        inner.calls += 1;
        if applied {
            inner.applied += 1;
        }
        if guard_tripped {
            inner.guard_tripped += 1;
        }
        if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
            if inner.window_ms.len() >= RERANK_STATS_WINDOW {
                inner.window_ms.pop_front();
            }
            inner.window_ms.push_back(elapsed_ms);
        }
        if inner.calls <= 3 || inner.calls % (RERANK_STATS_WINDOW as u64) == 0 {
            Some(Self::snapshot_locked(&inner))
        } else {
            None
        }
    }

    pub fn snapshot(&self) -> RerankStatsSnapshot {
        let Ok(inner) = self.inner.lock() else {
            return RerankStatsSnapshot {
                calls: 0,
                applied: 0,
                guard_tripped: 0,
                p50_ms: 0.0,
                p95_ms: 0.0,
            };
        };
        Self::snapshot_locked(&inner)
    }
}

fn emit_rerank_stats_log(snap: RerankStatsSnapshot) {
    let msg = format!(
        "rerank stats: calls={} applied={} guard_tripped={} p50={:.2}ms p95={:.2}ms",
        snap.calls, snap.applied, snap.guard_tripped, snap.p50_ms, snap.p95_ms
    );
    #[cfg(target_os = "android")]
    {
        #[link(name = "log")]
        extern "C" {
            fn __android_log_print(
                prio: std::os::raw::c_int,
                tag: *const std::os::raw::c_char,
                fmt: *const std::os::raw::c_char,
                ...
            ) -> std::os::raw::c_int;
        }
        const ANDROID_LOG_INFO: std::os::raw::c_int = 4;
        if let (Ok(c_tag), Ok(c_fmt), Ok(c_msg)) = (
            std::ffi::CString::new("TypeNeoRerank"),
            std::ffi::CString::new("%s"),
            std::ffi::CString::new(msg),
        ) {
            unsafe {
                __android_log_print(ANDROID_LOG_INFO, c_tag.as_ptr(), c_fmt.as_ptr(), c_msg.as_ptr());
            }
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        eprintln!("[TypeNeoRerank] {msg}");
    }
}

/// Reads optional Android debug property `debug.typeneo.rerank_budget` clamped to `10..=5000` ms.
#[cfg(target_os = "android")]
pub fn read_android_rerank_budget_override_ms() -> Option<f64> {
    extern "C" {
        fn __system_property_get(
            name: *const std::os::raw::c_char,
            value: *mut std::os::raw::c_char,
        ) -> std::os::raw::c_int;
    }
    const PROP: &[u8] = b"debug.typeneo.rerank_budget\0";
    let mut buf = [0u8; 92];
    let len = unsafe { __system_property_get(PROP.as_ptr().cast(), buf.as_mut_ptr().cast()) };
    if len <= 0 {
        return None;
    }
    let s = std::str::from_utf8(&buf[..len as usize]).ok()?.trim();
    let val: f64 = s.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some(val.clamp(10.0, 5000.0))
}

#[cfg(not(target_os = "android"))]
pub fn read_android_rerank_budget_override_ms() -> Option<f64> {
    None
}

/// Stage-1 L1 NoHope pruning: keeps candidates with `score >= top1_l1 - 8.0`,
/// always preserving at least the top 4 candidates (or all if `pool.len() <= 4`).
pub(crate) fn select_l1_active_indices(pool: &[CandidateItem]) -> Vec<usize> {
    let n = pool.len();
    if n <= NO_HOPE_L1_MIN_KEEP {
        return (0..n).collect();
    }
    let top1_l1 = pool
        .iter()
        .map(|c| c.score as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let cutoff = top1_l1 - NO_HOPE_L1_MARGIN;
    let mut keep = vec![false; n];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| (pool[b].score as f64).total_cmp(&(pool[a].score as f64)).then_with(|| a.cmp(&b)));
    for &idx in order.iter().take(NO_HOPE_L1_MIN_KEEP) {
        keep[idx] = true;
    }
    for (idx, c) in pool.iter().enumerate() {
        if (c.score as f64) >= cutoff {
            keep[idx] = true;
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

/// Stage-2 cond NoHope(6.0) pruning before running `uncond_ln`:
/// keeps indices with `cond_ln[i] >= best_cond - 6.0`, always keeping index `0`
/// and the top 3 indices by `cond_ln`.
pub(crate) fn select_cond_active_indices(cond_ln: &[f64]) -> Vec<usize> {
    let n = cond_ln.len();
    if n <= NO_HOPE_COND_MIN_KEEP {
        return (0..n).collect();
    }
    let best_cond = cond_ln.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let cutoff = best_cond - NO_HOPE_COND_MARGIN;
    let mut keep = vec![false; n];
    keep[0] = true;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cond_ln[b].total_cmp(&cond_ln[a]).then_with(|| a.cmp(&b)));
    for &idx in order.iter().take(NO_HOPE_COND_MIN_KEEP) {
        keep[idx] = true;
    }
    for (idx, &v) in cond_ln.iter().enumerate() {
        if v >= cutoff {
            keep[idx] = true;
        }
    }
    (0..n).filter(|&i| keep[i]).collect()
}

/// Minimal synthetic 2-candidate warmup to fault ONNX/mmap pages without mutating caches or sessions.
pub(crate) fn warm_up_char_lm(lm: &CharLmOnnxBackend) -> Result<(), ImeCoreError> {
    let enc0 = lm.vocab.encode_candidate_masked_ctx("你", None);
    let enc1 = lm.vocab.encode_candidate_masked_ctx("好", None);
    let _ = lm.run_encoded_batch_uncached(&[enc0, enc1])?;
    Ok(())
}

/// Head artifact specification inside `p35_unified_fusion`.
#[derive(Debug, Clone, Deserialize)]
pub struct P35HeadSpec {
    pub file: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub tau_iso_short: f64,
    #[serde(default)]
    pub tau_ctx_short: f64,
}

/// Optional P3.5 unified 15-feature contextual PMI fusion metadata.
#[derive(Debug, Clone, Deserialize)]
pub struct P35UnifiedFusionSpec {
    #[serde(default)]
    pub selected_winner_dev_only: Option<String>,
    #[serde(default)]
    pub feature_count: usize,
    #[serde(default)]
    pub fusion_head_unified_pmi_mlp: Option<P35HeadSpec>,
    #[serde(default)]
    pub fusion_head_unified_pmi_linear: Option<P35HeadSpec>,
}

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

/// Variant artifact entry inside `variants` (e.g. `fp16`, `fp32`, `int8`).
#[derive(Debug, Clone, Deserialize)]
pub struct RerankVariantSpec {
    pub file: String,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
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
    #[serde(default = "default_max_prev_ctx_chars")]
    pub max_prev_ctx_chars: usize,
    #[serde(default = "default_gamma")]
    pub gamma_neural: f64,
    #[serde(default = "default_pool_size")]
    pub max_pool_size: usize,
    #[serde(default = "default_latency_guard")]
    pub latency_guard_ms: f64,
    #[serde(default)]
    pub candidate_biases: HashMap<String, f64>,
    #[serde(default)]
    pub p35_unified_fusion: Option<P35UnifiedFusionSpec>,
    #[serde(default)]
    pub variants: HashMap<String, RerankVariantSpec>,
    #[serde(default)]
    pub score_mode: Option<String>,
    #[serde(default)]
    pub skip_iso_short: Option<bool>,
}

fn default_input_dim() -> usize {
    DEFAULT_RERANK_INPUT_DIM
}
fn default_max_context_tokens() -> Option<usize> {
    Some(DEFAULT_MAX_CONTEXT_TOKENS)
}
fn default_max_prev_ctx_chars() -> usize {
    DEFAULT_MAX_PREV_CTX_CHARS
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
    #[serde(default = "default_max_prev_ctx_chars")]
    max_prev_ctx_chars: usize,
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
    pub max_prev_ctx_chars: usize,
}

impl CharVocab {
    pub fn from_json_str(raw: &str, max_context_override: Option<usize>) -> Result<Self, ImeCoreError> {
        Self::from_json_str_with_ctx(raw, max_context_override, None)
    }

    pub fn from_json_str_with_ctx(
        raw: &str,
        max_context_override: Option<usize>,
        max_prev_ctx_override: Option<usize>,
    ) -> Result<Self, ImeCoreError> {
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
        let max_prev_ctx_chars = max_prev_ctx_override
            .unwrap_or(parsed.max_prev_ctx_chars)
            .clamp(1, 32);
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
            max_prev_ctx_chars,
        })
    }

    pub fn from_file(
        path: &Path,
        expected_sha256: Option<&str>,
        max_context_override: Option<usize>,
    ) -> Result<Self, ImeCoreError> {
        Self::from_file_with_ctx(path, expected_sha256, max_context_override, None)
    }

    pub fn from_file_with_ctx(
        path: &Path,
        expected_sha256: Option<&str>,
        max_context_override: Option<usize>,
        max_prev_ctx_override: Option<usize>,
    ) -> Result<Self, ImeCoreError> {
        let bytes = read_verified_file(path, expected_sha256)?;
        let raw = std::str::from_utf8(&bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Self::from_json_str_with_ctx(raw, max_context_override, max_prev_ctx_override)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Encodes `(text, prev_word)` identically to `03_rerank_train.py::CharVocab.encode_candidate`.
    pub fn encode_candidate(&self, text: &str, prev_word: Option<&str>) -> (Vec<i64>, Vec<i64>) {
        let max_body = self.max_context_tokens.saturating_sub(2).max(1);
        let ctx_limit = if self.max_prev_ctx_chars > 8 {
            self.max_prev_ctx_chars.min(max_body / 2)
        } else {
            self.max_prev_ctx_chars.min(max_body / 3)
        };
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

    /// Encodes `[<bos>, ctx..., cand..., <eos>]` with `attention_mask = 0` on `ctx` tokens.
    ///
    /// Matches `colab-pipeline/p3_contextual_pmi_fusion.py:116-141` verbatim so candidate
    /// tokens still attend to `ctx` under the causal mask while the summed log-prob covers
    /// `ln P(cand, <eos> | <bos>, ctx)` exactly.
    pub fn encode_candidate_masked_ctx(
        &self,
        text: &str,
        prev_word: Option<&str>,
    ) -> (Vec<i64>, Vec<i64>) {
        let max_body = self.max_context_tokens.saturating_sub(2).max(1);
        let all_cand: Vec<char> = text.chars().collect();
        let (ctx_chars, cand_chars): (Vec<char>, &[char]) = if all_cand.len() >= max_body {
            (Vec::new(), &all_cand[all_cand.len() - max_body..])
        } else if let Some(ctx) = prev_word.filter(|s| !s.is_empty()) {
            let ctx_cap = if self.max_prev_ctx_chars > 8 {
                self.max_prev_ctx_chars.min(max_body / 2)
            } else {
                self.max_prev_ctx_chars.min(max_body / 3)
            };
            let max_ctx = ctx_cap.min(max_body - all_cand.len());
            if max_ctx > 0 {
                let all_ctx: Vec<char> = ctx.chars().collect();
                let start = all_ctx.len().saturating_sub(max_ctx);
                (all_ctx[start..].to_vec(), &all_cand[..])
            } else {
                (Vec::new(), &all_cand[..])
            }
        } else {
            (Vec::new(), &all_cand[..])
        };

        let mut ids = Vec::with_capacity(ctx_chars.len() + cand_chars.len() + 2);
        let mut mask = Vec::with_capacity(ctx_chars.len() + cand_chars.len() + 2);
        ids.push(self.bos_id);
        mask.push(1i64);
        for ch in &ctx_chars {
            ids.push(self.token_to_id.get(ch).copied().unwrap_or(self.unk_id));
            mask.push(0i64);
        }
        for ch in cand_chars {
            ids.push(self.token_to_id.get(ch).copied().unwrap_or(self.unk_id));
            mask.push(1i64);
        }
        ids.push(self.eos_id);
        mask.push(1i64);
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
            flat_ids.extend(std::iter::repeat_n(self.pad_id, pad_n));
            flat_mask.extend_from_slice(mask);
            flat_mask.extend(std::iter::repeat_n(0i64, pad_n));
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

/// Extracts the 15 non-collinear unified PMI fusion features for a Chinese candidate pool.
///
/// Matches `colab-pipeline/p35_unified_pmi_fusion.py:181-237` verbatim.
pub fn extract_unified_pmi_features(
    pool: &[CandidateItem],
    breakdowns: &HashMap<u64, ScoreBreakdown>,
    cond_ln: &[f64],
    uncond_ln: &[f64],
    has_prev: bool,
) -> Vec<[f32; P35_FEATURE_COUNT]> {
    let m = pool.len();
    if m == 0 || cond_ln.len() != m || uncond_ln.len() != m {
        return Vec::new();
    }
    let get_bd = |cand: &CandidateItem| -> (f64, f64, f64, f64) {
        if let Some(bd) = breakdowns.get(&cand.candidate_id) {
            (bd.touch_ln, bd.ngram_ln, bd.user_bonus_ln, bd.total_score)
        } else {
            (0.0, 0.0, 0.0, cand.score as f64)
        }
    };
    let has_prev_f = if has_prev { 1.0_f64 } else { 0.0_f64 };
    let (t0, g0, u0, fp0) = get_bd(&pool[0]);
    let l0 = (pool[0].text.chars().count().max(1)) as f64;
    let c0 = cond_ln[0];
    let uc0 = uncond_ln[0];
    let pmi0 = c0 - uc0;
    let cm0 = c0 / l0;
    let pmim0 = pmi0 / l0;

    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let c = &pool[i];
        let (ti, gi, ui, fpi) = get_bd(c);
        let clen = (c.text.chars().count().max(1)) as f64;
        let ci = cond_ln[i];
        let uci = uncond_ln[i];
        let pmii = ci - uci;
        let fp_d = fpi - fp0;
        let cond_d = ci - c0;
        let pmi_d = pmii - pmi0;
        let is_long = if clen >= 3.0 { 1.0_f64 } else { 0.0_f64 };
        let is_short = if clen <= 2.0 { 1.0_f64 } else { 0.0_f64 };
        let is_iso_short = if clen <= 2.0 && !has_prev {
            1.0_f64
        } else {
            0.0_f64
        };
        let is_ctx_short = if clen <= 2.0 && has_prev {
            1.0_f64
        } else {
            0.0_f64
        };
        rows.push([
            (ti - t0) as f32,
            (gi - g0) as f32,
            (ui - u0) as f32,
            fp_d as f32,
            cond_d as f32,
            ((ci / clen) - cm0) as f32,
            (uci - uc0) as f32,
            pmi_d as f32,
            ((pmii / clen) - pmim0) as f32,
            (i as f64 / 7.0) as f32,
            (cond_d * has_prev_f) as f32,
            (cond_d * is_long) as f32,
            (cond_d * is_iso_short) as f32,
            (pmi_d * is_ctx_short) as f32,
            (fp_d * is_short) as f32,
        ]);
    }
    rows
}

#[derive(Debug, Clone, Deserialize)]
struct P35LinearHeadFile {
    weights_f32: Vec<f32>,
    #[serde(default)]
    intercept_f32: f32,
}

/// P3.5 unified fusion head: ONNX residual MLP or JSON linear fallback.
pub enum P35FusionHead {
    Mlp {
        runnable: Arc<TypedRunnableModel>,
        tau_iso_short: f64,
        tau_ctx_short: f64,
    },
    Linear {
        weights: [f32; P35_FEATURE_COUNT],
        intercept: f32,
        tau_iso_short: f64,
        tau_ctx_short: f64,
    },
}

impl P35FusionHead {
    pub fn from_mlp_bytes(
        bytes: &[u8],
        tau_iso_short: f64,
        tau_ctx_short: f64,
    ) -> Result<Self, ImeCoreError> {
        Self::from_mlp_bytes_with_detail(bytes, tau_iso_short, tau_ctx_short)
            .map_err(|_| ImeCoreError::ShardLoadFailed)
    }

    pub fn from_mlp_bytes_with_detail(
        bytes: &[u8],
        tau_iso_short: f64,
        tau_ctx_short: f64,
    ) -> Result<Self, String> {
        if bytes.is_empty() {
            return Err("empty MLP ONNX bytes".to_string());
        }
        let mut cursor = Cursor::new(bytes);
        let runnable = tract_onnx::onnx()
            .model_for_read(&mut cursor)
            .map_err(|e| format!("model_for_read: {e:#}"))?
            .into_optimized()
            .map_err(|e| format!("into_optimized: {e:#}"))?
            .into_runnable()
            .map_err(|e| format!("into_runnable: {e:#}"))?;
        Ok(Self::Mlp {
            runnable,
            tau_iso_short,
            tau_ctx_short,
        })
    }

    pub fn from_mlp_file(
        path: &Path,
        expected_sha256: Option<&str>,
        tau_iso_short: f64,
        tau_ctx_short: f64,
    ) -> Result<Self, ImeCoreError> {
        let bytes = read_verified_file(path, expected_sha256)?;
        Self::from_mlp_bytes(&bytes, tau_iso_short, tau_ctx_short)
    }

    pub fn from_linear_json_str(
        raw: &str,
        tau_iso_short: f64,
        tau_ctx_short: f64,
    ) -> Result<Self, ImeCoreError> {
        let parsed: P35LinearHeadFile =
            serde_json::from_str(raw).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        if parsed.weights_f32.len() != P35_FEATURE_COUNT {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let mut weights = [0.0_f32; P35_FEATURE_COUNT];
        for (dst, src) in weights.iter_mut().zip(parsed.weights_f32) {
            if !src.is_finite() {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            *dst = src;
        }
        if !parsed.intercept_f32.is_finite() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        Ok(Self::Linear {
            weights,
            intercept: parsed.intercept_f32,
            tau_iso_short,
            tau_ctx_short,
        })
    }

    pub fn from_linear_file(
        path: &Path,
        expected_sha256: Option<&str>,
        tau_iso_short: f64,
        tau_ctx_short: f64,
    ) -> Result<Self, ImeCoreError> {
        let bytes = read_verified_file(path, expected_sha256)?;
        let raw = std::str::from_utf8(&bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Self::from_linear_json_str(raw, tau_iso_short, tau_ctx_short)
    }

    pub fn tau_iso_short(&self) -> f64 {
        match self {
            Self::Mlp { tau_iso_short, .. } | Self::Linear { tau_iso_short, .. } => *tau_iso_short,
        }
    }

    pub fn tau_ctx_short(&self) -> f64 {
        match self {
            Self::Mlp { tau_ctx_short, .. } | Self::Linear { tau_ctx_short, .. } => *tau_ctx_short,
        }
    }

    pub fn score_features(
        &self,
        features: &[[f32; P35_FEATURE_COUNT]],
    ) -> Result<Vec<f64>, ImeCoreError> {
        let n = features.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        match self {
            Self::Linear {
                weights, intercept, ..
            } => {
                let mut out = Vec::with_capacity(n);
                for row in features {
                    let mut sum = *intercept as f64;
                    for j in 0..P35_FEATURE_COUNT {
                        sum += (row[j] as f64) * (weights[j] as f64);
                    }
                    if !sum.is_finite() {
                        return Err(ImeCoreError::ShardLoadFailed);
                    }
                    out.push(sum);
                }
                Ok(out)
            }
            Self::Mlp { runnable, .. } => {
                let mut flat = Vec::with_capacity(n * P35_FEATURE_COUNT);
                for row in features {
                    flat.extend_from_slice(row);
                }
                let input = Tensor::from_shape(&[n, P35_FEATURE_COUNT], &flat)
                    .map_err(|_| ImeCoreError::ShardLoadFailed)?;
                let outputs = runnable
                    .run(tvec![input.into()])
                    .map_err(|_| ImeCoreError::ShardLoadFailed)?;
                let out_tensor = outputs.first().ok_or(ImeCoreError::ShardLoadFailed)?;
                let view = out_tensor
                    .to_plain_array_view::<f32>()
                    .map_err(|_| ImeCoreError::ShardLoadFailed)?;
                let mut out = Vec::with_capacity(n);
                for &v in view.iter() {
                    if !v.is_finite() {
                        return Err(ImeCoreError::ShardLoadFailed);
                    }
                    out.push(v as f64);
                }
                if out.len() != n {
                    return Err(ImeCoreError::ShardLoadFailed);
                }
                Ok(out)
            }
        }
    }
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
type EncodedSeq = (Vec<i64>, Vec<i64>);

/// Dual-bucket bounded LRU score cache separating static unconditional (`prev_word = None`)
/// priors from transient context-conditioned scores so conditional churn never wipes out
/// reusable Pass-2 PMI priors. Evicts only the least-recently-used entry per bucket.
#[derive(Default)]
struct DualLruScoreCache {
    uncond: HashMap<EncodedSeq, (f64, u64)>,
    cond: HashMap<EncodedSeq, (f64, u64)>,
    tick: u64,
}

impl DualLruScoreCache {
    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get_and_touch(&mut self, key: &EncodedSeq, is_cond: bool) -> Option<f64> {
        let t = self.next_tick();
        let map = if is_cond { &mut self.cond } else { &mut self.uncond };
        if let Some(slot) = map.get_mut(key) {
            slot.1 = t;
            Some(slot.0)
        } else {
            None
        }
    }

    fn insert(&mut self, key: EncodedSeq, score: f64, is_cond: bool) {
        let t = self.next_tick();
        let (map, cap) = if is_cond {
            (&mut self.cond, MAX_CHAR_LM_COND_CACHE_ENTRIES)
        } else {
            (&mut self.uncond, MAX_CHAR_LM_UNCOND_CACHE_ENTRIES)
        };
        if let Some(slot) = map.get_mut(&key) {
            slot.0 = score;
            slot.1 = t;
            return;
        }
        if map.len() >= cap {
            if let Some(lru_key) = map
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                map.remove(&lru_key);
            }
        }
        map.insert(key, (score, t));
    }

    fn len(&self) -> usize {
        self.uncond.len() + self.cond.len()
    }

    fn clear_and_shrink(&mut self) {
        self.uncond.clear();
        self.uncond.shrink_to_fit();
        self.cond.clear();
        self.cond.shrink_to_fit();
        self.tick = 0;
    }
}

pub struct CharLmOnnxBackend {
    runnable: Arc<TypedRunnableModel>,
    vocab: Arc<CharVocab>,
    score_cache: Mutex<DualLruScoreCache>,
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

    /// Compiles a dynamic-shape `[batch, seq]` Char-LM ONNX model from raw bytes.
    pub fn from_onnx_bytes(bytes: &[u8], vocab: Arc<CharVocab>) -> Result<Self, ImeCoreError> {
        let runnable = Self::compile_runnable(bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        Ok(Self {
            runnable,
            vocab,
            score_cache: Mutex::new(DualLruScoreCache::default()),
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
            score_cache: Mutex::new(DualLruScoreCache::default()),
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

    /// Scores a single `(text, prev_word)` pair via the dual-bucket bounded LRU cache.
    pub fn score_text(&self, text: &str, prev_word: Option<&str>) -> Result<f64, ImeCoreError> {
        let is_cond = prev_word.is_some_and(|s| !s.is_empty());
        let enc = self.vocab.encode_candidate(text, prev_word);
        if let Ok(mut cache) = self.score_cache.lock() {
            if let Some(cached) = cache.get_and_touch(&enc, is_cond) {
                return Ok(cached);
            }
        }
        let key = enc.clone();
        let score = self.run_encoded_batch_uncached(&[enc])?[0];
        if let Ok(mut cache) = self.score_cache.lock() {
            cache.insert(key, score, is_cond);
        }
        Ok(score)
    }

    /// Looks up cached masked-context scores without triggering model inference.
    pub fn lookup_cached_masked_scores(
        &self,
        texts: &[&str],
        prev_word: Option<&str>,
    ) -> Vec<Option<f64>> {
        let is_cond = prev_word.is_some_and(|s| !s.is_empty());
        let Ok(mut cache) = self.score_cache.lock() else {
            return vec![None; texts.len()];
        };
        texts
            .iter()
            .map(|&t| {
                let enc = self.vocab.encode_candidate_masked_ctx(t, prev_word);
                cache.get_and_touch(&enc, is_cond)
            })
            .collect()
    }

    /// Scores candidates using exact masked-context encoding (`encode_candidate_masked_ctx`),
    /// batching and deduplicating only cache misses.
    pub fn score_candidates_masked(
        &self,
        texts: &[&str],
        prev_word: Option<&str>,
    ) -> Result<Vec<f64>, ImeCoreError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let is_cond = prev_word.is_some_and(|s| !s.is_empty());
        let mut results = vec![0.0_f64; texts.len()];
        let mut misses_enc: Vec<(Vec<i64>, Vec<i64>)> = Vec::new();
        let mut miss_index_by_key: HashMap<(Vec<i64>, Vec<i64>), usize> = HashMap::new();
        let mut target_miss_idx: Vec<Option<usize>> = Vec::with_capacity(texts.len());

        {
            let mut cache_guard = self.score_cache.lock().ok();
            for (idx, &text) in texts.iter().enumerate() {
                let enc = self.vocab.encode_candidate_masked_ctx(text, prev_word);
                if let Some(score) = cache_guard
                    .as_mut()
                    .and_then(|c| c.get_and_touch(&enc, is_cond))
                {
                    results[idx] = score;
                    target_miss_idx.push(None);
                } else if let Some(&mi) = miss_index_by_key.get(&enc) {
                    target_miss_idx.push(Some(mi));
                } else {
                    let mi = misses_enc.len();
                    miss_index_by_key.insert(enc.clone(), mi);
                    misses_enc.push(enc);
                    target_miss_idx.push(Some(mi));
                }
            }
        }

        if misses_enc.is_empty() {
            return Ok(results);
        }

        let miss_scores = self.run_encoded_batch_uncached(&misses_enc)?;
        if let Ok(mut cache) = self.score_cache.lock() {
            for (enc, &score) in misses_enc.iter().zip(miss_scores.iter()) {
                cache.insert(enc.clone(), score, is_cond);
            }
        }
        for (idx, maybe_mi) in target_miss_idx.into_iter().enumerate() {
            if let Some(mi) = maybe_mi {
                results[idx] = miss_scores[mi];
            }
        }
        Ok(results)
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
        let is_cond = prev_word.is_some_and(|s| !s.is_empty());
        let mut misses: Vec<(u64, EncodedSeq)> = Vec::new();
        {
            let mut cache_guard = self.score_cache.lock().ok();
            for cand in pool {
                let enc = self.vocab.encode_candidate(&cand.text, prev_word);
                if let Some(score) = cache_guard
                    .as_mut()
                    .and_then(|c| c.get_and_touch(&enc, is_cond))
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
            for ((cand_id, enc), score) in misses.into_iter().zip(scores) {
                cache.insert(enc, score, is_cond);
                out.insert(cand_id, score);
            }
        } else {
            for ((cand_id, _), score) in misses.into_iter().zip(scores) {
                out.insert(cand_id, score);
            }
        }
        out
    }

    fn release_cache(&self) {
        if let Ok(mut cache) = self.score_cache.lock() {
            cache.clear_and_shrink();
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
    pub first_pass_breakdowns: HashMap<u64, ScoreBreakdown>,
}

#[derive(Clone)]
pub(crate) struct P35Runtime {
    lm: Arc<CharLmOnnxBackend>,
    head: Arc<P35FusionHead>,
}

/// Snapshot of a queued rerank job so inference executes completely lock-free.
pub struct RerankJob {
    req: RerankRequest,
    backend: Arc<dyn RerankBackend>,
    p35_runtime: Option<P35Runtime>,
    gamma_neural: f64,
    max_pool_size: usize,
    latency_guard_ms: f64,
    skip_iso_short: bool,
}

/// Result produced by [`run_rerank_job`], applied back to [`RerankScheduler`] under a brief lock.
pub struct RerankJobOutcome {
    pub target: InputTarget,
    pub session_id: u64,
    pub input_rev: u64,
    pub elapsed_ms: f64,
    pub tripped_guard: bool,
    pub items: Option<Vec<CandidateItem>>,
    pub default_candidate_id: Option<u64>,
    pub first_pass_batch: CandidateBatch,
}

/// Executes a [`RerankJob`] outside all scheduler/session locks.
pub fn run_rerank_job(job: RerankJob) -> RerankJobOutcome {
    let target = job.req.target;
    let session_id = job.req.session_id;
    let input_rev = job.req.input_rev;
    let first_pass_batch = job.req.first_pass_batch;

    let pool: Vec<CandidateItem> = first_pass_batch
        .items
        .iter()
        .filter(|c| c.is_full_coverage && !c.is_en_whitelist && !c.syllable_path.is_empty())
        .take(job.max_pool_size.min(RERANK_POOL_TOP_K))
        .cloned()
        .collect();
    if pool.is_empty() {
        return RerankJobOutcome {
            target,
            session_id,
            input_rev,
            elapsed_ms: 0.0,
            tripped_guard: false,
            items: None,
            default_candidate_id: None,
            first_pass_batch,
        };
    }

    // Lightweight `skip_iso_short` gate for calibrated single-pass char-LM models (e.g. v3_b2):
    // when there is no preceding context and L1 Top-1 is a short word (<= 2 chars), keep L1 unchanged.
    if job.p35_runtime.is_none() && job.skip_iso_short {
        let no_prev = job
            .req
            .prev_word
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty();
        let top1_is_short = pool
            .first()
            .map(|c| c.text.chars().count() <= 2)
            .unwrap_or(false);
        if no_prev && top1_is_short {
            return RerankJobOutcome {
                target,
                session_id,
                input_rev,
                elapsed_ms: 0.0,
                tripped_guard: false,
                items: None,
                default_candidate_id: None,
                first_pass_batch,
            };
        }
    }

    let max_cand_chars = pool
        .iter()
        .map(|c| c.text.chars().count())
        .max()
        .unwrap_or(1);

    let t0 = Instant::now();
    let items_opt = if let Some(ref rt) = job.p35_runtime {
        let prev_opt = job.req.prev_word.as_deref().filter(|s| !s.is_empty());
        let has_prev = prev_opt.is_some();

        // Stage-1 NoHope pruning on L1 scores (always keeps top 4 and index 0..4).
        let active_l1 = select_l1_active_indices(&pool);
        let active_pool: Vec<CandidateItem> = active_l1.iter().map(|&i| pool[i].clone()).collect();
        let active_texts: Vec<&str> = active_pool.iter().map(|c| c.text.as_str()).collect();

        match rt.lm.score_candidates_masked(&active_texts, prev_opt) {
            Ok(cond_ln) => {
                let uncond_res = if !has_prev {
                    Ok(cond_ln.clone())
                } else {
                    // Stage-2 NoHope(6.0) pruning before uncond_ln forward pass:
                    // always keep index 0 and top 3 by cond_ln; tail synthesizes uncond_ln = cond_ln.
                    let active_cond_local = select_cond_active_indices(&cond_ln);
                    let mut uncond_out = cond_ln.clone();
                    let pass2_texts: Vec<&str> =
                        active_cond_local.iter().map(|&k| active_texts[k]).collect();
                    let cached = rt.lm.lookup_cached_masked_scores(&pass2_texts, None);
                    let has_miss = cached.iter().any(|v| v.is_none());
                    if !has_miss {
                        for (pos, &k) in active_cond_local.iter().enumerate() {
                            if let Some(val) = cached[pos] {
                                uncond_out[k] = val;
                            }
                        }
                        Ok(uncond_out)
                    } else if t0.elapsed().as_secs_f64() * 1000.0 > job.latency_guard_ms * 0.55 {
                        // Protect global latency guard: reuse cached uncond_ln if any,
                        // otherwise keep uncond_ln = cond_ln (pmi = 0.0) and skip uncached pass 2.
                        for (pos, &k) in active_cond_local.iter().enumerate() {
                            if let Some(val) = cached[pos] {
                                uncond_out[k] = val;
                            }
                        }
                        Ok(uncond_out)
                    } else {
                        rt.lm
                            .score_candidates_masked(&pass2_texts, None)
                            .map(|vals| {
                                for (pos, &k) in active_cond_local.iter().enumerate() {
                                    uncond_out[k] = vals[pos];
                                }
                                uncond_out
                            })
                    }
                };
                match uncond_res {
                    Ok(uncond_ln) => {
                        let feats = extract_unified_pmi_features(
                            &active_pool,
                            &job.req.first_pass_breakdowns,
                            &cond_ln,
                            &uncond_ln,
                            has_prev,
                        );
                        rt.head.score_features(&feats).ok().map(|active_fused| {
                            let mut fused_full = vec![-1e6_f64; pool.len()];
                            for (k, &orig_idx) in active_l1.iter().enumerate() {
                                fused_full[orig_idx] = active_fused[k];
                            }
                            apply_fusion_rerank_scores(
                                &first_pass_batch.items,
                                &fused_full,
                                has_prev,
                                rt.head.tau_iso_short(),
                                rt.head.tau_ctx_short(),
                                job.max_pool_size,
                            )
                        })
                    }
                    Err(_) => None,
                }
            }
            Err(_) => None,
        }
    } else {
        let effective_gamma = if max_cand_chars >= 4 {
            job.gamma_neural * (max_cand_chars as f64 / 2.5).clamp(1.0, 3.5)
        } else {
            job.gamma_neural
        };
        let scores = job
            .backend
            .score_candidates(&pool, job.req.prev_word.as_deref());
        Some(apply_rerank_scores(
            &first_pass_batch.items,
            &scores,
            effective_gamma,
        ))
    };

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let Some(items) = items_opt else {
        return RerankJobOutcome {
            target,
            session_id,
            input_rev,
            elapsed_ms,
            tripped_guard: false,
            items: None,
            default_candidate_id: None,
            first_pass_batch,
        };
    };

    let effective_guard_ms = if max_cand_chars >= 5 {
        (job.latency_guard_ms * 1.9).max(95.0)
    } else {
        job.latency_guard_ms
    };
    if elapsed_ms > effective_guard_ms {
        return RerankJobOutcome {
            target,
            session_id,
            input_rev,
            elapsed_ms,
            tripped_guard: max_cand_chars < 5,
            items: None,
            default_candidate_id: None,
            first_pass_batch,
        };
    }

    let default_candidate_id = items
        .iter()
        .find(|c| c.is_full_coverage && !c.is_en_whitelist)
        .map(|c| c.candidate_id);

    RerankJobOutcome {
        target,
        session_id,
        input_rev,
        elapsed_ms,
        tripped_guard: false,
        items: Some(items),
        default_candidate_id,
        first_pass_batch,
    }
}

/// Single-target Last-Wins async rerank scheduler with `> 50 ms` latency guard.
pub struct RerankScheduler {
    backend: Option<Arc<dyn RerankBackend>>,
    char_lm: Option<Arc<CharLmOnnxBackend>>,
    p35_runtime: Option<P35Runtime>,
    gamma_neural: f64,
    max_pool_size: usize,
    latency_guard_ms: f64,
    latency_guard_override_ms: Option<f64>,
    max_prev_ctx_chars: usize,
    skip_iso_short: bool,
    paused_for_latency: bool,
    last_latency_ms: f64,
    stats: RerankStats,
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
            char_lm: None,
            p35_runtime: None,
            gamma_neural: 1.0,
            max_pool_size: RERANK_POOL_TOP_K,
            latency_guard_ms: DEFAULT_LATENCY_GUARD_MS,
            latency_guard_override_ms: None,
            max_prev_ctx_chars: DEFAULT_MAX_PREV_CTX_CHARS,
            skip_iso_short: false,
            paused_for_latency: false,
            last_latency_ms: 0.0,
            stats: RerankStats::new(),
            pending_by_target: HashMap::new(),
        }
    }

    pub fn set_latency_guard_override_ms(&mut self, override_ms: Option<f64>) {
        self.latency_guard_override_ms = override_ms
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(10.0, 5000.0));
    }

    pub fn effective_latency_guard_ms(&self) -> f64 {
        self.latency_guard_override_ms
            .or_else(read_android_rerank_budget_override_ms)
            .unwrap_or(self.latency_guard_ms)
    }

    pub fn stats_snapshot(&self) -> RerankStatsSnapshot {
        self.stats.snapshot()
    }

    /// Runs a minimal synthetic 2-candidate warmup on the loaded `char_lm` without mutating user state.
    pub fn warm_up_once(&self) -> bool {
        let Some(ref lm) = self.char_lm else {
            return false;
        };
        warm_up_char_lm(lm).is_ok()
    }

    pub fn char_lm_backend(&self) -> Option<(Arc<CharLmOnnxBackend>, f64)> {
        if self.paused_for_latency {
            return None;
        }
        let guard_ms = self.effective_latency_guard_ms();
        self.char_lm.as_ref().map(|lm| (lm.clone(), guard_ms))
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

    pub fn max_prev_ctx_chars(&self) -> usize {
        self.max_prev_ctx_chars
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
        let mut p35_runtime: Option<P35Runtime> = None;
        let mut loaded_char_lm: Option<Arc<CharLmOnnxBackend>> = None;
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
            let clamped_prev_ctx = manifest.max_prev_ctx_chars.clamp(1, 32);
            let vocab = Arc::new(CharVocab::from_file_with_ctx(
                &vocab_path,
                tok.sha256.as_deref(),
                manifest.max_context_tokens,
                Some(clamped_prev_ctx),
            )?);
            if tok.vocab_size > 0 && vocab.vocab_size() != tok.vocab_size {
                return Err(ImeCoreError::ShardLoadFailed);
            }
            if vocab.pad_id != tok.pad_id
                || vocab.unk_id != tok.unk_id
                || vocab.bos_id != tok.bos_id
                || vocab.eos_id != tok.eos_id
            {
                return Err(ImeCoreError::ShardLoadFailed);
            }

            // Try primary `file` first (strict SHA-256 verification if present; never bypass mismatch).
            // If primary is absent or unsupported by `tract-onnx` (e.g. INT8 DynamicQuantizeLinear),
            // fall back cleanly to SHA-verified `variants.fp16` -> `variants.fp32`.
            let mut loaded_lm: Option<CharLmOnnxBackend> = None;
            if model_path.is_file() {
                let bytes = read_verified_file(&model_path, manifest.sha256.as_deref())?;
                if let Ok(lm) = CharLmOnnxBackend::from_onnx_bytes(&bytes, vocab.clone()) {
                    loaded_lm = Some(lm);
                }
            }
            if loaded_lm.is_none() {
                for key in ["fp16", "fp32"] {
                    let Some(spec) = manifest.variants.get(key) else {
                        continue;
                    };
                    let vfile = spec.file.trim();
                    if vfile.is_empty() {
                        continue;
                    }
                    let vpath = resolve_manifest_rel_path(path, vfile);
                    if vpath == model_path || !vpath.is_file() {
                        continue;
                    }
                    let bytes = read_verified_file(&vpath, spec.sha256.as_deref())?;
                    if let Ok(lm) = CharLmOnnxBackend::from_onnx_bytes(&bytes, vocab.clone()) {
                        loaded_lm = Some(lm);
                        break;
                    }
                }
            }
            let char_lm = Arc::new(loaded_lm.ok_or(ImeCoreError::ShardLoadFailed)?);
            loaded_char_lm = Some(char_lm.clone());
            if let Some(ref p35) = manifest.p35_unified_fusion {
                if p35.feature_count != 0 && p35.feature_count != P35_FEATURE_COUNT {
                    return Err(ImeCoreError::ShardLoadFailed);
                }
                let winner = p35.selected_winner_dev_only.as_deref();
                let load_mlp = |spec: &P35HeadSpec| -> Result<P35FusionHead, ImeCoreError> {
                    let hpath = resolve_manifest_rel_path(path, spec.file.trim());
                    P35FusionHead::from_mlp_file(
                        &hpath,
                        spec.sha256.as_deref(),
                        spec.tau_iso_short,
                        spec.tau_ctx_short,
                    )
                };
                let load_linear = |spec: &P35HeadSpec| -> Result<P35FusionHead, ImeCoreError> {
                    let hpath = resolve_manifest_rel_path(path, spec.file.trim());
                    P35FusionHead::from_linear_file(
                        &hpath,
                        spec.sha256.as_deref(),
                        spec.tau_iso_short,
                        spec.tau_ctx_short,
                    )
                };
                let head = match winner {
                    Some("p35_unified_pmi_linear") => {
                        let spec = p35
                            .fusion_head_unified_pmi_linear
                            .as_ref()
                            .ok_or(ImeCoreError::ShardLoadFailed)?;
                        load_linear(spec)?
                    }
                    Some("p35_unified_pmi_mlp") => {
                        let spec = p35
                            .fusion_head_unified_pmi_mlp
                            .as_ref()
                            .ok_or(ImeCoreError::ShardLoadFailed)?;
                        load_mlp(spec)?
                    }
                    _ => {
                        if let Some(spec) = p35.fusion_head_unified_pmi_mlp.as_ref() {
                            load_mlp(spec)?
                        } else if let Some(spec) = p35.fusion_head_unified_pmi_linear.as_ref() {
                            load_linear(spec)?
                        } else {
                            return Err(ImeCoreError::ShardLoadFailed);
                        }
                    }
                };
                p35_runtime = Some(P35Runtime {
                    lm: char_lm.clone(),
                    head: Arc::new(head),
                });
            }
            char_lm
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
        self.char_lm = loaded_char_lm;
        self.p35_runtime = p35_runtime;
        self.gamma_neural = manifest.gamma_neural;
        self.max_pool_size = manifest.max_pool_size.clamp(1, RERANK_POOL_TOP_K);
        self.latency_guard_ms = manifest.latency_guard_ms.max(1.0);
        self.max_prev_ctx_chars = manifest.max_prev_ctx_chars.clamp(1, 32);
        self.skip_iso_short = manifest
            .skip_iso_short
            .unwrap_or_else(|| manifest.score_mode.as_deref() == Some("mean_calibrated"));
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
        self.char_lm = None;
        self.p35_runtime = None;
        self.gamma_neural = gamma_neural;
        self.max_pool_size = RERANK_POOL_TOP_K;
        self.latency_guard_ms = latency_guard_ms.max(1.0);
        self.max_prev_ctx_chars = DEFAULT_MAX_PREV_CTX_CHARS;
        self.skip_iso_short = false;
        self.paused_for_latency = false;
        self.last_latency_ms = 0.0;
    }

    pub fn unload(&mut self) {
        self.char_lm = None;
        self.p35_runtime = None;
        self.max_prev_ctx_chars = DEFAULT_MAX_PREV_CTX_CHARS;
        self.skip_iso_short = false;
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

    /// Removes and snapshots the latest pending rerank job for `target` so it can run lock-free.
    pub fn take_next_job(&mut self, target: InputTarget) -> Option<RerankJob> {
        let req = self.pending_by_target.remove(&target)?;
        let backend = self.backend.as_ref()?.clone();
        if self.paused_for_latency {
            return None;
        }
        Some(RerankJob {
            req,
            backend,
            p35_runtime: self.p35_runtime.clone(),
            gamma_neural: self.gamma_neural,
            max_pool_size: self.max_pool_size,
            latency_guard_ms: self.effective_latency_guard_ms(),
            skip_iso_short: self.skip_iso_short,
        })
    }

    /// Records the measured latency and triggers the global latency guard if tripped.
    pub fn record_job_outcome(&mut self, outcome: &RerankJobOutcome) {
        let applied = outcome.items.is_some() && !outcome.tripped_guard;
        if outcome.elapsed_ms > 0.0 || outcome.items.is_some() || outcome.tripped_guard {
            self.last_latency_ms = outcome.elapsed_ms;
            if let Some(snap) = self
                .stats
                .record(applied, outcome.tripped_guard, outcome.elapsed_ms)
            {
                emit_rerank_stats_log(snap);
            }
        }
        if outcome.tripped_guard {
            self.paused_for_latency = true;
            if let Some(ref b) = self.backend {
                b.release_cache();
            }
            if let Some(ref rt) = self.p35_runtime {
                rt.lm.release_cache();
            }
            self.pending_by_target.clear();
        }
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
        let job = self.take_next_job(target)?;
        let outcome = run_rerank_job(job);
        self.record_job_outcome(&outcome);
        let items = outcome.items?;
        if outcome.tripped_guard {
            return None;
        }

        let max_slots = outcome.first_pass_batch.active_display_path.len();
        let active_display_path = if max_slots == 0 {
            Vec::new()
        } else {
            outcome
                .default_candidate_id
                .and_then(|id| items.iter().find(|c| c.candidate_id == id))
                .or_else(|| items.iter().find(|c| c.is_full_coverage && !c.is_en_whitelist))
                .or_else(|| items.iter().find(|c| !c.is_en_whitelist))
                .filter(|c| !c.syllable_path.is_empty() && c.syllable_path.len() <= max_slots)
                .map(|c| {
                    c.syllable_path
                        .iter()
                        .map(|s| crate::xiaohe_table::display_pinyin(s).unwrap_or(s.as_str()).to_string())
                        .collect()
                })
                .unwrap_or_else(|| outcome.first_pass_batch.active_display_path.clone())
        };

        let reranked = CandidateBatch {
            batch_id: next_batch_id,
            is_reranked: true,
            default_candidate_id: outcome.default_candidate_id,
            active_display_path,
            items,
            ..outcome.first_pass_batch
        };
        if let Some(cb) = callback {
            cb.on_rerank_batch(reranked.clone());
        }
        Some(reranked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{KeyRange, FLOW_LOCAL_DECODE, SOURCE_CORE};
    use std::path::PathBuf;

    fn mk_cand(id: u64, text: &str, score: f32) -> CandidateItem {
        CandidateItem {
            candidate_id: id,
            text: text.into(),
            syllable_path: vec!["aa".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score,
        }
    }

    #[test]
    fn p35_pass2_skip_guard_reuses_cached_and_skips_uncached_misses() {
        let fusion_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../assets-prebuilt/rerank_v2_fusion");
        let manifest_path = fusion_dir.join("rerank_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(&manifest_path).unwrap();
        let manifest: RerankModelManifest = serde_json::from_str(&raw).unwrap();
        let model_path = fusion_dir.join(manifest.onnx_model_file.as_deref().unwrap());
        if !model_path.is_file() {
            return;
        }
        let tok = manifest.tokenizer.as_ref().unwrap();
        let vocab_path = fusion_dir.join(&tok.file);
        let p35 = manifest.p35_unified_fusion.as_ref().unwrap();
        let lin_spec = p35.fusion_head_unified_pmi_linear.as_ref().unwrap();
        let lin_path = fusion_dir.join(&lin_spec.file);

        let lm = Arc::new(
            CharLmOnnxBackend::from_files(
                &model_path,
                manifest.sha256.as_deref(),
                &vocab_path,
                tok.sha256.as_deref(),
                manifest.max_context_tokens,
            )
            .unwrap(),
        );
        let head = Arc::new(
            P35FusionHead::from_linear_file(
                &lin_path,
                lin_spec.sha256.as_deref(),
                lin_spec.tau_iso_short,
                lin_spec.tau_ctx_short,
            )
            .unwrap(),
        );

        let items = vec![mk_cand(1, "电脑", -1.0), mk_cand(2, "电报", -1.2)];
        let mk_req = |rev: u64, prev: &str| RerankRequest {
            target: InputTarget::HostEditor,
            session_id: 1,
            input_rev: rev,
            prev_word: Some(prev.into()),
            first_pass_batch: CandidateBatch {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: rev,
                batch_id: rev,
                is_reranked: false,
                default_candidate_id: Some(1),
                items: items.clone(),
                active_display_path: vec!["dm".into(), "nc".into()],
                has_odd_tail_key: false,
                odd_tail_display: None,
            },
            first_pass_breakdowns: HashMap::new(),
        };

        // Case 1: Full cold miss with ultra-tight guard so pass 1 > 0.55 * guard (pass 2 must be skipped).
        // Set guard to 1.0 ms (0.55 ms threshold) -> pass 2 skipped -> uncond stays None in cache.
        lm.release_cache();
        let mut sched = RerankScheduler::new();
        sched.backend = Some(lm.clone());
        sched.p35_runtime = Some(P35Runtime {
            lm: lm.clone(),
            head: head.clone(),
        });
        sched.latency_guard_ms = 1.0;
        sched.submit(mk_req(1, "我想买"));
        // Even though total > 1.0 ms trips the global guard at the end, pass 2 MUST have been skipped
        // before running so neither unconditional entry was inserted into score_cache.
        let res_tripped = sched.execute_next(InputTarget::HostEditor, 10, None);
        assert!(res_tripped.is_none());
        assert!(sched.is_paused_for_latency());
        assert_eq!(lm.cache_len(), 0);

        // Case 2: Measure pass 1 time and choose guard so pass1 in (0.55*guard, guard):
        // pre-cache ONLY "电脑" uncond_ln; after execute_next returns Some(_),
        // "电脑" uncond_ln must remain cached and "电报" uncond_ln must remain None (pass 2 skipped!).
        lm.release_cache();
        let _ = lm.score_candidates_masked(&["电脑"], None).unwrap(); // warmup + pre-cache
        let t1_start = Instant::now();
        let _ = lm.score_candidates_masked(&["电脑", "电报"], Some("去修")).unwrap();
        let pass1_ms = t1_start.elapsed().as_secs_f64() * 1000.0;
        // Choose guard = pass1_ms * 1.4 so pass1_ms / guard ≈ 0.71 (> 0.55 and < 1.0)
        // Use a fresh context "来看" so pass 1 is uncached and takes ~pass1_ms.
        let guard_ms = (pass1_ms * 1.4).max(5.0);
        lm.release_cache();
        let pre_uncond = lm.score_candidates_masked(&["电脑"], None).unwrap()[0];
        let mut sched2 = RerankScheduler::new();
        sched2.backend = Some(lm.clone());
        sched2.p35_runtime = Some(P35Runtime {
            lm: lm.clone(),
            head,
        });
        sched2.latency_guard_ms = guard_ms;
        sched2.submit(mk_req(2, "来看"));
        let res_ok = sched2.execute_next(InputTarget::HostEditor, 11, None);
        if let Some(batch) = res_ok {
            assert!(batch.is_reranked);
            let cached_after = lm.lookup_cached_masked_scores(&["电脑", "电报"], None);
            assert_eq!(cached_after[0], Some(pre_uncond));
            assert_eq!(
                cached_after[1], None,
                "pass 2 must be skipped when pass 1 > 0.55 * latency_guard_ms (pass1={pass1_ms:.2}, guard={guard_ms:.2}, elapsed={:.2})",
                sched2.last_latency_ms()
            );
        } else {
            // Only acceptable if CPU jitter pushed pass 1 itself above guard_ms
            assert!(sched2.is_paused_for_latency());
            assert!(sched2.last_latency_ms() > guard_ms);
        }
    }

    struct StubSleepRerankBackend {
        scores: HashMap<u64, f64>,
        sleep_ms: u64,
    }

    impl RerankBackend for StubSleepRerankBackend {
        fn score_candidates(
            &self,
            pool: &[CandidateItem],
            _prev_word: Option<&str>,
        ) -> HashMap<u64, f64> {
            if self.sleep_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(self.sleep_ms));
            }
            pool.iter()
                .filter_map(|c| self.scores.get(&c.candidate_id).map(|&s| (c.candidate_id, s)))
                .collect()
        }

        fn release_cache(&self) {}
    }

    fn mk_job(items: Vec<CandidateItem>, gamma: f64, guard_ms: f64, sleep_ms: u64) -> RerankJob {
        let mut scores = HashMap::new();
        for c in &items {
            scores.insert(c.candidate_id, -1.0);
        }
        RerankJob {
            req: RerankRequest {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 1,
                prev_word: None,
                first_pass_batch: CandidateBatch {
                    target: InputTarget::HostEditor,
                    session_id: 1,
                    input_rev: 1,
                    batch_id: 1,
                    is_reranked: false,
                    default_candidate_id: items.first().map(|c| c.candidate_id),
                    items,
                    active_display_path: vec![],
                    has_odd_tail_key: false,
                    odd_tail_display: None,
                },
                first_pass_breakdowns: HashMap::new(),
            },
            backend: Arc::new(StubSleepRerankBackend { scores, sleep_ms }),
            p35_runtime: None,
            gamma_neural: gamma,
            max_pool_size: 8,
            latency_guard_ms: guard_ms,
            skip_iso_short: false,
        }
    }

    #[test]
    fn run_rerank_job_scales_gamma_for_long_candidates() {
        // Short (2 chars): effective_gamma = 1.0 * 0.5 = 0.5 -> score = 0.0 + 0.5 * (-1.0) = -0.5
        let short_out = run_rerank_job(mk_job(vec![mk_cand(1, "你好", 0.0)], 0.5, 50.0, 0));
        let short_score = short_out.items.unwrap()[0].score as f64;
        assert!((short_score - (-0.5)).abs() < 1e-5, "got {short_score}");

        // 5 chars: effective_gamma = 0.5 * (5.0 / 2.5) = 1.0 -> score = 0.0 + 1.0 * (-1.0) = -1.0
        let long_out = run_rerank_job(mk_job(vec![mk_cand(1, "今天天气好", 0.0)], 0.5, 50.0, 0));
        let long_score = long_out.items.unwrap()[0].score as f64;
        assert!((long_score - (-1.0)).abs() < 1e-5, "got {long_score}");

        // 10 chars: clamped to 3.5 -> effective_gamma = 0.5 * 3.5 = 1.75
        let very_long_out = run_rerank_job(mk_job(
            vec![mk_cand(1, "一二三四五六七八九十", 0.0)],
            0.5,
            50.0,
            0,
        ));
        let very_long_score = very_long_out.items.unwrap()[0].score as f64;
        assert!((very_long_score - (-1.75)).abs() < 1e-5, "got {very_long_score}");
    }

    #[test]
    fn run_rerank_job_long_sentence_timeout_is_non_sticky() {
        // Long sentence (>= 5 chars) exceeding effective_guard_ms (max(50*1.9, 95) = 95 ms):
        // must drop single result without tripping global latency guard.
        let long_timeout = run_rerank_job(mk_job(vec![mk_cand(1, "今天天气真好", 0.0)], 0.5, 50.0, 120));
        assert!(long_timeout.items.is_none());
        assert!(!long_timeout.tripped_guard, "long sentence timeout must NOT trip sticky guard");

        // Short/4-char candidate exceeding latency_guard_ms (50 ms): MUST trip guard.
        let short_timeout = run_rerank_job(mk_job(vec![mk_cand(1, "今天天气", 0.0)], 0.5, 50.0, 75));
        assert!(short_timeout.items.is_none());
        assert!(short_timeout.tripped_guard, "< 5 char timeout MUST trip sticky guard");
    }

    #[test]
    fn loads_v2_fusion_fp16_manifest_with_p35_runtime_and_scores_pool() {
        let src_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../assets-prebuilt");
        let tmp_root = std::env::temp_dir().join(format!(
            "typeneo_v2_fusion_5file_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);
        let rel_files = [
            "rerank_v2_500k/rerank_fp16.onnx",
            "rerank_v2_500k/char_vocab.json",
            "rerank_v2_fusion/rerank_manifest.json",
            "rerank_v2_fusion/fusion_head_unified_pmi_mlp.onnx",
            "rerank_v2_fusion/fusion_head_unified_pmi_linear.json",
        ];
        for rel in rel_files {
            let src = src_root.join(rel);
            assert!(src.is_file(), "missing bundled asset at {}", src.display());
            let dst = tmp_root.join(rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).expect("create isolated model dir");
            }
            std::fs::copy(&src, &dst).expect("copy bundled asset into isolated temp dir");
        }
        let manifest_path = tmp_root.join("rerank_v2_fusion/rerank_manifest.json");
        let mut sched = RerankScheduler::new();
        let load_res = sched.load_from_manifest_path(&manifest_path);
        let _ = std::fs::remove_dir_all(&tmp_root);
        load_res.expect("isolated 5-file v2_fusion FP16 + P3.5 bundle must load cleanly under tract-onnx");
        assert!(sched.backend.is_some(), "char LM backend must be loaded");
        assert!(
            sched.p35_runtime.is_some(),
            "P3.5 contextual PMI runtime must be initialized"
        );

        let items = vec![
            mk_cand(1, "电脑", -1.0),
            mk_cand(2, "电报", -1.2),
            mk_cand(3, "电话", -1.4),
        ];
        sched.submit(RerankRequest {
            target: InputTarget::HostEditor,
            session_id: 1,
            input_rev: 1,
            prev_word: Some("我想买".into()),
            first_pass_batch: CandidateBatch {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 1,
                batch_id: 1,
                is_reranked: false,
                default_candidate_id: Some(1),
                items,
                active_display_path: vec!["dm".into(), "nc".into()],
                has_odd_tail_key: false,
                odd_tail_display: None,
            },
            first_pass_breakdowns: HashMap::new(),
        });
        let mut job = sched
            .take_next_job(InputTarget::HostEditor)
            .expect("pending rerank job should be queued");
        if cfg!(debug_assertions) {
            // Unoptimized debug tract-onnx can exceed the 50 ms release latency guard under CPU load.
            job.latency_guard_ms = 60_000.0;
        }
        let outcome = run_rerank_job(job);
        sched.record_job_outcome(&outcome);
        assert!(
            !outcome.tripped_guard,
            "v2_fusion P3.5 rerank tripped latency guard ({:.2}ms)",
            outcome.elapsed_ms
        );
        let items = outcome
            .items
            .expect("v2_fusion P3.5 rerank must produce reranked items");
        assert_eq!(items.len(), 3);
        assert!(
            items.iter().all(|c| c.score.is_finite()),
            "all reranked candidate scores must be finite"
        );
    }

    #[test]
    fn char_vocab_max_prev_ctx_chars_legacy_8_vs_24() {
        let vocab_json_legacy = r#"{
            "schema_version": 1,
            "pad_id": 0, "unk_id": 1, "bos_id": 2, "eos_id": 3,
            "max_context_tokens": 64,
            "tokens": ["<pad>","<unk>","<bos>","<eos>","一","二","三","四","五","六","七","八","九","十","甲","乙","丙","丁","天","气"]
        }"#;
        let v_legacy = CharVocab::from_json_str(vocab_json_legacy, None).unwrap();
        assert_eq!(v_legacy.max_prev_ctx_chars, 8);
        assert_eq!(v_legacy.max_context_tokens, 64);

        let long_ctx = "一二三四五六七八九十甲乙丙丁一二三四五六七八九十甲乙丙丁";
        let (ids8, mask8) = v_legacy.encode_candidate_masked_ctx("天气", Some(long_ctx));
        // [<bos>, 8 ctx chars, 2 cand chars, <eos>] => len 12, zero mask on 8 ctx chars
        assert_eq!(ids8.len(), 1 + 8 + 2 + 1);
        assert_eq!(mask8.iter().filter(|&&m| m == 0).count(), 8);
        assert_eq!(mask8[0], 1);
        assert_eq!(mask8[1..9], [0; 8]);
        assert_eq!(mask8[9..12], [1, 1, 1]);

        let (ids8_plain, mask8_plain) = v_legacy.encode_candidate("天气", Some(long_ctx));
        assert_eq!(ids8_plain.len(), 1 + 8 + 2 + 1);
        assert!(mask8_plain.iter().all(|&m| m == 1));

        // Phase 4 ctx=24 with max_context_tokens=96 (max_body=94, 24.min(47) == 24)
        let v_ctx24 = CharVocab::from_json_str_with_ctx(vocab_json_legacy, Some(96), Some(24)).unwrap();
        assert_eq!(v_ctx24.max_prev_ctx_chars, 24);
        assert_eq!(v_ctx24.max_context_tokens, 96);

        let (ids24, mask24) = v_ctx24.encode_candidate_masked_ctx("天气", Some(long_ctx));
        assert_eq!(ids24.len(), 1 + 24 + 2 + 1);
        assert_eq!(mask24.iter().filter(|&&m| m == 0).count(), 24);
        assert_eq!(mask24[0], 1);
        assert_eq!(&mask24[1..25], &[0; 24][..]);
        assert_eq!(&mask24[25..28], &[1, 1, 1][..]);

        let (ids24_plain, _) = v_ctx24.encode_candidate("天气", Some(long_ctx));
        assert_eq!(ids24_plain.len(), 1 + 24 + 2 + 1);
        assert_eq!(&ids24_plain[1..25], &ids24[1..25]);
    }

    #[test]
    fn rerank_manifest_max_prev_ctx_chars_defaults_to_8_and_parses_24() {
        let legacy: RerankModelManifest = serde_json::from_str(
            r#"{"schema_version":1,"model_id":"legacy_v2"}"#,
        )
        .unwrap();
        assert_eq!(legacy.max_prev_ctx_chars, 8);

        let ctx24: RerankModelManifest = serde_json::from_str(
            r#"{"schema_version":1,"model_id":"v5_ctx24","max_prev_ctx_chars":24,"max_context_tokens":96}"#,
        )
        .unwrap();
        assert_eq!(ctx24.max_prev_ctx_chars, 24);
        assert_eq!(ctx24.max_context_tokens, Some(96));

        let sched = RerankScheduler::new();
        assert_eq!(sched.max_prev_ctx_chars(), 8);
    }

    #[test]
    fn isolated_v5_ctx24_loads_and_reranks_under_tract() {
        let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .expect("typeneo repo root");
        for dir_name in ["rerank_v5_ctx24"] {
            let src_dir = repo_root.join("assets-prebuilt").join(dir_name);
            let manifest_path = src_dir.join("rerank_manifest.json");
            if !manifest_path.is_file() {
                continue;
            }
            let tmp_root = std::env::temp_dir().join(format!(
                "typeneo_v5_isolated_{}_{}",
                dir_name,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&tmp_root);
            std::fs::create_dir_all(&tmp_root).expect("create isolated v5 dir");
            for fn_name in [
                "rerank_fp16.onnx",
                "char_vocab.json",
                "rerank_manifest.json",
                "fusion_head_unified_pmi_mlp.onnx",
                "fusion_head_unified_pmi_linear.json",
            ] {
                std::fs::copy(src_dir.join(fn_name), tmp_root.join(fn_name))
                    .unwrap_or_else(|e| panic!("copy {dir_name}/{fn_name}: {e}"));
            }
            let mut sched = RerankScheduler::new();
            let load_res = sched.load_from_manifest_path(&tmp_root.join("rerank_manifest.json"));
            let _ = std::fs::remove_dir_all(&tmp_root);
            load_res.unwrap_or_else(|e| panic!("{dir_name} must load cleanly under tract-onnx: {e:?}"));
            let char_lm = sched.char_lm.as_ref().expect("v5 char LM loaded");
            assert_eq!(char_lm.vocab.max_prev_ctx_chars, 24, "{dir_name} must use 24-char context");
            assert!(sched.p35_runtime.is_some(), "{dir_name} P3.5 runtime must be initialized");

            sched.submit(RerankRequest {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 1,
                prev_word: Some("今天天气确实不错我们吃完午饭准备一起去公园".into()),
                first_pass_batch: CandidateBatch {
                    target: InputTarget::HostEditor,
                    session_id: 1,
                    input_rev: 1,
                    batch_id: 1,
                    is_reranked: false,
                    default_candidate_id: Some(1),
                    items: vec![
                        mk_cand(1, "散步", -1.2),
                        mk_cand(2, "三部", -1.3),
                        mk_cand(3, "三不", -1.6),
                    ],
                    active_display_path: vec!["sj".into(), "bu".into()],
                    has_odd_tail_key: false,
                    odd_tail_display: None,
                },
                first_pass_breakdowns: HashMap::new(),
            });
            let mut job = sched.take_next_job(InputTarget::HostEditor).expect("pending v5 job");
            if cfg!(debug_assertions) {
                job.latency_guard_ms = 60_000.0;
            }
            let outcome = run_rerank_job(job);
            assert!(!outcome.tripped_guard, "{dir_name} tripped guard: {:.2}ms", outcome.elapsed_ms);
            let out_items = outcome.items.expect("v5 rerank must produce items");
            assert_eq!(out_items.len(), 3);
            assert!(out_items.iter().all(|c| c.score.is_finite()));
        }
    }

    #[test]
    fn no_hope_l1_and_cond_pruning_rules() {
        // <= 4 items: keep all even with huge L1 gaps.
        let small = vec![
            mk_cand(1, "a", 0.0),
            mk_cand(2, "b", -20.0),
            mk_cand(3, "c", -30.0),
            mk_cand(4, "d", -40.0),
        ];
        assert_eq!(select_l1_active_indices(&small), vec![0, 1, 2, 3]);

        // 7 items: top 4 by L1 score kept unconditionally; item 4 (-7.9) kept (>= -8.0);
        // item 5 (-8.1) & item 6 (-15.0) pruned.
        let pool = vec![
            mk_cand(1, "a", 0.0),
            mk_cand(2, "b", -1.0),
            mk_cand(3, "c", -2.0),
            mk_cand(4, "d", -3.0),
            mk_cand(5, "e", -7.9),  // >= -8.0
            mk_cand(6, "f", -8.1),  // pruned (< -8.0 and outside top 4)
            mk_cand(7, "g", -15.0), // pruned
        ];
        assert_eq!(select_l1_active_indices(&pool), vec![0, 1, 2, 3, 4]);

        // Unsorted pool where 4th-best L1 is at index 4 (-3.0) while index 3 is -12.0:
        // top 4 by L1 score are [0, 1, 2, 4]; index 3 (-12.0) is pruned.
        let unsorted = vec![
            mk_cand(1, "a", 0.0),
            mk_cand(2, "b", -1.0),
            mk_cand(3, "c", -2.0),
            mk_cand(4, "d", -12.0),
            mk_cand(5, "e", -3.0),
            mk_cand(6, "f", -9.0),
        ];
        assert_eq!(select_l1_active_indices(&unsorted), vec![0, 1, 2, 4]);

        // Stage-2 cond NoHope(6.0): index 0 is worst (-20.0), MUST still be kept;
        // top 3 by cond_ln are indices 1 (-1.0), 3 (-2.0), 4 (-3.0);
        // index 2 (-7.0) == best - 6.0 -> kept; index 5 (-7.1) -> pruned.
        let cond = vec![-20.0, -1.0, -7.0, -2.0, -3.0, -7.1];
        assert_eq!(select_cond_active_indices(&cond), vec![0, 1, 2, 3, 4]);

        // When <= 3 items: keep all.
        assert_eq!(select_cond_active_indices(&[-50.0, 0.0, -100.0]), vec![0, 1, 2]);
    }

    #[test]
    fn rerank_stats_quantiles_window_and_triggers() {
        let stats = RerankStats::new();
        assert!(stats.record(true, false, 10.0).is_some()); // call 1
        assert!(stats.record(true, false, 20.0).is_some()); // call 2
        assert!(stats.record(false, true, 100.0).is_some()); // call 3
        assert!(stats.record(true, false, 30.0).is_none()); // call 4
        for i in 5..50 {
            assert!(stats.record(true, false, i as f64).is_none());
        }
        let snap50 = stats
            .record(true, false, 50.0)
            .expect("call 50 must emit stats snapshot");
        assert_eq!(snap50.calls, 50);
        assert_eq!(snap50.applied, 49);
        assert_eq!(snap50.guard_tripped, 1);
        assert!(snap50.p50_ms >= 20.0 && snap50.p50_ms <= 30.0, "p50={}", snap50.p50_ms);
        assert!(snap50.p95_ms >= 46.0 && snap50.p95_ms <= 100.0, "p95={}", snap50.p95_ms);

        // Push 50 more fast values (1.0ms): old 100.0ms drops out of the sliding window.
        for _ in 0..50 {
            let _ = stats.record(true, false, 1.0);
        }
        let snap100 = stats.snapshot();
        assert_eq!(snap100.calls, 100);
        assert!((snap100.p50_ms - 1.0).abs() < 1e-9);
        assert!((snap100.p95_ms - 1.0).abs() < 1e-9);
    }

    #[test]
    fn rerank_scheduler_warmup_and_budget_override_clamping() {
        let mut sched = RerankScheduler::new();
        assert!(!sched.warm_up_once());
        assert_eq!(sched.effective_latency_guard_ms(), DEFAULT_LATENCY_GUARD_MS);

        sched.set_latency_guard_override_ms(Some(1.0));
        assert_eq!(sched.effective_latency_guard_ms(), 10.0);
        sched.set_latency_guard_override_ms(Some(99_999.0));
        assert_eq!(sched.effective_latency_guard_ms(), 5000.0);
        sched.set_latency_guard_override_ms(Some(120.0));
        assert_eq!(sched.effective_latency_guard_ms(), 120.0);
        sched.set_latency_guard_override_ms(Some(f64::NAN));
        assert_eq!(sched.effective_latency_guard_ms(), DEFAULT_LATENCY_GUARD_MS);
    }

    #[test]
    fn p35_no_hope_l1_pruning_keeps_tail_unscored_and_never_promotes() {
        let fusion_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../assets-prebuilt/rerank_v2_fusion");
        let manifest_path = fusion_dir.join("rerank_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let raw = std::fs::read_to_string(&manifest_path).unwrap();
        let manifest: RerankModelManifest = serde_json::from_str(&raw).unwrap();
        let model_path = fusion_dir.join(manifest.onnx_model_file.as_deref().unwrap());
        if !model_path.is_file() {
            return;
        }
        let tok = manifest.tokenizer.as_ref().unwrap();
        let vocab_path = fusion_dir.join(&tok.file);
        let p35 = manifest.p35_unified_fusion.as_ref().unwrap();
        let lin_spec = p35.fusion_head_unified_pmi_linear.as_ref().unwrap();
        let lin_path = fusion_dir.join(&lin_spec.file);

        let lm = Arc::new(
            CharLmOnnxBackend::from_files(
                &model_path,
                manifest.sha256.as_deref(),
                &vocab_path,
                tok.sha256.as_deref(),
                manifest.max_context_tokens,
            )
            .unwrap(),
        );
        let head = Arc::new(
            P35FusionHead::from_linear_file(
                &lin_path,
                lin_spec.sha256.as_deref(),
                lin_spec.tau_iso_short,
                lin_spec.tau_ctx_short,
            )
            .unwrap(),
        );

        lm.release_cache();
        assert!(warm_up_char_lm(&lm).is_ok());
        assert_eq!(lm.cache_len(), 0, "warmup must not pollute score_cache");

        let items = vec![
            mk_cand(1, "电脑", -1.0),
            mk_cand(2, "电报", -1.5),
            mk_cand(3, "电话", -2.0),
            mk_cand(4, "电视", -2.5),
            mk_cand(5, "电线", -20.0), // L1 pruned (< -1.0 - 8.0)
        ];
        let mut sched = RerankScheduler::new();
        sched.backend = Some(lm.clone());
        sched.char_lm = Some(lm.clone());
        sched.p35_runtime = Some(P35Runtime { lm: lm.clone(), head });
        sched.latency_guard_ms = 60_000.0;
        assert!(sched.warm_up_once());
        assert_eq!(lm.cache_len(), 0);

        sched.submit(RerankRequest {
            target: InputTarget::HostEditor,
            session_id: 1,
            input_rev: 1,
            prev_word: Some("我想买".into()),
            first_pass_batch: CandidateBatch {
                target: InputTarget::HostEditor,
                session_id: 1,
                input_rev: 1,
                batch_id: 1,
                is_reranked: false,
                default_candidate_id: Some(1),
                items,
                active_display_path: vec!["dm".into(), "nc".into()],
                has_odd_tail_key: false,
                odd_tail_display: None,
            },
            first_pass_breakdowns: HashMap::new(),
        });
        let batch = sched.execute_next(InputTarget::HostEditor, 2, None).expect("rerank batch");
        assert_eq!(batch.items.last().unwrap().text, "电线", "pruned tail must remain at bottom");
        assert_eq!(
            lm.lookup_cached_masked_scores(&["电线"], Some("我想买"))[0],
            None,
            "L1-pruned candidate must skip cond_ln inference"
        );
        assert_eq!(
            lm.lookup_cached_masked_scores(&["电线"], None)[0],
            None,
            "L1-pruned candidate must skip uncond_ln inference"
        );
        assert_eq!(sched.stats_snapshot().calls, 1);
        assert_eq!(sched.stats_snapshot().applied, 1);
        sched.set_latency_guard_override_ms(Some(250.0));
        assert_eq!(sched.char_lm_backend().unwrap().1, 250.0);
    }

    #[test]
    fn dual_lru_score_cache_isolates_uncond_bucket_and_evicts_lru_only() {
        let mut cache = DualLruScoreCache::default();
        let mk = |id: i64| -> EncodedSeq { (vec![id, id + 1], vec![1, 1]) };

        // Populate 4 unconditional entries and touch #0 so #1 becomes the true LRU.
        for i in 0..4i64 {
            cache.insert(mk(i), -(i as f64) - 1.0, false);
        }
        assert_eq!(cache.get_and_touch(&mk(0), false), Some(-1.0));

        // Churn conditional bucket far past its capacity (128): uncond bucket must stay intact!
        for j in 0..(MAX_CHAR_LM_COND_CACHE_ENTRIES as i64 + 40) {
            cache.insert(mk(10_000 + j), -2.5, true);
        }
        assert_eq!(cache.cond.len(), MAX_CHAR_LM_COND_CACHE_ENTRIES);
        assert_eq!(cache.uncond.len(), 4);
        assert_eq!(cache.get_and_touch(&mk(0), false), Some(-1.0));
        assert_eq!(cache.get_and_touch(&mk(1), false), Some(-2.0));
        // Oldest conditional entry (10_000) was evicted; newest survived.
        assert_eq!(cache.get_and_touch(&mk(10_000), true), None);
        assert_eq!(
            cache.get_and_touch(&mk(10_000 + MAX_CHAR_LM_COND_CACHE_ENTRIES as i64 + 39), true),
            Some(-2.5)
        );

        // Fill uncond bucket past its cap (192) after touching mk(0): mk(0) survives, mk(2) is evicted.
        cache.get_and_touch(&mk(0), false);
        cache.get_and_touch(&mk(1), false);
        for i in 4..(MAX_CHAR_LM_UNCOND_CACHE_ENTRIES as i64 + 1) {
            cache.insert(mk(i), -3.0, false);
        }
        assert_eq!(cache.uncond.len(), MAX_CHAR_LM_UNCOND_CACHE_ENTRIES);
        assert_eq!(cache.get_and_touch(&mk(0), false), Some(-1.0));
        assert_eq!(cache.get_and_touch(&mk(2), false), None);

        // Empty prev_word Some("") maps to uncond bucket (is_cond == false).
        assert!(!Some("").is_some_and(|s| !s.is_empty()));
        assert!(Some("你好").is_some_and(|s| !s.is_empty()));

        cache.clear_and_shrink();
        assert_eq!(cache.len(), 0);
    }
}
