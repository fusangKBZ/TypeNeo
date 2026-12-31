//! Personal dictionary (`UserDict`) with:
//! - Independent confirmation staging pool (`>= 2` separate commits promote to user unigrams),
//! - Exponential frequency decay with fractional weight retention,
//! - Strict `source_flags` bitwise OR (union) & `allowed_flows` bitwise AND (intersection,
//!   always preserving `LOCAL_ONLY` when `SOURCE_CONTACTS` is present),
//! - Clean versioned JSON snapshot serialization for `.tnbak` export/restore.

use crate::decoder::PersonalLookup;
use crate::engine::{
    UserEntryItem, UserEntryPage, FLOW_LOCAL_DECODE, FLOW_OFFLINE_ASR_HOTWORD, SOURCE_CONTACTS,
    SOURCE_USER,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Number of independent commits required to promote a staged word into `unigrams`.
pub const PROMOTION_COMMIT_THRESHOLD: usize = 2;

/// Maximum number of records retained in `UserDict::staging` (oldest `last_ts_ms` evicted first).
pub const MAX_STAGING_ENTRIES: usize = 512;

/// Default exponential decay half-life (30 days in milliseconds).
pub const DEFAULT_DECAY_HALF_LIFE_MS: u64 = 30 * 24 * 3600 * 1000;

/// Minimum decayed weight before an entry is pruned.
pub const DECAY_PRUNE_THRESHOLD: f64 = 0.25;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserEntrySnapshot {
    pub key: String,
    pub code: String,
    pub freq: u32,
    #[serde(default)]
    pub weight_bits: Option<u64>,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StagingRecord {
    pub key: String,
    pub code: String,
    pub commit_ids: Vec<u64>,
    pub source_flags: u32,
    pub allowed_flows: u32,
    pub last_ts_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImportedExtWordSnapshot {
    pub word: String,
    pub code: String,
    pub freq_score_ln: f32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UserDictSnapshot {
    pub schema_version: u32,
    pub rust_gen: u64,
    #[serde(default)]
    pub active_restore_id: Option<String>,
    #[serde(default)]
    pub last_decay_ts_ms: u64,
    pub unigrams: Vec<UserEntrySnapshot>,
    pub bigrams: Vec<UserEntrySnapshot>,
    pub staging: Vec<StagingRecord>,
    pub penalties: BTreeMap<String, u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imported_ext_words: Vec<ImportedExtWordSnapshot>,
}

fn sanitize_flows(source_flags: u32, allowed_flows: u32) -> u32 {
    if source_flags & SOURCE_CONTACTS != 0 {
        allowed_flows & FLOW_LOCAL_DECODE
    } else {
        allowed_flows
    }
}

fn merge_masks(sf_a: u32, af_a: u32, sf_b: u32, af_b: u32) -> (u32, u32) {
    let sf = sf_a | sf_b;
    let af = sanitize_flows(sf, af_a & af_b);
    (sf, af)
}

#[derive(Debug, Clone)]
pub struct UserDict {
    pub unigrams: BTreeMap<String, UserEntryItem>,
    pub bigrams: BTreeMap<String, UserEntryItem>,
    pub staging: BTreeMap<String, StagingRecord>,
    pub penalties: BTreeMap<String, u32>,
    unigram_weights: BTreeMap<String, f64>,
    bigram_weights: BTreeMap<String, f64>,
    code_to_words: BTreeMap<String, Vec<String>>,
    pub last_decay_ts_ms: u64,
    pub rust_gen: u64,
    pub active_restore_id: Option<String>,
}

impl Default for UserDict {
    fn default() -> Self {
        Self {
            unigrams: BTreeMap::new(),
            bigrams: BTreeMap::new(),
            staging: BTreeMap::new(),
            penalties: BTreeMap::new(),
            unigram_weights: BTreeMap::new(),
            bigram_weights: BTreeMap::new(),
            code_to_words: BTreeMap::new(),
            last_decay_ts_ms: 0,
            rust_gen: 1,
            active_restore_id: None,
        }
    }
}

impl UserDict {
    pub fn new() -> Self {
        Self::default()
    }

    fn index_word(&mut self, code: &str, word: &str) {
        if code.is_empty() || word.is_empty() {
            return;
        }
        let words = self.code_to_words.entry(code.to_string()).or_default();
        if !words.iter().any(|w| w == word) {
            words.push(word.to_string());
        }
    }

    fn unindex_word(&mut self, code: &str, word: &str) {
        if code.is_empty() {
            return;
        }
        let mut remove_key = false;
        if let Some(words) = self.code_to_words.get_mut(code) {
            words.retain(|w| w != word);
            remove_key = words.is_empty();
        }
        if remove_key {
            self.code_to_words.remove(code);
        }
    }

    /// Directly records/increments a trusted unigram entry (manual add or matured known lexicon word).
    pub fn record_unigram(
        &mut self,
        word: &str,
        code: &str,
        source_flags: u32,
        allowed_flows: u32,
    ) {
        if word.trim().is_empty() {
            return;
        }
        let sf_in = source_flags | SOURCE_USER;
        let af_in = sanitize_flows(sf_in, allowed_flows);
        let mut needs_index = false;
        let entry = self
            .unigrams
            .entry(word.to_string())
            .or_insert_with(|| {
                needs_index = !code.is_empty();
                UserEntryItem {
                    key: word.to_string(),
                    code: code.to_string(),
                    freq: 0,
                    source_flags: sf_in,
                    allowed_flows: af_in,
                }
            });
        if entry.code.is_empty() && !code.is_empty() {
            entry.code = code.to_string();
            needs_index = true;
        }
        let (sf, af) = merge_masks(entry.source_flags, entry.allowed_flows, sf_in, af_in);
        entry.source_flags = sf;
        entry.allowed_flows = af;
        entry.freq = entry.freq.saturating_add(1);

        let w = self.unigram_weights.entry(word.to_string()).or_insert(0.0);
        *w += 1.0;

        if needs_index {
            self.index_word(code, word);
        }
    }

    /// Records an independent commit observation in the staging pool.
    ///
    /// - Duplicate `commit_id`s are ignored (never double-counted).
    /// - Merges `source_flags` via OR and `allowed_flows` via AND (preserving `LOCAL_ONLY`).
    /// - When a word accumulates `>= PROMOTION_COMMIT_THRESHOLD` (2) independent commits,
    ///   it is removed from `staging` and promoted into `unigrams`. Returns `true` if promoted.
    pub fn observe_staging_word(
        &mut self,
        word: &str,
        code: &str,
        commit_id: u64,
        source_flags: u32,
        allowed_flows: u32,
        ts_ms: u64,
    ) -> bool {
        if word.trim().is_empty() {
            return false;
        }
        let sf_in = source_flags | SOURCE_USER;
        let af_in = sanitize_flows(sf_in, allowed_flows);

        // If already promoted to unigrams, merge masks & increment frequency directly.
        if self.unigrams.contains_key(word) {
            self.record_unigram(word, code, sf_in, af_in);
            return false;
        }

        let rec = self
            .staging
            .entry(word.to_string())
            .or_insert_with(|| StagingRecord {
                key: word.to_string(),
                code: code.to_string(),
                commit_ids: Vec::new(),
                source_flags: sf_in,
                allowed_flows: af_in,
                last_ts_ms: ts_ms,
            });
        if rec.code.is_empty() && !code.is_empty() {
            rec.code = code.to_string();
        }
        let (sf, af) = merge_masks(rec.source_flags, rec.allowed_flows, sf_in, af_in);
        rec.source_flags = sf;
        rec.allowed_flows = af;
        if ts_ms > rec.last_ts_ms {
            rec.last_ts_ms = ts_ms;
        }
        if !rec.commit_ids.contains(&commit_id) {
            rec.commit_ids.push(commit_id);
        }

        let should_promote = rec.commit_ids.len() >= PROMOTION_COMMIT_THRESHOLD;
        if should_promote {
            let promoted = self.staging.remove(word).unwrap();
            let count = promoted.commit_ids.len() as u32;
            let promoted_code = promoted.code.clone();
            let promoted_key = promoted.key.clone();
            self.unigrams.insert(
                promoted_key.clone(),
                UserEntryItem {
                    key: promoted_key.clone(),
                    code: promoted.code,
                    freq: count,
                    source_flags: promoted.source_flags,
                    allowed_flows: sanitize_flows(promoted.source_flags, promoted.allowed_flows),
                },
            );
            self.unigram_weights.insert(promoted_key.clone(), count as f64);
            self.index_word(&promoted_code, &promoted_key);
            return true;
        }
        while self.staging.len() > MAX_STAGING_ENTRIES {
            let oldest_key = self
                .staging
                .iter()
                .filter(|(k, _)| k.as_str() != word)
                .min_by_key(|(_, v)| v.last_ts_ms)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest_key {
                self.staging.remove(&k);
            } else {
                break;
            }
        }
        false
    }

    pub fn record_bigram(
        &mut self,
        prev: &str,
        curr: &str,
        source_flags: u32,
        allowed_flows: u32,
    ) {
        if prev.is_empty() || curr.is_empty() {
            return;
        }
        let key = format!("{prev}→{curr}");
        let sf_in = source_flags | SOURCE_USER;
        let af_in = sanitize_flows(sf_in, allowed_flows);
        let entry = self.bigrams.entry(key.clone()).or_insert_with(|| UserEntryItem {
            key: key.clone(),
            code: String::new(),
            freq: 0,
            source_flags: sf_in,
            allowed_flows: af_in,
        });
        let (sf, af) = merge_masks(entry.source_flags, entry.allowed_flows, sf_in, af_in);
        entry.source_flags = sf;
        entry.allowed_flows = af;
        entry.freq = entry.freq.saturating_add(1);

        let w = self.bigram_weights.entry(key).or_insert(0.0);
        *w += 1.0;
    }

    pub fn seed_bigram(&mut self, prev: &str, curr: &str, freq: u32) {
        if prev.is_empty() || curr.is_empty() || freq == 0 {
            return;
        }
        let key = format!("{prev}→{curr}");
        self.bigrams.insert(
            key.clone(),
            UserEntryItem {
                key: key.clone(),
                code: String::new(),
                freq,
                source_flags: SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE,
            },
        );
        self.bigram_weights.insert(key, freq as f64);
    }

    /// Revokes one occurrence of a bigram (used on cross-commit rollback).
    pub fn revoke_bigram_once(&mut self, prev: &str, curr: &str) -> bool {
        let key = format!("{prev}→{curr}");
        let remove = if let Some(e) = self.bigrams.get_mut(&key) {
            e.freq = e.freq.saturating_sub(1);
            if let Some(w) = self.bigram_weights.get_mut(&key) {
                *w = (*w - 1.0).max(0.0);
            }
            e.freq == 0
        } else {
            return false;
        };
        if remove {
            self.bigrams.remove(&key);
            self.bigram_weights.remove(&key);
        }
        true
    }

    pub fn record_penalty(&mut self, word: &str) {
        if !word.is_empty() {
            *self.penalties.entry(word.to_string()).or_insert(0) += 1;
        }
    }

    /// Applies exponential decay `w <- w * 2^(-dt / half_life_ms)` across unigrams & bigrams.
    /// Entries whose decayed weight falls below `DECAY_PRUNE_THRESHOLD` are pruned.
    pub fn apply_exponential_decay(&mut self, now_ts_ms: u64, half_life_ms: u64) {
        if half_life_ms == 0 {
            return;
        }
        if self.last_decay_ts_ms == 0 {
            self.last_decay_ts_ms = now_ts_ms;
            return;
        }
        if now_ts_ms <= self.last_decay_ts_ms {
            return;
        }
        let elapsed_ms = now_ts_ms - self.last_decay_ts_ms;
        let factor = 2.0_f64.powf(-(elapsed_ms as f64) / (half_life_ms as f64));
        self.last_decay_ts_ms = now_ts_ms;

        let removed_unigrams =
            Self::decay_map(&mut self.unigrams, &mut self.unigram_weights, factor);
        for (code, word) in removed_unigrams {
            self.unindex_word(&code, &word);
        }
        Self::decay_map(&mut self.bigrams, &mut self.bigram_weights, factor);
    }

    fn decay_map(
        entries: &mut BTreeMap<String, UserEntryItem>,
        weights: &mut BTreeMap<String, f64>,
        factor: f64,
    ) -> Vec<(String, String)> {
        let mut to_remove = Vec::new();
        for (k, e) in entries.iter_mut() {
            let w = weights.entry(k.clone()).or_insert(e.freq as f64);
            *w *= factor;
            if *w < DECAY_PRUNE_THRESHOLD {
                to_remove.push(k.clone());
            } else {
                e.freq = (*w).round().max(1.0) as u32;
            }
        }
        let mut removed = Vec::with_capacity(to_remove.len());
        for k in to_remove {
            weights.remove(&k);
            if let Some(entry) = entries.remove(&k) {
                removed.push((entry.code, entry.key));
            }
        }
        removed
    }

    pub fn add_manual_word(&mut self, word: String, code: Option<String>) -> bool {
        if word.trim().is_empty() {
            return false;
        }
        let new_code = code.unwrap_or_default();
        if let Some(old_entry) = self.unigrams.get(&word) {
            if old_entry.code != new_code {
                let old_code = old_entry.code.clone();
                self.unindex_word(&old_code, &word);
            }
        }
        self.unigrams.insert(
            word.clone(),
            UserEntryItem {
                key: word.clone(),
                code: new_code.clone(),
                freq: 1,
                source_flags: SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD,
            },
        );
        self.unigram_weights.insert(word.clone(), 1.0);
        self.index_word(&new_code, &word);
        true
    }

    pub fn delete_unigram(&mut self, word: &str) {
        if let Some(removed) = self.unigrams.remove(word) {
            self.unindex_word(&removed.code, word);
        }
        self.unigram_weights.remove(word);
        // Cascade-remove any user bigrams referencing `word` as prev or next.
        let to_remove: Vec<String> = self
            .bigrams
            .keys()
            .filter(|k| match k.split_once('→') {
                Some((prev, next)) => prev == word || next == word,
                None => false,
            })
            .cloned()
            .collect();
        for key in to_remove {
            self.bigrams.remove(&key);
            self.bigram_weights.remove(&key);
        }
        self.bigram_weights.retain(|k, _| match k.split_once('→') {
            Some((prev, next)) => prev != word && next != word,
            None => true,
        });
    }

    pub fn delete_bigram(&mut self, key: &str) {
        self.bigrams.remove(key);
        self.bigram_weights.remove(key);
    }

    pub fn delete_staging(&mut self, word: &str) {
        self.staging.remove(word);
    }

    pub fn clear_staging(&mut self) {
        self.staging.clear();
    }

    pub fn clear_all(&mut self) {
        self.unigrams.clear();
        self.bigrams.clear();
        self.staging.clear();
        self.penalties.clear();
        self.unigram_weights.clear();
        self.bigram_weights.clear();
        self.code_to_words.clear();
    }

    pub fn list_unigrams(&self, offset: u32, limit: u32) -> UserEntryPage {
        paginate_map(&self.unigrams, offset, limit)
    }

    pub fn list_bigrams(&self, offset: u32, limit: u32) -> UserEntryPage {
        paginate_map(&self.bigrams, offset, limit)
    }

    pub fn list_staging(&self, offset: u32, limit: u32) -> UserEntryPage {
        let total_count = self.staging.len() as u32;
        let items = self
            .staging
            .values()
            .skip(offset as usize)
            .take(limit as usize)
            .map(|r| UserEntryItem {
                key: r.key.clone(),
                code: r.code.clone(),
                freq: r.commit_ids.len() as u32,
                source_flags: r.source_flags,
                allowed_flows: r.allowed_flows,
            })
            .collect();
        UserEntryPage { total_count, items }
    }

    pub fn to_snapshot(&self) -> UserDictSnapshot {
        self.to_snapshot_with_ext(Vec::new())
    }

    pub fn to_snapshot_with_ext(
        &self,
        imported_ext_words: Vec<ImportedExtWordSnapshot>,
    ) -> UserDictSnapshot {
        let unigrams = self
            .unigrams
            .values()
            .map(|e| UserEntrySnapshot {
                key: e.key.clone(),
                code: e.code.clone(),
                freq: e.freq,
                weight_bits: self.unigram_weights.get(&e.key).map(|w| w.to_bits()),
                source_flags: e.source_flags,
                allowed_flows: sanitize_flows(e.source_flags, e.allowed_flows),
            })
            .collect();
        let bigrams = self
            .bigrams
            .values()
            .map(|e| UserEntrySnapshot {
                key: e.key.clone(),
                code: e.code.clone(),
                freq: e.freq,
                weight_bits: self.bigram_weights.get(&e.key).map(|w| w.to_bits()),
                source_flags: e.source_flags,
                allowed_flows: sanitize_flows(e.source_flags, e.allowed_flows),
            })
            .collect();
        UserDictSnapshot {
            schema_version: 1,
            rust_gen: self.rust_gen,
            active_restore_id: self.active_restore_id.clone(),
            last_decay_ts_ms: self.last_decay_ts_ms,
            unigrams,
            bigrams,
            staging: self.staging.values().cloned().collect(),
            penalties: self.penalties.clone(),
            imported_ext_words,
        }
    }

    pub fn to_snapshot_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.to_snapshot()).map_err(|e| format!("serialize UserDict: {e}"))
    }

    pub fn to_snapshot_json_with_ext(
        &self,
        imported_ext_words: Vec<ImportedExtWordSnapshot>,
    ) -> Result<String, String> {
        serde_json::to_string(&self.to_snapshot_with_ext(imported_ext_words))
            .map_err(|e| format!("serialize UserDict: {e}"))
    }

    pub fn from_snapshot(snap: UserDictSnapshot) -> Self {
        let mut d = Self {
            rust_gen: snap.rust_gen,
            active_restore_id: snap.active_restore_id,
            last_decay_ts_ms: snap.last_decay_ts_ms,
            penalties: snap.penalties,
            ..Self::default()
        };
        for e in snap.unigrams {
            let af = sanitize_flows(e.source_flags, e.allowed_flows);
            let w = e
                .weight_bits
                .map(f64::from_bits)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(e.freq as f64);
            if let Some(old) = d.unigrams.get(&e.key) {
                if old.code != e.code {
                    let old_code = old.code.clone();
                    d.unindex_word(&old_code, &e.key);
                }
            }
            d.index_word(&e.code, &e.key);
            d.unigram_weights.insert(e.key.clone(), w);
            d.unigrams.insert(
                e.key.clone(),
                UserEntryItem {
                    key: e.key,
                    code: e.code,
                    freq: e.freq,
                    source_flags: e.source_flags,
                    allowed_flows: af,
                },
            );
        }
        for e in snap.bigrams {
            let af = sanitize_flows(e.source_flags, e.allowed_flows);
            let w = e
                .weight_bits
                .map(f64::from_bits)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(e.freq as f64);
            d.bigram_weights.insert(e.key.clone(), w);
            d.bigrams.insert(
                e.key.clone(),
                UserEntryItem {
                    key: e.key,
                    code: e.code,
                    freq: e.freq,
                    source_flags: e.source_flags,
                    allowed_flows: af,
                },
            );
        }
        for mut s in snap.staging {
            s.allowed_flows = sanitize_flows(s.source_flags, s.allowed_flows);
            d.staging.insert(s.key.clone(), s);
        }
        d
    }

    pub fn from_snapshot_json(json: &str) -> Result<Self, String> {
        let snap: UserDictSnapshot =
            serde_json::from_str(json).map_err(|e| format!("invalid UserDict JSON: {e}"))?;
        if snap.schema_version != 1 {
            return Err(format!("unsupported UserDict schema_version: {}", snap.schema_version));
        }
        Ok(Self::from_snapshot(snap))
    }

    /// Merges `other` into `self` with `source_flags` union and `allowed_flows` intersection.
    pub fn merge_from(&mut self, other: &UserDict) {
        for (k, e) in &other.unigrams {
            let other_w = other
                .unigram_weights
                .get(k)
                .copied()
                .unwrap_or(e.freq as f64);
            let mut newly_indexed_code: Option<String> = None;
            if let Some(cur) = self.unigrams.get_mut(k) {
                cur.freq = cur.freq.saturating_add(e.freq);
                let (sf, af) = merge_masks(
                    cur.source_flags,
                    cur.allowed_flows,
                    e.source_flags,
                    e.allowed_flows,
                );
                cur.source_flags = sf;
                cur.allowed_flows = af;
                if cur.code.is_empty() && !e.code.is_empty() {
                    cur.code = e.code.clone();
                    newly_indexed_code = Some(e.code.clone());
                }
                *self.unigram_weights.entry(k.clone()).or_insert(0.0) += other_w;
            } else {
                let mut cloned = e.clone();
                cloned.allowed_flows = sanitize_flows(cloned.source_flags, cloned.allowed_flows);
                if !cloned.code.is_empty() {
                    newly_indexed_code = Some(cloned.code.clone());
                }
                self.unigrams.insert(k.clone(), cloned);
                self.unigram_weights.insert(k.clone(), other_w);
            }
            if let Some(code) = newly_indexed_code {
                self.index_word(&code, k);
            }
        }
        for (k, e) in &other.bigrams {
            let other_w = other
                .bigram_weights
                .get(k)
                .copied()
                .unwrap_or(e.freq as f64);
            if let Some(cur) = self.bigrams.get_mut(k) {
                cur.freq = cur.freq.saturating_add(e.freq);
                let (sf, af) = merge_masks(
                    cur.source_flags,
                    cur.allowed_flows,
                    e.source_flags,
                    e.allowed_flows,
                );
                cur.source_flags = sf;
                cur.allowed_flows = af;
                *self.bigram_weights.entry(k.clone()).or_insert(0.0) += other_w;
            } else {
                let mut cloned = e.clone();
                cloned.allowed_flows = sanitize_flows(cloned.source_flags, cloned.allowed_flows);
                self.bigrams.insert(k.clone(), cloned);
                self.bigram_weights.insert(k.clone(), other_w);
            }
        }
        for s in other.staging.values() {
            for &cid in &s.commit_ids {
                self.observe_staging_word(&s.key, &s.code, cid, s.source_flags, s.allowed_flows, s.last_ts_ms);
            }
        }
        for (k, &p) in &other.penalties {
            *self.penalties.entry(k.clone()).or_insert(0) += p;
        }
        self.last_decay_ts_ms = self.last_decay_ts_ms.max(other.last_decay_ts_ms);
    }

    pub fn unigram_weight(&self, word: &str) -> f64 {
        self.unigram_weights
            .get(word)
            .copied()
            .unwrap_or_else(|| self.unigrams.get(word).map(|e| e.freq as f64).unwrap_or(0.0))
    }

    pub fn bigram_weight(&self, prev: &str, curr: &str) -> f64 {
        let key = format!("{prev}→{curr}");
        self.bigram_weights
            .get(&key)
            .copied()
            .unwrap_or_else(|| self.bigrams.get(&key).map(|e| e.freq as f64).unwrap_or(0.0))
    }

    /// Returns `(next_word, weight)` pairs for all personal bigrams starting with `"{prev}→"`.
    pub fn bigrams_after(&self, prev: &str) -> Vec<(String, f64)> {
        if prev.is_empty() {
            return Vec::new();
        }
        let prefix = format!("{prev}→");
        let mut out = Vec::new();
        for (k, e) in self.bigrams.range(prefix.clone()..) {
            let Some(next) = k.strip_prefix(&prefix) else {
                break;
            };
            if !next.is_empty() {
                let w = self.bigram_weights.get(k).copied().unwrap_or(e.freq as f64);
                if w > 0.0 {
                    out.push((next.to_string(), w));
                }
            }
        }
        out
    }

    /// Returns `(word, source_flags, allowed_flows, unigram_weight)` for user unigrams starting with `prefix`
    /// and strictly longer than `prefix` (bounded to `limit` items sorted by weight descending).
    pub fn prefix_continuations(&self, prefix: &str, limit: usize) -> Vec<(String, u32, u32, f64)> {
        if prefix.is_empty() || limit == 0 {
            return Vec::new();
        }
        let prefix_chars = prefix.chars().count();
        let mut out = Vec::new();
        for (word, e) in self.unigrams.range(prefix.to_string()..) {
            if !word.starts_with(prefix) {
                break;
            }
            let total_chars = word.chars().count();
            if total_chars > prefix_chars && total_chars <= 4 {
                let w = self
                    .unigram_weights
                    .get(word)
                    .copied()
                    .unwrap_or(e.freq as f64);
                if w > 0.0 {
                    let suffix = word[prefix.len()..].to_string();
                    out.push((suffix, e.source_flags, e.allowed_flows, w));
                }
            }
        }
        out.sort_by(|a, b| b.3.total_cmp(&a.3));
        out.truncate(limit);
        out
    }
}

impl PersonalLookup for UserDict {
    fn unigram_freq(&self, word: &str) -> f64 {
        self.unigram_weight(word)
    }

    fn bigram_freq(&self, prev: &str, curr: &str) -> f64 {
        self.bigram_weight(prev, curr)
    }

    fn penalty_count(&self, word: &str) -> f64 {
        self.penalties.get(word).copied().unwrap_or(0) as f64
    }

    fn user_words_for_code(&self, code: &str) -> Vec<(String, f32, u32, u32)> {
        let Some(words) = self.code_to_words.get(code) else {
            return Vec::new();
        };
        words
            .iter()
            .filter_map(|w| {
                let e = self.unigrams.get(w)?;
                Some((e.key.clone(), 0.0, e.source_flags, e.allowed_flows))
            })
            .collect()
    }

    fn has_user_prefix(&self, prefix: &str) -> bool {
        if prefix.is_empty() {
            return !self.code_to_words.is_empty();
        }
        self.code_to_words
            .range::<str, _>((std::ops::Bound::Included(prefix), std::ops::Bound::Unbounded))
            .next()
            .map(|(k, _)| k.starts_with(prefix))
            .unwrap_or(false)
    }
}

fn paginate_map(
    map: &BTreeMap<String, UserEntryItem>,
    offset: u32,
    limit: u32,
) -> UserEntryPage {
    let total_count = map.len() as u32;
    let items = map
        .values()
        .skip(offset as usize)
        .take(limit as usize)
        .cloned()
        .collect();
    UserEntryPage { total_count, items }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delete_unigram_cascades_associated_bigrams_only() {
        let mut dict = UserDict::default();
        assert!(dict.add_manual_word("保密".into(), Some("bcmi".into())));
        assert!(dict.add_manual_word("工作".into(), Some("gszo".into())));
        assert!(dict.add_manual_word("今天".into(), Some("jmtm".into())));
        dict.seed_bigram("保密", "工作", 3);
        dict.seed_bigram("今天", "保密", 2);
        dict.seed_bigram("今天", "工作", 4);
        dict.seed_bigram("保密局", "保密工作", 1);

        dict.delete_unigram("保密");

        assert!(dict.unigram_weight("保密") == 0.0);
        assert!(dict.unigram_weight("工作") > 0.0);
        assert!(dict.unigram_weight("今天") > 0.0);
        assert!(dict.bigram_weight("保密", "工作") == 0.0);
        assert!(dict.bigram_weight("今天", "保密") == 0.0);
        assert!(!dict.bigrams.contains_key("保密→工作"));
        assert!(!dict.bigrams.contains_key("今天→保密"));
        // Unrelated bigrams (including substring-only matches) MUST remain intact.
        assert_eq!(dict.bigram_weight("今天", "工作"), 4.0);
        assert_eq!(dict.bigram_weight("保密局", "保密工作"), 1.0);
        assert!(dict.bigrams.contains_key("今天→工作"));
        assert!(dict.bigrams.contains_key("保密局→保密工作"));
    }
}
