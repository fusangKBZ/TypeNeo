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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UserDictSnapshot {
    pub schema_version: u32,
    pub rust_gen: u64,
    #[serde(default)]
    pub last_decay_ts_ms: u64,
    pub unigrams: Vec<UserEntrySnapshot>,
    pub bigrams: Vec<UserEntrySnapshot>,
    pub staging: Vec<StagingRecord>,
    pub penalties: BTreeMap<String, u32>,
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
    pub last_decay_ts_ms: u64,
    pub rust_gen: u64,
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
            last_decay_ts_ms: 0,
            rust_gen: 1,
        }
    }
}

impl UserDict {
    pub fn new() -> Self {
        Self::default()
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
        let entry = self
            .unigrams
            .entry(word.to_string())
            .or_insert_with(|| UserEntryItem {
                key: word.to_string(),
                code: code.to_string(),
                freq: 0,
                source_flags: sf_in,
                allowed_flows: af_in,
            });
        if entry.code.is_empty() && !code.is_empty() {
            entry.code = code.to_string();
        }
        let (sf, af) = merge_masks(entry.source_flags, entry.allowed_flows, sf_in, af_in);
        entry.source_flags = sf;
        entry.allowed_flows = af;
        entry.freq = entry.freq.saturating_add(1);

        let w = self.unigram_weights.entry(word.to_string()).or_insert(0.0);
        *w += 1.0;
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

        if rec.commit_ids.len() >= PROMOTION_COMMIT_THRESHOLD {
            let promoted = self.staging.remove(word).unwrap();
            let count = promoted.commit_ids.len() as u32;
            self.unigrams.insert(
                promoted.key.clone(),
                UserEntryItem {
                    key: promoted.key.clone(),
                    code: promoted.code,
                    freq: count,
                    source_flags: promoted.source_flags,
                    allowed_flows: sanitize_flows(promoted.source_flags, promoted.allowed_flows),
                },
            );
            self.unigram_weights.insert(promoted.key, count as f64);
            return true;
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

        Self::decay_map(&mut self.unigrams, &mut self.unigram_weights, factor);
        Self::decay_map(&mut self.bigrams, &mut self.bigram_weights, factor);
    }

    fn decay_map(
        entries: &mut BTreeMap<String, UserEntryItem>,
        weights: &mut BTreeMap<String, f64>,
        factor: f64,
    ) {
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
        for k in to_remove {
            entries.remove(&k);
            weights.remove(&k);
        }
    }

    pub fn add_manual_word(&mut self, word: String, code: Option<String>) -> bool {
        if word.trim().is_empty() {
            return false;
        }
        self.unigrams.insert(
            word.clone(),
            UserEntryItem {
                key: word.clone(),
                code: code.unwrap_or_default(),
                freq: 1,
                source_flags: SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD,
            },
        );
        self.unigram_weights.insert(word, 1.0);
        true
    }

    pub fn delete_unigram(&mut self, word: &str) {
        self.unigrams.remove(word);
        self.unigram_weights.remove(word);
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
            last_decay_ts_ms: self.last_decay_ts_ms,
            unigrams,
            bigrams,
            staging: self.staging.values().cloned().collect(),
            penalties: self.penalties.clone(),
        }
    }

    pub fn to_snapshot_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.to_snapshot()).map_err(|e| format!("serialize UserDict: {e}"))
    }

    pub fn from_snapshot(snap: UserDictSnapshot) -> Self {
        let mut d = Self {
            rust_gen: snap.rust_gen,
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
                }
                *self.unigram_weights.entry(k.clone()).or_insert(0.0) += other_w;
            } else {
                let mut cloned = e.clone();
                cloned.allowed_flows = sanitize_flows(cloned.source_flags, cloned.allowed_flows);
                self.unigrams.insert(k.clone(), cloned);
                self.unigram_weights.insert(k.clone(), other_w);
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
        self.unigrams
            .values()
            .filter(|e| e.code == code)
            .map(|e| (e.key.clone(), 0.0, e.source_flags, e.allowed_flows))
            .collect()
    }

    fn has_user_prefix(&self, prefix: &str) -> bool {
        self.unigrams
            .values()
            .any(|e| !e.code.is_empty() && e.code.starts_with(prefix))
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
