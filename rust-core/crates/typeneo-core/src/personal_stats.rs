//! Multi-commit per-`WordSeg` 3-second rollback queue & personal statistics tracker.
//!
//! Enforces P0 invariants (`typeneo_wave_0_p0.md` §3.1 `CommitRollbackTxn` & G-3):
//! - Per-commit independent 3s maturity timer (`ROLLBACK_WINDOW_MS = 3_000`).
//! - `(commit_id, seg_idx)` deduplication for rollback penalties and bigram revocations.
//! - Bigram dependency revocation & accurate `prev_word` restoration on rollback.
//! - G-3 non-tail edit/insert protection (e.g. `"小河，"` double backspace): aborts penalty
//!   eligibility AND cancels positive learning + touch EMA for affected segments without
//!   promoting them into `staging` or `unigrams`.

use crate::engine::{
    BackspaceOutcome, CandidateItem, RangeConfidence, Utf16Range, WordSeg, WriteResult,
    ROLLBACK_WINDOW_MS, SOURCE_APPS, SOURCE_CONTACTS, SOURCE_CORE, SOURCE_EXT,
};
use crate::touch_model::TouchModel;
use crate::user_dict::UserDict;
use std::collections::{HashMap, HashSet};

pub const MAX_PENDING_COMMITS: usize = 64;

const TRUSTED_DICT_SOURCE_MASK: u32 = SOURCE_CORE | SOURCE_EXT | SOURCE_CONTACTS | SOURCE_APPS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentEligibility {
    Staged,
    CancelledPositive,
    RolledBack,
}

#[derive(Debug, Clone)]
pub struct CommittedSeg {
    pub seg: WordSeg,
    pub eligibility: SegmentEligibility,
    pub penalty_applied: bool,
    pub incoming_bigram: Option<(String, String)>,
    pub bigram_revoked: bool,
}

#[derive(Debug, Clone)]
pub struct PendingCommitRecord {
    pub commit_id: u64,
    pub input_rev: u64,
    pub batch_id: u64,
    pub candidate: CandidateItem,
    pub final_result: Option<WriteResult>,
    pub range_confidence: RangeConfidence,
    pub written_range: Option<Utf16Range>,
    pub committed_ts_ms: u64,
    pub prev_word_before: Option<String>,
    pub segments: Vec<CommittedSeg>,
    pub learning_flushed: bool,
}

#[derive(Debug, Default)]
pub struct RollbackQueue {
    records: HashMap<u64, PendingCommitRecord>,
    order: Vec<u64>,
    penalized_seg_keys: HashSet<(u64, u32)>,
    revoked_bigram_keys: HashSet<(u64, u32)>,
}

impl RollbackQueue {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_pending(
        &mut self,
        commit_id: u64,
        input_rev: u64,
        batch_id: u64,
        candidate: CandidateItem,
        prev_word_before: Option<String>,
    ) {
        let mut prev_text = prev_word_before.clone().filter(|s| !s.is_empty());
        let segments = candidate
            .word_segments
            .iter()
            .map(|ws| {
                let incoming_bigram = prev_text.as_ref().map(|p| (p.clone(), ws.text.clone()));
                prev_text = Some(ws.text.clone());
                CommittedSeg {
                    seg: ws.clone(),
                    eligibility: SegmentEligibility::Staged,
                    penalty_applied: false,
                    incoming_bigram,
                    bigram_revoked: false,
                }
            })
            .collect();

        self.records.insert(
            commit_id,
            PendingCommitRecord {
                commit_id,
                input_rev,
                batch_id,
                candidate,
                final_result: None,
                range_confidence: RangeConfidence::Unknown,
                written_range: None,
                committed_ts_ms: 0,
                prev_word_before,
                segments,
                learning_flushed: false,
            },
        );
    }

    pub fn get(&self, commit_id: u64) -> Option<&PendingCommitRecord> {
        self.records.get(&commit_id)
    }

    pub fn get_mut(&mut self, commit_id: u64) -> Option<&mut PendingCommitRecord> {
        self.records.get_mut(&commit_id)
    }

    pub fn push_committed(&mut self, commit_id: u64) {
        self.order.push(commit_id);
        while self.order.len() > MAX_PENDING_COMMITS {
            let evicted = self.order.remove(0);
            if let Some(rec) = self.records.get(&evicted) {
                if rec.learning_flushed {
                    self.records.remove(&evicted);
                }
            }
        }
    }

    pub fn queue_ids(&self) -> &[u64] {
        &self.order
    }

    pub fn reconcile_single(
        &mut self,
        commit_id: u64,
        verified_range: Option<Utf16Range>,
        upgrade_prior_optimistic: bool,
    ) {
        let Some(vr) = verified_range else {
            if let Some(rec) = self.records.get_mut(&commit_id) {
                if rec.range_confidence == RangeConfidence::Optimistic {
                    rec.range_confidence = RangeConfidence::Unknown;
                }
            }
            return;
        };
        if upgrade_prior_optimistic {
            self.reconcile_up_to(commit_id, Some(vr));
            return;
        }
        if let Some(rec) = self.records.get_mut(&commit_id) {
            if rec.range_confidence == RangeConfidence::Optimistic {
                if rec.written_range == Some(vr) {
                    rec.range_confidence = RangeConfidence::Verified;
                } else {
                    rec.range_confidence = RangeConfidence::Unknown;
                }
            }
        }
    }

    pub fn reconcile_up_to(&mut self, up_to_commit_id: u64, verified_range: Option<Utf16Range>) {
        let candidates: Vec<u64> = self
            .order
            .iter()
            .copied()
            .filter(|&cid| cid <= up_to_commit_id)
            .collect();
        let Some(vr) = verified_range else {
            for cid in candidates {
                if let Some(rec) = self.records.get_mut(&cid) {
                    if rec.range_confidence == RangeConfidence::Optimistic {
                        rec.range_confidence = RangeConfidence::Unknown;
                    }
                }
            }
            return;
        };

        let mut expected_end = vr.end;
        let mut tail_broken = false;
        let mut upgraded = Vec::new();
        let mut downgraded = Vec::new();

        for cid in candidates.into_iter().rev() {
            let Some(rec) = self.records.get(&cid) else {
                continue;
            };
            if rec.range_confidence != RangeConfidence::Optimistic {
                if !upgraded.is_empty() {
                    break;
                }
                continue;
            }
            if tail_broken {
                downgraded.push(cid);
                continue;
            }
            match rec.written_range {
                Some(wr) if wr.end == expected_end => {
                    upgraded.push(cid);
                    expected_end = wr.start;
                }
                _ => {
                    tail_broken = true;
                    downgraded.push(cid);
                }
            }
        }

        for cid in upgraded {
            if let Some(rec) = self.records.get_mut(&cid) {
                rec.range_confidence = RangeConfidence::Verified;
            }
        }
        for cid in downgraded {
            if let Some(rec) = self.records.get_mut(&cid) {
                rec.range_confidence = RangeConfidence::Unknown;
            }
        }
    }

    /// Processes a backspace deletion range against all pending matured-eligible commits.
    ///
    /// Returns `(BackspaceOutcome, Option<Option<String>>)` where the second element is
    /// `Some(restored_prev_word)` if any segment was rolled back and `prev_word` should be updated.
    pub fn on_backspace_progress(
        &mut self,
        deleted_range: Utf16Range,
        is_contiguous_suffix_from_tail: bool,
        monotonic_ts_ms: u64,
        user_dict: &mut UserDict,
        touch_model: &mut TouchModel,
    ) -> (BackspaceOutcome, Option<Option<String>>) {
        self.on_backspace_progress_with_policy(
            deleted_range,
            is_contiguous_suffix_from_tail,
            monotonic_ts_ms,
            user_dict,
            touch_model,
            true,
        )
    }

    /// Policy-aware variant of `on_backspace_progress`.
    /// When `allow_learn == false` (incognito), segment eligibility, touch sample cancellation,
    /// and `prev_word` restoration still run, but `user_dict` is never mutated and
    /// `penalized_any` stays `false`.
    pub fn on_backspace_progress_with_policy(
        &mut self,
        deleted_range: Utf16Range,
        is_contiguous_suffix_from_tail: bool,
        monotonic_ts_ms: u64,
        user_dict: &mut UserDict,
        touch_model: &mut TouchModel,
        allow_learn: bool,
    ) -> (BackspaceOutcome, Option<Option<String>>) {
        let mut rolled_back_words = 0u32;
        let mut cancelled_positive_words = 0u32;
        let mut penalized_any = false;
        let mut any_rolled_back = false;

        let ids = self.order.clone();
        for cid in ids.into_iter().rev() {
            let Some(rec) = self.records.get_mut(&cid) else {
                continue;
            };
            if rec.final_result != Some(WriteResult::Committed)
                || monotonic_ts_ms.saturating_sub(rec.committed_ts_ms) > ROLLBACK_WINDOW_MS
            {
                continue;
            }
            if rec.learning_flushed {
                continue;
            }
            if rec.range_confidence == RangeConfidence::Unknown {
                continue;
            }
            for cs in &mut rec.segments {
                let Some(hr) = cs.seg.host_utf16_range else {
                    continue;
                };
                let overlaps = deleted_range.start < hr.end && deleted_range.end > hr.start;
                if !overlaps {
                    continue;
                }
                let seg_key = (cid, cs.seg.seg_idx);
                if is_contiguous_suffix_from_tail {
                    if cs.eligibility == SegmentEligibility::Staged {
                        cancelled_positive_words += 1;
                        touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                    }
                    if deleted_range.start <= hr.start
                        && cs.eligibility != SegmentEligibility::RolledBack
                    {
                        cs.eligibility = SegmentEligibility::RolledBack;
                        touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                        rolled_back_words += 1;
                        any_rolled_back = true;
                        if allow_learn {
                            // Deduplicate penalty by (commit_id, seg_idx).
                            if self.penalized_seg_keys.insert(seg_key) && !cs.penalty_applied {
                                cs.penalty_applied = true;
                                user_dict.record_penalty(&cs.seg.text);
                                penalized_any = true;
                            }
                            // Deduplicate dependent bigram revocation by (commit_id, seg_idx).
                            if self.revoked_bigram_keys.insert(seg_key) && !cs.bigram_revoked {
                                cs.bigram_revoked = true;
                                if let Some((ref prev, ref curr)) = cs.incoming_bigram {
                                    user_dict.revoke_bigram_once(prev, curr);
                                }
                            }
                        }
                    } else if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                    }
                } else {
                    // G-3: Non-tail edit/insert (e.g. "小河，" double backspace)
                    // Aborts penalty eligibility AND cancels positive learning & touch EMA.
                    if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                        touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                        cancelled_positive_words += 1;
                    }
                }
            }
        }

        let restored = if any_rolled_back {
            Some(self.compute_surviving_prev_word())
        } else {
            None
        };

        (
            BackspaceOutcome {
                rolled_back_words,
                cancelled_positive_words,
                penalized_any,
            },
            restored,
        )
    }

    /// G-3: External edit/insert cancels positive learning & touch EMA for affected/pending
    /// staged segments without applying any penalty.
    pub fn on_external_edit_or_insert(
        &mut self,
        _affected_range: Utf16Range,
        touch_model: &mut TouchModel,
    ) {
        let ids = self.order.clone();
        for cid in ids {
            if let Some(rec) = self.records.get_mut(&cid) {
                if rec.learning_flushed {
                    continue;
                }
                touch_model.cancel_commit(cid);
                for cs in &mut rec.segments {
                    if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                    }
                }
            }
        }
    }

    /// Cancels all staged positive learning & touch EMA on policy tightening.
    pub fn cancel_unflushed_learning(
        &mut self,
        touch_model: &mut TouchModel,
        cancel_positive: bool,
    ) {
        let ids = self.order.clone();
        for cid in ids {
            if let Some(rec) = self.records.get_mut(&cid) {
                if !rec.learning_flushed {
                    touch_model.cancel_commit(cid);
                    if cancel_positive {
                        for cs in &mut rec.segments {
                            if cs.eligibility == SegmentEligibility::Staged {
                                cs.eligibility = SegmentEligibility::CancelledPositive;
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn abort_all(&mut self, touch_model: &mut TouchModel) {
        for cid in self.order.drain(..) {
            touch_model.cancel_commit(cid);
        }
    }

    /// Computes the accurate surviving `prev_word` across remaining commits after rollback.
    pub fn compute_surviving_prev_word(&self) -> Option<String> {
        for &cid in self.order.iter().rev() {
            let Some(rec) = self.records.get(&cid) else {
                continue;
            };
            if rec.final_result != Some(WriteResult::Committed) {
                continue;
            }
            for cs in rec.segments.iter().rev() {
                if cs.eligibility != SegmentEligibility::RolledBack {
                    return Some(cs.seg.text.clone());
                }
            }
            if let Some(ref pw) = rec.prev_word_before {
                return Some(pw.clone());
            }
        }
        None
    }

    /// Flushes matured (`>= ROLLBACK_WINDOW_MS`) commits into `UserDict`.
    ///
    /// - Known lexicon words (`CORE`/`EXT`/`CONTACTS`/`APPS`) update `unigrams` once matured.
    /// - Pure `USER`/OOV words enter the `staging` observation pool and promote to `unigrams`
    ///   only after `>= 2` independent commits!
    /// - Consecutive surviving segments record cross-word/cross-commit bigrams (revocable on rollback).
    /// - Returns `true` if at least one `Staged` segment wrote into `user_dict` (when `allow_learn == true`).
    pub fn flush_matured(
        &mut self,
        user_dict: &mut UserDict,
        allow_learn: bool,
        monotonic_ts_ms: u64,
        force_all: bool,
    ) -> bool {
        let mut wrote_any = false;
        for &cid in &self.order {
            let Some(rec) = self.records.get_mut(&cid) else {
                continue;
            };
            if rec.learning_flushed || rec.final_result != Some(WriteResult::Committed) {
                continue;
            }
            if !force_all && monotonic_ts_ms.saturating_sub(rec.committed_ts_ms) < ROLLBACK_WINDOW_MS
            {
                continue;
            }
            rec.learning_flushed = true;
            if !allow_learn {
                continue;
            }
            for cs in &rec.segments {
                if cs.eligibility != SegmentEligibility::Staged {
                    continue;
                }
                let is_known_dict = (cs.seg.source_flags & TRUSTED_DICT_SOURCE_MASK) != 0;
                if is_known_dict {
                    user_dict.record_unigram(
                        &cs.seg.text,
                        &cs.seg.code,
                        cs.seg.source_flags,
                        cs.seg.allowed_flows,
                    );
                    wrote_any = true;
                } else {
                    user_dict.observe_staging_word(
                        &cs.seg.text,
                        &cs.seg.code,
                        cid,
                        cs.seg.source_flags,
                        cs.seg.allowed_flows,
                        monotonic_ts_ms,
                    );
                    wrote_any = true;
                }
                if !cs.bigram_revoked {
                    if let Some((ref prev, ref curr)) = cs.incoming_bigram {
                        user_dict.record_bigram(
                            prev,
                            curr,
                            cs.seg.source_flags,
                            cs.seg.allowed_flows,
                        );
                        wrote_any = true;
                    }
                }
            }
        }
        wrote_any
    }
}
