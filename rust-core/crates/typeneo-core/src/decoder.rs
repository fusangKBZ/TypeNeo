//! Real Lattice + Beam Search L1 decoder implementing P0 unified natural-log (`ln`) scoring:
//!
//! `Score(W, S | T, C) = alpha * touch_ln + beta * ngram_ln + gamma * neural_ln + UserBonus(W, S, w_prev) + ExtBonus(W)`
//!
//! Key P0 invariants enforced here:
//! - No `/m` long-sentence dilution in `UserBonus`.
//! - Per-syllable unigram bonus: `syl(w_k) * min(u_max, a * ln(1 + f_uni))`.
//! - Learned-word-gated long-word integrity bias: `I[f_uni > 0 && syl >= 3] * delta_len_ge3`.
//! - Cross-commit `w_prev` bigram bonus (`k0 = 1` when `w_prev` present else `2`), sentence-capped at `B_max`.
//! - Independent penalty capped at `P_max`; unseen bonus is strictly `0.0`.
//! - Strict `default_candidate_id` full-coverage invariant (`None` when no valid full-coverage Chinese path or single soft key).
//! - `TNENW1` English whitelist secondary branch never pollutes full Chinese default; may cover odd-tail `[0, N)` on explicit pick.
//! - Top-8 full-coverage-only rerank pool boundary isolation (`apply_rerank_scores`).

use crate::engine::{
    CandidateItem, KeyInput, KeyRange, SessionConfig, SlotRange, Utf16Range, WordSeg,
    FLOW_LOCAL_DECODE, SOURCE_CORE,
};
use crate::overlay_trie::{merge_entry_masks, sanitize_entry_flows, OverlayTrie};
use crate::tngm_lm::TngmLm;
use crate::touch_model::{TouchModel, TouchSceneKey};
use crate::xiaohe_table::{
    display_pinyin, enumerate_valid_syllables_for_key_pair, key_index_for_key_id,
    letters_for_key_id,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

pub const BEAM_WIDTH: usize = 32;
pub const MAX_WORD_SYLS: usize = 16;
pub const MAX_EDGES_PER_SPAN: usize = 16;
pub const MAX_LOCKED_EDGES_PER_SPAN: usize = 200;
pub const MAX_CANDIDATES: usize = 48;
pub const MAX_LOCKED_CANDIDATES: usize = 160;
pub const RERANK_POOL_TOP_K: usize = 8;

/// Scoring weights aligned with `contracts/asset_manifest.schema.json` (`scoring_reference`).
#[derive(Debug, Clone, Deserialize)]
pub struct ScoringWeights {
    #[serde(default = "default_one")]
    pub alpha_touch: f64,
    #[serde(default = "default_one")]
    pub beta_ngram: f64,
    #[serde(default)]
    pub gamma_neural: f64,
    #[serde(default = "default_u_a")]
    pub user_unigram_scale_a: f64,
    #[serde(default = "default_u_max")]
    pub user_unigram_per_syl_cap_u_max: f64,
    #[serde(default = "default_delta_len")]
    pub user_long_word_bonus_ge3: f64,
    #[serde(default = "default_true")]
    pub user_long_word_bonus_requires_learned: bool,
    #[serde(default = "default_b_scale")]
    pub user_bigram_scale_b: f64,
    #[serde(default = "default_b_max")]
    pub user_bigram_sentence_cap_b_max: f64,
    #[serde(default = "default_c_scale")]
    pub penalty_scale_c: f64,
    #[serde(default = "default_p_max")]
    pub penalty_cap_p_max: f64,
    #[serde(default = "default_ext_cap")]
    pub ext_bonus_sentence_cap: f64,
    #[serde(default)]
    pub unseen_bonus_value: f64,
}

fn default_one() -> f64 { 1.0 }
fn default_u_a() -> f64 { 0.4 }
fn default_u_max() -> f64 { 0.6 }
fn default_delta_len() -> f64 { 0.35 }
fn default_true() -> bool { true }
fn default_b_scale() -> f64 { 0.8 }
fn default_b_max() -> f64 { 2.5 }
fn default_c_scale() -> f64 { 0.5 }
fn default_p_max() -> f64 { 2.0 }
fn default_ext_cap() -> f64 { 2.0 }

impl Default for ScoringWeights {
    fn default() -> Self {
        Self {
            alpha_touch: 1.0,
            beta_ngram: 1.0,
            gamma_neural: 0.0,
            user_unigram_scale_a: 0.4,
            user_unigram_per_syl_cap_u_max: 0.6,
            user_long_word_bonus_ge3: 0.35,
            user_long_word_bonus_requires_learned: true,
            user_bigram_scale_b: 0.8,
            user_bigram_sentence_cap_b_max: 2.5,
            penalty_scale_c: 0.5,
            penalty_cap_p_max: 2.0,
            ext_bonus_sentence_cap: 2.0,
            unseen_bonus_value: 0.0,
        }
    }
}

/// Exact unified-`ln` score decomposition for cross-end `< 1e-5` verification.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ScoreBreakdown {
    pub touch_ln: f64,
    pub ngram_ln: f64,
    pub neural_ln: f64,
    pub user_unigram_ln: f64,
    pub user_long_word_ln: f64,
    pub user_bigram_ln: f64,
    pub penalty_ln: f64,
    pub user_bonus_ln: f64,
    pub ext_bonus_ln: f64,
    pub total_score: f64,
}

impl ScoreBreakdown {
    pub fn recompute_total(&mut self, w: &ScoringWeights) {
        self.user_bonus_ln =
            self.user_unigram_ln + self.user_long_word_ln + self.user_bigram_ln - self.penalty_ln;
        self.total_score = w.alpha_touch * self.touch_ln
            + w.beta_ngram * self.ngram_ln
            + w.gamma_neural * self.neural_ln
            + self.user_bonus_ln
            + self.ext_bonus_ln;
    }
}

/// Lightweight read-only view of personal learning state passed into the decoder.
pub trait PersonalLookup {
    fn unigram_freq(&self, word: &str) -> f64;
    fn bigram_freq(&self, prev: &str, curr: &str) -> f64;
    fn penalty_count(&self, word: &str) -> f64;
    /// Returns dynamic user entries matching a given exact Xiaohe `code`:
    /// `(word_text, ext_bonus_ln, source_flags, allowed_flows)`.
    fn user_words_for_code(&self, code: &str) -> Vec<(String, f32, u32, u32)>;
    fn has_user_prefix(&self, prefix: &str) -> bool;
}

/// Standalone helper for exact P0 score breakdown calculation over a segmented word path.
pub fn compute_path_score_breakdown(
    words: &[(&str, u8, u32, f64)], // (text, syl_count, word_id, ext_bonus_ln)
    touch_ln: f64,
    prev_word: Option<&str>,
    prev_word_id: u32,
    lm: &TngmLm,
    personal: &dyn PersonalLookup,
    weights: &ScoringWeights,
    allow_personal_rank: bool,
    neural_ln: f64,
) -> ScoreBreakdown {
    let word_ids: Vec<u32> = words.iter().map(|w| w.2).collect();
    let ngram_ln = lm.score_sequence_ln(&[prev_word_id], &word_ids);

    let mut user_unigram_ln = 0.0f64;
    let mut user_long_word_ln = 0.0f64;
    let mut raw_bigram_ln = 0.0f64;
    let mut raw_pen = 0.0f64;
    let mut raw_ext_ln = 0.0f64;

    let mut prev_text_opt: Option<&str> = prev_word.filter(|s| !s.is_empty());

    for &(text, syl, _wid, ext_b) in words {
        raw_ext_ln += ext_b.max(0.0);
        if allow_personal_rank {
            let f_uni = personal.unigram_freq(text);
            if f_uni > 0.0 {
                let per_syl = weights
                    .user_unigram_per_syl_cap_u_max
                    .min(weights.user_unigram_scale_a * (1.0 + f_uni).ln());
                user_unigram_ln += (syl as f64) * per_syl;
                if syl >= 3 {
                    user_long_word_ln += weights.user_long_word_bonus_ge3;
                }
            } else if !weights.user_long_word_bonus_requires_learned && syl >= 3 {
                user_long_word_ln += weights.user_long_word_bonus_ge3;
            }
            if let Some(prev) = prev_text_opt {
                let f_bi = personal.bigram_freq(prev, text);
                if f_bi > 0.0 {
                    raw_bigram_ln += weights.user_bigram_scale_b * (1.0 + f_bi).ln();
                }
            }
            let pen = personal.penalty_count(text);
            if pen > 0.0 {
                raw_pen += pen;
            }
        }
        prev_text_opt = Some(text);
    }

    let user_bigram_ln = if allow_personal_rank {
        weights.user_bigram_sentence_cap_b_max.min(raw_bigram_ln)
    } else {
        weights.unseen_bonus_value
    };
    let penalty_ln = if allow_personal_rank {
        weights.penalty_scale_c * weights.penalty_cap_p_max.min(raw_pen)
    } else {
        0.0
    };
    let ext_bonus_ln = weights.ext_bonus_sentence_cap.min(raw_ext_ln);

    let mut bd = ScoreBreakdown {
        touch_ln,
        ngram_ln,
        neural_ln,
        user_unigram_ln,
        user_long_word_ln,
        user_bigram_ln,
        penalty_ln,
        user_bonus_ln: 0.0,
        ext_bonus_ln,
        total_score: 0.0,
    };
    bd.recompute_total(weights);
    bd
}

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub items: Vec<CandidateItem>,
    pub default_candidate_id: Option<u64>,
    pub active_display_path: Vec<String>,
    pub has_odd_tail_key: bool,
    pub odd_tail_display: Option<String>,
    pub breakdowns: HashMap<u64, ScoreBreakdown>,
}

#[derive(Debug, Clone)]
struct SlotOption {
    code: String,
    touch_ln: f64,
}

#[derive(Debug, Clone)]
struct LatticeEdge {
    start_slot: usize,
    end_slot: usize,
    word_id: u32,
    text: String,
    code: String,
    syllable_path: Vec<String>,
    touch_ln: f64,
    base_log_prob_ln: f64,
    ext_bonus_ln: f64,
    source_flags: u32,
    allowed_flows: u32,
}

#[derive(Debug, Clone)]
struct BeamWord {
    slot_range: SlotRange,
    text: String,
    code: String,
    source_flags: u32,
    allowed_flows: u32,
}

#[derive(Debug, Clone)]
struct BeamState {
    history_ids: Vec<u32>,
    prev_word_text: Option<String>,
    words: Vec<BeamWord>,
    syllable_path: Vec<String>,
    touch_ln: f64,
    ngram_ln: f64,
    user_unigram_ln: f64,
    user_long_word_ln: f64,
    raw_bigram_ln: f64,
    raw_penalty: f64,
    raw_ext_ln: f64,
    source_flags: u32,
    allowed_flows: u32,
    total_score: f64,
    initialized_masks: bool,
}

impl BeamState {
    fn breakdown(&self, w: &ScoringWeights) -> ScoreBreakdown {
        let user_bigram_ln = w.user_bigram_sentence_cap_b_max.min(self.raw_bigram_ln);
        let penalty_ln = w.penalty_scale_c * w.penalty_cap_p_max.min(self.raw_penalty);
        let ext_bonus_ln = w.ext_bonus_sentence_cap.min(self.raw_ext_ln);
        let mut bd = ScoreBreakdown {
            touch_ln: self.touch_ln,
            ngram_ln: self.ngram_ln,
            neural_ln: 0.0,
            user_unigram_ln: self.user_unigram_ln,
            user_long_word_ln: self.user_long_word_ln,
            user_bigram_ln,
            penalty_ln,
            user_bonus_ln: 0.0,
            ext_bonus_ln,
            total_score: 0.0,
        };
        bd.recompute_total(w);
        bd
    }

    fn visible_text(&self) -> String {
        let mut out = String::new();
        for w in &self.words {
            out.push_str(&w.text);
        }
        out
    }

    fn build_word_segments(&self) -> Vec<WordSeg> {
        let mut utf16_cursor = 0u32;
        self.words
            .iter()
            .enumerate()
            .map(|(idx, bw)| {
                let len = bw.text.encode_utf16().count() as u32;
                let seg = WordSeg {
                    seg_idx: idx as u32,
                    slot_range: bw.slot_range,
                    cand_utf16_range: Utf16Range {
                        start: utf16_cursor,
                        end: utf16_cursor + len,
                    },
                    host_utf16_range: None,
                    text: bw.text.clone(),
                    code: bw.code.clone(),
                    source_flags: bw.source_flags,
                    allowed_flows: bw.allowed_flows,
                };
                utf16_cursor += len;
                seg
            })
            .collect()
    }
}

fn key_label(k: &KeyInput) -> String {
    match k {
        KeyInput::SoftKeyTouch { key_id, .. } => key_id.to_ascii_uppercase(),
        KeyInput::PhysicalKey { ch, .. } => ch.to_ascii_lowercase(),
    }
}

fn encode_keys_to_14key_seq(layout: crate::xiaohe_table::LayoutId, keys: &[KeyInput]) -> Option<Vec<u8>> {
    let mut seq = Vec::with_capacity(keys.len());
    for k in keys {
        match k {
            KeyInput::SoftKeyTouch { key_id, .. } => {
                seq.push(key_index_for_key_id(layout, key_id)?);
            }
            KeyInput::PhysicalKey { ch, .. } => {
                let c = ch.chars().next()?;
                seq.push(key_index_for_key_id(layout, &c.to_string())?);
            }
        }
    }
    Some(seq)
}

fn edge_satisfies_pins(
    start_slot: usize,
    text: &str,
    pinned_chars: &std::collections::BTreeMap<u32, String>,
) -> bool {
    if pinned_chars.is_empty() {
        return true;
    }
    let chars: Vec<char> = text.chars().collect();
    for (i, ch) in chars.iter().enumerate() {
        let slot = (start_slot + i) as u32;
        if let Some(pin) = pinned_chars.get(&slot) {
            if ch.to_string() != *pin {
                return false;
            }
        }
    }
    true
}

/// Real Lattice + Beam Search decoder (beam width = 32).
#[allow(clippy::too_many_arguments)]
pub fn decode_beam(
    keys: &[KeyInput],
    config: &SessionConfig,
    locked_syllables: &std::collections::BTreeMap<u32, String>,
    pinned_chars: &std::collections::BTreeMap<u32, String>,
    prev_word: Option<&str>,
    overlay: &OverlayTrie,
    lm: &TngmLm,
    touch_model: &TouchModel,
    personal: &dyn PersonalLookup,
    weights: &ScoringWeights,
) -> DecodeOutput {
    let total_keys = keys.len();
    let full_zh_keys = (total_keys / 2) * 2;
    let num_slots = full_zh_keys / 2;
    let has_odd_tail_key = total_keys % 2 == 1;
    let odd_tail_display = if has_odd_tail_key {
        keys.last().map(key_label)
    } else {
        None
    };

    let scene = TouchSceneKey {
        layout_id: config.layout_id,
        hand_mode: config.hand_mode,
        keyboard_width_px: config.keyboard_width_px,
    };

    // 1. Enumerate valid Xiaohe syllable options per slot (pruned to canonical 410 table + locks).
    let mut slot_options: Vec<Vec<SlotOption>> = Vec::with_capacity(num_slots);
    for slot in 0..num_slots {
        let k1 = &keys[slot * 2];
        let k2 = &keys[slot * 2 + 1];
        let valid_codes = enumerate_valid_syllables_for_key_pair(
            config.layout_id,
            &key_label(k1),
            &key_label(k2),
        );
        let lock = locked_syllables.get(&(slot as u32)).map(String::as_str);
        let mut opts = Vec::new();
        for code in valid_codes {
            if let Some(lk) = lock {
                if code != lk {
                    continue;
                }
            }
            let b = code.as_bytes();
            let c1 = b[0] as char;
            let c2 = b[1] as char;
            let lp1 = touch_model.touch_log_prob_f64(scene, k1, c1);
            let lp2 = touch_model.touch_log_prob_f64(scene, k2, c2);
            let touch_ln = lp1 + lp2;
            if touch_ln.is_finite() {
                opts.push(SlotOption { code, touch_ln });
            }
        }
        opts.sort_by(|a, b| b.touch_ln.total_cmp(&a.touch_ln));
        slot_options.push(opts);
    }

    // 2. Build lattice edges grouped by start_slot via Trie-pruned DFS over syllable options.
    let mut locked_prefix_len: usize = 0;
    while locked_prefix_len < num_slots
        && locked_syllables.contains_key(&(locked_prefix_len as u32))
    {
        locked_prefix_len += 1;
    }

    let mut edges_by_start: Vec<Vec<LatticeEdge>> = vec![Vec::new(); num_slots];
    if num_slots > 0 {
        for start in 0..num_slots {
            let max_end = (start + MAX_WORD_SYLS).min(num_slots);
            let mut code_buf = String::with_capacity((max_end - start) * 2);
            let mut syl_buf: Vec<String> = Vec::with_capacity(max_end - start);

            #[allow(clippy::too_many_arguments)]
            fn expand(
                pos: usize,
                start: usize,
                max_end: usize,
                touch_sum: f64,
                code_buf: &mut String,
                syl_buf: &mut Vec<String>,
                slot_options: &[Vec<SlotOption>],
                locked_syllables: &std::collections::BTreeMap<u32, String>,
                config: &SessionConfig,
                pinned_chars: &std::collections::BTreeMap<u32, String>,
                overlay: &OverlayTrie,
                personal: &dyn PersonalLookup,
                out_edges: &mut Vec<LatticeEdge>,
            ) {
                if pos >= max_end {
                    return;
                }
                for opt in &slot_options[pos] {
                    let prev_len = code_buf.len();
                    code_buf.push_str(&opt.code);
                    syl_buf.push(opt.code.clone());
                    let new_touch = touch_sum + opt.touch_ln;

                    let has_core_or_shard = overlay.has_prefix(code_buf, config.readable_source_mask);
                    let has_user = (config.readable_source_mask & crate::engine::SOURCE_USER != 0)
                        && personal.has_user_prefix(code_buf);

                    if has_core_or_shard || has_user {
                        let user_words = if config.readable_source_mask & crate::engine::SOURCE_USER != 0 {
                            personal.user_words_for_code(code_buf)
                        } else {
                            Vec::new()
                        };
                        let entries = overlay.lookup_merged(
                            code_buf,
                            config.readable_source_mask,
                            &user_words,
                        );
                        let end_slot = pos + 1;
                        let mut span_edges = Vec::new();
                        for e in entries {
                            if !edge_satisfies_pins(start, &e.text, pinned_chars) {
                                continue;
                            }
                            if e.text.chars().count() != (end_slot - start) {
                                continue;
                            }
                            span_edges.push(LatticeEdge {
                                start_slot: start,
                                end_slot,
                                word_id: e.word_id,
                                text: e.text,
                                code: code_buf.clone(),
                                syllable_path: syl_buf.clone(),
                                touch_ln: new_touch,
                                base_log_prob_ln: e.base_log_prob_ln as f64,
                                ext_bonus_ln: e.ext_bonus_ln as f64,
                                source_flags: e.source_flags,
                                allowed_flows: e.allowed_flows,
                            });
                        }
                        if !span_edges.is_empty() {
                            span_edges.sort_by(|a, b| {
                                (b.base_log_prob_ln + b.ext_bonus_ln)
                                    .total_cmp(&(a.base_log_prob_ln + a.ext_bonus_ln))
                            });
                            let span_all_locked =
                                (start..end_slot).all(|sl| locked_syllables.contains_key(&(sl as u32)));
                            let edge_cap = if span_all_locked {
                                MAX_LOCKED_EDGES_PER_SPAN
                            } else {
                                MAX_EDGES_PER_SPAN
                            };
                            span_edges.truncate(edge_cap);
                            out_edges.extend(span_edges);
                        }

                        // Continue deeper along valid Trie prefix.
                        expand(
                            pos + 1,
                            start,
                            max_end,
                            new_touch,
                            code_buf,
                            syl_buf,
                            slot_options,
                            locked_syllables,
                            config,
                            pinned_chars,
                            overlay,
                            personal,
                            out_edges,
                        );
                    }

                    code_buf.truncate(prev_len);
                    syl_buf.pop();
                }
            }

            let mut out_edges = Vec::new();
            expand(
                start,
                start,
                max_end,
                0.0,
                &mut code_buf,
                &mut syl_buf,
                &slot_options,
                locked_syllables,
                config,
                pinned_chars,
                overlay,
                personal,
                &mut out_edges,
            );
            // Make sure edges from `start` are deterministically ordered (longer spans & higher score).
            edges_by_start[start] = out_edges;
        }
    }

    // 3. Beam Search DP over slot positions 0..=num_slots
    let max_hist = (lm.order() as usize).saturating_sub(1);
    let init_prev_text = prev_word.filter(|s| !s.is_empty()).map(str::to_string);
    let init_prev_wid = init_prev_text
        .as_deref()
        .and_then(|pw| overlay.core().word_id_for_text(pw))
        .unwrap_or_else(|| lm.bos_word_id());

    let mut beams: Vec<Vec<BeamState>> = vec![Vec::new(); num_slots + 1];
    if num_slots > 0 {
        beams[0].push(BeamState {
            history_ids: vec![init_prev_wid],
            prev_word_text: init_prev_text,
            words: Vec::new(),
            syllable_path: Vec::new(),
            touch_ln: 0.0,
            ngram_ln: 0.0,
            user_unigram_ln: 0.0,
            user_long_word_ln: 0.0,
            raw_bigram_ln: 0.0,
            raw_penalty: 0.0,
            raw_ext_ln: 0.0,
            source_flags: 0,
            allowed_flows: 0x0F,
            total_score: 0.0,
            initialized_masks: false,
        });
    }

    for pos in 0..num_slots {
        if beams[pos].is_empty() {
            continue;
        }
        let current_beam = beams[pos].clone();
        for edge in &edges_by_start[pos] {
            let next_pos = edge.end_slot;
            let syl = (edge.end_slot - edge.start_slot) as u8;
            let (edge_u_bonus, edge_long_bonus, edge_pen) = if config.allow_personal_rank {
                let f_uni = personal.unigram_freq(&edge.text);
                let (u_b, l_b) = if f_uni > 0.0 {
                    let per_syl = weights
                        .user_unigram_per_syl_cap_u_max
                        .min(weights.user_unigram_scale_a * (1.0 + f_uni).ln());
                    let long_b = if syl >= 3 {
                        weights.user_long_word_bonus_ge3
                    } else {
                        0.0
                    };
                    ((syl as f64) * per_syl, long_b)
                } else if !weights.user_long_word_bonus_requires_learned && syl >= 3 {
                    (0.0, weights.user_long_word_bonus_ge3)
                } else {
                    (0.0, 0.0)
                };
                (u_b, l_b, personal.penalty_count(&edge.text))
            } else {
                (0.0, 0.0, 0.0)
            };

            for st in &current_beam {
                let step_lm_ln = lm.score_ln(&st.history_ids, edge.word_id);
                let step_bi = if config.allow_personal_rank {
                    if let Some(pw) = st.prev_word_text.as_deref() {
                        let f_bi = personal.bigram_freq(pw, &edge.text);
                        if f_bi > 0.0 {
                            weights.user_bigram_scale_b * (1.0 + f_bi).ln()
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let mut next_hist = st.history_ids.clone();
                next_hist.push(edge.word_id);
                if next_hist.len() > max_hist {
                    let excess = next_hist.len() - max_hist;
                    next_hist.drain(0..excess);
                }

                let mut next_words = st.words.clone();
                next_words.push(BeamWord {
                    slot_range: SlotRange {
                        start: edge.start_slot as u32,
                        end: edge.end_slot as u32,
                    },
                    text: edge.text.clone(),
                    code: edge.code.clone(),
                    source_flags: edge.source_flags,
                    allowed_flows: edge.allowed_flows,
                });

                let mut next_syls = st.syllable_path.clone();
                next_syls.extend_from_slice(&edge.syllable_path);

                let (sf, af) = if st.initialized_masks {
                    merge_entry_masks(
                        st.source_flags,
                        st.allowed_flows,
                        edge.source_flags,
                        edge.allowed_flows,
                    )
                } else {
                    (
                        edge.source_flags,
                        sanitize_entry_flows(edge.source_flags, edge.allowed_flows),
                    )
                };

                let touch_ln = st.touch_ln + edge.touch_ln;
                let ngram_ln = st.ngram_ln + step_lm_ln;
                let user_unigram_ln = st.user_unigram_ln + edge_u_bonus;
                let user_long_word_ln = st.user_long_word_ln + edge_long_bonus;
                let raw_bigram_ln = st.raw_bigram_ln + step_bi;
                let raw_penalty = st.raw_penalty + edge_pen;
                let raw_ext_ln = st.raw_ext_ln + edge.ext_bonus_ln.max(0.0);

                let user_bi_capped = weights.user_bigram_sentence_cap_b_max.min(raw_bigram_ln);
                let pen_capped = weights.penalty_scale_c * weights.penalty_cap_p_max.min(raw_penalty);
                let ext_capped = weights.ext_bonus_sentence_cap.min(raw_ext_ln);
                let total_score = weights.alpha_touch * touch_ln
                    + weights.beta_ngram * ngram_ln
                    + user_unigram_ln
                    + user_long_word_ln
                    + user_bi_capped
                    - pen_capped
                    + ext_capped;

                beams[next_pos].push(BeamState {
                    history_ids: next_hist,
                    prev_word_text: Some(edge.text.clone()),
                    words: next_words,
                    syllable_path: next_syls,
                    touch_ln,
                    ngram_ln,
                    user_unigram_ln,
                    user_long_word_ln,
                    raw_bigram_ln,
                    raw_penalty,
                    raw_ext_ln,
                    source_flags: sf,
                    allowed_flows: af,
                    total_score,
                    initialized_masks: true,
                });
            }
        }

        // Prune beam at next slot positions only after all expansions into `pos` complete —
        // since edges strictly advance `next_pos > pos`, prune `beams[pos + 1]` before moving on.
        if pos + 1 <= num_slots {
            beams[pos + 1].sort_by(|a, b| {
                b.total_score
                    .total_cmp(&a.total_score)
                    .then_with(|| a.words.len().cmp(&b.words.len()))
            });
            // Keep beam diversity by deduplicating identical (visible_text, history_ids) pairs.
            let mut seen_key: HashSet<(String, Vec<u32>)> = HashSet::new();
            beams[pos + 1].retain(|st| seen_key.insert((st.visible_text(), st.history_ids.clone())));
            beams[pos + 1].truncate(BEAM_WIDTH);
        }
    }

    // 4. Collect candidates and deduplicate strictly by (visible_text, consumed_keys),
    //    folding alternate pronunciation paths into `alt_paths` and merging bitmasks!
    let mut items: Vec<CandidateItem> = Vec::new();
    let mut breakdowns: HashMap<u64, ScoreBreakdown> = HashMap::new();
    let mut dedup_idx: HashMap<(String, u32), usize> = HashMap::new();
    let mut next_cand_id = 1u64;

    let mut push_state = |st: &BeamState, consumed_end: u32, is_full: bool| {
        let text = st.visible_text();
        let key = (text.clone(), consumed_end);
        let bd = st.breakdown(weights);
        if let Some(&idx) = dedup_idx.get(&key) {
            let existing = &mut items[idx];
            let (sf, af) = merge_entry_masks(
                existing.source_flags,
                existing.allowed_flows,
                st.source_flags,
                st.allowed_flows,
            );
            existing.source_flags = sf;
            existing.allowed_flows = af;
            if bd.total_score as f32 > existing.score {
                let old_path = std::mem::replace(&mut existing.syllable_path, st.syllable_path.clone());
                if old_path != existing.syllable_path && !existing.alt_paths.contains(&old_path) {
                    existing.alt_paths.push(old_path);
                }
                existing.score = bd.total_score as f32;
                existing.word_segments = st.build_word_segments();
                breakdowns.insert(existing.candidate_id, bd);
            } else if st.syllable_path != existing.syllable_path
                && !existing.alt_paths.contains(&st.syllable_path)
            {
                existing.alt_paths.push(st.syllable_path.clone());
            }
            return;
        }
        let cid = next_cand_id;
        next_cand_id += 1;
        dedup_idx.insert(key, items.len());
        items.push(CandidateItem {
            candidate_id: cid,
            text,
            syllable_path: st.syllable_path.clone(),
            alt_paths: Vec::new(),
            consumed_keys: KeyRange {
                start: 0,
                end: consumed_end,
            },
            word_segments: st.build_word_segments(),
            is_full_coverage: is_full,
            is_en_whitelist: false,
            source_flags: st.source_flags,
            allowed_flows: st.allowed_flows,
            score: bd.total_score as f32,
        });
        breakdowns.insert(cid, bd);
    };

    if num_slots > 0 {
        for st in &beams[num_slots] {
            push_state(st, full_zh_keys as u32, true);
        }
        // Prefix candidates from longest to shortest (partial coverage, NEVER default).
        for pos in (1..num_slots).rev() {
            for st in beams[pos].iter().take(8) {
                push_state(st, (pos * 2) as u32, false);
            }
        }
    }

    // 4b. When user has locked a prefix (including single-slot lock or mid-syllable lock),
    // directly query ALL exact dictionary entries for the locked prefix (and single chars for slot 0)
    // so beam pruning never drops valid multi-char prefix words (e.g. "悬浮" when locking "xuan fu")
    // or rare single-char candidates.
    let mut locked_prefix_texts: HashSet<String> = HashSet::new();
    let mut locked_prefix_items: Vec<CandidateItem> = Vec::new();
    let mut locked_single_items: Vec<CandidateItem> = Vec::new();
    if locked_prefix_len > 0 {
        let locked_syl_vec: Vec<String> = (0..locked_prefix_len)
            .filter_map(|i| locked_syllables.get(&(i as u32)).cloned())
            .collect();
        let locked_code: String = locked_syl_vec.concat();
        let locked_consumed = (locked_prefix_len * 2) as u32;
        let locked_is_full = locked_prefix_len == num_slots;
        let user_words = if config.readable_source_mask & crate::engine::SOURCE_USER != 0 {
            personal.user_words_for_code(&locked_code)
        } else {
            Vec::new()
        };
        let mut exact_entries =
            overlay.lookup_merged(&locked_code, config.readable_source_mask, &user_words);
        exact_entries.sort_by(|a, b| {
            let ua = if config.allow_personal_rank {
                personal.unigram_freq(&a.text)
            } else {
                0.0
            };
            let ub = if config.allow_personal_rank {
                personal.unigram_freq(&b.text)
            } else {
                0.0
            };
            let sa = a.base_log_prob_ln as f64
                + a.ext_bonus_ln as f64
                + if ua > 0.0 {
                    (1.0 + ua).ln() * weights.user_unigram_scale_a
                } else {
                    0.0
                };
            let sb = b.base_log_prob_ln as f64
                + b.ext_bonus_ln as f64
                + if ub > 0.0 {
                    (1.0 + ub).ln() * weights.user_unigram_scale_a
                } else {
                    0.0
                };
            sb.total_cmp(&sa)
        });
        for e in exact_entries.into_iter().take(MAX_LOCKED_CANDIDATES) {
            if !edge_satisfies_pins(0, &e.text, pinned_chars) {
                continue;
            }
            if e.text.chars().count() != locked_prefix_len {
                continue;
            }
            locked_prefix_texts.insert(e.text.clone());
            let key = (e.text.clone(), locked_consumed);
            if dedup_idx.contains_key(&key) {
                continue;
            }
            let cid = next_cand_id;
            next_cand_id += 1;
            dedup_idx.insert(key, usize::MAX);
            let sf = e.source_flags;
            let af = sanitize_entry_flows(e.source_flags, e.allowed_flows);
            let score = e.base_log_prob_ln + e.ext_bonus_ln;
            let item = CandidateItem {
                candidate_id: cid,
                text: e.text.clone(),
                syllable_path: locked_syl_vec.clone(),
                alt_paths: Vec::new(),
                consumed_keys: KeyRange {
                    start: 0,
                    end: locked_consumed,
                },
                word_segments: vec![WordSeg {
                    seg_idx: 0,
                    slot_range: SlotRange {
                        start: 0,
                        end: locked_prefix_len as u32,
                    },
                    cand_utf16_range: Utf16Range {
                        start: 0,
                        end: e.text.encode_utf16().count() as u32,
                    },
                    host_utf16_range: None,
                    text: e.text,
                    code: locked_code.clone(),
                    source_flags: sf,
                    allowed_flows: af,
                }],
                is_full_coverage: locked_is_full,
                is_en_whitelist: false,
                source_flags: sf,
                allowed_flows: af,
                score,
            };
            breakdowns.insert(
                cid,
                ScoreBreakdown {
                    ngram_ln: e.base_log_prob_ln as f64,
                    ext_bonus_ln: e.ext_bonus_ln as f64,
                    total_score: score as f64,
                    ..ScoreBreakdown::default()
                },
            );
            locked_prefix_items.push(item);
        }

        // When a multi-slot prefix is locked, also surface single-char entries for slot 0
        // so the expanded panel always offers full single-char choices for locked syllables.
        if locked_prefix_len > 1 {
            if let Some(slot0_code) = locked_syllables.get(&0) {
                let s0_user = if config.readable_source_mask & crate::engine::SOURCE_USER != 0 {
                    personal.user_words_for_code(slot0_code)
                } else {
                    Vec::new()
                };
                let mut s0_entries =
                    overlay.lookup_merged(slot0_code, config.readable_source_mask, &s0_user);
                s0_entries.sort_by(|a, b| {
                    (b.base_log_prob_ln + b.ext_bonus_ln)
                        .total_cmp(&(a.base_log_prob_ln + a.ext_bonus_ln))
                });
                for e in s0_entries.into_iter().take(120) {
                    if !edge_satisfies_pins(0, &e.text, pinned_chars) || e.text.chars().count() != 1 {
                        continue;
                    }
                    let key = (e.text.clone(), 2u32);
                    if dedup_idx.contains_key(&key) {
                        continue;
                    }
                    let cid = next_cand_id;
                    next_cand_id += 1;
                    dedup_idx.insert(key, usize::MAX);
                    let sf = e.source_flags;
                    let af = sanitize_entry_flows(e.source_flags, e.allowed_flows);
                    let score = e.base_log_prob_ln + e.ext_bonus_ln;
                    locked_single_items.push(CandidateItem {
                        candidate_id: cid,
                        text: e.text.clone(),
                        syllable_path: vec![slot0_code.clone()],
                        alt_paths: Vec::new(),
                        consumed_keys: KeyRange { start: 0, end: 2 },
                        word_segments: vec![WordSeg {
                            seg_idx: 0,
                            slot_range: SlotRange { start: 0, end: 1 },
                            cand_utf16_range: Utf16Range {
                                start: 0,
                                end: e.text.encode_utf16().count() as u32,
                            },
                            host_utf16_range: None,
                            text: e.text,
                            code: slot0_code.clone(),
                            source_flags: sf,
                            allowed_flows: af,
                        }],
                        is_full_coverage: false,
                        is_en_whitelist: false,
                        source_flags: sf,
                        allowed_flows: af,
                        score,
                    });
                }
            }
        }
    }

    // Sort Chinese candidates: full-coverage first (invariant), then longest prefix, then highest score.
    items.sort_by(|a, b| {
        b.is_full_coverage
            .cmp(&a.is_full_coverage)
            .then_with(|| b.consumed_keys.end.cmp(&a.consumed_keys.end))
            .then_with(|| b.score.total_cmp(&a.score))
    });

    if locked_prefix_len > 0 {
        let locked_consumed = (locked_prefix_len * 2) as u32;
        if locked_prefix_len < num_slots {
            // Keep top-3 full-coverage Chinese candidates first (preserves default_candidate_id at 0),
            // then immediately surface exact locked-prefix multi-char words (e.g. "悬浮" right in TopBar!),
            // then remaining beam candidates + single-char fallback candidates.
            let mut full_items = Vec::new();
            let mut existing_prefix_exact = Vec::new();
            let mut other_items = Vec::new();
            for item in items {
                if item.is_full_coverage {
                    full_items.push(item);
                } else if item.consumed_keys.end == locked_consumed
                    && locked_prefix_texts.contains(&item.text)
                {
                    existing_prefix_exact.push(item);
                } else {
                    other_items.push(item);
                }
            }
            existing_prefix_exact.extend(locked_prefix_items);
            existing_prefix_exact.sort_by(|a, b| b.score.total_cmp(&a.score));

            let mut merged = Vec::with_capacity(
                full_items.len()
                    + existing_prefix_exact.len()
                    + other_items.len()
                    + locked_single_items.len(),
            );
            let head_full_count = full_items.len().min(3);
            merged.extend(full_items.drain(0..head_full_count));
            merged.extend(existing_prefix_exact);
            merged.extend(full_items);
            merged.extend(other_items);
            merged.extend(locked_single_items);
            items = merged;
        } else {
            items.extend(locked_prefix_items);
            items.sort_by(|a, b| {
                b.is_full_coverage
                    .cmp(&a.is_full_coverage)
                    .then_with(|| b.consumed_keys.end.cmp(&a.consumed_keys.end))
                    .then_with(|| b.score.total_cmp(&a.score))
            });
        }
        items.truncate(MAX_LOCKED_CANDIDATES);
    } else {
        items.truncate(MAX_CANDIDATES);
    }

    // Default candidate invariant: MUST be full-coverage non-English Chinese, else None.
    let default_candidate_id = items
        .iter()
        .find(|c| c.is_full_coverage && !c.is_en_whitelist)
        .map(|c| c.candidate_id);

    // 5. Collect TNENW1 English whitelist secondary candidates (NEVER pollutes default_candidate_id).
    // Policy (`en_whitelist_slot2_policy`): when total_keys >= 2 and an exact hit exists,
    // pin top-scoring EN match strictly at Slot-2 (index 1) while keeping ZH Top-1 untouched.
    if config.allow_en_whitelist && total_keys >= 2 {
        if let Some(seq) = encode_keys_to_14key_seq(config.layout_id, keys) {
            let mut en_items: Vec<CandidateItem> = Vec::new();
            for en in overlay.lookup_en_whitelist(config.layout_id, &seq) {
                let physical_ok = keys.iter().zip(en.lower.chars()).all(|(k, c)| match k {
                    KeyInput::PhysicalKey { ch, .. } => {
                        ch.chars().next().map(|x| x.to_ascii_lowercase()) == Some(c)
                    }
                    KeyInput::SoftKeyTouch { .. } => {
                        if let KeyInput::SoftKeyTouch { key_id, .. } = k {
                            letters_for_key_id(config.layout_id, key_id).contains(&c)
                        } else {
                            false
                        }
                    }
                });
                if !physical_ok {
                    continue;
                }
                let cid = next_cand_id;
                next_cand_id += 1;
                en_items.push(CandidateItem {
                    candidate_id: cid,
                    text: en.display.clone(),
                    syllable_path: Vec::new(),
                    alt_paths: Vec::new(),
                    consumed_keys: KeyRange {
                        start: 0,
                        end: total_keys as u32,
                    },
                    word_segments: Vec::new(),
                    is_full_coverage: true,
                    is_en_whitelist: true,
                    source_flags: SOURCE_CORE,
                    allowed_flows: FLOW_LOCAL_DECODE,
                    score: en.freq_prior_ln,
                });
            }
            en_items.sort_by(|a, b| b.score.total_cmp(&a.score));
            if total_keys >= 2 && !en_items.is_empty() && !items.is_empty() {
                let top_en = en_items.remove(0);
                items.insert(1, top_en);
            }
            items.extend(en_items);
        }
    }

    let active_display_path = if let Some(def_id) = default_candidate_id {
        items
            .iter()
            .find(|c| c.candidate_id == def_id)
            .map(|c| {
                c.syllable_path
                    .iter()
                    .map(|code| display_pinyin(code).unwrap_or(code).to_string())
                    .collect()
            })
            .unwrap_or_default()
    } else if num_slots > 0 {
        (0..num_slots)
            .map(|slot| {
                if let Some(code) = locked_syllables.get(&(slot as u32)) {
                    display_pinyin(code).unwrap_or(code).to_string()
                } else if let Some(opt) = slot_options[slot].first() {
                    display_pinyin(&opt.code).unwrap_or(&opt.code).to_string()
                } else {
                    format!("{}{}", key_label(&keys[slot * 2]), key_label(&keys[slot * 2 + 1]))
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    DecodeOutput {
        items,
        default_candidate_id,
        active_display_path,
        has_odd_tail_key,
        odd_tail_display,
        breakdowns,
    }
}

/// Applies neural rerank scores strictly inside the Top-8 full-coverage-only Chinese candidate pool.
///
/// Pool boundary invariant (`typeneo_wave_0_p0.md` §4.1.3 & `asset_manifest.schema.json`):
/// - At most the first `RERANK_POOL_TOP_K` (8) full-coverage non-English Chinese items are eligible.
/// - Items inside the pool receive `gamma_neural * neural_ln` and reorder ONLY among those pool slots.
/// - Rank 9+ full-coverage items, partial prefixes, and English whitelist items stay in their EXACT
///   first-pass slots with untouched scores (so a negative neural log-likelihood never lets rank 9
///   jump ahead of the reranked Top-8 pool).
pub fn apply_rerank_scores(
    first_pass_items: &[CandidateItem],
    neural_scores_by_id: &HashMap<u64, f64>,
    gamma_neural: f64,
) -> Vec<CandidateItem> {
    let mut out = first_pass_items.to_vec();
    let pool_slots: Vec<usize> = out
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_full_coverage && !c.is_en_whitelist)
        .take(RERANK_POOL_TOP_K)
        .map(|(idx, _)| idx)
        .collect();

    if pool_slots.is_empty() {
        return out;
    }

    let mut reranked_pool: Vec<(usize, CandidateItem)> = pool_slots
        .iter()
        .enumerate()
        .map(|(orig_rank, &slot_idx)| {
            let mut item = out[slot_idx].clone();
            if let Some(&neural_ln) = neural_scores_by_id.get(&item.candidate_id) {
                item.score = (item.score as f64 + gamma_neural * neural_ln) as f32;
            }
            (orig_rank, item)
        })
        .collect();

    reranked_pool.sort_by(|(ra, a), (rb, b)| {
        b.score.total_cmp(&a.score).then_with(|| ra.cmp(rb))
    });

    for (&slot_idx, (_, item)) in pool_slots.iter().zip(reranked_pool.into_iter()) {
        out[slot_idx] = item;
    }
    out
}

/// Applies P3.5 unified PMI fusion scores with runtime-observable short-word gating strictly
/// inside the Top-8 full-coverage-only Chinese candidate pool.
///
/// Matches `colab-pipeline/p35_unified_pmi_fusion.py:432-447` verbatim:
/// - Sorts `0..cnt` descending by `fused_scores[i]`, tie-break descending by first-pass score,
///   then ascending by original index `i`.
/// - When `cnt >= 2 && order[0] != 0` and the first-pass Top-1 Chinese candidate has
///   `chars().count() <= 2`: keeps original order if `margin < tau_iso_short` (isolated) or
///   `margin < tau_ctx_short` (contextual).
/// - Leaves Slot-2 EN whitelist, rank 9+, and partial prefixes untouched in their exact slots.
pub fn apply_fusion_rerank_scores(
    first_pass_items: &[CandidateItem],
    fused_scores: &[f64],
    has_prev: bool,
    tau_iso_short: f64,
    tau_ctx_short: f64,
    max_pool_size: usize,
) -> Vec<CandidateItem> {
    let mut out = first_pass_items.to_vec();
    let limit = max_pool_size.clamp(1, RERANK_POOL_TOP_K);
    let pool_slots: Vec<usize> = out
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_full_coverage && !c.is_en_whitelist)
        .take(limit)
        .map(|(idx, _)| idx)
        .collect();

    let cnt = pool_slots.len();
    if cnt < 2 || fused_scores.len() != cnt {
        return out;
    }

    let orig_scores: Vec<f32> = pool_slots.iter().map(|&idx| out[idx].score).collect();
    let mut order: Vec<usize> = (0..cnt).collect();
    order.sort_by(|&a, &b| {
        fused_scores[b]
            .total_cmp(&fused_scores[a])
            .then_with(|| orig_scores[b].total_cmp(&orig_scores[a]))
            .then_with(|| a.cmp(&b))
    });

    let top1_is_short = out[pool_slots[0]].text.chars().count() <= 2;
    if order[0] != 0 {
        let margin = fused_scores[order[0]] - fused_scores[0];
        if !has_prev && top1_is_short && margin < tau_iso_short {
            return out;
        } else if has_prev && top1_is_short && margin < tau_ctx_short {
            return out;
        }
    }

    let orig_items: Vec<CandidateItem> = pool_slots.iter().map(|&idx| out[idx].clone()).collect();
    for (slot_pos, &orig_i) in order.iter().enumerate() {
        out[pool_slots[slot_pos]] = orig_items[orig_i].clone();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(id: u64, text: &str, score: f32, full: bool, en: bool) -> CandidateItem {
        CandidateItem {
            candidate_id: id,
            text: text.into(),
            syllable_path: vec![],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: if full { 4 } else { 2 } },
            word_segments: vec![],
            is_full_coverage: full,
            is_en_whitelist: en,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score,
        }
    }

    #[test]
    fn rerank_pool_strictly_isolates_top8_full_coverage_only() {
        let mut items = Vec::new();
        // 10 full-coverage Chinese candidates descending from -1.0 to -10.0
        for i in 1..=10u64 {
            items.push(mk_cand(i, &format!("c{i}"), -(i as f32), true, false));
        }
        // Plus 1 partial prefix and 1 English whitelist item
        items.push(mk_cand(11, "prefix", -0.5, false, false));
        items.push(mk_cand(12, "pdf", -0.2, true, true));

        // Give every Top-8 candidate a large negative neural log-likelihood (-20.0),
        // AND even pass a bogus positive score for rank 9 (id=9) and prefix (id=11) — MUST be ignored!
        let mut neural = HashMap::new();
        for i in 1..=8u64 {
            neural.insert(i, -20.0);
        }
        // Reverse order inside Top-8: id=8 gets -1.0, id=1 gets -20.0
        neural.insert(8, -1.0);
        neural.insert(9, 100.0);
        neural.insert(11, 100.0);
        neural.insert(12, 100.0);

        let reranked = apply_rerank_scores(&items, &neural, 1.0);
        // id=8 rises to rank 1 inside Top-8 pool
        assert_eq!(reranked[0].candidate_id, 8);
        assert!((reranked[0].score - (-9.0)).abs() < 1e-5);
        // Rank 9 & 10 stay STRICTLY at indices 8 and 9 with untouched scores,
        // even though -9.0 and -10.0 are higher than reranked pool item scores (-21.0..-27.0)!
        assert_eq!(reranked[8].candidate_id, 9);
        assert_eq!(reranked[8].score, -9.0);
        assert_eq!(reranked[9].candidate_id, 10);
        assert_eq!(reranked[9].score, -10.0);
        // Partial prefix & EN whitelist untouched
        assert_eq!(reranked[10].candidate_id, 11);
        assert_eq!(reranked[10].score, -0.5);
        assert_eq!(reranked[11].candidate_id, 12);
        assert_eq!(reranked[11].score, -0.2);
    }

    #[test]
    fn fusion_rerank_short_word_gate_and_slot2_en_preservation() {
        // Pool: ZH short top-1 ("电脑"), EN pinned at Slot-2 ("pdf"), ZH ("电报"), ZH ("电池")
        let items = vec![
            mk_cand(1, "电脑", -1.0, true, false),
            mk_cand(99, "pdf", -0.8, true, true),
            mk_cand(2, "电报", -1.2, true, false),
            mk_cand(3, "电池", -1.5, true, false),
            mk_cand(10, "prefix", -0.3, false, false),
        ];
        // Isolated short-word gate (tau_iso_short = 2.0): margin 1.5 < 2.0 keeps L1 order
        let fused_small = [0.0, 1.5, -0.5];
        let gated = apply_fusion_rerank_scores(&items, &fused_small, false, 2.0, 0.0, 8);
        assert_eq!(gated[0].text, "电脑");
        assert_eq!(gated[1].text, "pdf");
        assert_eq!(gated[2].text, "电报");
        assert_eq!(gated[4].text, "prefix");

        // Isolated short-word gate: margin 2.5 >= 2.0 allows reorder, Slot-2 EN stays pinned at index 1!
        let fused_large = [0.0, 2.5, -0.5];
        let reordered_iso = apply_fusion_rerank_scores(&items, &fused_large, false, 2.0, 0.0, 8);
        assert_eq!(reordered_iso[0].text, "电报");
        assert_eq!(reordered_iso[1].text, "pdf");
        assert_eq!(reordered_iso[2].text, "电脑");
        assert_eq!(reordered_iso[4].text, "prefix");

        // Contextual short-word gate (tau_ctx_short = 0.0): margin 0.1 >= 0.0 allows reorder
        let fused_ctx = [0.0, 0.1, -0.5];
        let reordered_ctx = apply_fusion_rerank_scores(&items, &fused_ctx, true, 2.0, 0.0, 8);
        assert_eq!(reordered_ctx[0].text, "电报");
        assert_eq!(reordered_ctx[1].text, "pdf");
        assert_eq!(reordered_ctx[2].text, "电脑");

        // Contextual short-word gate with tau_ctx_short > 0.0 gates small margin and allows >= tau
        let gated_ctx = apply_fusion_rerank_scores(&items, &fused_ctx, true, 2.0, 0.5, 8);
        assert_eq!(gated_ctx[0].text, "电脑");
        assert_eq!(gated_ctx[1].text, "pdf");
        let fused_ctx_eq = [0.0, 0.5, -0.5];
        let reordered_ctx_eq = apply_fusion_rerank_scores(&items, &fused_ctx_eq, true, 2.0, 0.5, 8);
        assert_eq!(reordered_ctx_eq[0].text, "电报");
        assert_eq!(reordered_ctx_eq[1].text, "pdf");

        // Exact boundary margin == tau_iso_short (2.0) allows reorder
        let fused_iso_eq = [0.0, 2.0, -0.5];
        let reordered_iso_eq = apply_fusion_rerank_scores(&items, &fused_iso_eq, false, 2.0, 0.0, 8);
        assert_eq!(reordered_iso_eq[0].text, "电报");

        // order[0] == 0 with short Top-1 still allows rank 2+ to reorder
        let fused_tail_swap = [1.0, 0.0, 0.5];
        let tail_swapped = apply_fusion_rerank_scores(&items, &fused_tail_swap, false, 2.0, 0.0, 8);
        assert_eq!(tail_swapped[0].text, "电脑");
        assert_eq!(tail_swapped[1].text, "pdf");
        assert_eq!(tail_swapped[2].text, "电池");
        assert_eq!(tail_swapped[3].text, "电报");

        // Long Top-1 (chars >= 3) bypasses short-word gate even with tiny margin
        let long_items = vec![
            mk_cand(1, "计算机", -1.0, true, false),
            mk_cand(99, "pdf", -0.8, true, true),
            mk_cand(2, "电脑", -1.2, true, false),
        ];
        let long_reordered = apply_fusion_rerank_scores(&long_items, &[0.0, 0.01], false, 2.0, 2.0, 8);
        assert_eq!(long_reordered[0].text, "电脑");
        assert_eq!(long_reordered[1].text, "pdf");
        assert_eq!(long_reordered[2].text, "计算机");

        // Exact fused tie breaks by first-pass score desc, then original index asc
        let tie_items = vec![
            mk_cand(1, "电脑", -1.5, true, false),
            mk_cand(2, "电报", -1.0, true, false),
            mk_cand(3, "电池", -1.5, true, false),
        ];
        let tie_out = apply_fusion_rerank_scores(&tie_items, &[1.0, 1.0, 1.0], false, 0.0, 0.0, 8);
        assert_eq!(tie_out[0].candidate_id, 2);
        assert_eq!(tie_out[1].candidate_id, 1);
        assert_eq!(tie_out[2].candidate_id, 3);

        // Mismatched fused_scores length and cnt == 1 return unchanged
        assert_eq!(apply_fusion_rerank_scores(&items, &[1.0, 2.0], false, 2.0, 0.0, 8)[0].text, "电脑");
        let one_zh = vec![mk_cand(1, "电脑", -1.0, true, false), mk_cand(99, "pdf", -0.5, true, true)];
        assert_eq!(apply_fusion_rerank_scores(&one_zh, &[1.0], false, 2.0, 0.0, 8)[0].text, "电脑");
    }

    #[test]
    fn en_whitelist_slot2_policy_pins_at_len_ge_2() {
        use std::collections::BTreeMap;
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TnenwEntry, TnenwFile, TngmFile, TngmQuantMode,
            TngmUnigram, FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::FLOW_ALL;
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::xiaohe_table_sha256;

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let words = vec![
            ("an".into(), TndatWordEntry { word_id: 3, text: "安".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("an".into(), TndatWordEntry { word_id: 4, text: "按".into(), syllable_count: 1, base_log_prob_ln: -1.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("an".into(), TndatWordEntry { word_id: 5, text: "案".into(), syllable_count: 1, base_log_prob_ln: -1.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("pd".into(), TndatWordEntry { word_id: 6, text: "牌".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("pd".into(), TndatWordEntry { word_id: 7, text: "拍".into(), syllable_count: 1, base_log_prob_ln: -1.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("pd".into(), TndatWordEntry { word_id: 8, text: "排".into(), syllable_count: 1, base_log_prob_ln: -1.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
        ];
        let tndat = CoreDict::build_tndat_file(special, words);
        let core = CoreDict::from_bytes(&tndat.encode()).unwrap();

        let en = TnenwFile::build(
            xiaohe_table_sha256(),
            vec![
                TnenwEntry {
                    display: "an".into(),
                    lower: "an".into(),
                    freq_prior_ln: -0.5,
                    min_key_len: 2,
                },
                TnenwEntry {
                    display: "pdf".into(),
                    lower: "pdf".into(),
                    freq_prior_ln: -0.4,
                    min_key_len: 3,
                },
            ],
        );
        let overlay = OverlayTrie::new(core, Some(en));
        let empty_lm = TngmLm::from_file(TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.into(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            order: 2,
            quant_mode: TngmQuantMode::F32Ln,
            vocab_size: 9,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: (0..9)
                .map(|_| TngmUnigram {
                    prob_ln: -2.0,
                    bow_ln: 0.0,
                })
                .collect(),
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        });
        let touch = TouchModel::default();
        let weights = ScoringWeights::default();
        let config = SessionConfig::default();

        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        // total_keys == 2 ("an") -> top EN hit pinned strictly at index 1 while ZH Top-1 untouched!
        let keys2 = [
            KeyInput::PhysicalKey { ch: "a".into(), monotonic_ts_ms: 1 },
            KeyInput::PhysicalKey { ch: "n".into(), monotonic_ts_ms: 2 },
        ];
        let out2 = decode_beam(
            &keys2, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &empty_lm, &touch, &NoPersonal, &weights,
        );
        assert!(out2.items.len() >= 4);
        assert!(!out2.items[0].is_en_whitelist);
        assert_eq!(out2.default_candidate_id, Some(out2.items[0].candidate_id));
        assert!(out2.items[1].is_en_whitelist, "total_keys == 2 must pin EN at index 1");
        assert_eq!(out2.items[1].text, "an");

        // total_keys == 3 ("pdf") -> "pdf" MUST be pinned strictly at index 1; ZH Top-1 untouched!
        let keys3 = [
            KeyInput::PhysicalKey { ch: "p".into(), monotonic_ts_ms: 1 },
            KeyInput::PhysicalKey { ch: "d".into(), monotonic_ts_ms: 2 },
            KeyInput::PhysicalKey { ch: "f".into(), monotonic_ts_ms: 3 },
        ];
        let out3 = decode_beam(
            &keys3, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &empty_lm, &touch, &NoPersonal, &weights,
        );
        assert!(!out3.items[0].is_en_whitelist);
        assert_eq!(out3.default_candidate_id, Some(out3.items[0].candidate_id));
        assert_eq!(out3.items[1].text, "pdf");
        assert!(out3.items[1].is_en_whitelist);

        // Multiple competing TNENW1 hits for total_keys >= 3 (soft keys): highest score pinned at Slot-2,
        // ties stay stable, remaining EN hits appended in descending score order at the tail.
        let en_multi = TnenwFile::build(
            xiaohe_table_sha256(),
            vec![
                TnenwEntry { display: "pdf".into(), lower: "pdf".into(), freq_prior_ln: -1.5, min_key_len: 3 },
                TnenwEntry { display: "peg".into(), lower: "peg".into(), freq_prior_ln: -0.3, min_key_len: 3 },
                TnenwEntry { display: "odf".into(), lower: "odf".into(), freq_prior_ln: -0.3, min_key_len: 3 },
            ],
        );
        let core_multi = CoreDict::from_bytes(&tndat.encode()).unwrap();
        let overlay_multi = OverlayTrie::new(core_multi, Some(en_multi));
        let keys3_soft = [
            KeyInput::SoftKeyTouch { key_id: "OP".into(), norm_x: 0.5, norm_y: 0.5, monotonic_ts_ms: 1 },
            KeyInput::SoftKeyTouch { key_id: "DF".into(), norm_x: 0.5, norm_y: 0.5, monotonic_ts_ms: 2 },
            KeyInput::SoftKeyTouch { key_id: "DF".into(), norm_x: 0.5, norm_y: 0.5, monotonic_ts_ms: 3 },
        ];
        // Note: "odf" matches OP+DF+DF, "pdf" matches OP+DF+DF, "peg" does NOT match DF at pos 1 ("e" is ER).
        let out_multi = decode_beam(
            &keys3_soft, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay_multi, &empty_lm, &touch, &NoPersonal, &weights,
        );
        assert!(!out_multi.items[0].is_en_whitelist);
        assert_eq!(out_multi.default_candidate_id, Some(out_multi.items[0].candidate_id));
        assert_eq!(out_multi.items[1].text, "odf", "highest-scoring physical-verified EN must win Slot-2");
        assert!(out_multi.items[1].is_en_whitelist);
        assert_eq!(out_multi.items.last().unwrap().text, "pdf", "remaining EN hit must append to tail");
        assert!(out_multi.items.last().unwrap().is_en_whitelist);
        assert!(!out_multi.items.iter().any(|c| c.text == "peg"), "non-matching EN must be filtered out");
    }

    #[test]
    fn mid_syllable_lock_surfaces_locked_prefix_words_and_full_single_chars() {
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram,
            FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::xiaohe_table_sha256;
        use crate::FLOW_ALL;
        use std::collections::BTreeMap;

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let mut next_id = 3u32;
        let mut mk = |code: &str, text: &str, syls: u8, lp: f32| -> (String, TndatWordEntry) {
            let id = next_id;
            next_id += 1;
            (
                code.to_string(),
                TndatWordEntry {
                    word_id: id,
                    text: text.to_string(),
                    syllable_count: syls,
                    base_log_prob_ln: lp,
                    source_flags: SOURCE_CORE,
                    allowed_flows: FLOW_ALL,
                },
            )
        };
        // Build synthetic dict with "xuan fu chuang" -> "悬浮窗", "xuan fu" -> "悬浮",
        // and >20 single chars for "fu" so MAX_EDGES_PER_SPAN=16 truncation is tested.
        let mut words: Vec<(String, TndatWordEntry)> = vec![
            mk("xrfuil", "悬浮窗", 3, -1.0),
            mk("xrfu", "悬浮", 2, -1.2),
            mk("xr", "选", 1, -0.5),
            mk("xr", "悬", 1, -0.8),
            mk("il", "窗", 1, -0.6),
        ];
        // Add 22 single-char entries for "fu"
        for (idx, ch) in "浮夫父福富府复副付负服妇附赴肤腐辐傅覆赋缚抚".chars().enumerate() {
            words.push(mk("fu", &ch.to_string(), 1, -1.0 - (idx as f32) * 0.05));
        }
        let vocab_n = next_id as usize;
        let tndat = CoreDict::build_tndat_file(special, words);
        let core = CoreDict::from_bytes(&tndat.encode()).unwrap();
        let overlay = OverlayTrie::new(core, None);
        let lm = TngmLm::from_file(TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.into(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            order: 2,
            quant_mode: TngmQuantMode::F32Ln,
            vocab_size: vocab_n as u32,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: (0..vocab_n)
                .map(|_| TngmUnigram {
                    prob_ln: -2.0,
                    bow_ln: 0.0,
                })
                .collect(),
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        });
        let touch = TouchModel::default();
        let weights = ScoringWeights::default();
        let config = SessionConfig::default();

        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        // Case 1: 3 syllables typed ("xuan fu chuang"), first 2 locked ("xr", "fu")
        let keys3 = [
            KeyInput::PhysicalKey { ch: "x".into(), monotonic_ts_ms: 1 },
            KeyInput::PhysicalKey { ch: "r".into(), monotonic_ts_ms: 2 },
            KeyInput::PhysicalKey { ch: "f".into(), monotonic_ts_ms: 3 },
            KeyInput::PhysicalKey { ch: "u".into(), monotonic_ts_ms: 4 },
            KeyInput::PhysicalKey { ch: "i".into(), monotonic_ts_ms: 5 },
            KeyInput::PhysicalKey { ch: "l".into(), monotonic_ts_ms: 6 },
        ];
        let mut locks = BTreeMap::new();
        locks.insert(0u32, "xr".to_string());
        locks.insert(1u32, "fu".to_string());
        let out = decode_beam(
            &keys3, &config, &locks, &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        assert_eq!(out.items[0].text, "悬浮窗");
        let xf_pos = out.items.iter().position(|c| c.text == "悬浮");
        assert!(xf_pos.is_some(), "locked prefix '悬浮' must appear in candidates");
        assert!(xf_pos.unwrap() < 6, "locked prefix '悬浮' must surface near top, got {:?}", xf_pos);
        assert_eq!(out.items[xf_pos.unwrap()].consumed_keys.end, 4);

        // Case 2: single syllable "fu" locked -> ALL 22 single-char entries surfaced (> 16!)
        let keys1 = [
            KeyInput::PhysicalKey { ch: "f".into(), monotonic_ts_ms: 1 },
            KeyInput::PhysicalKey { ch: "u".into(), monotonic_ts_ms: 2 },
        ];
        let mut lock1 = BTreeMap::new();
        lock1.insert(0u32, "fu".to_string());
        let out1 = decode_beam(
            &keys1, &config, &lock1, &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let single_chars: Vec<&str> = out1
            .items
            .iter()
            .filter(|c| c.text.chars().count() == 1 && !c.is_en_whitelist)
            .map(|c| c.text.as_str())
            .collect();
        assert!(single_chars.len() >= 22, "expected all 22 single chars for locked 'fu', got {}", single_chars.len());
    }
}
