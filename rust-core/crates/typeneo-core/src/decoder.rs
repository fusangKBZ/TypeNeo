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
pub const MAX_CANDIDATES: usize = 48;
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
#[derive(Debug, Clone, PartialEq)]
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
                            span_edges.truncate(MAX_EDGES_PER_SPAN);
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

    // Sort Chinese candidates: full-coverage first (invariant), then longest prefix, then highest score.
    items.sort_by(|a, b| {
        b.is_full_coverage
            .cmp(&a.is_full_coverage)
            .then_with(|| b.consumed_keys.end.cmp(&a.consumed_keys.end))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    items.truncate(MAX_CANDIDATES);

    // Default candidate invariant: MUST be full-coverage non-English Chinese, else None.
    let default_candidate_id = items
        .iter()
        .find(|c| c.is_full_coverage && !c.is_en_whitelist)
        .map(|c| c.candidate_id);

    // 5. Append TNENW1 English whitelist secondary candidates (NEVER pollutes default_candidate_id).
    if config.allow_en_whitelist && total_keys >= 2 {
        if let Some(seq) = encode_keys_to_14key_seq(config.layout_id, keys) {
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
                items.push(CandidateItem {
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
}
