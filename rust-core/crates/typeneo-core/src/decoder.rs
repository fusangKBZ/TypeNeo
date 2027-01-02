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
    display_pinyin, key_index_for_key_id,
    letters_for_key_id,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

pub const BEAM_WIDTH: usize = 48;
pub const TWO_SYLLABLE_BEAM_WIDTH: usize = 72;
pub const LONG_SENTENCE_BEAM_WIDTH: usize = 40;
pub const MAX_WORD_SYLS: usize = 16;
pub const MAX_EDGES_PER_SPAN: usize = 24;
pub const MAX_EDGES_PER_SPAN_LONG: usize = 16;
pub const MAX_SINGLE_CHAR_EDGES_PER_SPAN: usize = 64;
pub const MAX_SINGLE_CHAR_EDGES_MID: usize = 24;
pub const MAX_SINGLE_CHAR_EDGES_LONG: usize = 16;
pub const MAX_SINGLE_CHAR_EDGES_XLONG: usize = 12;
pub const MAX_LOCKED_EDGES_PER_SPAN: usize = 200;
pub const MAX_CANDIDATES: usize = 64;
pub const MAX_TWO_SYLLABLE_CANDIDATES: usize = 80;
pub const MAX_LOCKED_CANDIDATES: usize = 160;
pub const RERANK_POOL_TOP_K: usize = 8;
pub const SOFT_KEY_TOUCH_FLOOR_LN: f64 = -2.5;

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
    /// Optional pure-RAM session topic bonus (`ln`), strictly capped at `1.2` by the decoder.
    fn topic_bonus_ln(&self, _word: &str) -> f64 {
        0.0
    }
}

/// Returns the effective minimum per-step LM log-prob floor for non-core OOV entries.
/// Priority order: `CONTACTS | APPS` -> `SOURCE_EXT` -> pure `SOURCE_USER`.
/// Checking `SOURCE_EXT` before `SOURCE_USER` prevents imported external words from being
/// demoted after the user types them once (which unions `SOURCE_USER` into `source_flags`).
#[inline]
fn non_core_oov_floor(word_id: u32, source_flags: u32, syl: u8) -> Option<f64> {
    let is_non_core_oov = word_id == 0
        && (source_flags
            & (crate::engine::SOURCE_EXT
                | crate::engine::SOURCE_CONTACTS
                | crate::engine::SOURCE_APPS
                | crate::engine::SOURCE_USER))
            != 0;
    if !is_non_core_oov {
        return None;
    }
    let floor = if (source_flags & (crate::engine::SOURCE_CONTACTS | crate::engine::SOURCE_APPS)) != 0
    {
        match syl {
            1 => -7.5,
            2 => -6.2,
            3 => -5.8,
            _ => -5.5,
        }
    } else if (source_flags & crate::engine::SOURCE_EXT) != 0 {
        match syl {
            1 => -8.5,
            2 => -7.8,
            3 => -7.2,
            _ => -6.8,
        }
    } else {
        match syl {
            1 => -10.0,
            2 => -9.8,
            3 => -8.6,
            _ => -8.4,
        }
    };
    Some(floor)
}

/// Computes the personal unigram bonus for a lattice edge.
/// In multi-syllable decoding (`num_slots >= 2`), single-character edges (`syl == 1`) are damped
/// (`0.35x` scale and capped at `min(u_max * 0.35, 0.55)`) so 4 common single characters cannot
/// stack unigram bonuses to overwhelm a 4-character core word.
#[inline]
fn user_unigram_bonus_ln(syl: u8, num_slots: usize, f_uni: f64, weights: &ScoringWeights) -> f64 {
    if f_uni <= 0.0 {
        return 0.0;
    }
    if syl == 1 && num_slots >= 2 {
        let damped_cap = (weights.user_unigram_per_syl_cap_u_max * 0.35).min(0.55);
        damped_cap.min(weights.user_unigram_scale_a * 0.35 * (1.0 + f_uni).ln())
    } else {
        let per_syl = weights
            .user_unigram_per_syl_cap_u_max
            .min(weights.user_unigram_scale_a * (1.0 + f_uni).ln());
        (syl as f64) * per_syl
    }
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
    code: Arc<str>,
    touch_ln: f64,
}

const SCENE_BONUS_SENTENCE_CAP_LN: f64 = 0.45;
const SINGLE_KEY_CTX_BOOST_CAP_LN: f64 = 0.75;

#[derive(Debug, Clone)]
struct LatticeEdge {
    start_slot: usize,
    end_slot: usize,
    word_id: u32,
    text: Arc<str>,
    code: Arc<str>,
    syllable_path: Vec<Arc<str>>,
    touch_ln: f64,
    #[allow(dead_code)]
    base_log_prob_ln: f64,
    ext_bonus_ln: f64,
    scene_bonus_ln: f64,
    source_flags: u32,
    allowed_flows: u32,
}

#[derive(Debug, Clone)]
struct BeamWord {
    slot_range: SlotRange,
    text: Arc<str>,
    code: Arc<str>,
    source_flags: u32,
    allowed_flows: u32,
}

#[derive(Debug, Clone)]
struct BeamState {
    history_ids: Vec<u32>,
    prev_word_text: Option<Arc<str>>,
    words: Vec<BeamWord>,
    syllable_path: Vec<Arc<str>>,
    touch_ln: f64,
    ngram_ln: f64,
    user_unigram_ln: f64,
    user_long_word_ln: f64,
    raw_bigram_ln: f64,
    raw_penalty: f64,
    raw_ext_ln: f64,
    raw_scene_ln: f64,
    source_flags: u32,
    allowed_flows: u32,
    #[allow(dead_code)]
    total_score: f64,
    initialized_masks: bool,
}

impl BeamState {
    fn breakdown(&self, w: &ScoringWeights) -> ScoreBreakdown {
        let user_bigram_ln = w.user_bigram_sentence_cap_b_max.min(self.raw_bigram_ln);
        let penalty_ln = w.penalty_scale_c * w.penalty_cap_p_max.min(self.raw_penalty);
        let ext_bonus_ln = w.ext_bonus_sentence_cap.min(self.raw_ext_ln)
            + SCENE_BONUS_SENTENCE_CAP_LN.min(self.raw_scene_ln.max(0.0));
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
                    text: bw.text.to_string(),
                    code: bw.code.to_string(),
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

pub(crate) fn detect_repeated_h_keys(layout_id: crate::xiaohe_table::LayoutId, keys: &[KeyInput]) -> Option<bool> {
    if keys.len() < 2 {
        return None;
    }
    let mut soft_x_sum = 0.0f64;
    let mut soft_count = 0usize;
    for k in keys {
        match k {
            KeyInput::PhysicalKey { ch, .. } => {
                if !ch.eq_ignore_ascii_case("h") {
                    return None;
                }
            }
            KeyInput::SoftKeyTouch { key_id, norm_x, .. } => {
                if !letters_for_key_id(layout_id, key_id).contains(&'h') {
                    return None;
                }
                soft_x_sum += (*norm_x).clamp(0.0, 1.0) as f64;
                soft_count += 1;
            }
        }
    }
    if keys.len() < 3 {
        return Some(false);
    }
    if soft_count == 0 {
        Some(true)
    } else {
        let avg_x = soft_x_sum / soft_count as f64;
        Some(avg_x >= 0.35)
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

/// Real Lattice + Beam Search decoder (beam width = 32) using default fuzzy config (`in ↔ ing` ON).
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
    decode_beam_with_fuzzy(
        keys,
        config,
        locked_syllables,
        pinned_chars,
        prev_word,
        overlay,
        lm,
        touch_model,
        personal,
        weights,
        &crate::fuzzy_pinyin::FuzzyPinyinConfig::default(),
    )
}

fn single_letter_quick_chars(ch: char) -> &'static [&'static str] {
    match ch.to_ascii_lowercase() {
        'l' => &["了", "来", "里", "路", "老", "两", "连", "立", "力", "联", "理", "领"],
        'd' => &["的", "到", "大", "都", "对", "但", "得", "多", "地", "等", "点", "定"],
        'w' => &["我", "为", "问", "无", "外", "完", "文", "位", "万", "望", "微", "网"],
        'n' => &["你", "那", "年", "能", "内", "南", "难", "拿", "女", "呢", "您", "农"],
        'b' => &["不", "把", "被", "本", "比", "并", "表", "部", "办", "报", "保", "别"],
        'z' => &["在", "自", "做", "最", "走", "再", "作", "总", "组", "子", "字", "早"],
        'v' => &["这", "中", "只", "主", "知", "着", "真", "正", "之", "长", "重", "种"],
        's' => &["所", "四", "三", "死", "送", "岁", "算", "虽", "思", "私", "司", "速"],
        'u' => &["是", "上", "说", "时", "生", "事", "手", "少", "谁", "十", "实", "使"],
        'i' => &["出", "成", "从", "吃", "车", "长", "处", "常", "产", "场", "城", "传"],
        'c' => &["从", "才", "次", "此", "错", "存", "村", "采", "参", "策", "层", "词"],
        't' => &["他", "她", "太", "天", "同", "听", "头", "通", "提", "体", "条", "特"],
        'y' => &["一", "有", "也", "要", "用", "以", "与", "于", "又", "样", "已", "因"],
        'r' => &["人", "如", "日", "然", "让", "认", "入", "仍", "热", "任", "容", "若"],
        'g' => &["个", "过", "国", "工", "高", "给", "公", "更", "关", "管", "感", "该"],
        'h' => &["好", "和", "会", "还", "很", "后", "话", "行", "回", "合", "活", "花"],
        'j' => &["就", "家", "见", "经", "进", "将", "几", "机", "加", "间", "建", "今"],
        'k' => &["可", "看", "开", "快", "空", "口", "科", "克", "客", "控", "考", "块"],
        'm' => &["没", "们", "吗", "面", "明", "每", "民", "名", "美", "目", "买", "门"],
        'p' => &["平", "排", "品", "片", "批", "配", "票", "怕", "跑", "旁", "拍", "判"],
        'q' => &["去", "起", "前", "请", "全", "其", "情", "期", "区", "气", "强", "清"],
        'x' => &["想", "下", "小", "新", "些", "行", "先", "向", "学", "现", "信", "许"],
        'f' => &["发", "分", "方", "法", "放", "非", "反", "服", "风", "房", "飞", "复"],
        'a' => &["啊", "爱", "安", "按", "案", "暗", "岸", "傲", "奥", "阿"],
        'e' => &["而", "二", "儿", "尔", "额", "恶", "饿", "恩", "耳"],
        'o' => &["哦", "偶", "欧", "噢", "呕", "鸥"],
        _ => &[],
    }
}

pub(crate) fn apply_en_whitelist_items(
    config: &SessionConfig,
    keys: &[KeyInput],
    overlay: &OverlayTrie,
    items: &mut Vec<CandidateItem>,
    next_cand_id: &mut u64,
) {
    let total_keys = keys.len();
    if !(config.allow_en_whitelist && total_keys >= 2) {
        return;
    }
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
            let cid = *next_cand_id;
            *next_cand_id += 1;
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

/// Real Lattice + Beam Search decoder with explicit fuzzy pinyin configuration and `v = ü` alias support.
#[allow(clippy::too_many_arguments)]
pub fn decode_beam_with_fuzzy(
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
    fuzzy_cfg: &crate::fuzzy_pinyin::FuzzyPinyinConfig,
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

    // Fast path: single key input surfaces high-frequency initial Chinese characters
    // (Space commits index 0, Comma index 1, Period index 2, or tap any candidate).
    if total_keys == 1 {
        let k0 = &keys[0];
        let mut letters = letters_for_key_id(config.layout_id, &key_label(k0));
        letters.sort_by(|&a, &b| {
            let pa = touch_model.touch_log_prob_f64(scene, k0, a);
            let pb = touch_model.touch_log_prob_f64(scene, k0, b);
            pb.total_cmp(&pa)
        });
        let prev_text_opt = prev_word.filter(|s| !s.is_empty());
        let allow_core_bi = (config.readable_source_mask & crate::engine::SOURCE_CORE) != 0;
        let allow_user_bi = config.allow_personal_rank
            && (config.readable_source_mask & crate::engine::SOURCE_USER) != 0;
        let prev_core_wid = if allow_core_bi {
            prev_text_opt.and_then(|pw| overlay.core_word_id(pw))
        } else {
            None
        };
        let mut scored: Vec<(String, String, f64)> = Vec::new();
        let mut seen = HashSet::new();
        for (l_idx, letter) in letters.iter().enumerate() {
            let base_lp = touch_model.touch_log_prob_f64(scene, k0, *letter);
            for (rank, &ch_str) in single_letter_quick_chars(*letter).iter().enumerate() {
                if !seen.insert(ch_str) {
                    continue;
                }
                let p_boost = if config.allow_personal_rank {
                    let f = personal.unigram_freq(ch_str);
                    if f > 0.0 {
                        weights.user_unigram_per_syl_cap_u_max.min(weights.user_unigram_scale_a * (1.0 + f).ln())
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let mut ctx_boost = 0.0;
                if let Some(pw) = prev_text_opt {
                    if let (Some(p_wid), Some(c_wid)) = (prev_core_wid, overlay.core_word_id(ch_str)) {
                        if let Some(rec) = lm.lookup_record(&[p_wid, c_wid]) {
                            let lift = (rec.prob_ln as f64) - lm.unigram_ln(c_wid);
                            if lift > 0.0 {
                                ctx_boost += (lift * 0.25).min(0.45);
                            }
                        }
                    }
                    if allow_user_bi {
                        let f_bi = personal.bigram_freq(pw, ch_str);
                        if f_bi > 0.0 {
                            ctx_boost += 0.55 * (1.0 + f_bi).ln();
                        }
                    }
                }
                if allow_user_bi && config.allow_learn {
                    ctx_boost += personal.topic_bonus_ln(ch_str).clamp(0.0, 0.35);
                }
                let ctx_boost = ctx_boost.clamp(0.0, SINGLE_KEY_CTX_BOOST_CAP_LN);
                // Prioritize the touched letter's top frequency rank smoothly.
                let score = base_lp - (l_idx as f64) * 0.15 - (rank as f64) * 0.12 + p_boost + ctx_boost;
                scored.push((ch_str.to_string(), letter.to_string(), score));
            }
        }
        scored.sort_by(|a, b| b.2.total_cmp(&a.2));
        scored.truncate(16);

        let mut items = Vec::with_capacity(scored.len());
        let mut breakdowns = HashMap::new();
        for (idx, (ch_text, letter, sc)) in scored.into_iter().enumerate() {
            let cid = (idx + 1) as u64;
            let len_u16 = ch_text.encode_utf16().count() as u32;
            items.push(CandidateItem {
                candidate_id: cid,
                text: ch_text.clone(),
                syllable_path: vec![letter.clone()],
                alt_paths: Vec::new(),
                consumed_keys: KeyRange { start: 0, end: 1 },
                word_segments: vec![WordSeg {
                    seg_idx: 0,
                    slot_range: SlotRange { start: 0, end: 1 },
                    cand_utf16_range: Utf16Range { start: 0, end: len_u16 },
                    host_utf16_range: None,
                    text: ch_text,
                    code: letter,
                    source_flags: crate::engine::SOURCE_CORE,
                    allowed_flows: 0x0F,
                }],
                is_full_coverage: true,
                is_en_whitelist: false,
                source_flags: crate::engine::SOURCE_CORE,
                allowed_flows: 0x0F,
                score: sc as f32,
            });
            breakdowns.insert(
                cid,
                ScoreBreakdown {
                    touch_ln: sc,
                    total_score: sc,
                    ..ScoreBreakdown::default()
                },
            );
        }
        let default_candidate_id = items.first().map(|c| c.candidate_id);
        return DecodeOutput {
            items,
            breakdowns,
            default_candidate_id,
            active_display_path: Vec::new(),
            has_odd_tail_key: true,
            odd_tail_display,
        };
    }

    // 1. Enumerate valid Xiaohe syllable options per slot (canonical 410 + v=ü aliases + fuzzy + locks).
    let mut slot_options: Vec<Vec<SlotOption>> = Vec::with_capacity(num_slots);
    for slot in 0..num_slots {
        let k1 = &keys[slot * 2];
        let k2 = &keys[slot * 2 + 1];
        let raw_cands = crate::xiaohe_table::enumerate_syllable_candidates_for_key_pair(
            config.layout_id,
            &key_label(k1),
            &key_label(k2),
        );
        let lock = locked_syllables.get(&(slot as u32)).map(String::as_str);
        let mut best_by_code: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
        for (code, raw_c1, raw_c2) in raw_cands {
            let raw_lp1 = touch_model.touch_log_prob_f64(scene, k1, raw_c1);
            let raw_lp2 = touch_model.touch_log_prob_f64(scene, k2, raw_c2);
            let (lp1, lp2) = if num_slots >= 4 {
                let floor_lp = |k: &KeyInput, lp: f64| -> f64 {
                    if matches!(k, KeyInput::SoftKeyTouch { .. }) && lp.is_finite() {
                        lp.max(SOFT_KEY_TOUCH_FLOOR_LN)
                    } else {
                        lp
                    }
                };
                (floor_lp(k1, raw_lp1), floor_lp(k2, raw_lp2))
            } else {
                (raw_lp1, raw_lp2)
            };
            let touch_ln = lp1 + lp2;
            if !touch_ln.is_finite() {
                continue;
            }
            if lock.map(|lk| lk == code).unwrap_or(true) {
                let e = best_by_code.entry(code.clone()).or_insert(f64::NEG_INFINITY);
                if touch_ln > *e {
                    *e = touch_ln;
                }
            }
            if fuzzy_cfg.enabled {
                for alt in crate::fuzzy_pinyin::expand_fuzzy_syllables(&code, fuzzy_cfg) {
                    if lock.map(|lk| lk == alt).unwrap_or(true) {
                        let f_ln = touch_ln + crate::fuzzy_pinyin::FUZZY_PENALTY_LN;
                        let e = best_by_code.entry(alt).or_insert(f64::NEG_INFINITY);
                        if f_ln > *e {
                            *e = f_ln;
                        }
                    }
                }
            }
        }
        let mut opts: Vec<SlotOption> = best_by_code
            .into_iter()
            .map(|(code, touch_ln)| SlotOption {
                code: Arc::from(code),
                touch_ln,
            })
            .collect();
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
            let mut syl_buf: Vec<Arc<str>> = Vec::with_capacity(max_end - start);

            #[allow(clippy::too_many_arguments)]
            fn expand(
                pos: usize,
                start: usize,
                max_end: usize,
                num_slots: usize,
                touch_sum: f64,
                code_buf: &mut String,
                syl_buf: &mut Vec<Arc<str>>,
                slot_options: &[Vec<SlotOption>],
                locked_syllables: &std::collections::BTreeMap<u32, String>,
                config: &SessionConfig,
                pinned_chars: &std::collections::BTreeMap<u32, String>,
                overlay: &OverlayTrie,
                personal: &dyn PersonalLookup,
                weights: &ScoringWeights,
                out_edges: &mut Vec<LatticeEdge>,
            ) {
                if pos >= max_end {
                    return;
                }
                for opt in &slot_options[pos] {
                    let prev_len = code_buf.len();
                    code_buf.push_str(&opt.code);
                    syl_buf.push(Arc::clone(&opt.code));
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
                        if !entries.is_empty() {
                            let span_len = end_slot - start;
                            let span_all_locked =
                                (start..end_slot).all(|sl| locked_syllables.contains_key(&(sl as u32)));
                            let edge_cap = if span_all_locked {
                                MAX_LOCKED_EDGES_PER_SPAN
                            } else if span_len == 1 {
                                if num_slots <= 2 {
                                    MAX_SINGLE_CHAR_EDGES_PER_SPAN
                                } else if num_slots <= 4 {
                                    MAX_SINGLE_CHAR_EDGES_MID
                                } else if num_slots >= 6 {
                                    MAX_SINGLE_CHAR_EDGES_XLONG
                                } else {
                                    MAX_SINGLE_CHAR_EDGES_LONG
                                }
                            } else if num_slots >= 6 {
                                MAX_EDGES_PER_SPAN_LONG
                            } else {
                                MAX_EDGES_PER_SPAN
                            };
                            // Filter + score + truncate BEFORE allocating Arc<str> or cloning syl_buf.
                            let mut scored_entries = Vec::with_capacity(entries.len().min(64));
                            for e in entries {
                                if !edge_satisfies_pins(start, &e.text, pinned_chars) {
                                    continue;
                                }
                                if e.text.chars().count() != span_len {
                                    continue;
                                }
                                let u = if config.allow_personal_rank {
                                    personal.unigram_freq(&e.text)
                                } else {
                                    0.0
                                };
                                let s = e.base_log_prob_ln as f64
                                    + e.ext_bonus_ln as f64
                                    + e.scene_bonus_ln as f64
                                    + user_unigram_bonus_ln(span_len as u8, num_slots, u, weights);
                                scored_entries.push((e, s));
                            }
                            if !scored_entries.is_empty() {
                                if scored_entries.len() > edge_cap {
                                    scored_entries.select_nth_unstable_by(edge_cap, |a, b| {
                                        b.1.total_cmp(&a.1)
                                    });
                                    scored_entries.truncate(edge_cap);
                                }
                                scored_entries.sort_by(|a, b| b.1.total_cmp(&a.1));
                                let span_code: Arc<str> = Arc::from(code_buf.as_str());
                                let syl_arc: Vec<Arc<str>> = syl_buf.clone();
                                out_edges.reserve(scored_entries.len());
                                for (e, _) in scored_entries {
                                    out_edges.push(LatticeEdge {
                                        start_slot: start,
                                        end_slot,
                                        word_id: e.word_id,
                                        text: Arc::from(e.text),
                                        code: Arc::clone(&span_code),
                                        syllable_path: syl_arc.clone(),
                                        touch_ln: new_touch,
                                        base_log_prob_ln: e.base_log_prob_ln as f64,
                                        ext_bonus_ln: e.ext_bonus_ln as f64,
                                        scene_bonus_ln: e.scene_bonus_ln as f64,
                                        source_flags: e.source_flags,
                                        allowed_flows: e.allowed_flows,
                                    });
                                }
                            }
                        }

                        // Continue deeper along valid Trie prefix.
                        expand(
                            pos + 1,
                            start,
                            max_end,
                            num_slots,
                            new_touch,
                            code_buf,
                            syl_buf,
                            slot_options,
                            locked_syllables,
                            config,
                            pinned_chars,
                            overlay,
                            personal,
                            weights,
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
                num_slots,
                0.0,
                &mut code_buf,
                &mut syl_buf,
                &slot_options,
                locked_syllables,
                config,
                pinned_chars,
                overlay,
                personal,
                weights,
                &mut out_edges,
            );
            // Make sure edges from `start` are deterministically ordered (longer spans & higher score).
            edges_by_start[start] = out_edges;
        }
    }

    // 3. Beam Search DP over slot positions 0..=num_slots
    let max_hist = (lm.order() as usize).saturating_sub(1);
    let init_prev_text: Option<Arc<str>> = prev_word.filter(|s| !s.is_empty()).map(Arc::from);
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
            raw_scene_ln: 0.0,
            source_flags: 0,
            allowed_flows: 0x0F,
            total_score: 0.0,
            initialized_masks: false,
        });
    }

    // Zero-allocation transition buffering: defer cloning `words` / `syllable_path` until
    // AFTER sorting & pruning each `pos + 1` bucket to `beam_width`!
    struct PendingTransition {
        from_pos: usize,
        from_beam_idx: usize,
        edge_idx: usize,
        step_lm_ln: f64,
        step_bi: f64,
        edge_u_bonus: f64,
        edge_long_bonus: f64,
        edge_pen: f64,
        edge_ext_pos: f64,
        edge_scene_pos: f64,
        #[allow(dead_code)]
    total_score: f64,
        next_word_count: usize,
    }

    let mut pending_by_pos: Vec<Vec<PendingTransition>> =
        (0..=num_slots).map(|_| Vec::new()).collect();

    #[derive(Hash, Eq, PartialEq)]
    enum DedupHistKey {
        Inline([u32; 4], u8),
        Heap(Vec<u32>),
    }
    impl DedupHistKey {
        #[inline]
        fn from_parent_and_word(parent: &[u32], wid: u32, max_hist: usize) -> Self {
            let start = (parent.len() + 1).saturating_sub(max_hist);
            let tail = &parent[start..];
            let total_len = tail.len() + 1;
            if total_len <= 4 {
                let mut buf = [0u32; 4];
                buf[..tail.len()].copy_from_slice(tail);
                buf[tail.len()] = wid;
                Self::Inline(buf, total_len as u8)
            } else {
                let mut v = Vec::with_capacity(total_len);
                v.extend_from_slice(tail);
                v.push(wid);
                Self::Heap(v)
            }
        }
    }

    for pos in 0..num_slots {
        if !beams[pos].is_empty() {
            let beam_len = beams[pos].len();
            for (edge_idx, edge) in edges_by_start[pos].iter().enumerate() {
            let next_pos = edge.end_slot;
            let syl = (edge.end_slot - edge.start_slot) as u8;
            let (edge_u_bonus, edge_long_bonus, edge_pen) = if config.allow_personal_rank {
                let f_uni = personal.unigram_freq(&edge.text);
                let (u_b, l_b) = if f_uni > 0.0 {
                    let ub = user_unigram_bonus_ln(syl, num_slots, f_uni, weights);
                    let long_b = if syl >= 3 {
                        weights.user_long_word_bonus_ge3
                    } else {
                        0.0
                    };
                    (ub, long_b)
                } else if !weights.user_long_word_bonus_requires_learned && syl >= 3 {
                    (0.0, weights.user_long_word_bonus_ge3)
                } else {
                    (0.0, 0.0)
                };
                (u_b, l_b, personal.penalty_count(&edge.text))
            } else {
                (0.0, 0.0, 0.0)
            };
            let oov_floor_opt = non_core_oov_floor(edge.word_id, edge.source_flags, syl);
            let is_non_core_oov = oov_floor_opt.is_some();
            let oov_floor = oov_floor_opt.unwrap_or(f64::NEG_INFINITY);
            let topic_b = if config.allow_personal_rank && syl >= 2 {
                personal.topic_bonus_ln(&edge.text).clamp(0.0, 1.2)
            } else {
                0.0
            };
            let edge_ext_pos = edge.ext_bonus_ln.max(0.0) + topic_b;
            let edge_scene_pos = edge.scene_bonus_ln.max(0.0);

            let bucket = &mut pending_by_pos[next_pos];
            for st_idx in 0..beam_len {
                let st = &beams[pos][st_idx];
                let raw_lm_ln = lm.score_ln(&st.history_ids, edge.word_id);
                let step_lm_ln = if is_non_core_oov {
                    raw_lm_ln.max(oov_floor)
                } else {
                    raw_lm_ln
                };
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

                let touch_ln = st.touch_ln + edge.touch_ln;
                let ngram_ln = st.ngram_ln + step_lm_ln;
                let user_unigram_ln = st.user_unigram_ln + edge_u_bonus;
                let user_long_word_ln = st.user_long_word_ln + edge_long_bonus;
                let raw_bigram_ln = st.raw_bigram_ln + step_bi;
                let raw_penalty = st.raw_penalty + edge_pen;
                let raw_ext_ln = st.raw_ext_ln + edge_ext_pos;
                let raw_scene_ln = st.raw_scene_ln + edge_scene_pos;

                let user_bi_capped = weights.user_bigram_sentence_cap_b_max.min(raw_bigram_ln);
                let pen_capped = weights.penalty_scale_c * weights.penalty_cap_p_max.min(raw_penalty);
                let ext_capped = weights.ext_bonus_sentence_cap.min(raw_ext_ln)
                    + SCENE_BONUS_SENTENCE_CAP_LN.min(raw_scene_ln);
                let total_score = weights.alpha_touch * touch_ln
                    + weights.beta_ngram * ngram_ln
                    + user_unigram_ln
                    + user_long_word_ln
                    + user_bi_capped
                    - pen_capped
                    + ext_capped;

                bucket.push(PendingTransition {
                    from_pos: pos,
                    from_beam_idx: st_idx,
                    edge_idx,
                    step_lm_ln,
                    step_bi,
                    edge_u_bonus,
                    edge_long_bonus,
                    edge_pen,
                    edge_ext_pos,
                    edge_scene_pos,
                    total_score,
                    next_word_count: st.words.len() + 1,
                });
            }
        }
        }

        // Materialize strictly top `beam_width` unique states for `pos + 1`
        // (ALWAYS run even when `beams[pos]` was empty, because earlier multi-slot edges jump into `pos + 1`!).
        if pos < num_slots && !pending_by_pos[pos + 1].is_empty() {
            let next_pos = pos + 1;
            let beam_width = if num_slots >= 6 {
                LONG_SENTENCE_BEAM_WIDTH
            } else if num_slots == 2 {
                TWO_SYLLABLE_BEAM_WIDTH
            } else {
                BEAM_WIDTH
            };
            let mut cands = std::mem::take(&mut pending_by_pos[next_pos]);
            cands.sort_by(|a, b| {
                b.total_score
                    .total_cmp(&a.total_score)
                    .then_with(|| a.next_word_count.cmp(&b.next_word_count))
            });
            let mut seen_key: HashSet<(String, DedupHistKey)> =
                HashSet::with_capacity(beam_width * 2);
            let mut kept = Vec::with_capacity(beam_width);
            let mut txt_buf = String::with_capacity(next_pos * 3);
            for tr in cands {
                let st = &beams[tr.from_pos][tr.from_beam_idx];
                let edge = &edges_by_start[tr.from_pos][tr.edge_idx];
                txt_buf.clear();
                for w in &st.words {
                    txt_buf.push_str(&w.text);
                }
                txt_buf.push_str(&edge.text);
                let hk = DedupHistKey::from_parent_and_word(&st.history_ids, edge.word_id, max_hist);
                if !seen_key.insert((txt_buf.clone(), hk)) {
                    continue;
                }
                let mut next_hist = Vec::with_capacity(max_hist.max(1));
                let h_start = (st.history_ids.len() + 1).saturating_sub(max_hist);
                next_hist.extend_from_slice(&st.history_ids[h_start..]);
                next_hist.push(edge.word_id);

                let mut next_words = Vec::with_capacity(st.words.len() + 1);
                next_words.extend_from_slice(&st.words);
                next_words.push(BeamWord {
                    slot_range: SlotRange {
                        start: edge.start_slot as u32,
                        end: edge.end_slot as u32,
                    },
                    text: Arc::clone(&edge.text),
                    code: Arc::clone(&edge.code),
                    source_flags: edge.source_flags,
                    allowed_flows: edge.allowed_flows,
                });

                let mut next_syls =
                    Vec::with_capacity(st.syllable_path.len() + edge.syllable_path.len());
                next_syls.extend_from_slice(&st.syllable_path);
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

                kept.push(BeamState {
                    history_ids: next_hist,
                    prev_word_text: Some(Arc::clone(&edge.text)),
                    words: next_words,
                    syllable_path: next_syls,
                    touch_ln: st.touch_ln + edge.touch_ln,
                    ngram_ln: st.ngram_ln + tr.step_lm_ln,
                    user_unigram_ln: st.user_unigram_ln + tr.edge_u_bonus,
                    user_long_word_ln: st.user_long_word_ln + tr.edge_long_bonus,
                    raw_bigram_ln: st.raw_bigram_ln + tr.step_bi,
                    raw_penalty: st.raw_penalty + tr.edge_pen,
                    raw_ext_ln: st.raw_ext_ln + tr.edge_ext_pos,
                    raw_scene_ln: st.raw_scene_ln + tr.edge_scene_pos,
                    source_flags: sf,
                    allowed_flows: af,
                    total_score: tr.total_score,
                    initialized_masks: true,
                });
                if kept.len() >= beam_width {
                    break;
                }
            }
            beams[next_pos] = kept;
        }
    }

    // 4. Collect candidates and deduplicate strictly by (visible_text, consumed_keys),
    //    folding alternate pronunciation paths into `alt_paths` and merging bitmasks!
    let mut items: Vec<CandidateItem> = Vec::new();
    let mut breakdowns: HashMap<u64, ScoreBreakdown> = HashMap::new();
    let mut dedup_idx: HashMap<(String, u32), usize> = HashMap::new();
    let mut next_cand_id = 1u64;

    let syl_paths_equal = |a: &[String], b: &[Arc<str>]| -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.as_str() == y.as_ref())
    };
    let syl_path_to_strings = |b: &[Arc<str>]| -> Vec<String> {
        b.iter().map(|s| s.to_string()).collect()
    };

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
                let st_path = syl_path_to_strings(&st.syllable_path);
                let old_path = std::mem::replace(&mut existing.syllable_path, st_path);
                if old_path != existing.syllable_path && !existing.alt_paths.contains(&old_path) {
                    existing.alt_paths.push(old_path);
                }
                existing.score = bd.total_score as f32;
                existing.word_segments = st.build_word_segments();
                breakdowns.insert(existing.candidate_id, bd);
            } else if !syl_paths_equal(&existing.syllable_path, &st.syllable_path) {
                let st_path = syl_path_to_strings(&st.syllable_path);
                if !existing.alt_paths.contains(&st_path) {
                    existing.alt_paths.push(st_path);
                }
            }
            return;
        }
        let cid = next_cand_id;
        next_cand_id += 1;
        dedup_idx.insert(key, items.len());
        items.push(CandidateItem {
            candidate_id: cid,
            text,
            syllable_path: syl_path_to_strings(&st.syllable_path),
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

    // Apply session topic bonus for multi-segment full-coverage candidates (e.g. `疏`+`理` = `疏理`)
    // that did not exist as a single dictionary edge during beam search.
    if config.allow_personal_rank && num_slots >= 2 {
        let mut boosted_any = false;
        for c in &mut items {
            if !c.is_full_coverage
                || c.is_en_whitelist
                || c.word_segments.len() < 2
                || !c.word_segments.iter().all(|s| s.text.chars().count() == 1)
            {
                continue;
            }
            let topic_b = personal.topic_bonus_ln(&c.text).clamp(0.0, 1.2);
            if topic_b > 0.0 {
                if let Some(bd) = breakdowns.get_mut(&c.candidate_id) {
                    let prev_ext = bd.ext_bonus_ln;
                    let new_ext = weights.ext_bonus_sentence_cap.min(prev_ext + topic_b);
                    if new_ext > prev_ext {
                        bd.ext_bonus_ln = new_ext;
                        bd.recompute_total(weights);
                        c.score = bd.total_score as f32;
                        boosted_any = true;
                    }
                }
            }
        }
        if boosted_any {
            let mut full: Vec<CandidateItem> = Vec::with_capacity(items.len());
            let mut rest: Vec<CandidateItem> = Vec::new();
            for c in items.drain(..) {
                if c.is_full_coverage && !c.is_en_whitelist {
                    full.push(c);
                } else {
                    rest.push(c);
                }
            }
            full.sort_by(|a, b| b.score.total_cmp(&a.score));
            items.extend(full);
            items.extend(rest);
        }
    }

    // 4b. When user has locked a prefix (including single-slot lock or mid-syllable lock),
    // directly query ALL exact dictionary entries for the locked prefix (and single chars for slot 0)
    // so beam pruning never drops valid multi-char prefix words (e.g. "悬浮" when locking "xuan fu")
    // or rare single-char candidates.
    let mut locked_prefix_texts: HashSet<String> = HashSet::new();
    let mut locked_single_texts: HashSet<String> = HashSet::new();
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
                + a.scene_bonus_ln as f64
                + if ua > 0.0 {
                    (1.0 + ua).ln() * weights.user_unigram_scale_a
                } else {
                    0.0
                };
            let sb = b.base_log_prob_ln as f64
                + b.ext_bonus_ln as f64
                + b.scene_bonus_ln as f64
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
            if !locked_prefix_texts.insert(e.text.clone()) {
                continue;
            }
            let key = (e.text.clone(), locked_consumed);
            if locked_is_full && dedup_idx.contains_key(&key) {
                continue;
            }
            let cid = next_cand_id;
            next_cand_id += 1;
            dedup_idx.insert(key, usize::MAX);
            let sf = e.source_flags;
            let af = sanitize_entry_flows(e.source_flags, e.allowed_flows);
            let personal_bonus = if config.allow_personal_rank {
                let u = personal.unigram_freq(&e.text);
                if u > 0.0 {
                    (1.0 + u).ln() * weights.user_unigram_scale_a
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let scene_b = SCENE_BONUS_SENTENCE_CAP_LN.min((e.scene_bonus_ln as f64).max(0.0));
            let score = (e.base_log_prob_ln as f64 + e.ext_bonus_ln as f64 + scene_b + personal_bonus) as f32;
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
                    ext_bonus_ln: e.ext_bonus_ln as f64 + scene_b,
                    user_unigram_ln: personal_bonus,
                    total_score: score as f64,
                    ..ScoreBreakdown::default()
                },
            );
            locked_prefix_items.push(item);
        }

        // When a multi-slot prefix is locked (including full-slot locks like uifagdju),
        // also surface single-char entries for slot 0 sorted uniformly by LM + ext + personal freq.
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
                for e in s0_entries.into_iter().take(120) {
                    if !edge_satisfies_pins(0, &e.text, pinned_chars) || e.text.chars().count() != 1 {
                        continue;
                    }
                    if !locked_single_texts.insert(e.text.clone()) {
                        continue;
                    }
                    let key = (e.text.clone(), 2u32);
                    let cid = next_cand_id;
                    next_cand_id += 1;
                    dedup_idx.insert(key, usize::MAX);
                    let sf = e.source_flags;
                    let af = sanitize_entry_flows(e.source_flags, e.allowed_flows);
                    let personal_bonus = if config.allow_personal_rank {
                        let u = personal.unigram_freq(&e.text);
                        if u > 0.0 {
                            (1.0 + u).ln() * weights.user_unigram_scale_a
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let score =
                        (e.base_log_prob_ln as f64 + e.ext_bonus_ln as f64 + personal_bonus) as f32;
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
            // then immediately surface exact locked-prefix words in unified freq+personal order
            // (dropping duplicate beam-derived partial items that carry touch_ln skew).
            // When no exact locked-prefix word exists, immediately surface slot-0 single chars!
            let mut full_items = Vec::new();
            let mut other_items = Vec::new();
            for item in items {
                if item.is_full_coverage {
                    full_items.push(item);
                } else if (item.consumed_keys.end == locked_consumed
                    && locked_prefix_texts.contains(&item.text))
                    || (item.consumed_keys.end == 2 && locked_single_texts.contains(&item.text))
                {
                    continue;
                } else {
                    other_items.push(item);
                }
            }
            locked_prefix_items.sort_by(|a, b| b.score.total_cmp(&a.score));
            locked_single_items.sort_by(|a, b| b.score.total_cmp(&a.score));

            let mut merged = Vec::with_capacity(
                full_items.len()
                    + locked_prefix_items.len()
                    + other_items.len()
                    + locked_single_items.len(),
            );
            let head_full_count = full_items.len().min(3);
            merged.extend(full_items.drain(0..head_full_count));
            if locked_prefix_items.is_empty() {
                merged.extend(locked_single_items);
                merged.extend(full_items);
                merged.extend(other_items);
            } else {
                merged.extend(locked_prefix_items);
                merged.extend(full_items);
                merged.extend(other_items);
                merged.extend(locked_single_items);
            }
            items = merged;
        } else {
            // Full-slot lock: preserve top-3 full-coverage candidates first (default_candidate_id at 0),
            // then immediately surface slot-0 single chars when multi-slot (so user can always pick
            // e.g. '市' even when no 4-char exact dictionary word exists!), then remaining full/other items.
            let mut full_items = Vec::new();
            let mut other_items = Vec::new();
            for item in items {
                if item.is_full_coverage {
                    full_items.push(item);
                } else if item.consumed_keys.end == 2 && locked_single_texts.contains(&item.text) {
                    continue;
                } else {
                    other_items.push(item);
                }
            }
            full_items.extend(locked_prefix_items);
            full_items.sort_by(|a, b| b.score.total_cmp(&a.score));
            locked_single_items.sort_by(|a, b| b.score.total_cmp(&a.score));

            let mut merged = Vec::with_capacity(
                full_items.len() + other_items.len() + locked_single_items.len(),
            );
            let head_full_count = full_items.len().min(3);
            merged.extend(full_items.drain(0..head_full_count));
            merged.extend(locked_single_items);
            merged.extend(full_items);
            merged.extend(other_items);
            items = merged;
        }
        items.truncate(MAX_LOCKED_CANDIDATES);
    } else if num_slots == 2 {
        items.truncate(MAX_TWO_SYLLABLE_CANDIDATES);
    } else {
        if locked_syllables.is_empty() && pinned_chars.is_empty() && num_slots >= 3 {
            diversify_l1_top_pool(&mut items, num_slots);
        }
        items.truncate(MAX_CANDIDATES);
    }

    // 5. Collect TNENW1 English whitelist secondary candidates (NEVER pollutes default_candidate_id).
    // Policy (`en_whitelist_slot2_policy`): when total_keys >= 2 and an exact hit exists,
    // pin top-scoring EN match strictly at Slot-2 (index 1) while keeping ZH Top-1 untouched.
    apply_en_whitelist_items(config, keys, overlay, &mut items, &mut next_cand_id);

    // Special case (strictly 'h'-only): repeated `h` keys synthesize exact-length "哈..."
    // (`hh` / left-biased soft taps -> Slot-2; `hhh`+ physical or center/right soft taps -> Top-1).
    // Placed AFTER EN whitelist insertion so `hh` stays pinned at Slot-2 even on EN whitelist hits.
    if locked_syllables.is_empty() {
        if let Some(prefer_top1) = detect_repeated_h_keys(config.layout_id, keys) {
            let ha_text = "哈".repeat(total_keys);
            items.retain(|c| c.text != ha_text);
            let ha_cid = next_cand_id;
            let ha_item = CandidateItem {
                candidate_id: ha_cid,
                text: ha_text,
                syllable_path: Vec::new(),
                alt_paths: Vec::new(),
                consumed_keys: KeyRange {
                    start: 0,
                    end: total_keys as u32,
                },
                word_segments: Vec::new(),
                is_full_coverage: true,
                is_en_whitelist: false,
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_LOCAL_DECODE,
                score: 0.0,
            };
            if prefer_top1 {
                items.insert(0, ha_item);
            } else {
                items.insert(1.min(items.len()), ha_item);
            }
        }
    }

    // Default candidate invariant: MUST be full-coverage non-English Chinese, else None.
    let mut default_candidate_id = items
        .iter()
        .find(|c| c.is_full_coverage && !c.is_en_whitelist)
        .map(|c| c.candidate_id);

    let mut active_display_path = default_candidate_id
        .and_then(|def_id| items.iter().find(|c| c.candidate_id == def_id))
        .filter(|c| !c.syllable_path.is_empty())
        .map(|c| {
            c.syllable_path
                .iter()
                .map(|code| display_pinyin(code).unwrap_or(code).to_string())
                .collect()
        })
        .unwrap_or_else(|| {
            if num_slots > 0 {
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
            }
        });

    let max_cap = if !locked_syllables.is_empty() {
        MAX_LOCKED_CANDIDATES
    } else if num_slots == 2 {
        MAX_TWO_SYLLABLE_CANDIDATES
    } else {
        MAX_CANDIDATES
    };
    apply_odd_tail_initial_lookahead(
        keys,
        config,
        locked_syllables,
        pinned_chars,
        prev_word,
        overlay,
        lm,
        touch_model,
        personal,
        weights,
        &mut items,
        &mut breakdowns,
        &mut next_cand_id,
        &mut active_display_path,
        &mut default_candidate_id,
        max_cap,
    );

    DecodeOutput {
        items,
        default_candidate_id,
        active_display_path,
        has_odd_tail_key,
        odd_tail_display,
        breakdowns,
    }
}

/// Fast (< 0.3 ms) O(1)-Trie odd-tail initial lookahead for 14-key / physical Xiaohe Shuangpin.
///
/// When `keys.len() >= 3` and odd (e.g. `ulp`, `hzhvyzq`, `wzmduip`), the unpaired final key is
/// treated as the next syllable's initial letter to surface matching multi-syllable words and
/// sentence tail completions immediately (Scheme B: high-confidence Top-1 promotion when no EN
/// whitelist hit exists; keeps Slot-1 ZH + Slot-2 EN untouched on EN whitelist hits).
///
/// `active_display_path` strictly keeps length `num_slots = keys.len() / 2` so `TopBarStateMachine`
/// tracks `totalKeys = num_slots * 2 + 1 == consumed_keys.end` cleanly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_odd_tail_initial_lookahead(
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
    items: &mut Vec<CandidateItem>,
    breakdowns: &mut HashMap<u64, ScoreBreakdown>,
    next_cand_id: &mut u64,
    active_display_path: &mut Vec<String>,
    default_candidate_id: &mut Option<u64>,
    max_cap: usize,
) {
    let total_keys = keys.len();
    if total_keys < 3 || total_keys % 2 == 0 {
        return;
    }
    if !pinned_chars.is_empty() {
        return;
    }
    if locked_syllables.is_empty() && detect_repeated_h_keys(config.layout_id, keys).is_some() {
        return;
    }
    let num_slots = total_keys / 2;
    let tail_key = &keys[total_keys - 1];
    let tail_letters = letters_for_key_id(config.layout_id, &key_label(tail_key));
    if tail_letters.is_empty() {
        return;
    }

    let scene = TouchSceneKey {
        layout_id: config.layout_id,
        hand_mode: config.hand_mode,
        keyboard_width_px: config.keyboard_width_px,
    };
    let use_soft_floor = num_slots >= 3;
    let floor_lp = |k: &KeyInput, lp: f64| -> f64 {
        if use_soft_floor && matches!(k, KeyInput::SoftKeyTouch { .. }) && lp.is_finite() {
            lp.max(SOFT_KEY_TOUCH_FLOOR_LN)
        } else {
            lp
        }
    };

    let init_prev_text = prev_word.filter(|s| !s.is_empty());
    let init_prev_wid = init_prev_text
        .and_then(|pw| overlay.core().word_id_for_text(pw))
        .unwrap_or_else(|| lm.bos_word_id());
    let init_hist = [init_prev_wid];

    let has_en_hit = items
        .iter()
        .any(|c| c.is_en_whitelist && c.consumed_keys.end == total_keys as u32);
    let existing_texts: HashSet<String> = items.iter().map(|c| c.text.clone()).collect();

    let oov_floor_for = non_core_oov_floor;

    let compute_user_bonus = |text: &str, syl: u8, pw_opt: Option<&str>| -> (f64, f64, f64, f64) {
        if !config.allow_personal_rank {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let f_uni = personal.unigram_freq(text);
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
        let bi_b = pw_opt
            .map(|pw| {
                let f_bi = personal.bigram_freq(pw, text);
                if f_bi > 0.0 {
                    weights.user_bigram_scale_b * (1.0 + f_bi).ln()
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        let pen = personal.penalty_count(text);
        (u_b, l_b, bi_b, pen)
    };

    let mut lookahead_by_text: HashMap<String, (CandidateItem, ScoreBreakdown)> = HashMap::new();
    let mut ext_entries = Vec::new();
    let mut insert_cand = |item: CandidateItem, bd: ScoreBreakdown| {
        if existing_texts.contains(&item.text) {
            return;
        }
        match lookahead_by_text.get(&item.text) {
            Some((_, prev_bd)) if prev_bd.total_score >= bd.total_score => {}
            _ => {
                lookahead_by_text.insert(item.text.clone(), (item, bd));
            }
        }
    };

    // Case A: Whole-word lookahead (up to 6 syllables total).
    if num_slots + 1 <= 6 {
        let mut seen_prefixes: HashSet<Vec<String>> = HashSet::new();
        let mut prefixes: Vec<Vec<String>> = Vec::new();
        for c in items.iter() {
            if !c.is_full_coverage || c.is_en_whitelist || c.syllable_path.len() != num_slots {
                continue;
            }
            let lock_ok = locked_syllables
                .iter()
                .all(|(&slot, code)| c.syllable_path.get(slot as usize).map(String::as_str) == Some(code.as_str()));
            if !lock_ok {
                continue;
            }
            if seen_prefixes.insert(c.syllable_path.clone()) {
                prefixes.push(c.syllable_path.clone());
                if prefixes.len() >= 6 {
                    break;
                }
            }
        }
        let min_core_lp = if num_slots == 1 { -13.5 } else { -15.5 };
        for prefix_path in &prefixes {
            let mut prefix_touch_ln = 0.0f64;
            let mut prefix_code = String::with_capacity(num_slots * 2);
            for (slot, syl) in prefix_path.iter().enumerate() {
                prefix_code.push_str(syl);
                if syl.len() == 2 {
                    let b = syl.as_bytes();
                    let k1 = &keys[slot * 2];
                    let k2 = &keys[slot * 2 + 1];
                    prefix_touch_ln += floor_lp(k1, touch_model.touch_log_prob_f64(scene, k1, b[0] as char));
                    prefix_touch_ln += floor_lp(k2, touch_model.touch_log_prob_f64(scene, k2, b[1] as char));
                }
            }
            for &c1 in &tail_letters {
                let tail_touch_ln = floor_lp(tail_key, touch_model.touch_log_prob_f64(scene, tail_key, c1));
                overlay.lookup_initial_extensions(
                    &prefix_code,
                    c1,
                    config.readable_source_mask,
                    personal,
                    &mut ext_entries,
                );
                let total_syls = (num_slots + 1) as u8;
                for entry in &ext_entries {
                    let user_freq = if config.allow_personal_rank {
                        personal.unigram_freq(&entry.text)
                    } else {
                        0.0
                    };
                    let has_non_core = (entry.source_flags & !SOURCE_CORE) != 0;
                    if user_freq <= 0.0 && !has_non_core && (entry.base_log_prob_ln as f64) < min_core_lp {
                        continue;
                    }
                    let last_syl = if entry.code.len() >= 2 {
                        entry.code[entry.code.len() - 2..].to_string()
                    } else {
                        continue;
                    };
                    let raw_lm_ln = lm.score_ln(&init_hist, entry.word_id);
                    let ngram_ln = match oov_floor_for(entry.word_id, entry.source_flags, total_syls) {
                        Some(fl) => raw_lm_ln.max(fl),
                        None => raw_lm_ln,
                    };
                    let (u_b, l_b, bi_raw, pen_raw) = compute_user_bonus(&entry.text, total_syls, init_prev_text);
                    let topic_b = if config.allow_personal_rank && total_syls >= 2 {
                        personal.topic_bonus_ln(&entry.text).clamp(0.0, 1.2)
                    } else {
                        0.0
                    };
                    let mut bd = ScoreBreakdown {
                        touch_ln: prefix_touch_ln + tail_touch_ln,
                        ngram_ln,
                        neural_ln: 0.0,
                        user_unigram_ln: u_b,
                        user_long_word_ln: l_b,
                        user_bigram_ln: weights.user_bigram_sentence_cap_b_max.min(bi_raw),
                        penalty_ln: weights.penalty_cap_p_max.min(weights.penalty_scale_c * pen_raw),
                        user_bonus_ln: 0.0,
                        ext_bonus_ln: weights
                            .ext_bonus_sentence_cap
                            .min(entry.ext_bonus_ln.max(0.0) as f64 + topic_b)
                            + SCENE_BONUS_SENTENCE_CAP_LN.min((entry.scene_bonus_ln as f64).max(0.0)),
                        total_score: 0.0,
                    };
                    bd.recompute_total(weights);

                    let mut full_path = prefix_path.clone();
                    full_path.push(last_syl);
                    let len_u16 = entry.text.encode_utf16().count() as u32;
                    let item = CandidateItem {
                        candidate_id: 0,
                        text: entry.text.clone(),
                        syllable_path: full_path,
                        alt_paths: Vec::new(),
                        consumed_keys: KeyRange {
                            start: 0,
                            end: total_keys as u32,
                        },
                        word_segments: vec![WordSeg {
                            seg_idx: 0,
                            slot_range: SlotRange {
                                start: 0,
                                end: total_syls as u32,
                            },
                            cand_utf16_range: Utf16Range { start: 0, end: len_u16 },
                            host_utf16_range: None,
                            text: entry.text.clone(),
                            code: entry.code.clone(),
                            source_flags: entry.source_flags,
                            allowed_flows: entry.allowed_flows,
                        }],
                        is_full_coverage: true,
                        is_en_whitelist: false,
                        source_flags: entry.source_flags,
                        allowed_flows: entry.allowed_flows,
                        score: bd.total_score as f32,
                    };
                    insert_cand(item, bd);
                }
            }
        }
    }

    // Case B: Multi-word sentence tail lookahead (`num_slots >= 2`).
    if num_slots >= 2 {
        let base_sentences: Vec<CandidateItem> = items
            .iter()
            .filter(|c| c.is_full_coverage && !c.is_en_whitelist && c.syllable_path.len() == num_slots)
            .take(2)
            .cloned()
            .collect();
        for base in &base_sentences {
            let base_bd = breakdowns.get(&base.candidate_id).cloned().unwrap_or_default();
            for tail_syls in [1usize, 2usize] {
                if num_slots <= tail_syls {
                    continue;
                }
                let split_slot = num_slots - tail_syls;
                let Some(boundary_seg_idx) = base
                    .word_segments
                    .iter()
                    .position(|s| s.slot_range.end == split_slot as u32)
                else {
                    continue;
                };
                let head_segs = &base.word_segments[..=boundary_seg_idx];
                let Some(last_head_seg) = head_segs.last() else {
                    continue;
                };
                let tail_prefix_code: String = base.syllable_path[split_slot..num_slots].concat();
                let mut head_text = String::new();
                let mut head_sf = 0u32;
                let mut head_af = 0x0Fu32;
                for hs in head_segs {
                    head_text.push_str(&hs.text);
                    head_sf |= hs.source_flags;
                    head_af &= hs.allowed_flows;
                }
                let head_utf16 = head_text.encode_utf16().count() as u32;
                let head_last_wid = overlay
                    .core()
                    .word_id_for_text(&last_head_seg.text)
                    .unwrap_or_else(|| lm.bos_word_id());
                let head_hist = [head_last_wid];

                for &c1 in &tail_letters {
                    let tail_touch_ln = floor_lp(tail_key, touch_model.touch_log_prob_f64(scene, tail_key, c1));
                    overlay.lookup_initial_extensions(
                        &tail_prefix_code,
                        c1,
                        config.readable_source_mask,
                        personal,
                        &mut ext_entries,
                    );
                    let ext_word_syls = (tail_syls + 1) as u8;
                    for entry in &ext_entries {
                        let user_freq = if config.allow_personal_rank {
                            personal.unigram_freq(&entry.text)
                        } else {
                            0.0
                        };
                        let has_non_core = (entry.source_flags & !SOURCE_CORE) != 0;
                        if user_freq <= 0.0 && !has_non_core && (entry.base_log_prob_ln as f64) < -13.5 {
                            continue;
                        }
                        let last_syl = if entry.code.len() >= 2 {
                            entry.code[entry.code.len() - 2..].to_string()
                        } else {
                            continue;
                        };
                        let raw_lm_ln = lm.score_ln(&head_hist, entry.word_id);
                        let step_lm_ln = match oov_floor_for(entry.word_id, entry.source_flags, ext_word_syls) {
                            Some(fl) => raw_lm_ln.max(fl),
                            None => raw_lm_ln,
                        };
                        let (u_b, l_b, bi_raw, pen_raw) =
                            compute_user_bonus(&entry.text, ext_word_syls, Some(last_head_seg.text.as_str()));
                        let topic_b = if config.allow_personal_rank && ext_word_syls >= 2 {
                            personal.topic_bonus_ln(&entry.text).clamp(0.0, 1.2)
                        } else {
                            0.0
                        };
                        let base_ext = base_bd.ext_bonus_ln.min(weights.ext_bonus_sentence_cap);
                        let base_scene = (base_bd.ext_bonus_ln - base_ext).max(0.0);
                        let combined_ext = weights
                            .ext_bonus_sentence_cap
                            .min(base_ext + entry.ext_bonus_ln.max(0.0) as f64 + topic_b)
                            + SCENE_BONUS_SENTENCE_CAP_LN
                                .min(base_scene + (entry.scene_bonus_ln as f64).max(0.0));
                        let mut bd = ScoreBreakdown {
                            touch_ln: base_bd.touch_ln + tail_touch_ln,
                            ngram_ln: base_bd.ngram_ln + step_lm_ln,
                            neural_ln: 0.0,
                            user_unigram_ln: base_bd.user_unigram_ln + u_b,
                            user_long_word_ln: base_bd.user_long_word_ln + l_b,
                            user_bigram_ln: weights
                                .user_bigram_sentence_cap_b_max
                                .min(base_bd.user_bigram_ln + bi_raw),
                            penalty_ln: weights
                                .penalty_cap_p_max
                                .min(base_bd.penalty_ln + weights.penalty_scale_c * pen_raw),
                            user_bonus_ln: 0.0,
                            ext_bonus_ln: combined_ext,
                            total_score: 0.0,
                        };
                        bd.recompute_total(weights);

                        let mut full_text = head_text.clone();
                        full_text.push_str(&entry.text);
                        let mut full_path = base.syllable_path[..num_slots].to_vec();
                        full_path.push(last_syl);
                        let mut segs = head_segs.to_vec();
                        let entry_u16 = entry.text.encode_utf16().count() as u32;
                        segs.push(WordSeg {
                            seg_idx: segs.len() as u32,
                            slot_range: SlotRange {
                                start: split_slot as u32,
                                end: (num_slots + 1) as u32,
                            },
                            cand_utf16_range: Utf16Range {
                                start: head_utf16,
                                end: head_utf16 + entry_u16,
                            },
                            host_utf16_range: None,
                            text: entry.text.clone(),
                            code: entry.code.clone(),
                            source_flags: entry.source_flags,
                            allowed_flows: entry.allowed_flows,
                        });
                        let (sf, af) = merge_entry_masks(head_sf, head_af, entry.source_flags, entry.allowed_flows);
                        let item = CandidateItem {
                            candidate_id: 0,
                            text: full_text,
                            syllable_path: full_path,
                            alt_paths: Vec::new(),
                            consumed_keys: KeyRange {
                                start: 0,
                                end: total_keys as u32,
                            },
                            word_segments: segs,
                            is_full_coverage: true,
                            is_en_whitelist: false,
                            source_flags: sf,
                            allowed_flows: sanitize_entry_flows(sf, af),
                            score: bd.total_score as f32,
                        };
                        insert_cand(item, bd);
                    }
                }
            }
        }
    }

    if lookahead_by_text.is_empty() {
        return;
    }
    let mut ranked: Vec<(CandidateItem, ScoreBreakdown)> = lookahead_by_text.into_values().collect();
    ranked.sort_by(|a, b| {
        b.1.total_score
            .total_cmp(&a.1.total_score)
            .then_with(|| a.0.text.cmp(&b.0.text))
    });
    ranked.truncate(4);

    let insert_at = if has_en_hit { 2.min(items.len()) } else { 0 };
    let mut new_items = Vec::with_capacity(ranked.len());
    for (mut item, bd) in ranked {
        let cid = *next_cand_id;
        *next_cand_id += 1;
        item.candidate_id = cid;
        breakdowns.insert(cid, bd);
        new_items.push(item);
    }
    items.splice(insert_at..insert_at, new_items);
    items.truncate(max_cap);

    if !has_en_hit {
        if let Some(top) = items.first() {
            *default_candidate_id = Some(top.candidate_id);
            if top.syllable_path.len() >= num_slots {
                *active_display_path = top.syllable_path[..num_slots]
                    .iter()
                    .map(|code| display_pinyin(code).unwrap_or(code).to_string())
                    .collect();
            }
        }
    }
}

/// Softly diversifies the Top-8 full-coverage L1 Chinese pool (`num_slots >= 3`, unlocked)
/// so homogeneous single-character variants (e.g. `术法根据/湿法根据/师法根据` or `市发改局/是发改局/...`)
/// never monopolize all 8 slots fed to the TopBar & P3.5 neural reranker.
///
/// Guarantees:
/// - `full[0]` (L1 Top-1) is ALWAYS kept strictly at index 0.
/// - ZERO candidates are dropped; deferred variants are simply moved behind diverse picks.
fn diversify_l1_top_pool(items: &mut Vec<CandidateItem>, num_slots: usize) {
    const DIVERSITY_WINDOW: usize = RERANK_POOL_TOP_K;
    const MAX_SAME_TAIL_SUFFIX: usize = 2;
    const MAX_SAME_HEAD_PREFIX: usize = 2;
    const MAX_SAME_LAST_MULTI_WORD: usize = 3;
    const MAX_DIVERSITY_SCORE_GAP: f64 = 4.0;

    if num_slots < 3 || items.len() <= 3 {
        return;
    }
    let mut full: Vec<CandidateItem> = Vec::with_capacity(items.len());
    let mut other: Vec<CandidateItem> = Vec::new();
    for item in items.drain(..) {
        if item.is_full_coverage && !item.is_en_whitelist {
            full.push(item);
        } else {
            other.push(item);
        }
    }
    if full.len() <= 3 {
        items.extend(full);
        items.extend(other);
        return;
    }

    fn family_keys(c: &CandidateItem) -> (Option<String>, Option<String>, Option<String>) {
        let chars: Vec<char> = c.text.chars().collect();
        let (tail_suffix, head_prefix) = if chars.len() >= 3 {
            let tail: String = chars[1..].iter().collect();
            let head: String = chars[..chars.len() - 1].iter().collect();
            (Some(tail), Some(head))
        } else {
            (None, None)
        };
        let last_multi = if c.word_segments.len() >= 2 {
            c.word_segments.last().and_then(|seg| {
                if seg.text.chars().count() >= 2 {
                    Some(seg.text.clone())
                } else {
                    None
                }
            })
        } else {
            None
        };
        (tail_suffix, head_prefix, last_multi)
    }

    let mut tail_counts: HashMap<String, usize> = HashMap::new();
    let mut head_counts: HashMap<String, usize> = HashMap::new();
    let mut last_word_counts: HashMap<String, usize> = HashMap::new();

    let mut selected: Vec<CandidateItem> = Vec::with_capacity(DIVERSITY_WINDOW);
    let mut deferred: VecDeque<CandidateItem> = VecDeque::with_capacity(full.len());

    let mut iter = full.into_iter();
    if let Some(first) = iter.next() {
        let (t, h, lw) = family_keys(&first);
        if let Some(k) = t { *tail_counts.entry(k).or_insert(0) += 1; }
        if let Some(k) = h { *head_counts.entry(k).or_insert(0) += 1; }
        if let Some(k) = lw { *last_word_counts.entry(k).or_insert(0) += 1; }
        selected.push(first);
    }

    for cand in iter {
        if selected.len() >= DIVERSITY_WINDOW {
            deferred.push_back(cand);
            continue;
        }
        // Score-gap guard: never demote a deferred high-confidence candidate behind a diverse pick
        // that trails it by more than MAX_DIVERSITY_SCORE_GAP ln.
        while selected.len() < DIVERSITY_WINDOW {
            let should_flush = deferred
                .front()
                .map(|best_def| (best_def.score as f64) - (cand.score as f64) > MAX_DIVERSITY_SCORE_GAP)
                .unwrap_or(false);
            if !should_flush {
                break;
            }
            let promoted = deferred.pop_front().unwrap();
            let (pt, ph, plw) = family_keys(&promoted);
            if let Some(k) = pt { *tail_counts.entry(k).or_insert(0) += 1; }
            if let Some(k) = ph { *head_counts.entry(k).or_insert(0) += 1; }
            if let Some(k) = plw { *last_word_counts.entry(k).or_insert(0) += 1; }
            selected.push(promoted);
        }
        if selected.len() >= DIVERSITY_WINDOW {
            deferred.push_back(cand);
            continue;
        }
        let (t, h, lw) = family_keys(&cand);
        let tail_ok = t.as_ref().map(|k| tail_counts.get(k).copied().unwrap_or(0) < MAX_SAME_TAIL_SUFFIX).unwrap_or(true);
        let head_ok = h.as_ref().map(|k| head_counts.get(k).copied().unwrap_or(0) < MAX_SAME_HEAD_PREFIX).unwrap_or(true);
        let lw_ok = lw.as_ref().map(|k| last_word_counts.get(k).copied().unwrap_or(0) < MAX_SAME_LAST_MULTI_WORD).unwrap_or(true);
        if tail_ok && head_ok && lw_ok {
            if let Some(k) = t { *tail_counts.entry(k).or_insert(0) += 1; }
            if let Some(k) = h { *head_counts.entry(k).or_insert(0) += 1; }
            if let Some(k) = lw { *last_word_counts.entry(k).or_insert(0) += 1; }
            selected.push(cand);
        } else {
            deferred.push_back(cand);
        }
    }

    // Backfill to keep Top-8 full without dropping any candidate.
    let mut still_deferred: Vec<CandidateItem> = Vec::new();
    for cand in deferred {
        if selected.len() < DIVERSITY_WINDOW {
            selected.push(cand);
        } else {
            still_deferred.push(cand);
        }
    }

    items.extend(selected);
    items.extend(still_deferred);
    items.extend(other);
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
        .filter(|(_, c)| c.is_full_coverage && !c.is_en_whitelist && !c.syllable_path.is_empty())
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

    for (&slot_idx, (_, item)) in pool_slots.iter().zip(reranked_pool) {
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
        .filter(|(_, c)| c.is_full_coverage && !c.is_en_whitelist && !c.syllable_path.is_empty())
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

    let top1_item = &out[pool_slots[0]];
    let top1_is_short = top1_item.text.chars().count() <= 2;
    let top1_is_oov_personal = top1_item.word_segments.len() == 1 && {
        // Inspect the winning segment's own flags because candidate-level `source_flags`
        // can absorb `SOURCE_CORE` when deduplicated with a lower-scoring multi-char core path.
        let seg_sf = top1_item.word_segments[0].source_flags;
        (seg_sf & SOURCE_CORE) == 0
            && (seg_sf
                & (crate::engine::SOURCE_USER
                    | crate::engine::SOURCE_CONTACTS
                    | crate::engine::SOURCE_APPS))
                != 0
    };
    if order[0] != 0 {
        let margin = fused_scores[order[0]] - fused_scores[0];
        if top1_is_oov_personal {
            let tau_personal = if has_prev { 1.5 } else { 2.5 };
            if margin < tau_personal {
                return out;
            }
        }
        let tau_short = if has_prev { tau_ctx_short } else { tau_iso_short };
        if top1_is_short && margin < tau_short {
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
            syllable_path: if en { vec![] } else { vec!["aa".into()] },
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
        // and >24 single chars for "fu" so bypassing MAX_EDGES_PER_SPAN=24 when locked is tested.
        let mut words: Vec<(String, TndatWordEntry)> = vec![
            mk("xrfuil", "悬浮窗", 3, -1.0),
            mk("xrfu", "悬浮", 2, -1.2),
            mk("xr", "选", 1, -0.5),
            mk("xr", "悬", 1, -0.8),
            mk("il", "窗", 1, -0.6),
        ];
        // Add 26 unique single-char entries for "fu"
        for (idx, ch) in "浮夫父福富府复副付负服妇附赴肤腐辐傅覆赋缚抚伏符扶阜".chars().enumerate() {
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

        // Case 2: single syllable "fu" locked -> ALL 26 single-char entries surfaced (> MAX_EDGES_PER_SPAN=24!)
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
        assert!(single_chars.len() >= 26, "expected all 26 single chars for locked 'fu', got {}", single_chars.len());
    }

    #[test]
    fn real_core_assets_uifagdju_and_locked_shi_include_expected_candidates() {
        use std::collections::BTreeMap;
        use crate::overlay_trie::CoreDict;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets");
        let core_path = base.join("core.tndat1");
        let lm_path = base.join("lm.tngm1");
        if !core_path.is_file() || !lm_path.is_file() {
            return;
        }
        let core_bytes = std::fs::read(&core_path).expect("read core.tndat1");
        let lm_bytes = std::fs::read(&lm_path).expect("read lm.tngm1");
        let core_dict = CoreDict::from_bytes(&core_bytes).expect("decode core.tndat1");
        let overlay = OverlayTrie::new(core_dict, None);
        let lm = TngmLm::from_bytes(&lm_bytes).expect("decode lm.tngm1");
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

        let phys_keys: Vec<KeyInput> = "uifagdju"
            .chars()
            .enumerate()
            .map(|(i, c)| KeyInput::PhysicalKey {
                ch: c.to_string(),
                monotonic_ts_ms: (i + 1) as u64,
            })
            .collect();

        // 1. Physical keys uifagdju -> 市发改局 MUST appear in candidates
        let out_phys = decode_beam(
            &phys_keys, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let pos_sfgj_phys = out_phys.items.iter().position(|c| c.text == "市发改局");
        println!(
            "uifagdju phys: total={} pos_市发改局={:?} top10={:?}",
            out_phys.items.len(),
            pos_sfgj_phys,
            out_phys.items.iter().take(10).map(|c| c.text.as_str()).collect::<Vec<_>>()
        );
        assert!(pos_sfgj_phys.is_some(), "expected '市发改局' in uifagdju physical candidates");

        // 2. SoftKeyTouch on Standard14 mapping u,i,f,a,g,d,j,u -> key_ids
        let soft_keys: Vec<KeyInput> = "uifagdju"
            .chars()
            .enumerate()
            .map(|(i, c)| {
                let kid = match c {
                    'q' | 'w' => "QW",
                    'e' | 'r' => "ER",
                    't' | 'y' => "TY",
                    'u' | 'i' => "UI",
                    'o' | 'p' => "OP",
                    'a' | 's' => "AS",
                    'd' | 'f' => "DF",
                    'g' | 'h' => "GH",
                    'j' | 'k' => "JK",
                    'l' => "L",
                    'z' | 'x' => "ZX",
                    'c' | 'v' => "CV",
                    'b' | 'n' => "BN",
                    'm' => "M",
                    _ => unreachable!(),
                };
                KeyInput::SoftKeyTouch {
                    key_id: kid.to_string(),
                    norm_x: 0.5,
                    norm_y: 0.5,
                    monotonic_ts_ms: (i + 1) as u64,
                }
            })
            .collect();
        let out_soft = decode_beam(
            &soft_keys, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let pos_sfgj_soft = out_soft.items.iter().position(|c| c.text == "市发改局");
        println!(
            "uifagdju soft: total={} pos_市发改局={:?} top10={:?}",
            out_soft.items.len(),
            pos_sfgj_soft,
            out_soft.items.iter().take(10).map(|c| c.text.as_str()).collect::<Vec<_>>()
        );

        // 3. Locking slot 0 ("ui" = shi), slots 0..=2 ("ui/fa/gd"), and all 4 slots ("ui/fa/gd/ju")
        // ALL MUST include single char '市' within first 30 candidates with full-coverage default!
        let cases: Vec<(&str, BTreeMap<u32, String>)> = vec![
            ("lock_slot0", BTreeMap::from([(0u32, "ui".to_string())])),
            (
                "lock_0_1_2",
                BTreeMap::from([
                    (0u32, "ui".to_string()),
                    (1u32, "fa".to_string()),
                    (2u32, "gd".to_string()),
                ]),
            ),
            (
                "lock_all_4",
                BTreeMap::from([
                    (0u32, "ui".to_string()),
                    (1u32, "fa".to_string()),
                    (2u32, "gd".to_string()),
                    (3u32, "ju".to_string()),
                ]),
            ),
        ];
        for (name, locks) in cases {
            let out = decode_beam(
                &phys_keys, &config, &locks, &BTreeMap::new(), None,
                &overlay, &lm, &touch, &NoPersonal, &weights,
            );
            assert!(out.default_candidate_id.is_some());
            let def = out.items.iter().find(|c| Some(c.candidate_id) == out.default_candidate_id).unwrap();
            assert!(def.is_full_coverage && !def.is_en_whitelist);
            let pos_shi = out.items.iter().position(|c| c.text == "市");
            println!(
                "{name}: total={} pos_市={:?} def={}",
                out.items.len(),
                pos_shi,
                def.text
            );
            assert!(
                pos_shi.map(|p| p < 30).unwrap_or(false),
                "{name}: expected single char '市' in top 30, got {pos_shi:?}"
            );
        }
    }

    #[test]
    fn real_core_assets_uuli_includes_shuli_variants() {
        use std::collections::BTreeMap;
        use crate::overlay_trie::CoreDict;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets");
        let core_path = base.join("core.tndat1");
        let lm_path = base.join("lm.tngm1");
        if !core_path.is_file() || !lm_path.is_file() {
            return;
        }
        let core_dict = CoreDict::from_bytes(&std::fs::read(&core_path).unwrap()).unwrap();
        let overlay = OverlayTrie::new(core_dict, None);
        let lm = TngmLm::from_bytes(&std::fs::read(&lm_path).unwrap()).unwrap();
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

        let phys_keys: Vec<KeyInput> = "uuli"
            .chars()
            .enumerate()
            .map(|(i, c)| KeyInput::PhysicalKey {
                ch: c.to_string(),
                monotonic_ts_ms: (i + 1) as u64,
            })
            .collect();
        let out = decode_beam(
            &phys_keys, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let pos_shuli1 = out.items.iter().position(|c| c.text == "梳理");
        let pos_shuli2 = out.items.iter().position(|c| c.text == "疏理");
        println!(
            "uuli phys: total={} pos_梳理={:?} pos_疏理={:?} top10={:?}",
            out.items.len(),
            pos_shuli1,
            pos_shuli2,
            out.items.iter().take(10).map(|c| c.text.as_str()).collect::<Vec<_>>()
        );
        assert!(pos_shuli1.is_some(), "expected '梳理' in uuli candidates");
        assert!(pos_shuli2.is_some(), "expected '疏理' in uuli candidates");
    }

    #[test]
    fn long_sentence_soft_key_touch_applies_floor_while_short_stays_exact() {
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram,
            FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::xiaohe_table_sha256;
        use crate::FLOW_ALL;
        use std::collections::BTreeMap;

        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let words = vec![
            ("ni".to_string(), TndatWordEntry { word_id: 3, text: "你".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("hc".to_string(), TndatWordEntry { word_id: 4, text: "好".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("ma".to_string(), TndatWordEntry { word_id: 5, text: "吗".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("wo".to_string(), TndatWordEntry { word_id: 6, text: "我".into(), syllable_count: 1, base_log_prob_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
        ];
        let vocab_n = 7usize;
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

        let soft_pair = |k1: &str, k2: &str, ts: u64| -> [KeyInput; 2] {
            [
                KeyInput::SoftKeyTouch {
                    key_id: k1.into(),
                    norm_x: 0.0,
                    norm_y: 0.5,
                    monotonic_ts_ms: ts,
                },
                KeyInput::SoftKeyTouch {
                    key_id: k2.into(),
                    norm_x: 0.0,
                    norm_y: 0.5,
                    monotonic_ts_ms: ts + 1,
                },
            ]
        };

        // 3 slots (ni hc ma): NO floor applied
        let mut keys3 = Vec::new();
        keys3.extend_from_slice(&soft_pair("BN", "UI", 1));
        keys3.extend_from_slice(&soft_pair("GH", "CV", 3));
        keys3.extend_from_slice(&soft_pair("M", "AS", 5));
        let out3 = decode_beam(
            &keys3, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let c3 = out3.items.iter().find(|c| c.text == "你好吗").unwrap();
        let bd3 = out3.breakdowns.get(&c3.candidate_id).unwrap();

        let scene = TouchSceneKey {
            layout_id: config.layout_id,
            hand_mode: config.hand_mode,
            keyboard_width_px: config.keyboard_width_px,
        };
        let raw_sum3: f64 = [
            (&keys3[0], 'n'), (&keys3[1], 'i'),
            (&keys3[2], 'h'), (&keys3[3], 'c'),
            (&keys3[4], 'm'), (&keys3[5], 'a'),
        ]
        .iter()
        .map(|(k, ch)| touch.touch_log_prob_f64(scene, k, *ch))
        .sum();
        assert!(
            (bd3.touch_ln - raw_sum3).abs() < 1e-9,
            "3-slot decode must NOT clamp touch_ln: got {} vs raw {}",
            bd3.touch_ln,
            raw_sum3
        );

        // 4 slots (ni hc ma wo): per-key soft floor -2.0 MUST apply
        let mut keys4 = keys3.clone();
        keys4.extend_from_slice(&soft_pair("QW", "OP", 7));
        let out4 = decode_beam(
            &keys4, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let c4 = out4.items.iter().find(|c| c.text == "你好吗我").unwrap();
        let bd4 = out4.breakdowns.get(&c4.candidate_id).unwrap();
        let floored_sum4: f64 = [
            (&keys4[0], 'n'), (&keys4[1], 'i'),
            (&keys4[2], 'h'), (&keys4[3], 'c'),
            (&keys4[4], 'm'), (&keys4[5], 'a'),
            (&keys4[6], 'w'), (&keys4[7], 'o'),
        ]
        .iter()
        .map(|(k, ch)| touch.touch_log_prob_f64(scene, k, *ch).max(SOFT_KEY_TOUCH_FLOOR_LN))
        .sum();
        let raw_sum4: f64 = [
            (&keys4[0], 'n'), (&keys4[1], 'i'),
            (&keys4[2], 'h'), (&keys4[3], 'c'),
            (&keys4[4], 'm'), (&keys4[5], 'a'),
            (&keys4[6], 'w'), (&keys4[7], 'o'),
        ]
        .iter()
        .map(|(k, ch)| touch.touch_log_prob_f64(scene, k, *ch))
        .sum();
        assert!(
            (bd4.touch_ln - floored_sum4).abs() < 1e-9,
            "4-slot decode MUST apply {} soft floor: got {} vs floored {} (raw {})",
            SOFT_KEY_TOUCH_FLOOR_LN,
            bd4.touch_ln,
            floored_sum4,
            raw_sum4
        );
        assert!(bd4.touch_ln >= raw_sum4);
    }

    #[test]
    fn oov_floor_separates_pure_ext_from_contacts_apps_user() {
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram,
            TnshdEntry, TnshdFile, FORMAT_VERSION_V1, MAGIC_TNGM1, MAGIC_TNSHD1,
            TNGM1_HEADER_SIZE, TNSHD1_HEADER_SIZE,
        };
        use crate::overlay_trie::{CoreDict, OverlayShard};
        use crate::xiaohe_table::xiaohe_table_sha256;
        use std::collections::BTreeMap;

        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -18.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let tndat = CoreDict::build_tndat_file(special, vec![]);
        let core_bytes = tndat.encode();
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
            vocab_size: 3,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: vec![
                TngmUnigram { prob_ln: -18.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            ],
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        });
        let touch = TouchModel::default();
        let weights = ScoringWeights::default();
        let mut config = SessionConfig::default();
        config.readable_source_mask =
            SOURCE_CORE | crate::engine::SOURCE_EXT | crate::engine::SOURCE_CONTACTS;

        let keys: Vec<KeyInput> = "cewd"
            .chars()
            .enumerate()
            .map(|(i, c)| KeyInput::PhysicalKey {
                ch: c.to_string(),
                monotonic_ts_ms: (i + 1) as u64,
            })
            .collect();

        let mk_shard = |id: &str, word: &str, sf: u32| -> OverlayShard {
            let file = TnshdFile {
                common: CommonHeader {
                    magic: MAGIC_TNSHD1.into(),
                    format_version: FORMAT_VERSION_V1,
                    header_size: TNSHD1_HEADER_SIZE as u32,
                    flags: 0,
                    payload_size: 0,
                    xiaohe_table_sha256: xiaohe_table_sha256(),
                },
                shard_id_hash: 42,
                default_source_flags: sf,
                default_allowed_flows: FLOW_LOCAL_DECODE,
                entries: vec![TnshdEntry {
                    code: "cewd".into(),
                    word: word.into(),
                    freq_score_ln: 0.0,
                    source_flags: sf,
                    allowed_flows: FLOW_LOCAL_DECODE,
                }],
            };
            OverlayShard::from_bytes(id.into(), id.into(), &file.encode().unwrap(), None, None)
                .unwrap()
        };

        // Pure SOURCE_EXT 2-char OOV word -> floor -7.8
        let mut ext_overlay = OverlayTrie::new(CoreDict::from_bytes(&core_bytes).unwrap(), None);
        ext_overlay.mount_shard(mk_shard("ext_shard", "测外", crate::engine::SOURCE_EXT));
        let out_ext = decode_beam(
            &keys, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &ext_overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let c_ext = out_ext.items.iter().find(|c| c.text == "测外").unwrap();
        let bd_ext = out_ext.breakdowns.get(&c_ext.candidate_id).unwrap();
        assert!(
            (bd_ext.ngram_ln - (-7.8)).abs() < 1e-6,
            "pure SOURCE_EXT 2-char OOV floor should be -7.8, got {}",
            bd_ext.ngram_ln
        );

        // SOURCE_CONTACTS 2-char OOV word -> floor -6.2
        let mut contacts_overlay =
            OverlayTrie::new(CoreDict::from_bytes(&core_bytes).unwrap(), None);
        contacts_overlay.mount_shard(mk_shard(
            "contacts_shard",
            "测人",
            crate::engine::SOURCE_CONTACTS,
        ));
        let out_contacts = decode_beam(
            &keys, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &contacts_overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let c_contacts = out_contacts.items.iter().find(|c| c.text == "测人").unwrap();
        let bd_contacts = out_contacts.breakdowns.get(&c_contacts.candidate_id).unwrap();
        assert!(
            (bd_contacts.ngram_ln - (-6.2)).abs() < 1e-6,
            "SOURCE_CONTACTS 2-char OOV floor should be -6.2, got {}",
            bd_contacts.ngram_ln
        );
        assert!(bd_contacts.ngram_ln > bd_ext.ngram_ln);

        // Pure SOURCE_USER 2-char OOV word -> core-equivalent floor -9.8
        let user_personal = {
            struct UserOnly;
            impl PersonalLookup for UserOnly {
                fn unigram_freq(&self, word: &str) -> f64 {
                    if word == "测用" { 1.0 } else { 0.0 }
                }
                fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
                fn penalty_count(&self, _: &str) -> f64 { 0.0 }
                fn user_words_for_code(&self, code: &str) -> Vec<(String, f32, u32, u32)> {
                    if code == "cewd" {
                        vec![("测用".into(), 0.0, crate::engine::SOURCE_USER, FLOW_LOCAL_DECODE)]
                    } else {
                        Vec::new()
                    }
                }
                fn has_user_prefix(&self, prefix: &str) -> bool {
                    "cewd".starts_with(prefix)
                }
            }
            UserOnly
        };
        let mut user_cfg = config.clone();
        user_cfg.readable_source_mask = SOURCE_CORE | crate::engine::SOURCE_USER;
        let user_overlay = OverlayTrie::new(CoreDict::from_bytes(&core_bytes).unwrap(), None);
        let out_user = decode_beam(
            &keys, &user_cfg, &BTreeMap::new(), &BTreeMap::new(), None,
            &user_overlay, &lm, &touch, &user_personal, &weights,
        );
        let c_user = out_user.items.iter().find(|c| c.text == "测用").unwrap();
        let bd_user = out_user.breakdowns.get(&c_user.candidate_id).unwrap();
        assert!(
            (bd_user.ngram_ln - (-9.8)).abs() < 1e-6,
            "pure SOURCE_USER 2-char OOV floor should be -9.8, got {}",
            bd_user.ngram_ln
        );
    }

    #[test]
    fn fusion_rerank_protects_oov_personal_top1_with_ctx_override() {
        let top1 = CandidateItem {
            candidate_id: 1,
            text: "市政数局".into(),
            syllable_path: vec!["ui".into(), "vg".into(), "uu".into(), "ju".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 8 },
            word_segments: vec![WordSeg {
                seg_idx: 0,
                slot_range: SlotRange { start: 0, end: 4 },
                cand_utf16_range: Utf16Range { start: 0, end: 4 },
                host_utf16_range: None,
                text: "市政数局".into(),
                code: "uivguuju".into(),
                source_flags: crate::engine::SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE,
            }],
            is_full_coverage: true,
            is_en_whitelist: false,
            // Simulate push_state OR-merging SOURCE_CORE from the lower-scoring 4-char core path.
            source_flags: SOURCE_CORE | crate::engine::SOURCE_USER,
            allowed_flows: FLOW_LOCAL_DECODE,
            score: -5.2,
        };
        let top2 = CandidateItem {
            candidate_id: 2,
            text: "市政数据".into(),
            syllable_path: vec!["ui".into(), "vg".into(), "uu".into(), "ju".into()],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 8 },
            word_segments: vec![],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score: -10.0,
        };
        let items = vec![top1, top2];

        // Isolated: margin 2.4 < 2.5 -> keeps 市政数局
        let iso_hold = apply_fusion_rerank_scores(&items, &[0.0, 2.4], false, 0.0, 0.0, 8);
        assert_eq!(iso_hold[0].text, "市政数局");

        // Isolated: margin 2.6 >= 2.5 -> allows override
        let iso_flip = apply_fusion_rerank_scores(&items, &[0.0, 2.6], false, 0.0, 0.0, 8);
        assert_eq!(iso_flip[0].text, "市政数据");

        // Contextual: margin 1.4 < 1.5 -> keeps 市政数局
        let ctx_hold = apply_fusion_rerank_scores(&items, &[0.0, 1.4], true, 0.0, 0.0, 8);
        assert_eq!(ctx_hold[0].text, "市政数局");

        // Contextual: margin 1.6 >= 1.5 -> allows contextual override to 市政数据
        let ctx_flip = apply_fusion_rerank_scores(&items, &[0.0, 1.6], true, 0.0, 0.0, 8);
        assert_eq!(ctx_flip[0].text, "市政数据");
    }

    #[test]
    fn repeated_h_special_case_and_rerank_protection() {
        use std::collections::BTreeMap;
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram,
            FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::{xiaohe_table_sha256, LayoutId};
        use crate::FLOW_ALL;

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let words = vec![
            ("hh".into(), TndatWordEntry { word_id: 3, text: "行".into(), syllable_count: 1, base_log_prob_ln: -0.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("hg".into(), TndatWordEntry { word_id: 4, text: "更".into(), syllable_count: 1, base_log_prob_ln: -0.6, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("gg".into(), TndatWordEntry { word_id: 5, text: "刚".into(), syllable_count: 1, base_log_prob_ln: -0.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("aa".into(), TndatWordEntry { word_id: 6, text: "啊".into(), syllable_count: 1, base_log_prob_ln: -0.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
        ];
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
            vocab_size: 7,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: (0..7)
                .map(|_| TngmUnigram {
                    prob_ln: -2.0,
                    bow_ln: 0.0,
                })
                .collect(),
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        });
        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }
        let touch = TouchModel::default();
        let personal = NoPersonal;
        let weights = ScoringWeights::default();
        let cfg = SessionConfig::default();

        let phys = |ch: char, i: u64| KeyInput::PhysicalKey {
            ch: ch.to_string(),
            monotonic_ts_ms: i,
        };
        let soft = |id: &str, x: f32, i: u64| KeyInput::SoftKeyTouch {
            key_id: id.into(),
            norm_x: x,
            norm_y: 0.5,
            monotonic_ts_ms: i,
        };

        // 1. Physical `hh` -> Slot-2 "哈哈", Top-1 stays "行"
        let hh_keys = vec![phys('h', 1), phys('h', 2)];
        let hh_out = decode_beam(&hh_keys, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(hh_out.items[0].text, "行");
        assert_eq!(hh_out.items[1].text, "哈哈");
        assert_eq!(hh_out.default_candidate_id, Some(hh_out.items[0].candidate_id));

        // 2. Physical `hhh` and `hhhhh` -> exact-length Top-1, full coverage 0..total_keys, non-empty active_display_path
        let hhh_keys = vec![phys('h', 1), phys('h', 2), phys('h', 3)];
        let hhh_out = decode_beam(&hhh_keys, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(hhh_out.items[0].text, "哈哈哈");
        assert_eq!(hhh_out.items[0].consumed_keys, KeyRange { start: 0, end: 3 });
        assert_eq!(hhh_out.default_candidate_id, Some(hhh_out.items[0].candidate_id));
        assert!(!hhh_out.active_display_path.is_empty());

        let h5_keys: Vec<_> = (0..5).map(|i| phys('h', i)).collect();
        let h5_out = decode_beam(&h5_keys, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(h5_out.items[0].text, "哈哈哈哈哈");
        assert_eq!(h5_out.items[0].consumed_keys, KeyRange { start: 0, end: 5 });
        assert_eq!(h5_out.default_candidate_id, Some(h5_out.items[0].candidate_id));
        assert_eq!(h5_out.active_display_path.len(), 2);

        // 3. Soft GH keys: left-biased (avg_norm_x < 0.35) -> Slot-2; right-biased (>= 0.35) -> Top-1
        let left_gh: Vec<_> = (0..4).map(|i| soft("GH", 0.2, i)).collect();
        let left_out = decode_beam(&left_gh, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(left_out.items[1].text, "哈哈哈哈");
        assert_ne!(left_out.default_candidate_id, Some(left_out.items[1].candidate_id));

        let right_gh: Vec<_> = (0..4).map(|i| soft("GH", 0.75, i)).collect();
        let right_out = decode_beam(&right_gh, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(right_out.items[0].text, "哈哈哈哈");
        assert_eq!(right_out.default_candidate_id, Some(right_out.items[0].candidate_id));
        assert!(!right_out.active_display_path.is_empty());

        // 4. LowConflict14 FH keys trigger, Standard14 FH does not
        let mut lc_cfg = cfg.clone();
        lc_cfg.layout_id = LayoutId::LowConflict14;
        let fh_keys: Vec<_> = (0..3).map(|i| soft("FH", 0.7, i)).collect();
        let lc_out = decode_beam(&fh_keys, &lc_cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(lc_out.items[0].text, "哈哈哈");

        // 5. Mixed physical + soft 'h' keys
        let mixed = vec![phys('h', 1), soft("GH", 0.8, 2), phys('h', 3)];
        let mixed_out = decode_beam(&mixed, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert_eq!(mixed_out.items[0].text, "哈哈哈");

        // 6. Non-`h` keys MUST NOT trigger
        let g5: Vec<_> = (0..5).map(|i| phys('g', i)).collect();
        let g5_out = decode_beam(&g5, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert!(g5_out.items.iter().all(|c| !c.text.contains('哈')));

        let a5: Vec<_> = (0..5).map(|i| phys('a', i)).collect();
        let a5_out = decode_beam(&a5, &cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert!(a5_out.items.iter().all(|c| !c.text.contains('哈')));

        // 7. Rerank protection: synthetic item stays pinned in both apply_rerank_scores & apply_fusion_rerank_scores
        let ha_synth = CandidateItem {
            candidate_id: 900,
            text: "哈哈哈哈".into(),
            syllable_path: vec![],
            alt_paths: vec![],
            consumed_keys: KeyRange { start: 0, end: 4 },
            word_segments: vec![],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score: 0.0,
        };
        let mut pool_items = vec![
            ha_synth,
            mk_cand(1, "行行", -1.0, true, false),
            mk_cand(2, "刚刚", -1.5, true, false),
        ];
        let mut neural = HashMap::new();
        neural.insert(900, -100.0);
        neural.insert(1, -10.0);
        neural.insert(2, 10.0);
        let reranked = apply_rerank_scores(&pool_items, &neural, 1.0);
        assert_eq!(reranked[0].text, "哈哈哈哈");
        assert_eq!(reranked[1].text, "刚刚");
        assert_eq!(reranked[2].text, "行行");

        // Fusion rerank pool has ONLY the 2 real Chinese candidates (synthetic excluded)
        let fused = apply_fusion_rerank_scores(&pool_items, &[0.0, 5.0], false, 2.0, 0.0, 8);
        assert_eq!(fused[0].text, "哈哈哈哈");
        assert_eq!(fused[1].text, "刚刚");
        assert_eq!(fused[2].text, "行行");

        // Also when synthetic item is pinned at Slot-2 (index 1)
        pool_items.swap(0, 1);
        let fused_slot2 = apply_fusion_rerank_scores(&pool_items, &[0.0, 5.0], false, 2.0, 0.0, 8);
        assert_eq!(fused_slot2[0].text, "刚刚");
        assert_eq!(fused_slot2[1].text, "哈哈哈哈");
        assert_eq!(fused_slot2[2].text, "行行");

        // 8. locked_syllables suppresses repeated-h synthesis
        let mut locked = BTreeMap::new();
        locked.insert(0u32, "hh".to_string());
        let locked_out = decode_beam(&hh_keys, &cfg, &locked, &BTreeMap::new(), None, &overlay, &lm, &touch, &personal, &weights);
        assert!(locked_out.items.iter().all(|c| !c.text.contains('哈')));

        // 9. hh stays pinned at Slot-2 even when EN whitelist hits on `hh`
        use crate::binary_format::{TnenwEntry, TnenwFile};
        let en_file = TnenwFile::build(
            xiaohe_table_sha256(),
            vec![TnenwEntry {
                display: "hh".into(),
                lower: "hh".into(),
                freq_prior_ln: -0.1,
                min_key_len: 2,
            }],
        );
        let core_with_en = CoreDict::from_bytes(&tndat.encode()).unwrap();
        let overlay_with_en = OverlayTrie::new(core_with_en, Some(en_file));
        let mut en_cfg = cfg.clone();
        en_cfg.allow_en_whitelist = true;
        let hh_en_out = decode_beam(&hh_keys, &en_cfg, &BTreeMap::new(), &BTreeMap::new(), None, &overlay_with_en, &lm, &touch, &personal, &weights);
        assert_eq!(hh_en_out.items[0].text, "行");
        assert_eq!(hh_en_out.items[1].text, "哈哈");
        assert_eq!(hh_en_out.items[2].text, "hh");
        assert!(hh_en_out.items[2].is_en_whitelist);
        assert_eq!(hh_en_out.default_candidate_id, Some(hh_en_out.items[0].candidate_id));
    }

    #[test]
    fn adaptive_edge_cap_uses_24_short_and_16_long() {
        use std::collections::BTreeMap;
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram, FORMAT_VERSION_V1,
            MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::xiaohe_table_sha256;

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let mut next_id = 3u32;
        let mut mk = |code: &str, text: &str, syls: u8, lp: f32| {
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
                    allowed_flows: FLOW_LOCAL_DECODE,
                },
            )
        };

        let mut words: Vec<(String, TndatWordEntry)> = Vec::new();
        let pairs = [
            "你好", "尼豪", "你号", "尼好", "妮好", "泥好", "逆好", "拟好",
            "匿好", "腻好", "霓好", "呢好", "倪好", "溺好", "睨好", "祢好",
            "你浩", "你耗", "你毫", "你嚎", "你镐", "你蒿", "你蚝", "你貉",
            "你皓", "你灏",
        ];
        for (idx, w) in pairs.iter().enumerate() {
            words.push(mk("nihc", w, 2, -1.0 - (idx as f32) * 0.01));
        }
        for (code, ch) in [("de", "的"), ("me", "么"), ("ba", "吧"), ("ma", "吗")] {
            words.push(mk(code, ch, 1, -0.5));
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
        let cfg = SessionConfig::default();
        let weights = ScoringWeights::default();

        struct NoPersonal;
        impl PersonalLookup for NoPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, _: &str, _: &str) -> f64 { 0.0 }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        let mk_keys = |s: &str| -> Vec<KeyInput> {
            s.chars()
                .enumerate()
                .map(|(i, c)| KeyInput::PhysicalKey {
                    ch: c.to_string(),
                    monotonic_ts_ms: (i + 1) as u64,
                })
                .collect()
        };

        // 4 slots (< 6): MAX_EDGES_PER_SPAN = 24
        let out_short = decode_beam(
            &mk_keys("nihcdeme"),
            &cfg,
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            &overlay,
            &lm,
            &touch,
            &NoPersonal,
            &weights,
        );
        let short_full = out_short.items.iter().filter(|c| c.is_full_coverage).count();
        assert_eq!(short_full, MAX_EDGES_PER_SPAN);

        // 6 slots (>= 6): MAX_EDGES_PER_SPAN_LONG = 16
        let out_long = decode_beam(
            &mk_keys("nihcdemebama"),
            &cfg,
            &BTreeMap::new(),
            &BTreeMap::new(),
            None,
            &overlay,
            &lm,
            &touch,
            &NoPersonal,
            &weights,
        );
        let long_full = out_long.items.iter().filter(|c| c.is_full_coverage).count();
        assert_eq!(long_full, MAX_EDGES_PER_SPAN_LONG);
    }

    #[test]
    fn source_ext_merged_with_user_keeps_ext_oov_floor() {
        use crate::engine::{SOURCE_APPS, SOURCE_CONTACTS, SOURCE_EXT, SOURCE_USER};
        // EXT | USER must keep EXT floor (-7.2 for 3-char, -6.8 for 4-char), NOT demote to USER
        assert_eq!(non_core_oov_floor(0, SOURCE_EXT | SOURCE_USER, 3), Some(-7.2));
        assert_eq!(non_core_oov_floor(0, SOURCE_EXT | SOURCE_USER, 4), Some(-6.8));
        assert_eq!(non_core_oov_floor(0, SOURCE_EXT, 3), Some(-7.2));
        // CONTACTS | APPS always takes highest priority
        assert_eq!(non_core_oov_floor(0, SOURCE_CONTACTS | SOURCE_EXT | SOURCE_USER, 3), Some(-5.8));
        assert_eq!(non_core_oov_floor(0, SOURCE_APPS | SOURCE_USER, 4), Some(-5.5));
        // Pure USER keeps 2-char at -9.8 (legacy contract) and lifts 3/4-char to -8.6/-8.4
        assert_eq!(non_core_oov_floor(0, SOURCE_USER, 2), Some(-9.8));
        assert_eq!(non_core_oov_floor(0, SOURCE_USER, 3), Some(-8.6));
        assert_eq!(non_core_oov_floor(0, SOURCE_USER, 4), Some(-8.4));
        // Core word (word_id != 0) gets no OOV floor
        assert_eq!(non_core_oov_floor(42, SOURCE_EXT | SOURCE_USER, 3), None);
    }

    #[test]
    fn single_char_user_unigram_damped_in_multi_slot_decode() {
        use std::collections::BTreeMap;
        use crate::binary_format::{
            CommonHeader, TndatWordEntry, TngmFile, TngmQuantMode, TngmUnigram, FORMAT_VERSION_V1,
            MAGIC_TNGM1, TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::CoreDict;
        use crate::xiaohe_table::xiaohe_table_sha256;

        let w = ScoringWeights {
            user_unigram_scale_a: 0.85,
            user_unigram_per_syl_cap_u_max: 1.15,
            user_bigram_scale_b: 0.45,
            user_bigram_sentence_cap_b_max: 2.5,
            ..ScoringWeights::default()
        };
        let single_multi = user_unigram_bonus_ln(1, 4, 10.0, &w);
        let single_iso = user_unigram_bonus_ln(1, 1, 10.0, &w);
        assert!(single_multi <= 0.55 + 1e-9);
        assert!(single_multi < single_iso * 0.5);
        assert!((user_unigram_bonus_ln(4, 4, 10.0, &w) - 4.0 * 1.15).abs() < 1e-9);

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -18.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let words = vec![
            ("rfgsving".into(), TndatWordEntry { word_id: 3, text: "人工智能".into(), syllable_count: 4, base_log_prob_ln: -7.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE }),
            ("rf".into(), TndatWordEntry { word_id: 4, text: "人".into(), syllable_count: 1, base_log_prob_ln: -6.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE }),
            ("gs".into(), TndatWordEntry { word_id: 5, text: "工".into(), syllable_count: 1, base_log_prob_ln: -8.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE }),
            ("vi".into(), TndatWordEntry { word_id: 6, text: "知".into(), syllable_count: 1, base_log_prob_ln: -7.4, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE }),
            ("ng".into(), TndatWordEntry { word_id: 7, text: "能".into(), syllable_count: 1, base_log_prob_ln: -7.9, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE }),
        ];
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
            vocab_size: 8,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: vec![
                TngmUnigram { prob_ln: -12.0, bow_ln: -0.1 },
                TngmUnigram { prob_ln: 0.0, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -5.5, bow_ln: -0.1 },
                TngmUnigram { prob_ln: -7.0, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -6.1, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -8.1, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -7.4, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -7.9, bow_ln: -0.35 },
            ],
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        });

        struct HeavySingleUser;
        impl PersonalLookup for HeavySingleUser {
            fn unigram_freq(&self, w: &str) -> f64 {
                match w {
                    "人" => 10.0,
                    "工" => 5.0,
                    "知" => 4.0,
                    "能" => 6.0,
                    _ => 0.0,
                }
            }
            fn bigram_freq(&self, p: &str, c: &str) -> f64 {
                match (p, c) {
                    ("人", "工") => 5.0,
                    ("工", "知") => 4.0,
                    ("知", "能") => 4.0,
                    _ => 0.0,
                }
            }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
        }

        let keys: Vec<KeyInput> = "rfgsving"
            .chars()
            .enumerate()
            .map(|(i, c)| KeyInput::PhysicalKey { ch: c.to_string(), monotonic_ts_ms: (i + 1) as u64 })
            .collect();
        let out = decode_beam(&keys, &SessionConfig::default(), &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &TouchModel::default(), &HeavySingleUser, &w);
        assert_eq!(out.items[0].text, "人工智能");
    }

    #[test]
    fn real_core_assets_ranking_regressions_fixed() {
        use std::collections::BTreeMap;
        use std::path::PathBuf;
        use crate::binary_format::{
            CommonHeader, MmapTndat, MmapTngm, TnshdEntry, TnshdFile, FORMAT_VERSION_V1,
            MAGIC_TNSHD1, TNSHD1_HEADER_SIZE,
        };
        use crate::engine::{FLOW_ALL, SOURCE_EXT, SOURCE_USER};
        use crate::overlay_trie::{CoreDict, OverlayShard};
        use crate::xiaohe_table::{xiaohe_table_sha256, LayoutId};

        let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let base_dir = manifest_path.parent().unwrap();
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        let core_path = base_dir.join(manifest["core_dict"]["file"].as_str().unwrap());
        let lm_path = base_dir.join(manifest["ngram_lm"]["file"].as_str().unwrap());
        let core = CoreDict::from_mmap(MmapTndat::open_and_verify(&core_path, None).unwrap());
        let lm = TngmLm::from_mmap(MmapTngm::open_and_verify(&lm_path, None).unwrap());
        let weights: ScoringWeights =
            serde_json::from_value(manifest["scoring_reference"].clone()).unwrap();
        let mut overlay = OverlayTrie::new(core, None);

        let shard = TnshdFile {
            common: CommonHeader {
                magic: MAGIC_TNSHD1.into(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            default_source_flags: SOURCE_EXT,
            default_allowed_flows: FLOW_ALL,
            shard_id_hash: 0,
            entries: vec![
                TnshdEntry { code: "uhgebj".into(), word: "上个班".into(), freq_score_ln: 7.08, source_flags: SOURCE_EXT, allowed_flows: FLOW_ALL },
                TnshdEntry { code: "uhgebjxm".into(), word: "上个班先".into(), freq_score_ln: 7.08, source_flags: SOURCE_EXT, allowed_flows: FLOW_ALL },
                TnshdEntry { code: "moyu".into(), word: "摸鱼".into(), freq_score_ln: 7.08, source_flags: SOURCE_EXT, allowed_flows: FLOW_ALL },
                TnshdEntry { code: "mogeyu".into(), word: "摸个鱼".into(), freq_score_ln: 7.08, source_flags: SOURCE_EXT, allowed_flows: FLOW_ALL },
                TnshdEntry { code: "mogeyuxm".into(), word: "摸个鱼先".into(), freq_score_ln: 7.08, source_flags: SOURCE_EXT, allowed_flows: FLOW_ALL },
            ],
        };
        overlay.mount_shard(OverlayShard::from_file("colloquial".into(), "colloquial".into(), shard));

        struct DevicePoisonedUser;
        impl PersonalLookup for DevicePoisonedUser {
            fn unigram_freq(&self, w: &str) -> f64 {
                match w {
                    "人" => 10.0,
                    "工" => 5.0,
                    "知" => 4.0,
                    "能" => 6.0,
                    "人工" => 9.0,
                    "智能" => 10.0,
                    "上" => 17.0,
                    "个" => 20.0,
                    "班" => 3.0,
                    "先" => 5.0,
                    "摸" => 1.0,
                    "鱼" => 3.0,
                    "上个班" => 2.0,
                    _ => 0.0,
                }
            }
            fn bigram_freq(&self, p: &str, c: &str) -> f64 {
                match (p, c) {
                    ("人", "工") => 5.0,
                    ("工", "知") => 4.0,
                    ("知", "能") => 4.0,
                    ("人工", "智能") => 9.0,
                    _ => 0.0,
                }
            }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, code: &str) -> Vec<(String, f32, u32, u32)> {
                if code == "uhgebj" {
                    vec![("上个班".into(), 0.0, SOURCE_USER | SOURCE_EXT, FLOW_ALL)]
                } else {
                    Vec::new()
                }
            }
            fn has_user_prefix(&self, prefix: &str) -> bool {
                "uhgebj".starts_with(prefix)
            }
        }

        let mk_phys = |s: &str| -> Vec<KeyInput> {
            s.chars()
                .enumerate()
                .map(|(i, c)| KeyInput::PhysicalKey { ch: c.to_string(), monotonic_ts_ms: (i + 1) as u64 })
                .collect()
        };
        let mk_soft14 = |keys: &[&str]| -> Vec<KeyInput> {
            keys.iter()
                .enumerate()
                .map(|(i, k)| KeyInput::SoftKeyTouch {
                    key_id: (*k).to_string(),
                    norm_x: 0.5,
                    norm_y: 0.5,
                    monotonic_ts_ms: (i + 1) as u64,
                })
                .collect()
        };

        let touch = TouchModel::default();
        let cfg_phys = SessionConfig { layout_id: LayoutId::Standard14, ..SessionConfig::default() };
        let cfg_s14 = SessionConfig { layout_id: LayoutId::Standard14, ..SessionConfig::default() };

        // 1. rfgsving -> Top-1 MUST be "人工智能"
        let ai_phys = decode_beam(&mk_phys("rfgsving"), &cfg_phys, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        assert_eq!(ai_phys.items[0].text, "人工智能", "phys top5: {:?}", ai_phys.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());
        let ai_s14 = decode_beam(&mk_soft14(&["ER","DF","GH","AS","CV","UI","BN","GH"]), &cfg_s14, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        assert_eq!(ai_s14.items[0].text, "人工智能", "s14 top5: {:?}", ai_s14.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());

        // 2. uhgebjxm -> "上个班先" in Top-2
        let uh_phys = decode_beam(&mk_phys("uhgebjxm"), &cfg_phys, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        let uh_phys_top2: Vec<&str> = uh_phys.items.iter().take(2).map(|c| c.text.as_str()).collect();
        assert!(uh_phys_top2.contains(&"上个班先"), "uh phys top5: {:?}", uh_phys.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());
        let uh_s14 = decode_beam(&mk_soft14(&["UI","GH","GH","ER","BN","JK","ZX","M"]), &cfg_s14, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        let uh_s14_top2: Vec<&str> = uh_s14.items.iter().take(2).map(|c| c.text.as_str()).collect();
        assert!(uh_s14_top2.contains(&"上个班先"), "uh s14 top5: {:?}", uh_s14.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());

        // 3. mogeyuxm -> "摸个鱼先" in Top-2
        let mo_phys = decode_beam(&mk_phys("mogeyuxm"), &cfg_phys, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        let mo_phys_top2: Vec<&str> = mo_phys.items.iter().take(2).map(|c| c.text.as_str()).collect();
        assert!(mo_phys_top2.contains(&"摸个鱼先"), "mo phys top5: {:?}", mo_phys.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());
        let mo_s14 = decode_beam(&mk_soft14(&["M","OP","GH","ER","TY","UI","ZX","M"]), &cfg_s14, &BTreeMap::new(), &BTreeMap::new(), None, &overlay, &lm, &touch, &DevicePoisonedUser, &weights);
        let mo_s14_top2: Vec<&str> = mo_s14.items.iter().take(2).map(|c| c.text.as_str()).collect();
        assert!(mo_s14_top2.contains(&"摸个鱼先"), "mo s14 top5: {:?}", mo_s14.items.iter().take(5).map(|c| (&c.text, c.score)).collect::<Vec<_>>());
    }

    #[test]
    fn diversify_l1_top_pool_respects_score_gap_guard_and_window_cap() {
        let mk_cand = |id: u64, text: &str, score: f32| CandidateItem {
            candidate_id: id,
            text: text.to_string(),
            syllable_path: Vec::new(),
            alt_paths: Vec::new(),
            consumed_keys: KeyRange { start: 0, end: 8 },
            word_segments: vec![WordSeg {
                seg_idx: 0,
                slot_range: SlotRange { start: 0, end: 4 },
                cand_utf16_range: Utf16Range { start: 0, end: text.encode_utf16().count() as u32 },
                host_utf16_range: None,
                text: text.to_string(),
                code: String::new(),
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_LOCAL_DECODE,
            }],
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_LOCAL_DECODE,
            score,
        };

        // Case 1: High-confidence 3rd same-prefix candidate (-15.43) beating diverse #4 (-23.19)
        // by > 4.0 ln MUST stay in Top-8 (specifically at index 2), and pool size stays strictly bounded.
        let mut items = vec![
            mk_cand(1, "睡个觉那", -14.62),
            mk_cand(2, "睡个觉把", -15.35),
            mk_cand(3, "睡个觉吧", -15.43),
            mk_cand(4, "睡个觉巴", -16.70),
            mk_cand(5, "水环境那", -23.19),
            mk_cand(6, "水环境把", -23.92),
            mk_cand(7, "炒个缴纳", -24.12),
            mk_cand(8, "水管缴纳", -24.74),
            mk_cand(9, "炒个交纳", -24.94),
            mk_cand(10, "水和缴纳", -24.97),
            mk_cand(11, "其他候选", -25.10),
        ];
        diversify_l1_top_pool(&mut items, 4);
        assert_eq!(items.len(), 11, "must never drop candidates");
        let pos_ba = items.iter().position(|c| c.text == "睡个觉吧").unwrap();
        assert_eq!(pos_ba, 2, "high-confidence 3rd prefix candidate must flush before -23.19 junk: {:?}", items.iter().take(8).map(|c| &c.text).collect::<Vec<_>>());
        assert_eq!(items[3].text, "睡个觉巴", "4th same-prefix candidate within gap guard must also stay ahead of -23.19 junk");

        // Case 2: Close-score homophone cluster (within 4.0 ln) MUST still diversify Top-8.
        let mut close_items = vec![
            mk_cand(1, "术法根据", -10.0),
            mk_cand(2, "术法根剧", -10.2),
            mk_cand(3, "术法根聚", -10.4),
            mk_cand(4, "术法根巨", -10.5),
            mk_cand(5, "数法根据", -10.6),
            mk_cand(6, "输法根据", -10.7),
            mk_cand(7, "书发根巨", -11.0),
            mk_cand(8, "舒发根举", -11.2),
            mk_cand(9, "束发根菊", -11.5),
        ];
        diversify_l1_top_pool(&mut close_items, 4);
        assert_eq!(close_items[0].text, "术法根据");
        let top8: Vec<&str> = close_items.iter().take(8).map(|c| c.text.as_str()).collect();
        assert!(top8.contains(&"书发根巨") && top8.contains(&"舒发根举") && top8.contains(&"束发根菊"), "close-score cluster must diversify Top-8: {top8:?}");

        // Case 3: Triggering flush near DIVERSITY_WINDOW boundary MUST NOT overflow window past 8.
        let mut edge_items = vec![
            mk_cand(1, "甲乙丙一", -10.0),
            mk_cand(2, "甲乙丙二", -10.1),
            mk_cand(3, "甲乙丙三", -10.2), // deferred
            mk_cand(4, "甲乙丙四", -10.3), // deferred
            mk_cand(5, "甲乙丙五", -10.4), // deferred
            mk_cand(6, "子丑寅卯", -10.5),
            mk_cand(7, "辰巳午未", -10.6),
            mk_cand(8, "申酉戌亥", -10.7),
            mk_cand(9, "东西南北", -10.8),
            mk_cand(10, "春夏秋冬", -10.9),
            mk_cand(11, "低分异词", -20.0),
        ];
        diversify_l1_top_pool(&mut edge_items, 4);
        assert_eq!(edge_items.len(), 11);
        let top8_edge: Vec<&str> = edge_items.iter().take(8).map(|c| c.text.as_str()).collect();
        assert!(!top8_edge.contains(&"低分异词"), "low-score diverse item must not enter Top-8 ahead of deferred high-score picks: {top8_edge:?}");
    }

    #[test]
    fn scene_bonus_breaks_saturated_ext_shard_tie_and_single_key_bigram_respects_touch_cap() {
        use crate::binary_format::{
            hash_ngram_key, CommonHeader, TndatWordEntry, TngmFile, TngmNgramRecord,
            TngmQuantMode, TngmUnigram, TnshdEntry, TnshdFile, FORMAT_VERSION_V1, MAGIC_TNGM1,
            TNGM1_HEADER_SIZE,
        };
        use crate::overlay_trie::{
            CoreDict, OverlayShard, SCENE_ID_CHAT, SCENE_ID_DOC_FORMAL, SCENE_ID_GENERAL,
        };
        use crate::xiaohe_table::xiaohe_table_sha256;
        use crate::{FLOW_ALL, SOURCE_EXT};
        use std::collections::BTreeMap;

        let special = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -10.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        // word_id 3="你好", 4="大", 5="发", 6="的"
        // On Standard14, key "DF" covers 'd' (left, rank-0 quick char "的") and 'f' (right, rank-0 quick char "发").
        let words = vec![
            ("nihc".into(), TndatWordEntry { word_id: 3, text: "你好".into(), syllable_count: 2, base_log_prob_ln: -2.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("da".into(), TndatWordEntry { word_id: 4, text: "大".into(), syllable_count: 1, base_log_prob_ln: -1.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("fa".into(), TndatWordEntry { word_id: 5, text: "发".into(), syllable_count: 1, base_log_prob_ln: -1.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
            ("de".into(), TndatWordEntry { word_id: 6, text: "的".into(), syllable_count: 1, base_log_prob_ln: -1.6, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL }),
        ];
        let tndat = CoreDict::build_tndat_file(special, words);
        let core = CoreDict::from_bytes(&tndat.encode()).unwrap();
        let mut overlay = OverlayTrie::new(core, None);

        // Two builtin shards with freq_score_ln = 2.8 (saturates ext_bonus_sentence_cap = 2.0!).
        let mk_shard = |id: &str, word: &str| {
            OverlayShard::from_file(
                id.into(),
                id.into(),
                TnshdFile {
                    common: CommonHeader {
                        magic: "TNSHD1".into(),
                        format_version: FORMAT_VERSION_V1,
                        header_size: 112,
                        flags: 0,
                        payload_size: 0,
                        xiaohe_table_sha256: xiaohe_table_sha256(),
                    },
                    shard_id_hash: 0x77,
                    default_source_flags: SOURCE_EXT,
                    default_allowed_flows: FLOW_ALL,
                    entries: vec![TnshdEntry {
                        code: "uuli".into(),
                        word: word.into(),
                        freq_score_ln: 2.8,
                        source_flags: SOURCE_EXT,
                        allowed_flows: FLOW_ALL,
                    }],
                },
            )
        };
        overlay.mount_shard(mk_shard("builtin_daily_colloquial.tnshd1", "顺溜"));
        overlay.mount_shard(mk_shard("builtin_gov_admin.tnshd1", "受理"));

        // Build LM with strong core bigram: "你好"(3) -> "发"(5) = -0.3 vs unigram -1.8 (+1.5 lift -> +0.375 boost).
        let unigrams = vec![
            TngmUnigram { prob_ln: -10.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: -2.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: -1.5, bow_ln: 0.0 },
            TngmUnigram { prob_ln: -1.8, bow_ln: 0.0 },
            TngmUnigram { prob_ln: -1.6, bow_ln: 0.0 },
        ];
        let bg_key = hash_ngram_key(&[3, 5]);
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
            vocab_size: unigrams.len() as u32,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_mode: TngmQuantMode::F32Ln,
            quant_params: vec![],
            unigrams,
            higher_orders: vec![vec![TngmNgramRecord {
                key: bg_key,
                prob_ln: -0.3,
                bow_ln: 0.0,
            }]],
            higher_order_counts: vec![1],
            higher_order_slot_counts: vec![1],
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

        // 1. Scene bonus breaks saturated ext_bonus_sentence_cap (2.0) tie cleanly.
        let keys_uuli = [
            KeyInput::PhysicalKey { ch: "u".into(), monotonic_ts_ms: 1 },
            KeyInput::PhysicalKey { ch: "u".into(), monotonic_ts_ms: 2 },
            KeyInput::PhysicalKey { ch: "l".into(), monotonic_ts_ms: 3 },
            KeyInput::PhysicalKey { ch: "i".into(), monotonic_ts_ms: 4 },
        ];
        overlay.set_active_scene(SCENE_ID_CHAT);
        let out_chat = decode_beam(
            &keys_uuli, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        assert_eq!(out_chat.items[0].text, "顺溜", "CHAT scene must rank colloquial shard Top-1");

        overlay.set_active_scene(SCENE_ID_DOC_FORMAL);
        let out_doc = decode_beam(
            &keys_uuli, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        assert_eq!(out_doc.items[0].text, "受理", "DOC_FORMAL scene must rank office shard Top-1");
        overlay.set_active_scene(SCENE_ID_GENERAL);

        // 2. Single-key (total_keys == 1) core bigram lift promotes "发" after "你好" on neutral center touch,
        //    while moderate/strong left touches are NEVER flipped even when personal bigram + topic saturate the 0.75 cap!
        let center_df = [KeyInput::SoftKeyTouch { key_id: "DF".into(), norm_x: 0.5, norm_y: 0.5, monotonic_ts_ms: 1 }];
        let out_no_ctx = decode_beam(
            &center_df, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        assert_eq!(out_no_ctx.items[0].text, "的", "without prev_word, 'd' rank-0 quick char '的' wins on center DF touch");

        let out_with_ctx = decode_beam(
            &center_df, &config, &BTreeMap::new(), &BTreeMap::new(), Some("你好"),
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        assert_eq!(out_with_ctx.items[0].text, "发", "core bigram lift must promote '发' after '你好' on center touch");

        struct HeavyPersonal;
        impl PersonalLookup for HeavyPersonal {
            fn unigram_freq(&self, _: &str) -> f64 { 0.0 }
            fn bigram_freq(&self, prev: &str, word: &str) -> f64 {
                if prev == "你好" && word == "发" { 10_000.0 } else { 0.0 }
            }
            fn penalty_count(&self, _: &str) -> f64 { 0.0 }
            fn user_words_for_code(&self, _: &str) -> Vec<(String, f32, u32, u32)> { Vec::new() }
            fn has_user_prefix(&self, _: &str) -> bool { false }
            fn topic_bonus_ln(&self, word: &str) -> f64 {
                if word == "发" { 1.0 } else { 0.0 }
            }
        }

        let mod_left_df = [KeyInput::SoftKeyTouch { key_id: "DF".into(), norm_x: 0.38, norm_y: 0.5, monotonic_ts_ms: 1 }];
        let out_mod_base = decode_beam(
            &mod_left_df, &config, &BTreeMap::new(), &BTreeMap::new(), None,
            &overlay, &lm, &touch, &NoPersonal, &weights,
        );
        let out_mod_heavy = decode_beam(
            &mod_left_df, &config, &BTreeMap::new(), &BTreeMap::new(), Some("你好"),
            &overlay, &lm, &touch, &HeavyPersonal, &weights,
        );
        assert_eq!(out_mod_heavy.items[0].text, "的", "capped 0.75 single-key boost must never override moderate left touch");
        let fa_base = out_mod_base.items.iter().find(|c| c.text == "发").unwrap().score;
        let fa_heavy = out_mod_heavy.items.iter().find(|c| c.text == "发").unwrap().score;
        assert!(
            ((fa_heavy - fa_base) as f64 - SINGLE_KEY_CTX_BOOST_CAP_LN).abs() < 1e-4,
            "expected exact saturation at SINGLE_KEY_CTX_BOOST_CAP_LN (0.75), got delta={:.5}",
            fa_heavy - fa_base
        );

        let strong_left_df = [KeyInput::SoftKeyTouch { key_id: "DF".into(), norm_x: 0.08, norm_y: 0.5, monotonic_ts_ms: 1 }];
        let out_left = decode_beam(
            &strong_left_df, &config, &BTreeMap::new(), &BTreeMap::new(), Some("你好"),
            &overlay, &lm, &touch, &HeavyPersonal, &weights,
        );
        assert_eq!(out_left.items[0].text, "的", "capped single-key context boost must never override strong left touch");
    }

    #[test]
    fn real_core_assets_colloquial_four_char_idioms_rank_top1_on_14key() {
        use crate::dict_importer::{import_dict_to_tnshd, ImportCancellationToken, ImportLimits};
        use crate::engine::{DictImportFormat, InputTarget, SessionConfig, TypeNeoCore, FLOW_ALL, SOURCE_EXT};
        use crate::xiaohe_table::LayoutId;
        use std::collections::HashMap;
        use std::path::PathBuf;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let manifest = root.join("app/src/main/assets/core_assets/asset_manifest.json");
        let col_txt = root.join("app/src/main/assets/builtin_dicts/builtin_daily_colloquial.txt");
        if !manifest.is_file() || !col_txt.is_file() {
            return;
        }
        let tmp_shard = std::env::temp_dir().join("typeneo_test_colloquial_idioms.tnshd1");
        let _ = std::fs::remove_file(&tmp_shard);
        let cancel = ImportCancellationToken::new();
        import_dict_to_tnshd(
            &col_txt,
            DictImportFormat::PlainTxt,
            &tmp_shard,
            SOURCE_EXT,
            FLOW_ALL,
            ImportLimits::default(),
            Some(&cancel),
            None,
        )
        .expect("import builtin_daily_colloquial.txt");

        let core = TypeNeoCore::new(
            String::new(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .expect("load core_assets");
        core.mount_shard(tmp_shard.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL)
            .expect("mount colloquial shard");
        let _ = std::fs::remove_file(&tmp_shard);

        let std14: HashMap<char, &str> = [
            ('q',"QW"),('w',"QW"),('e',"ER"),('r',"ER"),('t',"TY"),('y',"TY"),('u',"UI"),('i',"UI"),('o',"OP"),('p',"OP"),
            ('a',"AS"),('s',"AS"),('d',"DF"),('f',"DF"),('g',"GH"),('h',"GH"),('j',"JK"),('k',"JK"),('l',"L"),
            ('z',"ZX"),('x',"ZX"),('c',"CV"),('v',"CV"),('b',"BN"),('n',"BN"),('m',"M"),
        ].into_iter().collect();
        let lc14: HashMap<char, &str> = [
            ('q',"QW"),('w',"QW"),('e',"ER"),('r',"ER"),('t',"TY"),('y',"TY"),('u',"UI"),('i',"UI"),('o',"OP"),('p',"OP"),
            ('a',"AS"),('s',"AS"),('d',"DG"),('g',"DG"),('f',"FH"),('h',"FH"),('j',"JK"),('k',"JK"),('l',"L"),
            ('z',"ZX"),('x',"ZX"),('c',"CV"),('v',"CV"),('b',"BN"),('n',"BN"),('m',"M"),
        ].into_iter().collect();

        let run_soft = |layout: LayoutId, map: &HashMap<char, &str>, code: &str| -> String {
            let mut cfg = SessionConfig::default();
            cfg.layout_id = layout;
            let s = core.open_session(InputTarget::HostEditor, 1, cfg).unwrap();
            let mut last = None;
            for (i, ch) in code.chars().enumerate() {
                last = Some(
                    s.push_key(
                        KeyInput::SoftKeyTouch {
                            key_id: map[&ch].into(),
                            norm_x: 0.5,
                            norm_y: 0.5,
                            monotonic_ts_ms: i as u64 + 1,
                        },
                        None,
                        None,
                    )
                    .unwrap(),
                );
            }
            last.unwrap().items.first().map(|c| c.text.clone()).unwrap_or_default()
        };

        // Newly added 4-char colloquial idioms MUST rank Top-1 on both Standard14 & LowConflict14 center touch
        for (word, code) in [
            ("一把好牌", "yibahcpd"),
            ("打得稀烂", "dadexilj"),
            ("逆风翻盘", "nifgfjpj"),
            ("离了大谱", "liledapu"),
            ("头都大了", "tzdzdale"),
            ("原地起飞", "yrdiqifw"),
            ("彻底摆烂", "iedibdlj"),
            ("提桶跑路", "titspclu"),
            ("带飞全场", "ddfwqrih"),
        ] {
            assert_eq!(run_soft(LayoutId::Standard14, &std14, code), word, "Standard14 {code} must rank {word} Top-1");
            assert_eq!(run_soft(LayoutId::LowConflict14, &lc14, code), word, "LowConflict14 {code} must rank {word} Top-1");
        }

        // Physical yibahcpd must also rank 一把好牌 Top-1
        let s_phys = core.open_session(InputTarget::HostEditor, 2, SessionConfig::default()).unwrap();
        let mut bp = None;
        for (i, ch) in "yibahcpd".chars().enumerate() {
            bp = Some(s_phys.push_key(KeyInput::PhysicalKey { ch: ch.to_string(), monotonic_ts_ms: i as u64 + 1 }, None, None).unwrap());
        }
        assert_eq!(bp.unwrap().items[0].text, "一把好牌");

        // Guard against collateral hijack on adjacent/existing common 4-char phrases
        assert_eq!(run_soft(LayoutId::Standard14, &std14, "jbtmtmqi"), "今天天气");
        assert_eq!(run_soft(LayoutId::Standard14, &std14, "rfgsving"), "人工智能");
    }
}
