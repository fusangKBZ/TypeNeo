//! 3-layer hybrid next-word association engine with lazy inverted bigram index,
//! prefix-continuation index, personal bigram recall, 3-gram LM scoring,
//! lock-free `CharLmOnnxBackend` neural context reranking, stop-particle anti-spam,
//! and strict confidence quality gating.

use crate::decoder::ScoringWeights;
use crate::engine::{
    CandidateItem, KeyRange, SessionConfig, SlotRange, Utf16Range, WordSeg, FLOW_ALL,
    SOURCE_CORE, SOURCE_USER,
};
use crate::overlay_trie::{merge_entry_masks, sanitize_entry_flows, OverlayTrie};
use crate::tngm_lm::TngmLm;
use crate::user_dict::UserDict;
use std::collections::HashMap;

pub const MAX_CONTEXT_TAIL_CHARS: usize = 16;
pub const MAX_BIGRAM_ADJ_PER_WORD: usize = 16;
pub const MAX_BIGRAM_FALLBACK_PER_CHAR: usize = 8;
pub const MAX_PREFIX_EXT_PER_PREFIX: usize = 8;
pub const MAX_RECALL_POOL: usize = 24;
pub const MAX_NEURAL_POOL: usize = 12;
pub const MAX_FINAL_ASSOCIATIONS: usize = 8;

pub const FALLBACK_CHAR_BIGRAM_PENALTY: f64 = -0.8;
pub const PREFIX_COMPLETION_BONUS: f64 = 1.2;
pub const PERSONAL_UNIGRAM_SCALE: f64 = 0.35;
pub const CONTENT_2_3_CHAR_BONUS: f64 = 0.45;
pub const CONTENT_4_CHAR_BONUS: f64 = 0.25;
pub const TOPIC_ASSOCIATION_MAX_BONUS: f64 = 0.55;
pub const NEURAL_BLEND_WEIGHT: f64 = 0.75;
pub const MIN_STOP_PARTICLE_RANK0_PERSONAL_FREQ: f64 = 3.0;
pub const MIN_ABS_BASE_SCORE: f64 = -11.5;
pub const MAX_DROP_FROM_TOP_BASE: f64 = 5.5;

pub const STOP_PARTICLES: &[&str] = &[
    "的", "了", "是", "在", "有", "和", "也", "就", "都", "而", "及", "与", "或", "啊", "呀", "吧",
    "呢", "吗", "哦", "嗯", "着", "过", "把", "被",
];

#[inline]
pub fn is_cjk_ideograph(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}')
}

#[inline]
pub fn is_valid_hanzi_candidate(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_cjk_ideograph)
}

#[inline]
pub fn is_stop_particle(text: &str) -> bool {
    STOP_PARTICLES.contains(&text)
}

/// Extracts up to `max_chars` contiguous trailing CJK Unified Ideographs from `context_before`.
/// Returns `None` immediately if `context_before` is empty or ends with non-Hanzi text
/// (whitespace, ASCII, digits, or punctuation).
pub fn extract_hanzi_context_tail(context_before: &str, max_chars: usize) -> Option<String> {
    if max_chars == 0 {
        return None;
    }
    let last = context_before.chars().next_back()?;
    if !is_cjk_ideograph(last) {
        return None;
    }
    let mut rev: Vec<char> = Vec::with_capacity(max_chars.min(context_before.len()));
    for ch in context_before.chars().rev() {
        if !is_cjk_ideograph(ch) {
            break;
        }
        rev.push(ch);
        if rev.len() >= max_chars {
            break;
        }
    }
    if rev.is_empty() {
        return None;
    }
    rev.reverse();
    Some(rev.into_iter().collect())
}

/// Extracts up to `max_chars` CJK ideographs scanning backward across soft intra-sentence
/// clause separators (`，`, `、`, `；`, `,`, ` `), while stopping at hard sentence boundaries
/// (`。`, `！`, `？`, `!`, `?`, `\n`, `\r`) or non-CJK characters.
/// Returns `None` if `context_before` ends with a hard sentence break or has no CJK before it.
pub fn extract_hanzi_context_tail_multiclause(
    context_before: &str,
    max_chars: usize,
) -> Option<String> {
    if max_chars == 0 || context_before.is_empty() {
        return None;
    }
    let last = context_before.chars().next_back()?;
    if matches!(last, '。' | '！' | '？' | '!' | '?' | '\n' | '\r') {
        return None;
    }
    let mut rev: Vec<char> = Vec::with_capacity(max_chars.min(context_before.len()));
    for ch in context_before.chars().rev() {
        if matches!(ch, '。' | '！' | '？' | '!' | '?' | '\n' | '\r') {
            break;
        }
        if is_cjk_ideograph(ch) {
            rev.push(ch);
            if rev.len() >= max_chars {
                break;
            }
        } else if matches!(ch, '，' | '、' | '；' | ',' | ' ') {
            continue;
        } else {
            break;
        }
    }
    if rev.is_empty() {
        return None;
    }
    rev.reverse();
    Some(rev.into_iter().collect())
}

/// Returns the richer Hanzi context tail for neural reranking without mutating `prev_word`.
pub fn richer_neural_context(
    last_context_before: Option<&str>,
    prev_word: Option<&str>,
    max_chars: usize,
) -> Option<String> {
    let tail = last_context_before.and_then(|c| {
        if max_chars > 8 {
            extract_hanzi_context_tail_multiclause(c, max_chars)
        } else {
            extract_hanzi_context_tail(c, max_chars)
        }
    });
    let prev_chars = prev_word.map(|p| p.chars().count()).unwrap_or(0);
    match tail {
        Some(t) if t.chars().count() > prev_chars => Some(t),
        _ => prev_word.map(|p| p.to_string()),
    }
}

/// Compact prefix continuation bucket referencing contiguous slices of `prefix_edges` & `prefix_pool`.
#[derive(Debug, Clone, Copy)]
struct PrefixBucket {
    pool_off: u32,
    pool_len: u16,
    edge_start: u32,
    edge_count: u16,
}

/// Zero-copy prefix continuation edge pointing directly into `CoreDict`'s entry text at `suffix_byte_off`.
#[derive(Debug, Clone, Copy)]
pub struct PrefixExtEdge {
    pub full_word_id: u32,
    pub suffix_byte_off: u16,
    pub full_unigram_ln: f32,
}

/// Compact, permanently-resident CSR inverted bigram & flat prefix-continuation index.
/// Eliminates nested `HashMap<String, Vec<String>>` overhead and never unloads on memory pressure.
#[derive(Debug, Default)]
pub struct AssociationIndex {
    /// Sorted `w1_id` keys for CSR bigram lookup.
    bigram_keys: Box<[u32]>,
    /// Length `bigram_keys.len() + 1` offsets into `bigram_edges`.
    bigram_offsets: Box<[u32]>,
    /// Contiguous Top-16 `(w2_id, bigram_prob_ln)` sorted descending by `prob_ln`.
    bigram_edges: Box<[(u32, f32)]>,
    /// Single contiguous UTF-8 pool holding all unique 2/3-char Hanzi prefixes.
    prefix_pool: Box<str>,
    /// Sorted lexicographically by `&prefix_pool[b.pool_off..b.pool_off+b.pool_len]`.
    prefix_entries: Box<[PrefixBucket]>,
    /// Contiguous Top-8 prefix extension edges per prefix.
    prefix_edges: Box<[PrefixExtEdge]>,
}

impl AssociationIndex {
    pub fn build(overlay: &OverlayTrie, lm: &TngmLm) -> Self {
        let unk_id = lm.unk_word_id();
        let bos_id = lm.bos_word_id();
        let eos_id = lm.eos_word_id();

        let mut bigram_map: HashMap<u32, Vec<(u32, f32)>> = HashMap::new();
        lm.for_each_bigram(|rec| {
            let w1 = (rec.key & 0xFFFF_FFFF) as u32;
            let w2 = (rec.key >> 32) as u32;
            if w1 == unk_id
                || w1 == bos_id
                || w1 == eos_id
                || w2 == unk_id
                || w2 == bos_id
                || w2 == eos_id
            {
                return;
            }
            let Some(entry) = overlay.core_word_entry(w2) else {
                return;
            };
            if entry.syllable_count == 0 || !is_valid_hanzi_candidate(entry.text) {
                return;
            }
            bigram_map.entry(w1).or_default().push((w2, rec.prob_ln));
        });
        let mut sorted_bigrams: Vec<(u32, Vec<(u32, f32)>)> = bigram_map.into_iter().collect();
        sorted_bigrams.sort_unstable_by_key(|(w1, _)| *w1);
        let mut bigram_keys = Vec::with_capacity(sorted_bigrams.len());
        let mut bigram_offsets = Vec::with_capacity(sorted_bigrams.len() + 1);
        let mut bigram_edges = Vec::new();
        bigram_offsets.push(0u32);
        for (w1, mut list) in sorted_bigrams {
            list.sort_by(|a, b| b.1.total_cmp(&a.1));
            list.truncate(MAX_BIGRAM_ADJ_PER_WORD);
            bigram_keys.push(w1);
            bigram_edges.extend(list);
            bigram_offsets.push(bigram_edges.len() as u32);
        }

        let mut prefix_map: HashMap<String, Vec<PrefixExtEdge>> = HashMap::new();
        overlay.for_each_core_word_entry(|entry| {
            if entry.syllable_count < 3 || entry.source_flags & SOURCE_CORE == 0 {
                return;
            }
            let char_count = entry.text.chars().count();
            if !(3..=4).contains(&char_count) || !is_valid_hanzi_candidate(entry.text) {
                return;
            }
            let full_unigram_ln = lm.unigram_ln(entry.word_id) as f32;
            let char_indices: Vec<usize> = entry.text.char_indices().map(|(i, _)| i).collect();
            for prefix_len in [2usize, 3usize] {
                if prefix_len >= char_count {
                    continue;
                }
                let split_byte = char_indices[prefix_len];
                if split_byte == 0 || split_byte >= entry.text.len() || split_byte > u16::MAX as usize {
                    continue;
                }
                let prefix = &entry.text[..split_byte];
                prefix_map.entry(prefix.to_string()).or_default().push(PrefixExtEdge {
                    full_word_id: entry.word_id,
                    suffix_byte_off: split_byte as u16,
                    full_unigram_ln,
                });
            }
        });
        let mut sorted_prefixes: Vec<(String, Vec<PrefixExtEdge>)> = prefix_map.into_iter().collect();
        sorted_prefixes.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let mut prefix_pool = String::new();
        let mut prefix_entries = Vec::with_capacity(sorted_prefixes.len());
        let mut prefix_edges = Vec::new();
        for (prefix, mut list) in sorted_prefixes {
            list.sort_by(|a, b| b.full_unigram_ln.total_cmp(&a.full_unigram_ln));
            let mut deduped: Vec<PrefixExtEdge> = Vec::with_capacity(MAX_PREFIX_EXT_PER_PREFIX);
            for edge in list {
                let Some(entry) = overlay.core_word_entry(edge.full_word_id) else {
                    continue;
                };
                let suffix = &entry.text[edge.suffix_byte_off as usize..];
                if deduped.iter().any(|prev| {
                    overlay
                        .core_word_entry(prev.full_word_id)
                        .map(|pe| &pe.text[prev.suffix_byte_off as usize..] == suffix)
                        .unwrap_or(false)
                }) {
                    continue;
                }
                deduped.push(edge);
                if deduped.len() >= MAX_PREFIX_EXT_PER_PREFIX {
                    break;
                }
            }
            if deduped.is_empty() {
                continue;
            }
            let Ok(pool_off) = u32::try_from(prefix_pool.len()) else {
                continue;
            };
            let Ok(pool_len) = u16::try_from(prefix.len()) else {
                continue;
            };
            let Ok(edge_start) = u32::try_from(prefix_edges.len()) else {
                continue;
            };
            let Ok(edge_count) = u16::try_from(deduped.len()) else {
                continue;
            };
            prefix_pool.push_str(&prefix);
            prefix_edges.extend(deduped);
            prefix_entries.push(PrefixBucket {
                pool_off,
                pool_len,
                edge_start,
                edge_count,
            });
        }

        Self {
            bigram_keys: bigram_keys.into_boxed_slice(),
            bigram_offsets: bigram_offsets.into_boxed_slice(),
            bigram_edges: bigram_edges.into_boxed_slice(),
            prefix_pool: prefix_pool.into_boxed_str(),
            prefix_entries: prefix_entries.into_boxed_slice(),
            prefix_edges: prefix_edges.into_boxed_slice(),
        }
    }

    pub fn bigram_successors(&self, w1_id: u32) -> &[(u32, f32)] {
        let Ok(pos) = self.bigram_keys.binary_search(&w1_id) else {
            return &[];
        };
        let start = self.bigram_offsets[pos] as usize;
        let end = self.bigram_offsets[pos + 1] as usize;
        &self.bigram_edges[start..end]
    }

    pub fn prefix_continuations(&self, prefix: &str) -> &[PrefixExtEdge] {
        let pool = &*self.prefix_pool;
        let Ok(pos) = self.prefix_entries.binary_search_by(|b| {
            let s = b.pool_off as usize;
            let e = s + b.pool_len as usize;
            pool[s..e].cmp(prefix)
        }) else {
            return &[];
        };
        let b = self.prefix_entries[pos];
        let start = b.edge_start as usize;
        let end = start + b.edge_count as usize;
        &self.prefix_edges[start..end]
    }
}

fn greedy_tail_word(
    s: &str,
    overlay: &OverlayTrie,
    user_dict: &UserDict,
) -> String {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let total = chars.len();
    if total == 0 {
        return String::new();
    }
    for len in [4usize, 3, 2, 1] {
        if len > total {
            continue;
        }
        let start_byte = chars[total - len].0;
        let sub = &s[start_byte..];
        if overlay.core_word_id(sub).is_some() || user_dict.unigram_weight(sub) > 0.0 {
            return sub.to_string();
        }
    }
    let last_byte = chars[total - 1].0;
    s[last_byte..].to_string()
}

/// Segments the tail of `ctx_tail` into `(w_prev2, w_prev1)` for 3-gram context scoring.
pub fn segment_tail_words(
    ctx_tail: &str,
    prev_word: Option<&str>,
    overlay: &OverlayTrie,
    user_dict: &UserDict,
) -> (Option<String>, String) {
    let w_prev1 = match prev_word {
        Some(pw) if is_valid_hanzi_candidate(pw) && ctx_tail.ends_with(pw) => pw.to_string(),
        _ => greedy_tail_word(ctx_tail, overlay, user_dict),
    };
    let prefix_end = ctx_tail.len().saturating_sub(w_prev1.len());
    let prefix = &ctx_tail[..prefix_end];
    let w_prev2 = if prefix.is_empty() {
        None
    } else {
        let w2 = greedy_tail_word(prefix, overlay, user_dict);
        if w2.is_empty() {
            None
        } else {
            Some(w2)
        }
    };
    (w_prev2, w_prev1)
}

#[derive(Debug, Clone)]
pub struct AssocCandidate {
    pub text: String,
    pub source_flags: u32,
    pub allowed_flows: u32,
    pub personal_bigram_freq: f64,
    pub personal_unigram_freq: f64,
    pub is_prefix_ext: bool,
    pub full_word_unigram_ln: f64,
    pub has_direct_source: bool,
    pub used_fallback_tail1: bool,
    pub base_score: f64,
    pub final_score: f64,
}

#[derive(Debug, Clone)]
pub struct AssocPool {
    pub ctx_tail: String,
    pub w_prev2: Option<String>,
    pub w_prev1: String,
    pub candidates: Vec<AssocCandidate>,
}

fn upsert_candidate<'a>(
    map: &'a mut HashMap<String, AssocCandidate>,
    text: String,
    source_flags: u32,
    allowed_flows: u32,
    w_prev1: &str,
    readable_source_mask: u32,
) -> Option<&'a mut AssocCandidate> {
    if source_flags & readable_source_mask == 0 {
        return None;
    }
    if text == w_prev1 || !is_valid_hanzi_candidate(&text) {
        return None;
    }
    let sanitized_flows = sanitize_entry_flows(source_flags, allowed_flows);
    let entry = map.entry(text.clone()).or_insert_with(|| AssocCandidate {
        text,
        source_flags,
        allowed_flows: sanitized_flows,
        personal_bigram_freq: 0.0,
        personal_unigram_freq: 0.0,
        is_prefix_ext: false,
        full_word_unigram_ln: f64::NEG_INFINITY,
        has_direct_source: false,
        used_fallback_tail1: false,
        base_score: f64::NEG_INFINITY,
        final_score: f64::NEG_INFINITY,
    });
    let (sf, af) = merge_entry_masks(
        entry.source_flags,
        entry.allowed_flows,
        source_flags,
        sanitized_flows,
    );
    entry.source_flags = sf;
    entry.allowed_flows = af;
    Some(entry)
}

/// Pure neural blend formula for association reranking:
/// `norm_neural_ln = neural_ln / (cand_char_len + 0.8)^0.65`
/// `final_score = base_score + 0.75 * norm_neural_ln`
#[inline]
pub fn blend_neural_association_score(
    base_score: f64,
    neural_ln: f64,
    cand_char_len: usize,
) -> f64 {
    let norm_neural_ln = neural_ln / ((cand_char_len as f64) + 0.8).powf(0.65);
    base_score + NEURAL_BLEND_WEIGHT * norm_neural_ln
}

/// Recalls and base-scores up to `MAX_RECALL_POOL` deduplicated association candidates across:
/// 1. Personal bigrams (`UserDict.bigrams`)
/// 2. `lm.tngm1` 2-gram reverse adjacency (`AssociationIndex.bigram_next`)
/// 3. Prefix continuations (`AssociationIndex.prefix_ext`, enabled overlay shards, `UserDict.unigrams`)
#[allow(clippy::too_many_arguments)]
pub fn recall_association_pool(
    context_before: &str,
    prev_word: Option<&str>,
    config: &SessionConfig,
    index: &AssociationIndex,
    overlay: &OverlayTrie,
    lm: &TngmLm,
    user_dict: &UserDict,
    weights: &ScoringWeights,
) -> Option<AssocPool> {
    recall_association_pool_with_topic(
        context_before,
        prev_word,
        config,
        index,
        overlay,
        lm,
        user_dict,
        weights,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn recall_association_pool_with_topic(
    context_before: &str,
    prev_word: Option<&str>,
    config: &SessionConfig,
    index: &AssociationIndex,
    overlay: &OverlayTrie,
    lm: &TngmLm,
    user_dict: &UserDict,
    weights: &ScoringWeights,
    topic_bonus_lookup: Option<&dyn Fn(&str, f64) -> f64>,
) -> Option<AssocPool> {
    let ctx_tail = extract_hanzi_context_tail(context_before, MAX_CONTEXT_TAIL_CHARS)?;
    let (w_prev2, w_prev1) = segment_tail_words(&ctx_tail, prev_word, overlay, user_dict);
    if w_prev1.is_empty() {
        return None;
    }

    let mask = config.readable_source_mask;
    let allow_personal = config.allow_personal_rank;
    let mut map: HashMap<String, AssocCandidate> = HashMap::new();

    // Channel 1 — Personal bigrams
    if allow_personal && (mask & SOURCE_USER) != 0 {
        for (next_word, weight) in user_dict.bigrams_after(&w_prev1) {
            if let Some(c) = upsert_candidate(
                &mut map,
                next_word,
                SOURCE_USER,
                FLOW_ALL,
                &w_prev1,
                mask,
            ) {
                if weight > c.personal_bigram_freq {
                    c.personal_bigram_freq = weight;
                }
                c.has_direct_source = true;
            }
        }
    }

    // Channel 2 — Core LM 2-gram reverse adjacency
    if (mask & SOURCE_CORE) != 0 {
        let mut direct_bigram_hits = 0usize;
        if let Some(w1_id) = overlay.core_word_id(&w_prev1) {
            for &(w2_id, _prob_ln) in index.bigram_successors(w1_id) {
                let Some(entry) = overlay.core_word_entry(w2_id) else {
                    continue;
                };
                if let Some(c) = upsert_candidate(
                    &mut map,
                    entry.text.to_string(),
                    entry.source_flags,
                    entry.allowed_flows,
                    &w_prev1,
                    mask,
                ) {
                    c.has_direct_source = true;
                    direct_bigram_hits += 1;
                }
            }
        }

        if w_prev1.chars().count() >= 2 && direct_bigram_hits < 4 {
            if let Some(tail_ch) = w_prev1.chars().next_back() {
                let tail1 = tail_ch.to_string();
                if let Some(tail1_id) = overlay.core_word_id(&tail1) {
                    for &(w2_id, _prob_ln) in index
                        .bigram_successors(tail1_id)
                        .iter()
                        .take(MAX_BIGRAM_FALLBACK_PER_CHAR)
                    {
                        let Some(entry) = overlay.core_word_entry(w2_id) else {
                            continue;
                        };
                        if let Some(c) = upsert_candidate(
                            &mut map,
                            entry.text.to_string(),
                            entry.source_flags,
                            entry.allowed_flows,
                            &w_prev1,
                            mask,
                        ) {
                            if !c.has_direct_source {
                                c.used_fallback_tail1 = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // Channel 3 — Prefix continuations (trailing 2-char and 3-char Hanzi slices of ctx_tail)
    let tail_chars: Vec<(usize, char)> = ctx_tail.char_indices().collect();
    let tail_len = tail_chars.len();
    for slice_len in [2usize, 3usize] {
        if slice_len > tail_len {
            continue;
        }
        let start_byte = tail_chars[tail_len - slice_len].0;
        let prefix = &ctx_tail[start_byte..];

        if (mask & SOURCE_CORE) != 0 {
            for edge in index.prefix_continuations(prefix) {
                let Some(entry) = overlay.core_word_entry(edge.full_word_id) else {
                    continue;
                };
                let suffix = &entry.text[edge.suffix_byte_off as usize..];
                if let Some(c) = upsert_candidate(
                    &mut map,
                    suffix.to_string(),
                    entry.source_flags,
                    entry.allowed_flows,
                    &w_prev1,
                    mask,
                ) {
                    c.is_prefix_ext = true;
                    c.has_direct_source = true;
                    let ln = edge.full_unigram_ln as f64;
                    if ln > c.full_word_unigram_ln {
                        c.full_word_unigram_ln = ln;
                    }
                }
            }
        }

        for (suffix, sf, af, freq_ln) in overlay.enabled_ext_prefix_continuations(prefix, mask, 8) {
            if let Some(c) = upsert_candidate(&mut map, suffix, sf, af, &w_prev1, mask) {
                c.is_prefix_ext = true;
                c.has_direct_source = true;
                let full_word = format!("{prefix}{}", c.text);
                // TNSHD1 stores positive log-count bonus `(1.0 + raw_freq).ln()`, NOT a negative
                // LM log-probability. Reuse core LM unigram_ln when known, else map into a bounded
                // LM-compatible baseline so imported shards never swamp core/personal candidates.
                let est_ln = overlay
                    .core_word_id(&full_word)
                    .map(|wid| lm.unigram_ln(wid))
                    .unwrap_or_else(|| (-12.5 + 0.45 * (freq_ln as f64).clamp(0.0, 10.0)).min(-8.0));
                if est_ln > c.full_word_unigram_ln {
                    c.full_word_unigram_ln = est_ln;
                }
            }
        }

        if allow_personal && (mask & SOURCE_USER) != 0 {
            for (suffix, sf, af, w) in user_dict.prefix_continuations(prefix, 8) {
                if let Some(c) = upsert_candidate(&mut map, suffix, sf, af, &w_prev1, mask) {
                    c.is_prefix_ext = true;
                    c.has_direct_source = true;
                    let full_word = format!("{prefix}{}", c.text);
                    let est_ln = overlay
                        .core_word_id(&full_word)
                        .map(|wid| lm.unigram_ln(wid))
                        .unwrap_or(-7.5);
                    if est_ln > c.full_word_unigram_ln {
                        c.full_word_unigram_ln = est_ln;
                    }
                    let uni_w = w.max(c.personal_unigram_freq);
                    c.personal_unigram_freq = uni_w;
                }
            }
        }
    }

    if map.is_empty() {
        return None;
    }

    // Build 3-gram context IDs: [w_prev2_id, w_prev1_id] or [w_prev1_id]
    let mut ctx_word_ids: Vec<u32> = Vec::with_capacity(2);
    if let Some(ref p2) = w_prev2 {
        if let Some(id2) = overlay.core_word_id(p2) {
            ctx_word_ids.push(id2);
        }
    }
    if let Some(id1) = overlay.core_word_id(&w_prev1) {
        ctx_word_ids.push(id1);
    }

    let unk_id = lm.unk_word_id();
    let mut candidates: Vec<AssocCandidate> = map.into_values().collect();
    for cand in &mut candidates {
        if allow_personal && (mask & SOURCE_USER) != 0 {
            if cand.personal_bigram_freq == 0.0 {
                cand.personal_bigram_freq = user_dict.bigram_weight(&w_prev1, &cand.text);
            }
            let uni = user_dict.unigram_weight(&cand.text);
            if uni > cand.personal_unigram_freq {
                cand.personal_unigram_freq = uni;
            }
        }

        let cand_word_id = overlay.core_word_id(&cand.text).unwrap_or(unk_id);
        let lm_3gram_ln = if !ctx_word_ids.is_empty() {
            lm.score_sequence_ln(&ctx_word_ids, &[cand_word_id])
        } else {
            lm.unigram_ln(cand_word_id)
        };

        let mut score = if cand.is_prefix_ext && cand.full_word_unigram_ln.is_finite() {
            lm_3gram_ln.max(cand.full_word_unigram_ln) + PREFIX_COMPLETION_BONUS
        } else {
            lm_3gram_ln
        };

        if cand.used_fallback_tail1 && !cand.has_direct_source {
            score += FALLBACK_CHAR_BIGRAM_PENALTY;
        }

        if allow_personal {
            if cand.personal_bigram_freq > 0.0 {
                score += weights.user_bigram_scale_b * (1.0 + cand.personal_bigram_freq).ln();
            }
            if cand.personal_unigram_freq > 0.0 {
                score += PERSONAL_UNIGRAM_SCALE * (1.0 + cand.personal_unigram_freq).ln();
            }
            if let Some(lookup) = topic_bonus_lookup {
                let raw_topic = lookup(&cand.text, cand.personal_unigram_freq);
                if raw_topic > 0.0 {
                    score += (raw_topic * 0.5).clamp(0.0, TOPIC_ASSOCIATION_MAX_BONUS);
                }
            }
        }

        if !is_stop_particle(&cand.text) {
            let char_len = cand.text.chars().count();
            if (2..=3).contains(&char_len) {
                score += CONTENT_2_3_CHAR_BONUS;
            } else if char_len == 4 {
                score += CONTENT_4_CHAR_BONUS;
            }
        }

        cand.base_score = score;
        cand.final_score = score;
    }

    candidates.sort_by(|a, b| {
        b.base_score
            .total_cmp(&a.base_score)
            .then_with(|| a.text.cmp(&b.text))
    });
    candidates.truncate(MAX_RECALL_POOL);

    Some(AssocPool {
        ctx_tail,
        w_prev2,
        w_prev1,
        candidates,
    })
}

/// Selects up to `limit` candidates for neural scoring, capping stop-particles at 2
/// (unless needed to fill `limit` or backed by strong personal bigram frequency) so a burst
/// of stop-particles cannot starve content candidates out of the Top-12 neural pool.
pub fn select_neural_pool(candidates: Vec<AssocCandidate>, limit: usize) -> Vec<AssocCandidate> {
    if candidates.len() <= limit {
        return candidates;
    }
    let mut selected = Vec::with_capacity(limit);
    let mut overflow_stops = Vec::new();
    let mut stop_count = 0usize;
    for c in candidates {
        if selected.len() >= limit {
            break;
        }
        if is_stop_particle(&c.text) {
            if stop_count < 2 || c.personal_bigram_freq >= MIN_STOP_PARTICLE_RANK0_PERSONAL_FREQ {
                stop_count += 1;
                selected.push(c);
            } else {
                overflow_stops.push(c);
            }
        } else {
            selected.push(c);
        }
    }
    for c in overflow_stops {
        if selected.len() >= limit {
            break;
        }
        selected.push(c);
    }
    selected
}

/// Applies confidence gating, stop-particle anti-spam cap (`<= 1`), rank-0 protection,
/// and converts the top `MAX_FINAL_ASSOCIATIONS` (8) items into `CandidateItem`s.
pub fn finalize_association_items(candidates: &[AssocCandidate]) -> Vec<CandidateItem> {
    if candidates.is_empty() {
        return Vec::new();
    }

    let top_base = candidates
        .iter()
        .map(|c| c.base_score)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut passed: Vec<&AssocCandidate> = candidates
        .iter()
        .filter(|c| {
            c.personal_bigram_freq >= 1.0
                || c.is_prefix_ext
                || (c.base_score >= MIN_ABS_BASE_SCORE
                    && (top_base - c.base_score) <= MAX_DROP_FROM_TOP_BASE)
        })
        .collect();

    if passed.is_empty() {
        return Vec::new();
    }

    passed.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| a.text.cmp(&b.text))
    });

    // Stop-particle anti-spam: keep at most 1 stop-particle in final Top-8
    let mut selected: Vec<&AssocCandidate> = Vec::with_capacity(MAX_FINAL_ASSOCIATIONS);
    let mut stop_count = 0usize;
    for c in passed {
        if selected.len() >= MAX_FINAL_ASSOCIATIONS {
            break;
        }
        if is_stop_particle(&c.text) {
            if stop_count >= 1 {
                continue;
            }
            stop_count += 1;
        }
        selected.push(c);
    }

    // Rank-0 protection: do not let a stop-particle take rank 0 ahead of a content candidate
    // unless its personal_bigram_freq >= 3.0.
    if let Some(first) = selected.first() {
        if is_stop_particle(&first.text)
            && first.personal_bigram_freq < MIN_STOP_PARTICLE_RANK0_PERSONAL_FREQ
        {
            if let Some(content_pos) = selected
                .iter()
                .position(|c| !is_stop_particle(&c.text))
            {
                let content_item = selected.remove(content_pos);
                selected.insert(0, content_item);
            }
        }
    }

    selected
        .into_iter()
        .enumerate()
        .map(|(idx, c)| {
            let utf16_len = c.text.encode_utf16().count() as u32;
            let sanitized_flows = sanitize_entry_flows(c.source_flags, c.allowed_flows);
            CandidateItem {
                candidate_id: (idx + 1) as u64,
                text: c.text.clone(),
                syllable_path: Vec::new(),
                alt_paths: Vec::new(),
                consumed_keys: KeyRange { start: 0, end: 0 },
                word_segments: vec![WordSeg {
                    seg_idx: 0,
                    slot_range: SlotRange { start: 0, end: 0 },
                    cand_utf16_range: Utf16Range {
                        start: 0,
                        end: utf16_len,
                    },
                    host_utf16_range: None,
                    text: c.text.clone(),
                    code: String::new(),
                    source_flags: c.source_flags,
                    allowed_flows: sanitized_flows,
                }],
                is_full_coverage: false,
                is_en_whitelist: false,
                source_flags: c.source_flags,
                allowed_flows: sanitized_flows,
                score: c.final_score as f32,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_format::{
        hash_ngram_key, CommonHeader, TndatWordEntry, TngmFile, TngmNgramRecord, TngmQuantMode,
        TngmUnigram, FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_EMPTY_SENTINEL, TNGM1_HEADER_SIZE,
    };
    use crate::engine::{InputTarget, TypeNeoCore, WriteResult, FLOW_LOCAL_DECODE, SOURCE_EXT};
    use crate::overlay_trie::CoreDict;
    use crate::xiaohe_table::xiaohe_table_sha256;

    fn mk_entry(word_id: u32, text: &str, code: &str, prob: f32) -> (String, TndatWordEntry) {
        (
            code.to_string(),
            TndatWordEntry {
                word_id,
                text: text.to_string(),
                syllable_count: text.chars().count() as u8,
                base_log_prob_ln: prob,
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_ALL,
            },
        )
    }

    fn build_test_assets() -> (OverlayTrie, TngmLm) {
        let specials = vec![
            TndatWordEntry {
                word_id: 0,
                text: "<unk>".into(),
                syllable_count: 0,
                base_log_prob_ln: -12.0,
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_LOCAL_DECODE,
            },
            TndatWordEntry {
                word_id: 1,
                text: "<bos>".into(),
                syllable_count: 0,
                base_log_prob_ln: 0.0,
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_LOCAL_DECODE,
            },
            TndatWordEntry {
                word_id: 2,
                text: "<eos>".into(),
                syllable_count: 0,
                base_log_prob_ln: 0.0,
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_LOCAL_DECODE,
            },
        ];

        // Word IDs:
        // 3: 今天, 4: 天气, 5: 真好, 6: 不错, 7: 我, 8: 去, 9: 北京, 10: 旅游,
        // 11: 的, 12: 了, 13: 是, 14: 人工智能, 15: 人工, 16: 智能, 17: 悬浮窗,
        // 18: 悬浮, 19: 窗, 20: 天, 21: 气, 22: 123 (invalid ASCII), 23: 垃圾词 (low prob)
        let lex = vec![
            mk_entry(3, "今天", "jbtm", -2.0),
            mk_entry(4, "天气", "tmqi", -2.1),
            mk_entry(5, "真好", "vfhc", -2.5),
            mk_entry(6, "不错", "buco", -2.6),
            mk_entry(7, "我", "wo", -1.5),
            mk_entry(8, "去", "qu", -1.8),
            mk_entry(9, "北京", "bejk", -2.0),
            mk_entry(10, "旅游", "lvyb", -2.4),
            mk_entry(11, "的", "de", -0.5),
            mk_entry(12, "了", "le", -0.6),
            mk_entry(13, "是", "ui", -0.7),
            mk_entry(14, "人工智能", "rfgsving", -1.2),
            mk_entry(15, "人工", "rfgs", -2.3),
            mk_entry(16, "智能", "ving", -2.2),
            mk_entry(17, "悬浮窗", "xrfuii", -2.0),
            mk_entry(18, "悬浮", "xrfu", -3.0),
            mk_entry(19, "窗", "ii", -3.5),
            mk_entry(20, "天", "tm", -2.5),
            mk_entry(21, "气", "qi", -2.8),
            mk_entry(22, "abc123", "aa", -1.0),
            mk_entry(23, "冷门", "lgmf", -14.0),
        ];

        let mut unigrams = vec![
            TngmUnigram { prob_ln: -12.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: -2.0, bow_ln: 0.0 },
        ];
        for (_, e) in &lex {
            unigrams.push(TngmUnigram {
                prob_ln: e.base_log_prob_ln,
                bow_ln: -0.2,
            });
        }
        let vocab_size = unigrams.len() as u32;

        let mut bigrams = vec![
            // Sentinels that MUST be skipped
            TngmNgramRecord {
                key: TNGM1_EMPTY_SENTINEL,
                prob_ln: 0.0,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[1, 3]), // <bos> -> 今天
                prob_ln: -0.5,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[3, 22]), // 今天 -> abc123 (must be filtered!)
                prob_ln: -0.1,
                bow_ln: 0.0,
            },
            // Valid bigrams
            TngmNgramRecord {
                key: hash_ngram_key(&[3, 4]), // 今天 -> 天气
                prob_ln: -1.1,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[4, 11]), // 天气 -> 的 (stop particle with high prob!)
                prob_ln: -0.5,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[4, 12]), // 天气 -> 了 (stop particle #2)
                prob_ln: -0.6,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[4, 13]), // 天气 -> 是 (stop particle #3)
                prob_ln: -0.7,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[4, 5]), // 天气 -> 真好
                prob_ln: -1.3,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[4, 6]), // 天气 -> 不错
                prob_ln: -1.4,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[3, 23]), // 今天 -> 冷门 (below confidence gate)
                prob_ln: -13.5,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[20, 6]), // 单字 天 -> 不错 (for tail1 fallback)
                prob_ln: -1.5,
                bow_ln: 0.0,
            },
        ];
        bigrams.sort_by_key(|r| r.key);

        let mut trigrams = vec![
            // 3-gram prefers 不错 over 真好 when context is [今天, 天气]
            TngmNgramRecord {
                key: hash_ngram_key(&[3, 4, 6]), // 今天 天气 -> 不错
                prob_ln: -0.4,
                bow_ln: 0.0,
            },
            TngmNgramRecord {
                key: hash_ngram_key(&[3, 4, 5]), // 今天 天气 -> 真好
                prob_ln: -2.2,
                bow_ln: 0.0,
            },
        ];
        trigrams.sort_by_key(|r| r.key);

        let bi_len = bigrams.len() as u64;
        let tri_len = trigrams.len() as u64;
        let tngm = TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            order: 3,
            quant_mode: TngmQuantMode::F32Ln,
            vocab_size,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams,
            higher_orders: vec![bigrams, trigrams],
            higher_order_counts: vec![bi_len, tri_len],
            higher_order_slot_counts: vec![bi_len, tri_len],
        };
        let tndat = CoreDict::build_tndat_file(specials, lex);
        let overlay = OverlayTrie::new(CoreDict::from_file(tndat), None);
        let lm = TngmLm::from_file(tngm);
        (overlay, lm)
    }

    #[test]
    fn context_tail_rejects_punctuation_ascii_digits_and_whitespace() {
        assert_eq!(extract_hanzi_context_tail("", 16), None);
        assert_eq!(extract_hanzi_context_tail("   ", 16), None);
        assert_eq!(extract_hanzi_context_tail("你好。", 16), None);
        assert_eq!(extract_hanzi_context_tail("你好！", 16), None);
        assert_eq!(extract_hanzi_context_tail("你好?", 16), None);
        assert_eq!(extract_hanzi_context_tail("你好, ", 16), None);
        assert_eq!(extract_hanzi_context_tail("hello", 16), None);
        assert_eq!(extract_hanzi_context_tail("第123", 16), None);
        assert_eq!(extract_hanzi_context_tail("你好(世界)", 16), None);
        assert_eq!(
            extract_hanzi_context_tail("hello，今天天气", 16).as_deref(),
            Some("今天天气")
        );
        assert_eq!(
            extract_hanzi_context_tail("一二三四五六七八九十", 4).as_deref(),
            Some("七八九十")
        );
    }

    #[test]
    fn index_skips_sentinels_and_non_hanzi_and_builds_prefix_ext() {
        let (overlay, lm) = build_test_assets();
        let idx = AssociationIndex::build(&overlay, &lm);

        // <bos> must be skipped
        assert!(idx.bigram_successors(1).is_empty());
        // 今天 (3) should include 天气 (4) but NOT abc123 (22)
        let succ3: Vec<u32> = idx.bigram_successors(3).iter().map(|&(id, _)| id).collect();
        assert!(succ3.contains(&4));
        assert!(!succ3.contains(&22));

        // Prefix continuation: 人工 -> 智能, 悬浮 -> 窗
        let ext_rg: Vec<&str> = idx
            .prefix_continuations("人工")
            .iter()
            .filter_map(|e| overlay.core_word_entry(e.full_word_id).map(|ce| &ce.text[e.suffix_byte_off as usize..]))
            .collect();
        assert_eq!(ext_rg, vec!["智能"]);
        let ext_xf: Vec<&str> = idx
            .prefix_continuations("悬浮")
            .iter()
            .filter_map(|e| overlay.core_word_entry(e.full_word_id).map(|ce| &ce.text[e.suffix_byte_off as usize..]))
            .collect();
        assert_eq!(ext_xf, vec!["窗"]);
    }

    #[test]
    fn three_gram_rerank_stop_particle_cap_and_rank0_protection() {
        let (overlay, lm) = build_test_assets();
        let idx = AssociationIndex::build(&overlay, &lm);
        let user_dict = UserDict::new();
        let cfg = SessionConfig::default();
        let weights = ScoringWeights::default();

        let pool = recall_association_pool(
            "今天天气",
            None,
            &cfg,
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .unwrap();
        assert_eq!(pool.w_prev2.as_deref(), Some("今天"));
        assert_eq!(pool.w_prev1, "天气");

        let items = finalize_association_items(&pool.candidates);
        assert!(!items.is_empty());
        // Rank 0 must be content word 不错 (3-gram preferred over 真好), NOT stop particle 的!
        assert_eq!(items[0].text, "不错");
        assert!(!is_stop_particle(&items[0].text));
        // At most 1 stop particle allowed in Top-8
        let stop_count = items.iter().filter(|i| is_stop_particle(&i.text)).count();
        assert!(stop_count <= 1, "expected <= 1 stop particle, got {stop_count}");
        // Every association item has empty consumed_keys and is_full_coverage=false
        for (i, item) in items.iter().enumerate() {
            assert_eq!(item.candidate_id, (i + 1) as u64);
            assert_eq!(item.consumed_keys, KeyRange { start: 0, end: 0 });
            assert!(!item.is_full_coverage);
            assert!(!item.is_en_whitelist);
            assert_eq!(item.word_segments[0].code, "");
        }
    }

    #[test]
    fn stop_particle_allowed_at_rank0_only_when_personal_freq_ge_3() {
        let (overlay, lm) = build_test_assets();
        let idx = AssociationIndex::build(&overlay, &lm);
        let mut user_dict = UserDict::new();
        user_dict.seed_bigram("天气", "的", 4);
        let cfg = SessionConfig::default();
        let weights = ScoringWeights::default();

        let pool = recall_association_pool(
            "今天天气",
            None,
            &cfg,
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .unwrap();
        let items = finalize_association_items(&pool.candidates);
        assert_eq!(items[0].text, "的");
    }

    #[test]
    fn prefix_continuation_and_personal_bigram_boost_and_privacy_mask() {
        let (overlay, lm) = build_test_assets();
        let idx = AssociationIndex::build(&overlay, &lm);
        let mut user_dict = UserDict::new();
        user_dict.seed_bigram("北京", "旅游", 3);
        let weights = ScoringWeights::default();

        // Prefix continuation ranks 人工 -> 智能 at top
        let rg_pool = recall_association_pool(
            "人工",
            None,
            &SessionConfig::default(),
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .unwrap();
        let rg_items = finalize_association_items(&rg_pool.candidates);
        assert_eq!(rg_items[0].text, "智能");

        // Personal bigram boosts 北京 -> 旅游
        let bj_pool = recall_association_pool(
            "我去北京",
            None,
            &SessionConfig::default(),
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .unwrap();
        let bj_items = finalize_association_items(&bj_pool.candidates);
        assert_eq!(bj_items[0].text, "旅游");

        // When personal ranking is disabled, personal bigram must NOT appear
        let mut restricted_cfg = SessionConfig::default();
        restricted_cfg.allow_personal_rank = false;
        restricted_cfg.readable_source_mask = SOURCE_CORE;
        let bj_restricted = recall_association_pool(
            "我去北京",
            None,
            &restricted_cfg,
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        );
        if let Some(p) = bj_restricted {
            let items = finalize_association_items(&p.candidates);
            assert!(items.iter().all(|i| i.text != "旅游"));
        }

        // EXT source mask respected
        let mut ext_only = SessionConfig::default();
        ext_only.readable_source_mask = SOURCE_EXT;
        assert!(recall_association_pool(
            "人工",
            None,
            &ext_only,
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .is_none());
    }

    #[test]
    fn confidence_gate_drops_weak_candidates() {
        let weak = vec![AssocCandidate {
            text: "冷门".into(),
            source_flags: SOURCE_CORE,
            allowed_flows: FLOW_ALL,
            personal_bigram_freq: 0.0,
            personal_unigram_freq: 0.0,
            is_prefix_ext: false,
            full_word_unigram_ln: f64::NEG_INFINITY,
            has_direct_source: true,
            used_fallback_tail1: false,
            base_score: -13.0,
            final_score: -13.0,
        }];
        assert!(finalize_association_items(&weak).is_empty());

        // Personal bigram >= 1.0 bypasses the absolute floor
        let mut personal = weak;
        personal[0].personal_bigram_freq = 1.0;
        assert_eq!(finalize_association_items(&personal).len(), 1);
    }

    #[test]
    fn neural_blend_formula_flips_ranking() {
        let s_a = blend_neural_association_score(-2.0, -4.0, 2);
        let s_b = blend_neural_association_score(-2.2, -1.0, 2);
        assert!(s_b > s_a, "expected neural score to promote candidate B ({s_b} > {s_a})");
        let expected = -2.2 + 0.75 * (-1.0 / (2.8_f64).powf(0.65));
        assert!((s_b - expected).abs() < 1e-9);
    }

    #[test]
    fn engine_association_commit_learns_bigram_and_redecode_none_unchanged() {
        let core = TypeNeoCore::new(String::new(), String::new(), None).unwrap();
        let session = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        // redecode(None, None) keeps original behavior (empty composing batch)
        let idle = session.redecode(None, None).unwrap();
        assert!(idle.items.is_empty());
        assert_eq!(idle.default_candidate_id, None);
        assert!(!idle.is_reranked);

        // Trailing punctuation returns empty batch without disturbing session
        let punct = session.redecode(Some("你好。".into()), None).unwrap();
        assert!(punct.items.is_empty());

        // Golden fixture contains bigram 去见 -> 陈明轩
        let assoc = session
            .redecode(Some("我去见".into()), Some("去见".into()))
            .unwrap();
        assert!(
            assoc.items.iter().any(|c| c.text == "陈明轩"),
            "expected 陈明轩 in association items: {:?}",
            assoc.items.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert_eq!(assoc.default_candidate_id, None);
        assert!(assoc.items[0].consumed_keys == KeyRange { start: 0, end: 0 });

        // Commit the association item and verify personal bigram is learned on maturity
        let pick = assoc.items.iter().find(|c| c.text == "陈明轩").unwrap();
        let plan = session
            .prepare_commit(assoc.input_rev, assoc.batch_id, pick.candidate_id)
            .unwrap();
        assert_eq!(plan.text, "陈明轩");
        assert_eq!(plan.consumed_keys, KeyRange { start: 0, end: 0 });
        session
            .finish_commit(
                plan.commit_id,
                WriteResult::Committed,
                Some(Utf16Range { start: 0, end: 3 }),
                crate::engine::RangeConfidence::Verified,
                1_000,
            )
            .unwrap();
        // Flush after 3s rollback window
        session.flush_matured_learning(5_000);

        let bigrams = core.list_user_bigrams(0, 20);
        assert!(
            bigrams.items.iter().any(|b| b.key == "去见→陈明轩"),
            "expected 去见→陈明轩 in user_bigrams: {:?}",
            bigrams.items
        );
    }

    #[test]
    fn engine_association_stale_rev_guard_after_typing() {
        let core = TypeNeoCore::new(String::new(), String::new(), None).unwrap();
        let session = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let assoc = session
            .redecode(Some("我去见".into()), Some("去见".into()))
            .unwrap();
        assert!(!assoc.items.is_empty());

        // User starts typing -> input_rev bumps -> old association batch is stale
        let _ = session
            .push_key(
                crate::engine::KeyInput::PhysicalKey {
                    ch: "n".into(),
                    monotonic_ts_ms: 100,
                },
                Some("我去见".into()),
                Some("去见".into()),
            )
            .unwrap();
        let err = session.prepare_commit(assoc.input_rev, assoc.batch_id, assoc.items[0].candidate_id);
        assert_eq!(err, Err(crate::engine::ImeCoreError::StaleInputRevision));
    }

    #[test]
    fn richer_neural_context_prefers_longer_hanzi_tail() {
        assert_eq!(
            richer_neural_context(Some("今天天气不错我们"), Some("我们"), 8).as_deref(),
            Some("今天天气不错我们")
        );
        assert_eq!(
            richer_neural_context(Some("你好。"), Some("你好"), 8).as_deref(),
            Some("你好")
        );
        assert_eq!(
            richer_neural_context(None, Some("北京"), 8).as_deref(),
            Some("北京")
        );
        // Legacy max_chars <= 8 must still stop at comma
        assert_eq!(
            richer_neural_context(Some("今天天气不错，我们去"), Some("我们去"), 8).as_deref(),
            Some("我们去")
        );
        // Phase 4 max_chars > 8 bridges soft intra-sentence clause separators
        assert_eq!(
            richer_neural_context(Some("第一句。今天天气不错，我们去"), Some("我们去"), 24).as_deref(),
            Some("今天天气不错我们去")
        );
    }

    #[test]
    fn extract_hanzi_context_tail_multiclause_crosses_soft_stops_at_hard() {
        assert_eq!(extract_hanzi_context_tail_multiclause("", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("   ", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天天气不错。", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天天气不错！", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天天气不错？", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天。", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天。  ", 24), None);
        assert_eq!(extract_hanzi_context_tail_multiclause("今天。\n", 24), None);
        assert_eq!(
            extract_hanzi_context_tail_multiclause("上一段。今天天气真好，我们、准备出发；马上", 24).as_deref(),
            Some("今天天气真好我们准备出发马上")
        );
        assert_eq!(
            extract_hanzi_context_tail_multiclause("一二，三四, 五六 七八", 6).as_deref(),
            Some("三四五六七八")
        );
        assert_eq!(
            extract_hanzi_context_tail_multiclause("第一行\n第二行，第三行", 24).as_deref(),
            Some("第二行第三行")
        );
        assert_eq!(
            extract_hanzi_context_tail_multiclause("hello，今天天气", 24).as_deref(),
            Some("今天天气")
        );
    }

    #[test]
    fn ext_shard_freq_score_ln_does_not_swamp_core_candidates() {
        let (mut overlay, lm) = build_test_assets();
        let tnshd = crate::binary_format::TnshdFile {
            common: CommonHeader {
                magic: crate::binary_format::MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: crate::binary_format::TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 42,
            default_source_flags: SOURCE_EXT,
            default_allowed_flows: FLOW_LOCAL_DECODE,
            entries: vec![crate::binary_format::TnshdEntry {
                code: "rfgsgb".into(),
                word: "人工狗".into(),
                // TNSHD1 stores positive `(1 + raw_freq).ln()`, e.g. ~9.0 for freq ~8100.
                freq_score_ln: 9.0,
                source_flags: SOURCE_EXT,
                allowed_flows: FLOW_LOCAL_DECODE,
            }],
        };
        let shard = crate::overlay_trie::OverlayShard::from_file(
            "ext_test".into(),
            "EXT Test".into(),
            tnshd,
        );
        overlay.mount_shard(shard);
        let idx = AssociationIndex::build(&overlay, &lm);
        let user_dict = UserDict::new();
        let cfg = SessionConfig::default();
        let weights = ScoringWeights::default();

        let pool = recall_association_pool(
            "人工",
            None,
            &cfg,
            &idx,
            &overlay,
            &lm,
            &user_dict,
            &weights,
        )
        .unwrap();
        let items = finalize_association_items(&pool.candidates);
        assert_eq!(
            items[0].text, "智能",
            "imported TNSHD1 freq_score_ln must not swamp core LM word 智能: {:?}",
            items.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
        );
        let ext_item = items.iter().find(|c| c.text == "狗").unwrap();
        assert!(
            ext_item.score < 0.0,
            "expected bounded negative LM-compatible score for ext shard word, got {}",
            ext_item.score
        );
    }

    #[test]
    fn select_neural_pool_prevents_stop_particle_starvation() {
        let mut cands = Vec::new();
        for (i, sp) in ["的", "了", "是", "在", "有", "和", "也", "就"].iter().enumerate() {
            cands.push(AssocCandidate {
                text: (*sp).into(),
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_ALL,
                personal_bigram_freq: 0.0,
                personal_unigram_freq: 0.0,
                is_prefix_ext: false,
                full_word_unigram_ln: f64::NEG_INFINITY,
                has_direct_source: true,
                used_fallback_tail1: false,
                base_score: -1.0 - (i as f64) * 0.05,
                final_score: -1.0 - (i as f64) * 0.05,
            });
        }
        let content = [
            "真好", "不错", "晴朗", "寒冷", "温暖", "适合", "出门", "下雨", "刮风", "凉爽", "闷热",
            "舒适",
        ];
        for (i, w) in content.iter().enumerate() {
            cands.push(AssocCandidate {
                text: (*w).into(),
                source_flags: SOURCE_CORE,
                allowed_flows: FLOW_ALL,
                personal_bigram_freq: 0.0,
                personal_unigram_freq: 0.0,
                is_prefix_ext: false,
                full_word_unigram_ln: f64::NEG_INFINITY,
                has_direct_source: true,
                used_fallback_tail1: false,
                base_score: -2.0 - (i as f64) * 0.05,
                final_score: -2.0 - (i as f64) * 0.05,
            });
        }

        let neural_pool = select_neural_pool(cands, MAX_NEURAL_POOL);
        assert_eq!(neural_pool.len(), MAX_NEURAL_POOL);
        let stop_in_pool = neural_pool.iter().filter(|c| is_stop_particle(&c.text)).count();
        assert_eq!(stop_in_pool, 2);

        let items = finalize_association_items(&neural_pool);
        assert_eq!(items.len(), MAX_FINAL_ASSOCIATIONS);
        assert!(!is_stop_particle(&items[0].text));
        assert!(items.iter().filter(|c| is_stop_particle(&c.text)).count() <= 1);
    }

    #[test]
    fn association_rollback_revokes_bigram_and_prevents_learning() {
        let core = TypeNeoCore::new(String::new(), String::new(), None).unwrap();
        let session = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let assoc = session
            .redecode(Some("我去见".into()), Some("去见".into()))
            .unwrap();
        let pick = assoc.items.iter().find(|c| c.text == "陈明轩").unwrap();
        let plan = session
            .prepare_commit(assoc.input_rev, assoc.batch_id, pick.candidate_id)
            .unwrap();
        session
            .finish_commit(
                plan.commit_id,
                WriteResult::Committed,
                Some(Utf16Range { start: 3, end: 6 }),
                crate::engine::RangeConfidence::Verified,
                1_000,
            )
            .unwrap();

        // User immediately deletes the committed association within the 3s window
        let back = session.on_backspace_progress(
            Utf16Range { start: 3, end: 6 },
            true,
            1_500,
        );
        assert_eq!(back.rolled_back_words, 1);
        assert!(back.penalized_any);

        // Even after flushing past 3s, the rolled-back association bigram must NOT be learned
        session.flush_matured_learning(6_000);
        let bigrams = core.list_user_bigrams(0, 20);
        assert!(
            !bigrams.items.iter().any(|b| b.key == "去见→陈明轩"),
            "rolled-back association bigram must not be learned: {:?}",
            bigrams.items
        );
    }

    #[test]
    fn real_core_assets_association_build_and_queries() {
        let manifest_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let core = TypeNeoCore::new(
            String::new(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        assert!(core.is_using_disk_assets());
        let session = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        // Trailing punctuation/ASCII/whitespace must return empty immediately
        assert!(session.redecode(Some("你好。".into()), None).unwrap().items.is_empty());
        assert!(session.redecode(Some("hello".into()), None).unwrap().items.is_empty());

        let t0 = std::time::Instant::now();
        let b1 = session.redecode(Some("今天天气".into()), None).unwrap();
        let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let b2 = session.redecode(Some("人工".into()), None).unwrap();
        let warm_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let b3 = session.redecode(Some("输入".into()), None).unwrap();
        let b4 = session.redecode(Some("悬浮".into()), None).unwrap();

        eprintln!("REAL_ASSOC cold_ms={cold_ms:.2} warm_ms={warm_ms:.2}");
        eprintln!("  今天天气 -> {:?}", b1.items.iter().map(|c| &c.text).collect::<Vec<_>>());
        eprintln!("  人工 -> {:?}", b2.items.iter().map(|c| &c.text).collect::<Vec<_>>());
        eprintln!("  输入 -> {:?}", b3.items.iter().map(|c| &c.text).collect::<Vec<_>>());
        eprintln!("  悬浮 -> {:?}", b4.items.iter().map(|c| &c.text).collect::<Vec<_>>());

        assert!(!b1.items.is_empty(), "expected associations after 今天天气");
        assert!(b1.items.iter().filter(|c| is_stop_particle(&c.text)).count() <= 1);
        assert!(!is_stop_particle(&b1.items[0].text));
        assert!(!b2.items.is_empty(), "expected associations after 人工");
        assert!(
            b2.items.iter().any(|c| c.text == "智能"),
            "expected 智能 after 人工, got {:?}",
            b2.items.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert!(
            b3.items.iter().any(|c| c.text == "法"),
            "expected 法 after 输入, got {:?}",
            b3.items.iter().map(|c| &c.text).collect::<Vec<_>>()
        );
        assert!(!b4.items.is_empty(), "expected associations after 悬浮");
    }

    #[test]
    fn association_topic_cache_boosts_recalled_item_and_respects_privacy_gate() {
        let core = TypeNeoCore::new(String::new(), String::new(), None).unwrap();

        // Normal session: baseline association scores after "我去见"
        let s_base = core
            .open_session(InputTarget::HostEditor, 10, SessionConfig::default())
            .unwrap();
        let b_base = s_base
            .redecode(Some("我去见".into()), Some("去见".into()))
            .unwrap();
        let base_score = b_base
            .items
            .iter()
            .find(|c| c.text == "陈明轩")
            .expect("陈明轩 must be recalled after 去见")
            .score;

        // Normal session where "陈明轩" appeared earlier in context -> topic cache seeds & boosts it!
        let s_topic = core
            .open_session(InputTarget::HostEditor, 11, SessionConfig::default())
            .unwrap();
        let b_topic = s_topic
            .redecode(Some("刚才聊到陈明轩，现在我去见".into()), Some("去见".into()))
            .unwrap();
        let topic_score = b_topic
            .items
            .iter()
            .find(|c| c.text == "陈明轩")
            .expect("陈明轩 must be recalled")
            .score;
        assert!(
            topic_score > base_score + 0.1
                && topic_score <= base_score + (TOPIC_ASSOCIATION_MAX_BONUS as f32) + 1e-5,
            "expected bounded topic boost on recalled association (base={base_score:.3}, topic={topic_score:.3})"
        );

        // Incognito session (allow_learn = false): triple privacy gate MUST disable topic boost!
        let mut incog_cfg = SessionConfig::default();
        incog_cfg.allow_learn = false;
        let s_incog = core
            .open_session(InputTarget::HostEditor, 12, incog_cfg)
            .unwrap();
        let b_incog = s_incog
            .redecode(Some("刚才聊到陈明轩，现在我去见".into()), Some("去见".into()))
            .unwrap();
        let incog_score = b_incog
            .items
            .iter()
            .find(|c| c.text == "陈明轩")
            .expect("陈明轩 must be recalled")
            .score;
        assert!(
            (incog_score - base_score).abs() < 1e-6,
            "incognito must not apply topic cache boost (base={base_score:.3}, incog={incog_score:.3})"
        );
    }
}
