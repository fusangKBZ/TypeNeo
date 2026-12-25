pub mod binary_format;
pub mod decoder;
pub mod engine;
pub mod overlay_trie;
pub mod tngm_lm;
pub mod touch_model;
pub mod xiaohe_table;

pub use decoder::{
    apply_rerank_scores, compute_path_score_breakdown, decode_beam, DecodeOutput, PersonalLookup,
    ScoreBreakdown, ScoringWeights, BEAM_WIDTH, RERANK_POOL_TOP_K,
};
pub use engine::*;
pub use overlay_trie::{
    merge_entry_masks, sanitize_entry_flows, CoreDict, MergedLexEntry, OverlayShard, OverlayTrie,
};
pub use tngm_lm::TngmLm;
pub use touch_model::{GaussianParams2D, StagedTouchSample, TouchModel, TouchSceneKey};
pub use xiaohe_table::{
    display_pinyin, encode_14key_seq, enumerate_valid_syllables_for_key_pair,
    full_pinyin_to_code, is_valid_syllable, key_id_for_char, letters_for_key_id,
    resolve_ascii_alias, xiaohe_table_sha256, LayoutId, XiaoheTable, XIAOHE_SYLLABLE_COUNT,
};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
