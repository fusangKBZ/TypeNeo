//! C-1 domain types and Wave 0 golden-fixture skeleton engine for `TypeNeoCore`.

use crate::binary_format::{
    decode_tnbak_tlv, encode_tnbak_tlv, hash_ngram_key, CommonHeader, TnbakPrefix, TndatWordEntry,
    TnenwEntry, TnenwFile, TngmFile, TngmNgramRecord, TngmQuantMode, TngmUnigram,
    FORMAT_VERSION_V1, MAGIC_TNGM1, TNGM1_HEADER_SIZE, TLV_PHRASES_JSON, TLV_RUST_PERSONAL_DB,
};
use crate::decoder::{
    apply_rerank_scores, decode_beam, PersonalLookup, ScoreBreakdown, ScoringWeights,
};
use crate::overlay_trie::{CoreDict, OverlayShard, OverlayTrie};
use crate::tngm_lm::TngmLm;
use crate::touch_model::{StagedTouchSample, TouchModel, TouchSceneKey};
use crate::xiaohe_table::{
    display_pinyin, enumerate_valid_syllables_for_key_pair, xiaohe_table_sha256, LayoutId,
    XiaoheTable,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

pub const SOURCE_CORE: u32 = 1 << 0;
pub const SOURCE_EXT: u32 = 1 << 1;
pub const SOURCE_CONTACTS: u32 = 1 << 2;
pub const SOURCE_APPS: u32 = 1 << 3;
pub const SOURCE_USER: u32 = 1 << 4;

pub const FLOW_LOCAL_DECODE: u32 = 1 << 0;
pub const FLOW_OFFLINE_ASR_HOTWORD: u32 = 1 << 1;
pub const FLOW_CLOUD_ASR_HOTWORD: u32 = 1 << 2;
pub const FLOW_SYSTEM_ASR_HOTWORD: u32 = 1 << 3;
pub const FLOW_ALL: u32 = 0x0F;

pub const ROLLBACK_WINDOW_MS: u64 = 3_000;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ImeCoreError {
    #[error("InvalidSession")]
    InvalidSession,
    #[error("StaleInputRevision")]
    StaleInputRevision,
    #[error("BatchNotFound")]
    BatchNotFound,
    #[error("CandidateNotFound")]
    CandidateNotFound,
    #[error("InvalidSlot")]
    InvalidSlot,
    #[error("InvalidSyllableCode")]
    InvalidSyllableCode,
    #[error("ShardLoadFailed")]
    ShardLoadFailed,
    #[error("ImportFailed")]
    ImportFailed,
    #[error("ImportCancelled")]
    ImportCancelled,
    #[error("BackupCryptoFailed")]
    BackupCryptoFailed,
    #[error("BackupFormatInvalid")]
    BackupFormatInvalid,
    #[error("RestoreStageFailed")]
    RestoreStageFailed,
    #[error("IoError")]
    IoError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InputTarget {
    HostEditor,
    AskPanel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandMode {
    Standard,
    LeftHand,
    RightHand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyRange {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRange {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf16Range {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum KeyInput {
    SoftKeyTouch {
        key_id: String,
        norm_x: f32,
        norm_y: f32,
        monotonic_ts_ms: u64,
    },
    PhysicalKey {
        ch: String,
        monotonic_ts_ms: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsrEngineScope {
    OfflineSenseVoice,
    CloudAsr,
    SystemAsr,
}

impl AsrEngineScope {
    fn required_flow_bit(self) -> u32 {
        match self {
            Self::OfflineSenseVoice => FLOW_OFFLINE_ASR_HOTWORD,
            Self::CloudAsr => FLOW_CLOUD_ASR_HOTWORD,
            Self::SystemAsr => FLOW_SYSTEM_ASR_HOTWORD,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    pub layout_id: LayoutId,
    pub hand_mode: HandMode,
    pub keyboard_width_px: u32,
    pub readable_source_mask: u32,
    pub allow_learn: bool,
    pub allow_personal_rank: bool,
    pub allow_touch_calib: bool,
    pub allow_neural_rerank: bool,
    pub allow_en_whitelist: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            layout_id: LayoutId::Standard14,
            hand_mode: HandMode::Standard,
            keyboard_width_px: 1080,
            readable_source_mask: 0x1F,
            allow_learn: true,
            allow_personal_rank: true,
            allow_touch_calib: true,
            allow_neural_rerank: false,
            allow_en_whitelist: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SyllableOption {
    pub code: String,
    pub display_pinyin: String,
    pub touch_log_prob: f32,
    pub is_locked: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordSeg {
    pub seg_idx: u32,
    pub slot_range: SlotRange,
    pub cand_utf16_range: Utf16Range,
    pub host_utf16_range: Option<Utf16Range>,
    pub text: String,
    pub code: String,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateItem {
    pub candidate_id: u64,
    pub text: String,
    pub syllable_path: Vec<String>,
    pub alt_paths: Vec<Vec<String>>,
    pub consumed_keys: KeyRange,
    pub word_segments: Vec<WordSeg>,
    pub is_full_coverage: bool,
    pub is_en_whitelist: bool,
    pub source_flags: u32,
    pub allowed_flows: u32,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateBatch {
    pub target: InputTarget,
    pub session_id: u64,
    pub input_rev: u64,
    pub batch_id: u64,
    pub is_reranked: bool,
    pub default_candidate_id: Option<u64>,
    pub items: Vec<CandidateItem>,
    pub active_display_path: Vec<String>,
    pub has_odd_tail_key: bool,
    pub odd_tail_display: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteResult {
    Committed,
    Failed,
    Cancelled,
    Uncertain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RangeConfidence {
    Optimistic,
    Verified,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitPlan {
    pub commit_id: u64,
    pub target: InputTarget,
    pub session_id: u64,
    pub input_rev: u64,
    pub batch_id: u64,
    pub candidate_id: u64,
    pub text: String,
    pub consumed_keys: KeyRange,
    pub word_segments: Vec<WordSeg>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackspaceOutcome {
    pub rolled_back_words: u32,
    pub cancelled_positive_words: u32,
    pub penalized_any: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DictImportFormat {
    SogouScel,
    RimeYaml,
    PlainTxt,
    Csv,
    BaiduBdict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreMode {
    Merge,
    Overwrite,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub shard_id: String,
    pub display_name: String,
    pub source_flags: u32,
    pub allowed_flows: u32,
    pub word_count: u32,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserEntryItem {
    pub key: String,
    pub code: String,
    pub freq: u32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserEntryPage {
    pub total_count: u32,
    pub items: Vec<UserEntryItem>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreStageResult {
    pub restore_id: String,
    pub rust_gen: u64,
    pub pending_phrases_json: String,
    pub schema_version: u32,
}

pub trait RerankCallback: Send + Sync {
    fn on_rerank_batch(&self, batch: CandidateBatch);
}

pub trait ImportProgressCallback: Send + Sync {
    fn on_progress(&self, parsed_words: u32, total_hint: u32);
}

// ==================== Golden Fixture Mini Dictionary ====================

#[derive(Debug, Clone)]
struct MiniEntry {
    text: &'static str,
    code: &'static str, // exact 2*n lowercase Xiaohe ASCII bytes
    base_score_ln: f32,
    source_flags: u32,
    allowed_flows: u32,
}

#[derive(Debug, Clone)]
struct MiniEnEntry {
    display: &'static str,
    lower: &'static str,
    score_ln: f32,
    min_key_len: usize,
}

const MINI_ZH_DICT: &[MiniEntry] = &[
    // RK-01 / IX-01 / IX-02
    MiniEntry { text: "你在打什么", code: "nizddaufme", base_score_ln: -1.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "你在发什么", code: "nizdfaufme", base_score_ln: -1.25, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "你在", code: "nizd", base_score_ln: -2.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "打什么", code: "daufme", base_score_ln: -2.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "发什么", code: "faufme", base_score_ln: -2.15, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "什么", code: "ufme", base_score_ln: -2.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // RK-02
    MiniEntry { text: "人工智能", code: "rfgsving", base_score_ln: -0.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // RK-03 / RK-03b
    MiniEntry { text: "我今天下午去见陈明轩讨论", code: "wojbtmxxwuqujmifmkxrtcly", base_score_ln: -1.4, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "陈明轩", code: "ifmkxr", base_score_ln: -2.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "去见", code: "qujm", base_score_ln: -2.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "讨论", code: "tcly", base_score_ln: -2.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // IX-03 / IX-04 / IX-05
    MiniEntry { text: "小", code: "xn", base_score_ln: -1.3, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "小河", code: "xnhe", base_score_ln: -1.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "小鹤", code: "xnhe", base_score_ln: -1.05, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "小鹤双拼", code: "xnheulpb", base_score_ln: -0.9, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "天气", code: "tmqi", base_score_ln: -0.95, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "你好", code: "nihc", base_score_ln: -0.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // OP DF -> 2-key Chinese default for IX-05 ("OP DF DF" has odd tail DF)
    MiniEntry { text: "哦", code: "oo", base_score_ln: -2.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "牌", code: "pd", base_score_ln: -2.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "拍", code: "pd", base_score_ln: -2.15, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "盆", code: "pf", base_score_ln: -2.2, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // Single-char helpers
    MiniEntry { text: "你", code: "ni", base_score_ln: -3.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "在", code: "zd", base_score_ln: -3.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "打", code: "da", base_score_ln: -3.6, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "发", code: "fa", base_score_ln: -3.65, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "动", code: "ds", base_score_ln: -3.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "什", code: "uf", base_score_ln: -3.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "么", code: "me", base_score_ln: -3.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "河", code: "he", base_score_ln: -3.9, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "天", code: "tm", base_score_ln: -3.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "气", code: "qi", base_score_ln: -3.9, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "好", code: "hc", base_score_ln: -3.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
];

const MINI_EN_WHITELIST: &[MiniEnEntry] = &[
    MiniEnEntry { display: "pdf", lower: "pdf", score_ln: -0.8, min_key_len: 3 },
    MiniEnEntry { display: "app", lower: "app", score_ln: -0.7, min_key_len: 3 },
    MiniEnEntry { display: "bug", lower: "bug", score_ln: -0.9, min_key_len: 3 },
    MiniEnEntry { display: "api", lower: "api", score_ln: -0.9, min_key_len: 3 },
    MiniEnEntry { display: "wifi", lower: "wifi", score_ln: -0.8, min_key_len: 3 },
    MiniEnEntry { display: "ok", lower: "ok", score_ln: -1.2, min_key_len: 2 },
];

// ==================== Asset Manifest Loader ====================

#[derive(Debug, Deserialize)]
struct AssetManifest {
    schema_version: u32,
    binary_spec_version: u32,
    xiaohe_syllable_count: u32,
    endianness: String,
    xiaohe_syllable_table_sha256: String,
    core_dict: ManifestCoreDict,
    ngram_lm: ManifestNgramLm,
    en_whitelist: Option<ManifestEnWhitelist>,
    scoring_reference: ScoringWeights,
}

#[derive(Debug, Deserialize)]
struct ManifestCoreDict {
    file: String,
    sha256: String,
    unk_word_id: u32,
}

#[derive(Debug, Deserialize)]
struct ManifestNgramLm {
    file: String,
    sha256: String,
    order: u8,
}

#[derive(Debug, Deserialize)]
struct ManifestEnWhitelist {
    file: String,
    sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn resolve_asset_path(base_dir: &Path, rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn load_and_verify_bytes(path: &Path, expected_sha256: &str) -> Result<Vec<u8>, ImeCoreError> {
    let bytes = std::fs::read(path).map_err(|_| ImeCoreError::ShardLoadFailed)?;
    let actual = sha256_hex(&bytes);
    if actual != expected_sha256.to_ascii_lowercase() {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    Ok(bytes)
}

fn hex_to_bytes32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn build_golden_fallback_assets() -> (OverlayTrie, TngmLm, ScoringWeights) {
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
    let mut lex_items = Vec::with_capacity(MINI_ZH_DICT.len());
    let mut unigrams = vec![
        TngmUnigram { prob_ln: -12.0, bow_ln: 0.0 },
        TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
        TngmUnigram { prob_ln: -2.0, bow_ln: 0.0 },
    ];
    let mut text_to_wid: HashMap<&'static str, u32> = HashMap::new();
    for (idx, e) in MINI_ZH_DICT.iter().enumerate() {
        let wid = (idx + 3) as u32;
        text_to_wid.insert(e.text, wid);
        lex_items.push((
            e.code.to_string(),
            TndatWordEntry {
                word_id: wid,
                text: e.text.to_string(),
                syllable_count: (e.code.len() / 2) as u8,
                base_log_prob_ln: e.base_score_ln,
                source_flags: e.source_flags,
                allowed_flows: e.allowed_flows,
            },
        ));
        unigrams.push(TngmUnigram {
            prob_ln: e.base_score_ln,
            bow_ln: 0.0,
        });
    }

    let tndat = CoreDict::build_tndat_file(specials, lex_items);
    let vocab_size = unigrams.len() as u32;
    let core = CoreDict::from_file(tndat);

    // Real TNGM1 bigram capturing natural cross-commit context (e.g. "去见" -> "陈明轩")
    let mut bigrams = Vec::new();
    if let (Some(&w_prev), Some(&w_curr)) = (text_to_wid.get("去见"), text_to_wid.get("陈明轩")) {
        bigrams.push(TngmNgramRecord {
            key: hash_ngram_key(&[w_prev, w_curr]),
            prob_ln: -0.8,
            bow_ln: 0.0,
        });
    }
    bigrams.sort_by_key(|r| r.key);
    let bi_count = bigrams.len() as u64;

    let tngm = TngmFile {
        common: CommonHeader {
            magic: MAGIC_TNGM1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNGM1_HEADER_SIZE as u32,
            flags: 0,
            payload_size: 0,
            xiaohe_table_sha256: xiaohe_table_sha256(),
        },
        order: 2,
        quant_mode: TngmQuantMode::F32Ln,
        vocab_size,
        unk_word_id: 0,
        bos_word_id: 1,
        eos_word_id: 2,
        quant_params: vec![],
        unigrams,
        higher_orders: vec![bigrams],
        higher_order_counts: vec![bi_count],
        higher_order_slot_counts: vec![bi_count],
    };
    let lm = TngmLm::from_file(tngm);

    let en_entries: Vec<TnenwEntry> = MINI_EN_WHITELIST
        .iter()
        .map(|e| TnenwEntry {
            display: e.display.to_string(),
            lower: e.lower.to_string(),
            freq_prior_ln: e.score_ln,
            min_key_len: e.min_key_len as u8,
        })
        .collect();
    let en = TnenwFile::build(xiaohe_table_sha256(), en_entries);

    let overlay = OverlayTrie::new(core, Some(en));
    (overlay, lm, ScoringWeights::default())
}

fn load_assets_from_manifest(
    data_dir: &str,
    manifest_path: &Path,
) -> Result<(OverlayTrie, TngmLm, ScoringWeights, u32), ImeCoreError> {
    let manifest_text = std::fs::read_to_string(manifest_path).map_err(|_| ImeCoreError::ShardLoadFailed)?;
    let manifest: AssetManifest =
        serde_json::from_str(&manifest_text).map_err(|_| ImeCoreError::ShardLoadFailed)?;

    if manifest.schema_version != 1
        || manifest.binary_spec_version != 1
        || manifest.xiaohe_syllable_count != 410
        || manifest.endianness != "little"
        || manifest.core_dict.unk_word_id != 0
        || !(2..=5).contains(&manifest.ngram_lm.order)
    {
        return Err(ImeCoreError::ShardLoadFailed);
    }

    let expected_table_sha = hex_to_bytes32(&manifest.xiaohe_syllable_table_sha256)
        .ok_or(ImeCoreError::ShardLoadFailed)?;

    let base_dir = manifest_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new(data_dir));

    let core_path = resolve_asset_path(base_dir, &manifest.core_dict.file);
    let core_bytes = load_and_verify_bytes(&core_path, &manifest.core_dict.sha256)?;
    let core_file =
        crate::binary_format::TndatFile::decode(&core_bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
    if core_file.common.xiaohe_table_sha256 != expected_table_sha || core_file.unk_word_id != 0 {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    let core_word_count = core_file
        .word_entries
        .iter()
        .filter(|e| e.syllable_count > 0)
        .count() as u32;
    let core = CoreDict::from_file(core_file);

    let lm_path = resolve_asset_path(base_dir, &manifest.ngram_lm.file);
    let lm_bytes = load_and_verify_bytes(&lm_path, &manifest.ngram_lm.sha256)?;
    let lm_file =
        TngmFile::decode(&lm_bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
    if lm_file.common.xiaohe_table_sha256 != expected_table_sha
        || lm_file.order != manifest.ngram_lm.order
    {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    let lm = TngmLm::from_file(lm_file);

    let en = if let Some(en_meta) = &manifest.en_whitelist {
        let en_path = resolve_asset_path(base_dir, &en_meta.file);
        let en_bytes = load_and_verify_bytes(&en_path, &en_meta.sha256)?;
        let en_file =
            TnenwFile::decode(&en_bytes).map_err(|_| ImeCoreError::ShardLoadFailed)?;
        if en_file.common.xiaohe_table_sha256 != expected_table_sha {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        Some(en_file)
    } else {
        None
    };

    let overlay = OverlayTrie::new(core, en);
    Ok((overlay, lm, manifest.scoring_reference, core_word_count))
}

// ==================== Core State & Snapshots ====================

#[derive(Debug, Clone)]
struct LearningState {
    unigrams: BTreeMap<String, UserEntryItem>,
    bigrams: BTreeMap<String, UserEntryItem>,
    staging: BTreeMap<String, UserEntryItem>,
    penalties: BTreeMap<String, u32>,
    rust_gen: u64,
}

impl Default for LearningState {
    fn default() -> Self {
        Self {
            unigrams: BTreeMap::new(),
            bigrams: BTreeMap::new(),
            staging: BTreeMap::new(),
            penalties: BTreeMap::new(),
            rust_gen: 1,
        }
    }
}

impl PersonalLookup for LearningState {
    fn unigram_freq(&self, word: &str) -> f64 {
        self.unigrams.get(word).map(|e| e.freq as f64).unwrap_or(0.0)
    }

    fn bigram_freq(&self, prev: &str, curr: &str) -> f64 {
        let key = format!("{prev}→{curr}");
        self.bigrams.get(&key).map(|e| e.freq as f64).unwrap_or(0.0)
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

struct CoreState {
    #[allow(dead_code)]
    data_dir: String,
    shards: BTreeMap<String, ShardInfo>,
    learning: LearningState,
    overlay: OverlayTrie,
    lm: TngmLm,
    scoring_weights: ScoringWeights,
    touch_model: TouchModel,
    cancelled_imports: HashSet<String>,
    staged_restores: HashMap<String, (u64, LearningState, String)>,
    next_gen: u64,
    rerank_loaded: bool,
    active_sessions: u64,
    using_disk_assets: bool,
}

pub struct ExportSnapshotHandle {
    snapshot_ts_ms: u64,
    learning_snapshot: LearningState,
    released: Mutex<bool>,
}

impl ExportSnapshotHandle {
    pub fn snapshot_ts_ms(&self) -> u64 {
        self.snapshot_ts_ms
    }

    pub fn release(&self) {
        *self.released.lock().unwrap() = true;
    }

    fn is_released(&self) -> bool {
        *self.released.lock().unwrap()
    }
}

pub struct TypeNeoCore {
    state: Arc<Mutex<CoreState>>,
}

impl TypeNeoCore {
    pub fn new(
        data_dir: String,
        core_manifest_path: String,
        active_restore_json_path: Option<String>,
    ) -> Result<Self, ImeCoreError> {
        let mut shards = BTreeMap::new();
        let (overlay, lm, scoring_weights, using_disk_assets) =
            if !core_manifest_path.trim().is_empty() && Path::new(&core_manifest_path).exists() {
                let (ov, lm, weights, core_wc) =
                    load_assets_from_manifest(&data_dir, Path::new(&core_manifest_path))?;
                shards.insert(
                    "core_zh_v1".into(),
                    ShardInfo {
                        shard_id: "core_zh_v1".into(),
                        display_name: "Core Xiaohe TNDAT1".into(),
                        source_flags: SOURCE_CORE,
                        allowed_flows: FLOW_ALL,
                        word_count: core_wc,
                        enabled: true,
                    },
                );
                (ov, lm, weights, true)
            } else {
                let (ov, lm, weights) = build_golden_fallback_assets();
                shards.insert(
                    "core_zh_v1".into(),
                    ShardInfo {
                        shard_id: "core_zh_v1".into(),
                        display_name: "Core Xiaohe Mini Fixture".into(),
                        source_flags: SOURCE_CORE,
                        allowed_flows: FLOW_ALL,
                        word_count: MINI_ZH_DICT.iter().filter(|e| !e.code.contains(' ')).count() as u32,
                        enabled: true,
                    },
                );
                (ov, lm, weights, false)
            };

        let mut learning = LearningState::default();
        let mut next_gen = 2u64;
        if let Some(restore_path) = active_restore_json_path {
            if !restore_path.trim().is_empty() && Path::new(&restore_path).exists() {
                if let Ok(raw) = std::fs::read_to_string(&restore_path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if let Some(rg) = v.get("rust_gen").and_then(|x| x.as_u64()) {
                            learning.rust_gen = rg;
                            next_gen = rg.saturating_add(1);
                        }
                    }
                }
            }
        }

        Ok(Self {
            state: Arc::new(Mutex::new(CoreState {
                data_dir,
                shards,
                learning,
                overlay,
                lm,
                scoring_weights,
                touch_model: TouchModel::new(),
                cancelled_imports: HashSet::new(),
                staged_restores: HashMap::new(),
                next_gen,
                rerank_loaded: false,
                active_sessions: 0,
                using_disk_assets,
            })),
        })
    }

    pub fn is_using_disk_assets(&self) -> bool {
        self.state.lock().unwrap().using_disk_assets
    }

    pub fn calibrated_touch_sample_count(&self, scene: TouchSceneKey) -> u64 {
        self.state
            .lock()
            .unwrap()
            .touch_model
            .calibrated_sample_count(scene)
    }

    pub fn scoring_weights(&self) -> ScoringWeights {
        self.state.lock().unwrap().scoring_weights.clone()
    }

    /// Directly seeds a user bigram frequency for deterministic scoring tests.
    pub fn add_manual_user_bigram(&self, prev: String, curr: String, freq: u32) {
        if prev.is_empty() || curr.is_empty() || freq == 0 {
            return;
        }
        let key = format!("{prev}→{curr}");
        self.state.lock().unwrap().learning.bigrams.insert(
            key.clone(),
            UserEntryItem {
                key,
                code: String::new(),
                freq,
                source_flags: SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE,
            },
        );
    }

    pub fn open_session(
        &self,
        target: InputTarget,
        session_id: u64,
        config: SessionConfig,
    ) -> Result<Arc<EngineSession>, ImeCoreError> {
        self.state.lock().unwrap().active_sessions += 1;
        Ok(Arc::new(EngineSession {
            core_state: Arc::clone(&self.state),
            inner: Mutex::new(SessionInner::new(target, session_id, config)),
        }))
    }

    pub fn load_rerank_model(&self, _rerank_manifest_path: String) -> Result<(), ImeCoreError> {
        self.state.lock().unwrap().rerank_loaded = true;
        Ok(())
    }

    pub fn unload_rerank_model(&self) {
        self.state.lock().unwrap().rerank_loaded = false;
    }

    pub fn on_memory_pressure(&self, level: u8) {
        if level >= 2 {
            self.state.lock().unwrap().rerank_loaded = false;
        }
    }

    pub fn list_shards(&self) -> Vec<ShardInfo> {
        self.state.lock().unwrap().shards.values().cloned().collect()
    }

    pub fn mount_shard(
        &self,
        shard_path: String,
        source_flags: u32,
        allowed_flows: u32,
    ) -> Result<ShardInfo, ImeCoreError> {
        if shard_path.is_empty() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        let mut word_count = 0u32;
        let loaded_shard = if Path::new(&shard_path).exists() {
            let bytes = std::fs::read(&shard_path).map_err(|_| ImeCoreError::ShardLoadFailed)?;
            let shard = OverlayShard::from_bytes(
                shard_path.clone(),
                shard_path.clone(),
                &bytes,
                Some(source_flags),
                Some(allowed_flows),
            )
            .map_err(|_| ImeCoreError::ShardLoadFailed)?;
            word_count = shard.word_count();
            Some(shard)
        } else {
            None
        };
        let sanitized_flows = if source_flags & SOURCE_CONTACTS != 0 {
            allowed_flows & FLOW_LOCAL_DECODE
        } else {
            allowed_flows
        };
        let info = ShardInfo {
            shard_id: shard_path.clone(),
            display_name: shard_path,
            source_flags,
            allowed_flows: sanitized_flows,
            word_count,
            enabled: true,
        };
        let mut st = self.state.lock().unwrap();
        if let Some(shard) = loaded_shard {
            st.overlay.mount_shard(shard);
        }
        st.shards.insert(info.shard_id.clone(), info.clone());
        Ok(info)
    }

    pub fn set_shard_enabled(&self, shard_id: String, enabled: bool) -> Result<(), ImeCoreError> {
        let mut st = self.state.lock().unwrap();
        let shard = st
            .shards
            .get_mut(&shard_id)
            .ok_or(ImeCoreError::ShardLoadFailed)?;
        shard.enabled = enabled;
        st.overlay.set_shard_enabled(&shard_id, enabled);
        Ok(())
    }

    pub fn unmount_shard(
        &self,
        shard_id: String,
        _purge_files: bool,
    ) -> Result<(), ImeCoreError> {
        let mut st = self.state.lock().unwrap();
        if st.shards.remove(&shard_id).is_none() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        st.overlay.unmount_shard(&shard_id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_dict(
        &self,
        import_id: String,
        _src_path: String,
        _format: DictImportFormat,
        dst_shard_path: String,
        source_flags: u32,
        allowed_flows: u32,
        progress_cb: Option<Box<dyn ImportProgressCallback>>,
    ) -> Result<ShardInfo, ImeCoreError> {
        {
            let mut st = self.state.lock().unwrap();
            if st.cancelled_imports.remove(&import_id) {
                return Err(ImeCoreError::ImportCancelled);
            }
        }
        if let Some(cb) = progress_cb {
            cb.on_progress(1, 1);
        }
        {
            let mut st = self.state.lock().unwrap();
            if st.cancelled_imports.remove(&import_id) {
                return Err(ImeCoreError::ImportCancelled);
            }
        }
        self.mount_shard(dst_shard_path, source_flags, allowed_flows)
    }

    pub fn cancel_dict_import(&self, import_id: String) {
        self.state.lock().unwrap().cancelled_imports.insert(import_id);
    }

    pub fn export_hotwords(&self, engine_scope: AsrEngineScope, limit: u32) -> Vec<String> {
        let req = engine_scope.required_flow_bit();
        let st = self.state.lock().unwrap();
        st.learning
            .unigrams
            .values()
            .filter(|e| e.allowed_flows & req != 0)
            .take(limit as usize)
            .map(|e| e.key.clone())
            .collect()
    }

    pub fn list_user_unigrams(&self, offset: u32, limit: u32) -> UserEntryPage {
        let st = self.state.lock().unwrap();
        paginate(&st.learning.unigrams, offset, limit)
    }

    pub fn list_user_bigrams(&self, offset: u32, limit: u32) -> UserEntryPage {
        let st = self.state.lock().unwrap();
        paginate(&st.learning.bigrams, offset, limit)
    }

    pub fn list_staging_words(&self, offset: u32, limit: u32) -> UserEntryPage {
        let st = self.state.lock().unwrap();
        paginate(&st.learning.staging, offset, limit)
    }

    pub fn add_manual_user_word(&self, word: String, code: Option<String>) -> bool {
        if word.trim().is_empty() {
            return false;
        }
        let mut st = self.state.lock().unwrap();
        st.learning.unigrams.insert(
            word.clone(),
            UserEntryItem {
                key: word,
                code: code.unwrap_or_default(),
                freq: 1,
                source_flags: SOURCE_USER,
                allowed_flows: FLOW_LOCAL_DECODE | FLOW_OFFLINE_ASR_HOTWORD,
            },
        );
        true
    }

    pub fn delete_user_unigram(&self, word: String) {
        self.state.lock().unwrap().learning.unigrams.remove(&word);
    }

    pub fn delete_user_bigram(&self, bigram_key: String) {
        self.state.lock().unwrap().learning.bigrams.remove(&bigram_key);
    }

    pub fn delete_staging_word(&self, word: String) {
        self.state.lock().unwrap().learning.staging.remove(&word);
    }

    pub fn clear_staging_pool(&self) {
        self.state.lock().unwrap().learning.staging.clear();
    }

    pub fn reset_all_learning(&self) {
        let mut st = self.state.lock().unwrap();
        st.learning.unigrams.clear();
        st.learning.bigrams.clear();
        st.learning.staging.clear();
        st.learning.penalties.clear();
        st.touch_model.clear_calibration();
    }

    pub fn export_tnbak(
        &self,
        passphrase: String,
        phrases_json: String,
        dst_path: String,
    ) -> Result<(), ImeCoreError> {
        let snap = self.acquire_export_snapshot()?;
        let res = self.export_tnbak_from_snapshot(snap.clone(), passphrase, phrases_json, dst_path);
        snap.release();
        res
    }

    pub fn acquire_export_snapshot(&self) -> Result<Arc<ExportSnapshotHandle>, ImeCoreError> {
        let st = self.state.lock().unwrap();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Ok(Arc::new(ExportSnapshotHandle {
            snapshot_ts_ms: ts,
            learning_snapshot: st.learning.clone(),
            released: Mutex::new(false),
        }))
    }

    pub fn export_tnbak_from_snapshot(
        &self,
        snapshot: Arc<ExportSnapshotHandle>,
        passphrase: String,
        phrases_json: String,
        dst_path: String,
    ) -> Result<(), ImeCoreError> {
        if snapshot.is_released() || passphrase.is_empty() {
            return Err(ImeCoreError::BackupCryptoFailed);
        }
        // Wave 0 framing placeholder: writes exact TNBAK1 prefix + AAD + TLV checksum.
        // Real Argon2id + AES-256-GCM sealing is scheduled in Wave 2 (A2-05a).
        let db_json = serde_json::json!({
            "rust_gen": snapshot.learning_snapshot.rust_gen,
            "unigram_count": snapshot.learning_snapshot.unigrams.len(),
            "bigram_count": snapshot.learning_snapshot.bigrams.len(),
        })
        .to_string();
        let tlv = encode_tnbak_tlv(&[
            (TLV_RUST_PERSONAL_DB, db_json.as_bytes()),
            (TLV_PHRASES_JSON, phrases_json.as_bytes()),
        ]);
        let prefix = TnbakPrefix {
            format_version: FORMAT_VERSION_V1,
            kdf_id: 1,
            aead_id: 1,
            argon2_m_kib: 65536,
            argon2_t_cost: 3,
            argon2_p_cost: 1,
            salt: [0u8; 16],
            nonce: [0u8; 12],
            aad_json_utf8: format!(
                r#"{{"schema_version":1,"created_epoch_ms":{},"includes_touch_calib":false}}"#,
                snapshot.snapshot_ts_ms
            ),
        };
        let mut bytes = prefix.write_header();
        bytes.extend_from_slice(&tlv);
        std::fs::write(&dst_path, bytes).map_err(|_| ImeCoreError::IoError)
    }

    pub fn prepare_restore_tnbak(
        &self,
        restore_id: String,
        src_path: String,
        passphrase: String,
        _mode: RestoreMode,
        _import_touch_calib: bool,
    ) -> Result<RestoreStageResult, ImeCoreError> {
        if passphrase.is_empty() {
            return Err(ImeCoreError::BackupCryptoFailed);
        }
        let raw = std::fs::read(&src_path).map_err(|_| ImeCoreError::IoError)?;
        let (_prefix, _aad, body) =
            TnbakPrefix::parse_and_verify_aad(&raw).map_err(|_| ImeCoreError::BackupFormatInvalid)?;
        let records = decode_tnbak_tlv(body).map_err(|_| ImeCoreError::BackupFormatInvalid)?;
        let pending_phrases_json = records
            .iter()
            .find(|(t, _)| *t == TLV_PHRASES_JSON)
            .and_then(|(_, v)| String::from_utf8(v.clone()).ok())
            .unwrap_or_else(|| "[]".to_string());

        let mut st = self.state.lock().unwrap();
        let rust_gen = st.next_gen;
        st.next_gen += 1;
        let mut staged = st.learning.clone();
        staged.rust_gen = rust_gen;
        st.staged_restores
            .insert(restore_id.clone(), (rust_gen, staged, pending_phrases_json.clone()));

        Ok(RestoreStageResult {
            restore_id,
            rust_gen,
            pending_phrases_json,
            schema_version: 1,
        })
    }

    pub fn activate_restore_generation(
        &self,
        restore_id: String,
        rust_gen: u64,
    ) -> Result<(), ImeCoreError> {
        let mut st = self.state.lock().unwrap();
        let Some((staged_gen, staged_state, _)) = st.staged_restores.remove(&restore_id) else {
            return Err(ImeCoreError::RestoreStageFailed);
        };
        if staged_gen != rust_gen {
            return Err(ImeCoreError::RestoreStageFailed);
        }
        st.learning = staged_state;
        Ok(())
    }

    pub fn discard_restore_staging(&self, restore_id: String) {
        self.state.lock().unwrap().staged_restores.remove(&restore_id);
    }
}

fn paginate(map: &BTreeMap<String, UserEntryItem>, offset: u32, limit: u32) -> UserEntryPage {
    let total_count = map.len() as u32;
    let items = map
        .values()
        .skip(offset as usize)
        .take(limit as usize)
        .cloned()
        .collect();
    UserEntryPage { total_count, items }
}

// ==================== EngineSession ====================

#[derive(Debug, Clone)]
struct SnapshotState {
    keys: Vec<KeyInput>,
    locked_syllables: BTreeMap<u32, String>,
    pinned_chars: BTreeMap<u32, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentEligibility {
    Staged,
    CancelledPositive,
    RolledBack,
}

#[derive(Debug, Clone)]
struct CommittedSeg {
    seg: WordSeg,
    eligibility: SegmentEligibility,
    penalty_applied: bool,
}

#[derive(Debug, Clone)]
struct PendingCommitRecord {
    #[allow(dead_code)]
    commit_id: u64,
    #[allow(dead_code)]
    input_rev: u64,
    #[allow(dead_code)]
    batch_id: u64,
    candidate: CandidateItem,
    final_result: Option<WriteResult>,
    range_confidence: RangeConfidence,
    written_range: Option<Utf16Range>,
    committed_ts_ms: u64,
    segments: Vec<CommittedSeg>,
    learning_flushed: bool,
}

struct SessionInner {
    target: InputTarget,
    session_id: u64,
    config: SessionConfig,
    rerank_callback: Option<Box<dyn RerankCallback>>,
    keys: Vec<KeyInput>,
    locked_syllables: BTreeMap<u32, String>,
    pinned_chars: BTreeMap<u32, String>,
    prev_word: Option<String>,
    input_rev: u64,
    next_batch_id: u64,
    next_snapshot_id: u64,
    next_commit_id: u64,
    recent_batches: Vec<CandidateBatch>,
    recent_breakdowns: HashMap<u64, HashMap<u64, ScoreBreakdown>>,
    snapshots: HashMap<u64, SnapshotState>,
    commit_plans: HashMap<u64, PendingCommitRecord>,
    commit_queue: Vec<u64>,
}

impl SessionInner {
    fn new(target: InputTarget, session_id: u64, config: SessionConfig) -> Self {
        Self {
            target,
            session_id,
            config,
            rerank_callback: None,
            keys: Vec::new(),
            locked_syllables: BTreeMap::new(),
            pinned_chars: BTreeMap::new(),
            prev_word: None,
            input_rev: 0,
            next_batch_id: 1,
            next_snapshot_id: 1,
            next_commit_id: 1,
            recent_batches: Vec::new(),
            recent_breakdowns: HashMap::new(),
            snapshots: HashMap::new(),
            commit_plans: HashMap::new(),
            commit_queue: Vec::new(),
        }
    }

    fn touch_scene(&self) -> TouchSceneKey {
        TouchSceneKey {
            layout_id: self.config.layout_id,
            hand_mode: self.config.hand_mode,
            keyboard_width_px: self.config.keyboard_width_px,
        }
    }

    fn key_label(&self, k: &KeyInput) -> String {
        match k {
            KeyInput::SoftKeyTouch { key_id, .. } => key_id.to_ascii_uppercase(),
            KeyInput::PhysicalKey { ch, .. } => ch.to_ascii_lowercase(),
        }
    }

    fn sync_prev_word(&mut self, prev_word: Option<String>) {
        if let Some(pw) = prev_word {
            if pw.is_empty() {
                self.prev_word = None;
            } else {
                self.prev_word = Some(pw);
            }
        }
    }

    fn decode(&mut self, st: &CoreState) -> CandidateBatch {
        self.input_rev += 1;
        let batch_id = self.next_batch_id;
        self.next_batch_id += 1;

        let out = decode_beam(
            &self.keys,
            &self.config,
            &self.locked_syllables,
            &self.pinned_chars,
            self.prev_word.as_deref(),
            &st.overlay,
            &st.lm,
            &st.touch_model,
            &st.learning,
            &st.scoring_weights,
        );

        let batch = CandidateBatch {
            target: self.target,
            session_id: self.session_id,
            input_rev: self.input_rev,
            batch_id,
            is_reranked: false,
            default_candidate_id: out.default_candidate_id,
            items: out.items,
            active_display_path: out.active_display_path,
            has_odd_tail_key: out.has_odd_tail_key,
            odd_tail_display: out.odd_tail_display,
        };

        self.recent_breakdowns.insert(batch_id, out.breakdowns);
        self.recent_batches.push(batch.clone());
        while self.recent_batches.len() > 2 {
            let evicted = self.recent_batches.remove(0);
            self.recent_breakdowns.remove(&evicted.batch_id);
        }
        batch
    }

    fn shift_constraints_after_consume(&mut self, consumed_keys: usize) {
        self.keys.drain(0..consumed_keys.min(self.keys.len()));
        if consumed_keys % 2 != 0 {
            // Consuming an odd number of keys shifts syllable boundaries by half a slot.
            self.locked_syllables.clear();
            self.pinned_chars.clear();
            return;
        }
        let consumed_slots = (consumed_keys / 2) as u32;
        let mut new_locks = BTreeMap::new();
        for (&slot, code) in &self.locked_syllables {
            if slot >= consumed_slots {
                new_locks.insert(slot - consumed_slots, code.clone());
            }
        }
        self.locked_syllables = new_locks;
        let mut new_pins = BTreeMap::new();
        for (&slot, ch) in &self.pinned_chars {
            if slot >= consumed_slots {
                new_pins.insert(slot - consumed_slots, ch.clone());
            }
        }
        self.pinned_chars = new_pins;
    }

    fn flush_matured_locked(
        &mut self,
        learning: &mut LearningState,
        monotonic_ts_ms: u64,
        force_all: bool,
    ) {
        for &cid in &self.commit_queue {
            let Some(rec) = self.commit_plans.get_mut(&cid) else {
                continue;
            };
            if rec.learning_flushed || rec.final_result != Some(WriteResult::Committed) {
                continue;
            }
            if !force_all && monotonic_ts_ms.saturating_sub(rec.committed_ts_ms) < ROLLBACK_WINDOW_MS {
                continue;
            }
            rec.learning_flushed = true;
            if !self.config.allow_learn {
                continue;
            }
            for cs in &rec.segments {
                if cs.eligibility != SegmentEligibility::Staged {
                    continue;
                }
                let entry = learning
                    .unigrams
                    .entry(cs.seg.text.clone())
                    .or_insert_with(|| UserEntryItem {
                        key: cs.seg.text.clone(),
                        code: cs.seg.code.clone(),
                        freq: 0,
                        source_flags: cs.seg.source_flags | SOURCE_USER,
                        allowed_flows: cs.seg.allowed_flows,
                    });
                entry.freq += 1;
                entry.source_flags |= cs.seg.source_flags;
                entry.allowed_flows &= cs.seg.allowed_flows;
            }
        }
    }
}

pub struct EngineSession {
    core_state: Arc<Mutex<CoreState>>,
    inner: Mutex<SessionInner>,
}

impl EngineSession {
    pub fn update_config(&self, config: SessionConfig) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let learn_tightened = !config.allow_learn && s.config.allow_learn;
        let rank_tightened = !config.allow_personal_rank && s.config.allow_personal_rank;
        let touch_tightened = !config.allow_touch_calib && s.config.allow_touch_calib;
        let rerank_tightened = !config.allow_neural_rerank && s.config.allow_neural_rerank;
        let en_tightened = !config.allow_en_whitelist && s.config.allow_en_whitelist;
        let mask_tightened = (s.config.readable_source_mask & !config.readable_source_mask) != 0;
        let layout_changed = config.layout_id != s.config.layout_id;

        let tightened = learn_tightened
            || rank_tightened
            || touch_tightened
            || rerank_tightened
            || en_tightened
            || mask_tightened
            || layout_changed;
        s.config = config;
        if tightened {
            s.recent_batches.clear();
            s.recent_breakdowns.clear();
            s.input_rev += 1;
        }
        if learn_tightened || mask_tightened || touch_tightened {
            let q = s.commit_queue.clone();
            for cid in q {
                if let Some(rec) = s.commit_plans.get_mut(&cid) {
                    if !rec.learning_flushed {
                        st.touch_model.cancel_commit(cid);
                        if learn_tightened || mask_tightened {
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
    }

    pub fn set_rerank_callback(&self, callback: Option<Box<dyn RerankCallback>>) {
        self.inner.lock().unwrap().rerank_callback = callback;
    }

    pub fn push_key(
        &self,
        key: KeyInput,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.keys.push(key);
        Ok(s.decode(&st))
    }

    pub fn pop_key(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.keys.pop();
        let slots = (s.keys.len() / 2) as u32;
        s.locked_syllables.retain(|&slot, _| slot < slots);
        s.pinned_chars.retain(|&slot, _| slot < slots);
        Ok(s.decode(&st))
    }

    pub fn redecode(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        Ok(s.decode(&st))
    }

    /// Deterministic score-breakdown helper for cross-end `< 1e-5` verification.
    pub fn candidate_score_breakdown(
        &self,
        batch_id: u64,
        candidate_id: u64,
    ) -> Option<ScoreBreakdown> {
        self.inner
            .lock()
            .unwrap()
            .recent_breakdowns
            .get(&batch_id)
            .and_then(|m| m.get(&candidate_id))
            .cloned()
    }

    /// Applies neural rerank scores strictly inside the Top-8 full-coverage-only pool of the latest batch.
    pub fn apply_rerank_to_latest(
        &self,
        neural_scores_by_id: &HashMap<u64, f64>,
        gamma_neural: f64,
    ) -> Option<CandidateBatch> {
        let mut s = self.inner.lock().unwrap();
        let latest = s.recent_batches.last()?.clone();
        let items = apply_rerank_scores(&latest.items, neural_scores_by_id, gamma_neural);
        let default_candidate_id = items
            .iter()
            .find(|c| c.is_full_coverage && !c.is_en_whitelist)
            .map(|c| c.candidate_id);
        let batch_id = s.next_batch_id;
        s.next_batch_id += 1;
        let reranked = CandidateBatch {
            batch_id,
            is_reranked: true,
            default_candidate_id,
            items,
            ..latest
        };
        s.recent_batches.push(reranked.clone());
        while s.recent_batches.len() > 2 {
            let evicted = s.recent_batches.remove(0);
            s.recent_breakdowns.remove(&evicted.batch_id);
        }
        Some(reranked)
    }

    pub fn cancel_rerank(&self) {
        // No async worker active in Wave 1 L1 first-pass.
    }

    pub fn clear_composing_with_snapshot(&self) -> u64 {
        let mut s = self.inner.lock().unwrap();
        let id = s.next_snapshot_id;
        s.next_snapshot_id += 1;
        let snap = SnapshotState {
            keys: s.keys.clone(),
            locked_syllables: s.locked_syllables.clone(),
            pinned_chars: s.pinned_chars.clone(),
        };
        s.snapshots.insert(id, snap);
        s.keys.clear();
        s.locked_syllables.clear();
        s.pinned_chars.clear();
        s.recent_batches.clear();
        s.recent_breakdowns.clear();
        s.input_rev += 1;
        id
    }

    pub fn restore_snapshot(
        &self,
        snapshot_id: u64,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let snap = s
            .snapshots
            .remove(&snapshot_id)
            .ok_or(ImeCoreError::BatchNotFound)?;
        s.sync_prev_word(prev_word);
        s.keys = snap.keys;
        s.locked_syllables = snap.locked_syllables;
        s.pinned_chars = snap.pinned_chars;
        Ok(s.decode(&st))
    }

    pub fn enumerate_valid_syllables(&self, slot: u32) -> Result<Vec<SyllableOption>, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let s = self.inner.lock().unwrap();
        let start = (slot as usize) * 2;
        if start + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        let k1_input = &s.keys[start];
        let k2_input = &s.keys[start + 1];
        let k1 = s.key_label(k1_input);
        let k2 = s.key_label(k2_input);
        let scene = s.touch_scene();
        let locked = s.locked_syllables.get(&slot).cloned();
        let codes = enumerate_valid_syllables_for_key_pair(s.config.layout_id, &k1, &k2);
        Ok(codes
            .into_iter()
            .map(|code| {
                let mut lp = 0.0f64;
                let mut chars = code.chars();
                if let Some(c1) = chars.next() {
                    lp += st.touch_model.touch_log_prob_f64(scene, k1_input, c1);
                }
                if let Some(c2) = chars.next() {
                    lp += st.touch_model.touch_log_prob_f64(scene, k2_input, c2);
                }
                let disp = display_pinyin(&code).unwrap_or(&code).to_string();
                let is_locked = locked.as_deref() == Some(code.as_str());
                SyllableOption {
                    code,
                    display_pinyin: disp,
                    touch_log_prob: lp as f32,
                    is_locked,
                }
            })
            .collect())
    }

    pub fn lock_syllable(
        &self,
        slot: u32,
        code: String,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let lower = code.to_ascii_lowercase();
        if !XiaoheTable::global().is_valid_syllable(&lower) {
            return Err(ImeCoreError::InvalidSyllableCode);
        }
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let start = (slot as usize) * 2;
        if start + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        let k1 = s.key_label(&s.keys[start]);
        let k2 = s.key_label(&s.keys[start + 1]);
        let valid_for_pair =
            enumerate_valid_syllables_for_key_pair(s.config.layout_id, &k1, &k2);
        if !valid_for_pair.contains(&lower) {
            return Err(ImeCoreError::InvalidSyllableCode);
        }
        s.sync_prev_word(prev_word);
        // Clear any incompatible CharPin on the same slot if the locked syllable cannot yield that char
        if let Some(pinned) = s.pinned_chars.get(&slot).cloned() {
            let compatible = st
                .overlay
                .lookup_merged(&lower, s.config.readable_source_mask, &[])
                .iter()
                .any(|e| e.text == pinned);
            let known_under_other = !compatible
                && s.recent_batches
                    .last()
                    .map(|b| {
                        b.items.iter().any(|c| {
                            c.text.chars().nth(slot as usize).map(|ch| ch.to_string())
                                == Some(pinned.clone())
                                && c.syllable_path.get(slot as usize).map(String::as_str)
                                    != Some(lower.as_str())
                        })
                    })
                    .unwrap_or(false);
            if known_under_other {
                s.pinned_chars.remove(&slot);
            }
        }
        s.locked_syllables.insert(slot, lower);
        Ok(s.decode(&st))
    }

    pub fn pin_char(
        &self,
        slot: u32,
        ch: String,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        if ch.chars().count() != 1 {
            return Err(ImeCoreError::InvalidSlot);
        }
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        if (slot as usize) * 2 + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        s.sync_prev_word(prev_word);
        s.pinned_chars.insert(slot, ch);
        Ok(s.decode(&st))
    }

    pub fn clear_temp_filter(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.locked_syllables.clear();
        s.pinned_chars.clear();
        Ok(s.decode(&st))
    }

    pub fn unlock_slot(
        &self,
        slot: u32,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.locked_syllables.remove(&slot);
        s.pinned_chars.remove(&slot);
        Ok(s.decode(&st))
    }

    pub fn unlock_all(
        &self,
        context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        self.clear_temp_filter(context_before, prev_word)
    }

    pub fn prepare_commit(
        &self,
        input_rev: u64,
        batch_id: u64,
        candidate_id: u64,
    ) -> Result<CommitPlan, ImeCoreError> {
        let mut s = self.inner.lock().unwrap();
        if input_rev != s.input_rev {
            return Err(ImeCoreError::StaleInputRevision);
        }
        let batch = s
            .recent_batches
            .iter()
            .find(|b| b.batch_id == batch_id)
            .ok_or(ImeCoreError::BatchNotFound)?;
        let cand = batch
            .items
            .iter()
            .find(|c| c.candidate_id == candidate_id)
            .cloned()
            .ok_or(ImeCoreError::CandidateNotFound)?;

        let commit_id = s.next_commit_id;
        s.next_commit_id += 1;

        let segments = cand
            .word_segments
            .iter()
            .map(|ws| CommittedSeg {
                seg: ws.clone(),
                eligibility: SegmentEligibility::Staged,
                penalty_applied: false,
            })
            .collect();

        s.commit_plans.insert(
            commit_id,
            PendingCommitRecord {
                commit_id,
                input_rev,
                batch_id,
                candidate: cand.clone(),
                final_result: None,
                range_confidence: RangeConfidence::Unknown,
                written_range: None,
                committed_ts_ms: 0,
                segments,
                learning_flushed: false,
            },
        );

        Ok(CommitPlan {
            commit_id,
            target: s.target,
            session_id: s.session_id,
            input_rev,
            batch_id,
            candidate_id,
            text: cand.text,
            consumed_keys: cand.consumed_keys,
            word_segments: cand.word_segments,
        })
    }

    pub fn finish_commit(
        &self,
        commit_id: u64,
        result: WriteResult,
        written_range: Option<Utf16Range>,
        range_confidence: RangeConfidence,
        monotonic_ts_ms: u64,
    ) -> Result<(), ImeCoreError> {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let scene = s.touch_scene();
        let allow_touch_stage = s.config.allow_learn && s.config.allow_touch_calib;
        let keys_snapshot = s.keys.clone();
        let rec = s
            .commit_plans
            .get_mut(&commit_id)
            .ok_or(ImeCoreError::BatchNotFound)?;
        // Idempotent: once finalized, ignore duplicate/late calls.
        if rec.final_result.is_some() {
            return Ok(());
        }
        rec.final_result = Some(result);
        rec.written_range = written_range;
        rec.range_confidence = range_confidence;
        rec.committed_ts_ms = monotonic_ts_ms;
        if let Some(wr) = written_range {
            for cs in &mut rec.segments {
                cs.seg.host_utf16_range = Some(Utf16Range {
                    start: wr.start + cs.seg.cand_utf16_range.start,
                    end: wr.start + cs.seg.cand_utf16_range.end,
                });
            }
        }
        let consumed = (rec.candidate.consumed_keys.end - rec.candidate.consumed_keys.start) as usize;
        let committed_text = rec.candidate.text.clone();
        let staged_samples = if result == WriteResult::Committed && allow_touch_stage {
            let mut samples = Vec::new();
            for cs in &rec.segments {
                let code_bytes = cs.seg.code.as_bytes();
                let key_start = (cs.seg.slot_range.start as usize) * 2;
                for (offset, &b) in code_bytes.iter().enumerate() {
                    if let Some(KeyInput::SoftKeyTouch {
                        key_id,
                        norm_x,
                        norm_y,
                        ..
                    }) = keys_snapshot.get(key_start + offset)
                    {
                        samples.push(StagedTouchSample {
                            seg_idx: cs.seg.seg_idx,
                            key_id: key_id.clone(),
                            ch: b as char,
                            norm_x: *norm_x,
                            norm_y: *norm_y,
                            eligible: true,
                        });
                    }
                }
            }
            samples
        } else {
            Vec::new()
        };
        if result == WriteResult::Committed {
            if !staged_samples.is_empty() {
                st.touch_model
                    .stage_commit_touches(commit_id, scene, monotonic_ts_ms, staged_samples);
            }
            s.commit_queue.push(commit_id);
            s.prev_word = Some(committed_text);
            s.shift_constraints_after_consume(consumed);
            s.recent_batches.clear();
            s.recent_breakdowns.clear();
            s.input_rev += 1;
        }
        Ok(())
    }

    pub fn reconcile_commit_range(
        &self,
        commit_id: u64,
        verified_range: Option<Utf16Range>,
        upgrade_prior_optimistic: bool,
        monotonic_ts_ms: u64,
    ) {
        let mut s = self.inner.lock().unwrap();
        let Some(vr) = verified_range else {
            if let Some(rec) = s.commit_plans.get_mut(&commit_id) {
                if rec.range_confidence == RangeConfidence::Optimistic {
                    rec.range_confidence = RangeConfidence::Unknown;
                }
            }
            return;
        };
        if upgrade_prior_optimistic {
            drop(s);
            self.reconcile_commit_ranges_up_to(commit_id, Some(vr), monotonic_ts_ms);
            return;
        }
        if let Some(rec) = s.commit_plans.get_mut(&commit_id) {
            if rec.range_confidence == RangeConfidence::Optimistic {
                if rec.written_range == Some(vr) {
                    rec.range_confidence = RangeConfidence::Verified;
                } else {
                    rec.range_confidence = RangeConfidence::Unknown;
                }
            }
        }
    }

    pub fn reconcile_commit_ranges_up_to(
        &self,
        up_to_commit_id: u64,
        verified_range: Option<Utf16Range>,
        _monotonic_ts_ms: u64,
    ) {
        let mut s = self.inner.lock().unwrap();
        let candidates: Vec<u64> = s
            .commit_queue
            .iter()
            .copied()
            .filter(|&cid| cid <= up_to_commit_id)
            .collect();
        let Some(vr) = verified_range else {
            for cid in candidates {
                if let Some(rec) = s.commit_plans.get_mut(&cid) {
                    if rec.range_confidence == RangeConfidence::Optimistic {
                        rec.range_confidence = RangeConfidence::Unknown;
                    }
                }
            }
            return;
        };

        // Walk backwards from the latest commit <= up_to_commit_id.
        // Upgrade the contiguous Optimistic tail ending at vr.end to Verified.
        // Stop contiguous upgrading at any non-Optimistic boundary (e.g. already Verified).
        // Downgrade mismatched or range-less Optimistic commits in the tail to Unknown.
        let mut expected_end = vr.end;
        let mut tail_broken = false;
        let mut upgraded = Vec::new();
        let mut downgraded = Vec::new();

        for cid in candidates.into_iter().rev() {
            let Some(rec) = s.commit_plans.get(&cid) else {
                continue;
            };
            if rec.range_confidence != RangeConfidence::Optimistic {
                // Do not let an earlier Verified/Unknown commit break an already-matched suffix.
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
            if let Some(rec) = s.commit_plans.get_mut(&cid) {
                rec.range_confidence = RangeConfidence::Verified;
            }
        }
        for cid in downgraded {
            if let Some(rec) = s.commit_plans.get_mut(&cid) {
                rec.range_confidence = RangeConfidence::Unknown;
            }
        }
    }

    pub fn on_backspace_progress(
        &self,
        deleted_range: Utf16Range,
        is_contiguous_suffix_from_tail: bool,
        monotonic_ts_ms: u64,
    ) -> BackspaceOutcome {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let mut rolled_back_words = 0u32;
        let mut cancelled_positive_words = 0u32;
        let mut penalized_any = false;

        let q = s.commit_queue.clone();
        for cid in q.into_iter().rev() {
            let Some(rec) = s.commit_plans.get_mut(&cid) else {
                continue;
            };
            if rec.learning_flushed
                || rec.final_result != Some(WriteResult::Committed)
                || monotonic_ts_ms.saturating_sub(rec.committed_ts_ms) > ROLLBACK_WINDOW_MS
            {
                continue;
            }
            if rec.range_confidence == RangeConfidence::Unknown {
                continue;
            }
            for cs in &mut rec.segments {
                let Some(hr) = cs.seg.host_utf16_range else {
                    continue;
                };
                // Check overlap [start, end)
                let overlaps = deleted_range.start < hr.end && deleted_range.end > hr.start;
                if !overlaps {
                    continue;
                }
                if is_contiguous_suffix_from_tail {
                    if cs.eligibility == SegmentEligibility::Staged {
                        cancelled_positive_words += 1;
                        st.touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                    }
                    if deleted_range.start <= hr.start && cs.eligibility != SegmentEligibility::RolledBack {
                        cs.eligibility = SegmentEligibility::RolledBack;
                        st.touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                        rolled_back_words += 1;
                        if !cs.penalty_applied {
                            cs.penalty_applied = true;
                            *st.learning.penalties.entry(cs.seg.text.clone()).or_insert(0) += 1;
                            penalized_any = true;
                        }
                    } else if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                    }
                } else {
                    // Non-contiguous (e.g. "小河，" double backspace): cancel positive learning, NO penalty!
                    if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                        st.touch_model.cancel_commit_segment(cid, cs.seg.seg_idx);
                        cancelled_positive_words += 1;
                    }
                }
            }
        }
        BackspaceOutcome {
            rolled_back_words,
            cancelled_positive_words,
            penalized_any,
        }
    }

    pub fn on_external_edit_or_insert(&self, _affected_range: Utf16Range, _monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let q = s.commit_queue.clone();
        for cid in q {
            if let Some(rec) = s.commit_plans.get_mut(&cid) {
                st.touch_model.cancel_commit(cid);
                for cs in &mut rec.segments {
                    if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                    }
                }
            }
        }
    }

    pub fn abort_pending_rollbacks(&self) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        for cid in s.commit_queue.drain(..) {
            st.touch_model.cancel_commit(cid);
        }
    }

    pub fn flush_matured_learning(&self, monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let allow_touch = s.config.allow_learn && s.config.allow_touch_calib;
        s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
        st.touch_model.flush_matured(monotonic_ts_ms, allow_touch);
    }

    pub fn end_session(&self, monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let allow_touch = s.config.allow_learn && s.config.allow_touch_calib;
        s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
        st.touch_model.flush_matured(monotonic_ts_ms, allow_touch);
        s.keys.clear();
        s.locked_syllables.clear();
        s.pinned_chars.clear();
        s.recent_batches.clear();
        s.recent_breakdowns.clear();
    }

    // Internal inspection helpers for unit tests
    #[cfg(test)]
    fn commit_confidence(&self, commit_id: u64) -> Option<RangeConfidence> {
        self.inner
            .lock()
            .unwrap()
            .commit_plans
            .get(&commit_id)
            .map(|r| r.range_confidence)
    }

    #[cfg(test)]
    fn commit_result(&self, commit_id: u64) -> Option<WriteResult> {
        self.inner
            .lock()
            .unwrap()
            .commit_plans
            .get(&commit_id)
            .and_then(|r| r.final_result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soft(key_id: &str, norm_x: f32, ts: u64) -> KeyInput {
        KeyInput::SoftKeyTouch {
            key_id: key_id.to_string(),
            norm_x,
            norm_y: 0.5,
            monotonic_ts_ms: ts,
        }
    }

    fn phys(ch: char, ts: u64) -> KeyInput {
        KeyInput::PhysicalKey {
            ch: ch.to_string(),
            monotonic_ts_ms: ts,
        }
    }

    fn make_core() -> TypeNeoCore {
        TypeNeoCore::new(".".into(), "manifest.json".into(), None).unwrap()
    }

    fn push_rk01(session: &EngineSession) -> CandidateBatch {
        let seq = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ];
        let mut last = None;
        for (i, (k, x)) in seq.iter().enumerate() {
            last = Some(session.push_key(soft(k, *x, i as u64 * 10), None, None).unwrap());
        }
        last.unwrap()
    }

    #[test]
    fn rk01_rk02_and_target_isolation() {
        let core = make_core();
        let host = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        let ask = core.open_session(InputTarget::AskPanel, 2, SessionConfig::default()).unwrap();

        let b1 = push_rk01(&host);
        let top1 = &b1.items[0];
        assert_eq!(top1.text, "你在打什么");
        assert_eq!(top1.syllable_path, vec!["ni", "zd", "da", "uf", "me"]);
        assert_eq!(b1.default_candidate_id, Some(top1.candidate_id));
        assert!(top1.is_full_coverage);

        let slot2: Vec<String> = host
            .enumerate_valid_syllables(2)
            .unwrap()
            .into_iter()
            .map(|o| o.code)
            .collect();
        assert!(slot2.contains(&"da".into()));
        assert!(slot2.contains(&"fa".into()));
        assert!(slot2.contains(&"ds".into()));

        // Independent AskPanel session is unaffected by HostEditor input.
        let mut b2 = None;
        for (i, ch) in "rfgsving".chars().enumerate() {
            b2 = Some(ask.push_key(phys(ch, i as u64 * 10), None, None).unwrap());
        }
        let b2 = b2.unwrap();
        assert_eq!(b2.items[0].text, "人工智能");
        assert_eq!(b2.items[0].syllable_path, vec!["rf", "gs", "vi", "ng"]);
        assert_eq!(b2.target, InputTarget::AskPanel);
    }

    #[test]
    fn rk04_and_ix05_en_whitelist_never_pollutes_zh_default() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        s.push_key(soft("OP", 0.5, 1), None, None).unwrap();
        s.push_key(soft("DF", 0.5, 2), None, None).unwrap();
        let batch = s.push_key(soft("DF", 0.5, 3), None, None).unwrap();

        assert!(batch.has_odd_tail_key);
        assert_eq!(batch.odd_tail_display.as_deref(), Some("DF"));

        let def_id = batch.default_candidate_id.expect("zh default must exist");
        let def_cand = batch.items.iter().find(|c| c.candidate_id == def_id).unwrap();
        assert!(!def_cand.is_en_whitelist);
        assert_eq!(def_cand.consumed_keys, KeyRange { start: 0, end: 2 });

        let pdf = batch.items.iter().find(|c| c.text == "pdf").expect("pdf whitelist expected");
        assert!(pdf.is_en_whitelist);
        assert_eq!(pdf.consumed_keys, KeyRange { start: 0, end: 3 });
    }

    #[test]
    fn ix01_ix02_pin_snapshot_and_prefix_shift() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        push_rk01(&s);

        let b_lock = s.lock_syllable(2, "fa".into(), None, None).unwrap();
        assert_eq!(b_lock.items[0].text, "你在发什么");
        let b_pin = s.pin_char(2, "发".into(), None, None).unwrap();
        assert_eq!(b_pin.items[0].text, "你在发什么");

        // IX-02: snapshot -> clear -> restore -> pick prefix "你在" -> shift slot 2 -> slot 0
        let snap_id = s.clear_composing_with_snapshot();
        let restored = s.restore_snapshot(snap_id, None, None).unwrap();
        assert_eq!(restored.items[0].text, "你在发什么");

        let prefix_cand = restored.items.iter().find(|c| c.text == "你在").unwrap();
        let plan = s
            .prepare_commit(restored.input_rev, restored.batch_id, prefix_cand.candidate_id)
            .unwrap();
        assert_eq!(plan.consumed_keys, KeyRange { start: 0, end: 4 });
        s.finish_commit(
            plan.commit_id,
            WriteResult::Committed,
            Some(Utf16Range { start: 0, end: 2 }),
            RangeConfidence::Verified,
            100,
        )
        .unwrap();

        let after_shift = s.redecode(None, None).unwrap();
        assert_eq!(after_shift.items[0].text, "发什么");
        assert_eq!(after_shift.items[0].syllable_path, vec!["fa", "uf", "me"]);
    }

    #[test]
    fn ix03_ix04_and_ix06_commit_idempotency_and_reconcile() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();

        // IX-03: ZX BN GH odd-tail
        s.push_key(soft("ZX", 0.5, 1), None, None).unwrap();
        s.push_key(soft("BN", 0.5, 2), None, None).unwrap();
        let b = s.push_key(soft("GH", 0.5, 3), None, None).unwrap();
        assert_eq!(b.items[0].text, "小");
        assert!(b.has_odd_tail_key);
        assert_eq!(b.odd_tail_display.as_deref(), Some("GH"));

        // Clear and test IX-06 coalesced selection reconcile + 4-state idempotency
        s.clear_composing_with_snapshot();
        for (i, ch) in "xnhe".chars().enumerate() {
            s.push_key(phys(ch, 10 + i as u64), None, None).unwrap();
        }
        let b1 = s.redecode(None, None).unwrap();
        let c1 = b1.items.iter().find(|c| c.text == "小河").unwrap();
        let p1 = s.prepare_commit(b1.input_rev, b1.batch_id, c1.candidate_id).unwrap();
        s.finish_commit(p1.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 2 }), RangeConfidence::Optimistic, 0).unwrap();
        // Duplicate call with Failed MUST be ignored (idempotent)
        s.finish_commit(p1.commit_id, WriteResult::Failed, None, RangeConfidence::Unknown, 5).unwrap();
        assert_eq!(s.commit_result(p1.commit_id), Some(WriteResult::Committed));

        for (i, ch) in "tmqi".chars().enumerate() {
            s.push_key(phys(ch, 20 + i as u64), None, None).unwrap();
        }
        let b2 = s.redecode(None, None).unwrap();
        let c2 = b2.items.iter().find(|c| c.text == "天气").unwrap();
        let p2 = s.prepare_commit(b2.input_rev, b2.batch_id, c2.candidate_id).unwrap();
        s.finish_commit(p2.commit_id, WriteResult::Committed, Some(Utf16Range { start: 2, end: 4 }), RangeConfidence::Optimistic, 50).unwrap();

        assert_eq!(s.commit_confidence(p1.commit_id), Some(RangeConfidence::Optimistic));
        assert_eq!(s.commit_confidence(p2.commit_id), Some(RangeConfidence::Optimistic));

        // Coalesced onUpdateSelection(4, 4) upgrades both p1 and p2 -> Verified
        s.reconcile_commit_range(p2.commit_id, Some(Utf16Range { start: 4, end: 4 }), true, 90);
        assert_eq!(s.commit_confidence(p1.commit_id), Some(RangeConfidence::Verified));
        assert_eq!(s.commit_confidence(p2.commit_id), Some(RangeConfidence::Verified));

        // Non-contiguous backspace cancels positive learning without penalizing
        let out_noncontig = s.on_backspace_progress(Utf16Range { start: 1, end: 2 }, false, 500);
        assert!(!out_noncontig.penalized_any);
        assert_eq!(out_noncontig.cancelled_positive_words, 1);

        // Contiguous suffix rollback penalizes 天气
        let out_contig = s.on_backspace_progress(Utf16Range { start: 2, end: 4 }, true, 700);
        assert_eq!(out_contig.rolled_back_words, 1);
        assert!(out_contig.penalized_any);
    }

    #[test]
    fn import_cancel_is_keyed_by_import_id() {
        let core = make_core();
        core.cancel_dict_import("job-a".into());
        assert_eq!(
            core.import_dict("job-a".into(), "a.txt".into(), DictImportFormat::PlainTxt, "a.tnshd".into(), SOURCE_EXT, FLOW_ALL, None),
            Err(ImeCoreError::ImportCancelled)
        );
        // Unrelated job-b proceeds normally.
        assert!(
            core.import_dict("job-b".into(), "b.txt".into(), DictImportFormat::PlainTxt, "b.tnshd".into(), SOURCE_EXT, FLOW_ALL, None).is_ok()
        );
    }

    #[test]
    fn rk03_rk03b_and_prev_word_override_clear() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();

        // RK-03: 12-char 24-key long sentence
        let mut b3 = None;
        for (i, ch) in "wojbtmxxwuqujmifmkxrtcly".chars().enumerate() {
            b3 = Some(s.push_key(phys(ch, i as u64 * 10), None, None).unwrap());
        }
        let b3 = b3.unwrap();
        assert_eq!(b3.items[0].text, "我今天下午去见陈明轩讨论");
        assert_eq!(
            b3.items[0].syllable_path,
            vec!["wo", "jb", "tm", "xx", "wu", "qu", "jm", "if", "mk", "xr", "tc", "ly"]
        );

        // RK-03b: prev_word = "去见" boosts "陈明轩", then "" clears prev_word
        s.clear_composing_with_snapshot();
        let mut b3b = None;
        for (i, ch) in "ifmkxr".chars().enumerate() {
            let pw = if i == 0 { Some("去见".to_string()) } else { None };
            b3b = Some(s.push_key(phys(ch, 100 + i as u64), Some("我今天下午去见".into()), pw).unwrap());
        }
        let b3b = b3b.unwrap();
        assert_eq!(b3b.items[0].text, "陈明轩");
        let score_with_prev = b3b.items[0].score;

        let b_cleared = s.redecode(None, Some(String::new())).unwrap();
        assert!(score_with_prev > b_cleared.items[0].score);
    }

    #[test]
    fn review_regressions_config_commit_reconcile_lock_and_flush() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();

        // 1. lock_syllable must reject codes impossible for the raw key pair
        push_rk01(&s);
        assert_eq!(
            s.lock_syllable(0, "fa".into(), None, None),
            Err(ImeCoreError::InvalidSyllableCode)
        );
        // Valid code for slot 2 (DF, AS) succeeds
        assert!(s.lock_syllable(2, "fa".into(), None, None).is_ok());

        // 2. Stale prepare_commit must be rejected after finish_commit(Committed)
        let b_pre = s.redecode(None, None).unwrap();
        let prefix = b_pre.items.iter().find(|c| c.text == "你在").unwrap();
        let p_pre = s.prepare_commit(b_pre.input_rev, b_pre.batch_id, prefix.candidate_id).unwrap();
        s.finish_commit(p_pre.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 2 }), RangeConfidence::Verified, 10).unwrap();
        assert_eq!(
            s.prepare_commit(b_pre.input_rev, b_pre.batch_id, prefix.candidate_id),
            Err(ImeCoreError::StaleInputRevision)
        );

        // 3. update_config bitmask tightening cancels staged learning even if toggled back on
        let s2 = core.open_session(InputTarget::HostEditor, 2, SessionConfig::default()).unwrap();
        for (i, ch) in "xnhe".chars().enumerate() {
            s2.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b_learn = s2.redecode(None, None).unwrap();
        let c_learn = b_learn.items.iter().find(|c| c.text == "小河").unwrap();
        let p_learn = s2.prepare_commit(b_learn.input_rev, b_learn.batch_id, c_learn.candidate_id).unwrap();
        s2.finish_commit(p_learn.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 2 }), RangeConfidence::Optimistic, 100).unwrap();
        // Tighten: switch mask from 0x1F -> 0x01 and disable learning, then re-enable
        let mut tightened_cfg = SessionConfig::default();
        tightened_cfg.readable_source_mask = SOURCE_CORE;
        tightened_cfg.allow_learn = false;
        s2.update_config(tightened_cfg);
        s2.update_config(SessionConfig::default());
        s2.flush_matured_learning(5_000);
        assert_eq!(core.list_user_unigrams(0, 10).total_count, 0);

        // Also verify non-monotonic bitmask drop (0b0011 -> 0b0100) invalidates stale batches
        let s3 = core.open_session(
            InputTarget::HostEditor,
            3,
            SessionConfig { readable_source_mask: SOURCE_CORE | SOURCE_EXT, ..SessionConfig::default() },
        ).unwrap();
        s3.push_key(phys('n', 1), None, None).unwrap();
        let b_old = s3.push_key(phys('i', 2), None, None).unwrap();
        s3.update_config(SessionConfig { readable_source_mask: SOURCE_CONTACTS, ..SessionConfig::default() });
        assert_eq!(
            s3.prepare_commit(b_old.input_rev, b_old.batch_id, b_old.items[0].candidate_id),
            Err(ImeCoreError::StaleInputRevision)
        );

        // 4. reconcile_commit_ranges_up_to stops at Verified boundary & downgrades mismatched Optimistic
        let s4 = core.open_session(InputTarget::HostEditor, 4, SessionConfig::default()).unwrap();
        for (i, ch) in "xnhe".chars().enumerate() {
            s4.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b4a = s4.redecode(None, None).unwrap();
        let c4a = b4a.items.iter().find(|c| c.text == "小河").unwrap();
        let p4a = s4.prepare_commit(b4a.input_rev, b4a.batch_id, c4a.candidate_id).unwrap();
        s4.finish_commit(p4a.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 2 }), RangeConfidence::Verified, 10).unwrap();

        for (i, ch) in "tmqi".chars().enumerate() {
            s4.push_key(phys(ch, 10 + i as u64), None, None).unwrap();
        }
        let b4b = s4.redecode(None, None).unwrap();
        let c4b = b4b.items.iter().find(|c| c.text == "天气").unwrap();
        let p4b = s4.prepare_commit(b4b.input_rev, b4b.batch_id, c4b.candidate_id).unwrap();
        s4.finish_commit(p4b.commit_id, WriteResult::Committed, Some(Utf16Range { start: 2, end: 4 }), RangeConfidence::Optimistic, 20).unwrap();

        // Late mismatched single-commit reconcile must NOT clobber already-Verified p4a
        s4.reconcile_commit_range(p4a.commit_id, Some(Utf16Range { start: 99, end: 99 }), false, 25);
        assert_eq!(s4.commit_confidence(p4a.commit_id), Some(RangeConfidence::Verified));

        // Up-to reconcile matching p4b upgrades p4b cleanly across the Verified p4a boundary
        s4.reconcile_commit_ranges_up_to(p4b.commit_id, Some(Utf16Range { start: 4, end: 4 }), 30);
        assert_eq!(s4.commit_confidence(p4b.commit_id), Some(RangeConfidence::Verified));

        // Mismatched up-to reconcile downgrades Optimistic commit to Unknown
        for (i, ch) in "nihc".chars().enumerate() {
            s4.push_key(phys(ch, 40 + i as u64), None, None).unwrap();
        }
        let b4c = s4.redecode(None, None).unwrap();
        let c4c = b4c.items.iter().find(|c| c.text == "你好").unwrap();
        let p4c = s4.prepare_commit(b4c.input_rev, b4c.batch_id, c4c.candidate_id).unwrap();
        s4.finish_commit(p4c.commit_id, WriteResult::Committed, Some(Utf16Range { start: 4, end: 6 }), RangeConfidence::Optimistic, 50).unwrap();
        s4.reconcile_commit_ranges_up_to(p4c.commit_id, Some(Utf16Range { start: 10, end: 10 }), 60);
        assert_eq!(s4.commit_confidence(p4c.commit_id), Some(RangeConfidence::Unknown));

        // 5. flush_matured_learning exact 3_000ms boundary prevents double rollback/penalty
        let core2 = make_core();
        let s5 = core2.open_session(InputTarget::HostEditor, 5, SessionConfig::default()).unwrap();
        for (i, ch) in "xnhe".chars().enumerate() {
            s5.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let b5 = s5.redecode(None, None).unwrap();
        let c5 = b5.items.iter().find(|c| c.text == "小河").unwrap();
        let p5 = s5.prepare_commit(b5.input_rev, b5.batch_id, c5.candidate_id).unwrap();
        s5.finish_commit(p5.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 2 }), RangeConfidence::Verified, 1_000).unwrap();
        s5.flush_matured_learning(3_999);
        assert_eq!(core2.list_user_unigrams(0, 10).total_count, 0);
        s5.flush_matured_learning(4_000);
        assert_eq!(core2.list_user_unigrams(0, 10).total_count, 1);
        let after_flush = s5.on_backspace_progress(Utf16Range { start: 0, end: 2 }, true, 4_000);
        assert_eq!(after_flush.rolled_back_words, 0);
        assert!(!after_flush.penalized_any);
    }

    fn write_golden_disk_bundle(dir: &Path, use_log10: bool, use_hash_lm: bool) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let (overlay, fallback_lm, weights) = build_golden_fallback_assets();

        // Build TNDAT1 bytes from fallback golden dict
        let specials = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -12.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let lex_items: Vec<(String, TndatWordEntry)> = MINI_ZH_DICT
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                (
                    e.code.to_string(),
                    TndatWordEntry {
                        word_id: (idx + 3) as u32,
                        text: e.text.to_string(),
                        syllable_count: (e.code.len() / 2) as u8,
                        base_log_prob_ln: e.base_score_ln,
                        source_flags: e.source_flags,
                        allowed_flows: e.allowed_flows,
                    },
                )
            })
            .collect();
        let tndat_bytes = CoreDict::build_tndat_file(specials, lex_items).encode();
        let tndat_sha = sha256_hex(&tndat_bytes);
        let tndat_path = dir.join("core.tndat1");
        std::fs::write(&tndat_path, &tndat_bytes).unwrap();

        // Build TNGM1 (optionally F32Log10 and/or open-addressing hash table)
        let mut tngm = fallback_lm.file().clone();
        tngm.quant_mode = if use_log10 {
            TngmQuantMode::F32Log10
        } else {
            TngmQuantMode::F32Ln
        };
        if use_hash_lm {
            tngm.common.flags = 1;
            let recs = tngm.higher_orders[0].clone();
            let slots = (recs.len() * 2 + 8).next_power_of_two();
            let mut tbl = vec![
                TngmNgramRecord {
                    key: crate::binary_format::TNGM1_EMPTY_SENTINEL,
                    prob_ln: 0.0,
                    bow_ln: 0.0,
                };
                slots
            ];
            for r in recs {
                let mut i = (r.key as usize) % slots;
                while tbl[i].key != crate::binary_format::TNGM1_EMPTY_SENTINEL {
                    i = (i + 1) % slots;
                }
                tbl[i] = r;
            }
            tngm.higher_order_counts = vec![tngm.higher_orders[0].len() as u64];
            tngm.higher_order_slot_counts = vec![slots as u64];
            tngm.higher_orders = vec![tbl];
        }
        let tngm_bytes = tngm.encode().unwrap();
        let tngm_sha = sha256_hex(&tngm_bytes);
        let tngm_path = dir.join("lm.tngm1");
        std::fs::write(&tngm_path, &tngm_bytes).unwrap();

        // Build TNENW1
        let tnenw_bytes = overlay.en_whitelist().unwrap().encode();
        let tnenw_sha = sha256_hex(&tnenw_bytes);
        let tnenw_path = dir.join("en_whitelist.tnenw1");
        std::fs::write(&tnenw_path, &tnenw_bytes).unwrap();

        let table_sha = {
            let b = xiaohe_table_sha256();
            let mut s = String::with_capacity(64);
            for x in b {
                use std::fmt::Write;
                let _ = write!(&mut s, "{x:02x}");
            }
            s
        };

        let manifest = serde_json::json!({
            "schema_version": 1,
            "binary_spec_version": 1,
            "xiaohe_syllable_count": 410,
            "endianness": "little",
            "asset_release_id": "test_disk_bundle_v1",
            "xiaohe_syllable_table_sha256": table_sha,
            "core_dict": {
                "magic": "TNDAT1",
                "format_version": 1,
                "file": "core.tndat1",
                "sha256": tndat_sha,
                "vocab_size": tngm.vocab_size,
                "unk_word_id": 0
            },
            "ngram_lm": {
                "magic": "TNGM1",
                "format_version": 1,
                "order": tngm.order,
                "file": "lm.tngm1",
                "sha256": tngm_sha,
                "quantization": if use_log10 { "f32_log10" } else { "f32_ln" }
            },
            "en_whitelist": {
                "magic": "TNENW1",
                "format_version": 1,
                "file": "en_whitelist.tnenw1",
                "sha256": tnenw_sha,
                "entry_count": 1000,
                "layout_indexes": ["Standard14", "LowConflict14"]
            },
            "scoring_reference": {
                "log_base": "ln",
                "log10_to_ln_factor": crate::binary_format::LN_10,
                "alpha_touch": weights.alpha_touch,
                "beta_ngram": weights.beta_ngram,
                "gamma_neural": weights.gamma_neural,
                "user_unigram_scale_a": weights.user_unigram_scale_a,
                "user_unigram_per_syl_cap_u_max": weights.user_unigram_per_syl_cap_u_max,
                "user_long_word_bonus_ge3": weights.user_long_word_bonus_ge3,
                "user_long_word_bonus_requires_learned": true,
                "user_bigram_scale_b": weights.user_bigram_scale_b,
                "user_bigram_sentence_cap_b_max": weights.user_bigram_sentence_cap_b_max,
                "penalty_scale_c": weights.penalty_scale_c,
                "penalty_cap_p_max": weights.penalty_cap_p_max,
                "ext_bonus_sentence_cap": weights.ext_bonus_sentence_cap,
                "unseen_bonus_value": 0.0
            },
            "precision_contract": {
                "same_quantized_cross_end_max_abs_err": 1e-5,
                "report_float_to_quant_loss_separately": true
            }
        });
        let manifest_path = dir.join("asset_manifest.json");
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
        manifest_path
    }

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("typeneo_core_test_{label}_{}_{}", std::process::id(), nanos))
    }

    #[test]
    fn disk_bundle_load_sha_verify_and_full_rk_ix_decode() {
        let dir = unique_temp_dir("disk_bundle");
        let manifest_path = write_golden_disk_bundle(&dir, true, true);

        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        assert!(core.is_using_disk_assets());

        // RK-01 via real disk TNDAT1 + TNGM1(f32_log10 hash) + TNENW1
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        let b1 = push_rk01(&s);
        let top1 = &b1.items[0];
        assert_eq!(top1.text, "你在打什么");
        assert_eq!(top1.syllable_path, vec!["ni", "zd", "da", "uf", "me"]);
        let bd = s.candidate_score_breakdown(b1.batch_id, top1.candidate_id).unwrap();
        assert!((bd.total_score as f32 - top1.score).abs() < 1e-5);
        assert!(bd.touch_ln <= 0.0);
        assert_eq!(bd.user_bonus_ln, 0.0);

        // RK-02
        s.clear_composing_with_snapshot();
        let mut b2 = None;
        for (i, ch) in "rfgsving".chars().enumerate() {
            b2 = Some(s.push_key(phys(ch, i as u64), None, None).unwrap());
        }
        let b2 = b2.unwrap();
        assert_eq!(b2.items[0].text, "人工智能");
        let bd2 = s.candidate_score_breakdown(b2.batch_id, b2.items[0].candidate_id).unwrap();
        assert_eq!(bd2.touch_ln, 0.0); // physical keys have zero ambiguity

        // RK-03 & RK-03b with learned unigram + cross-commit bigram (no /m dilution!)
        core.add_manual_user_word("陈明轩".into(), Some("ifmkxr".into()));
        core.add_manual_user_bigram("去见".into(), "陈明轩".into(), 4);
        s.clear_composing_with_snapshot();
        let mut b3 = None;
        for (i, ch) in "ifmkxr".chars().enumerate() {
            let pw = if i == 0 { Some("去见".to_string()) } else { None };
            b3 = Some(s.push_key(phys(ch, 50 + i as u64), None, pw).unwrap());
        }
        let b3 = b3.unwrap();
        assert_eq!(b3.items[0].text, "陈明轩");
        let bd3 = s.candidate_score_breakdown(b3.batch_id, b3.items[0].candidate_id).unwrap();
        let w = core.scoring_weights();
        // Verify exact P0 formula terms to < 1e-5:
        let expected_uni = 3.0 * w.user_unigram_per_syl_cap_u_max.min(w.user_unigram_scale_a * (2.0_f64).ln());
        let expected_long = w.user_long_word_bonus_ge3;
        let expected_bi = w.user_bigram_sentence_cap_b_max.min(w.user_bigram_scale_b * (5.0_f64).ln());
        assert!((bd3.user_unigram_ln - expected_uni).abs() < 1e-5);
        assert!((bd3.user_long_word_ln - expected_long).abs() < 1e-5);
        assert!((bd3.user_bigram_ln - expected_bi).abs() < 1e-5);
        assert!((bd3.user_bonus_ln - (expected_uni + expected_long + expected_bi)).abs() < 1e-5);

        // RK-04 physical "pdf" + IX-05 odd-tail isolation
        s.clear_composing_with_snapshot();
        s.push_key(soft("OP", 0.5, 1), None, None).unwrap();
        s.push_key(soft("DF", 0.5, 2), None, None).unwrap();
        let b4 = s.push_key(soft("DF", 0.5, 3), None, None).unwrap();
        assert!(b4.items.iter().any(|c| c.text == "pdf" && c.is_en_whitelist && c.consumed_keys == KeyRange { start: 0, end: 3 }));
        let def_cand = b4.items.iter().find(|c| Some(c.candidate_id) == b4.default_candidate_id).unwrap();
        assert!(!def_cand.is_en_whitelist);
        assert_eq!(def_cand.consumed_keys, KeyRange { start: 0, end: 2 });

        // Corrupt core.tndat1 -> SHA-256 verification MUST reject with ShardLoadFailed
        let core_path = dir.join("core.tndat1");
        let mut bytes = std::fs::read(&core_path).unwrap();
        let last_idx = bytes.len() - 1;
        bytes[last_idx] ^= 0xFF;
        std::fs::write(&core_path, &bytes).unwrap();
        let err = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        );
        assert!(matches!(err, Err(ImeCoreError::ShardLoadFailed)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contacts_shard_local_only_merge_and_core_only_isolation() {
        let dir = unique_temp_dir("contacts_shard");
        let manifest_path = write_golden_disk_bundle(&dir, false, false);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();

        // Mount a real TNSHD1 contacts shard containing both an overlapping word ("陈明轩")
        // and a contacts-only word ("张伟" -> "vhww").
        let contacts_file = crate::binary_format::TnshdFile {
            common: CommonHeader {
                magic: crate::binary_format::MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: crate::binary_format::TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 0xC097AC75,
            default_source_flags: SOURCE_CONTACTS,
            default_allowed_flows: FLOW_LOCAL_DECODE,
            entries: vec![
                crate::binary_format::TnshdEntry {
                    code: "ifmkxr".into(),
                    word: "陈明轩".into(),
                    freq_score_ln: 0.4,
                    source_flags: SOURCE_CONTACTS,
                    allowed_flows: FLOW_ALL, // MUST still clamp to LOCAL_ONLY
                },
                crate::binary_format::TnshdEntry {
                    code: "vhww".into(),
                    word: "张伟".into(),
                    freq_score_ln: 0.3,
                    source_flags: SOURCE_CONTACTS,
                    allowed_flows: FLOW_LOCAL_DECODE,
                },
            ],
        };
        let shd_path = dir.join("contacts.tnshd1");
        std::fs::write(&shd_path, contacts_file.encode().unwrap()).unwrap();
        let info = core
            .mount_shard(shd_path.to_string_lossy().into_owned(), SOURCE_CONTACTS, FLOW_ALL)
            .unwrap();
        assert_eq!(info.allowed_flows, FLOW_LOCAL_DECODE);
        assert_eq!(info.word_count, 2);

        // Full readable mask sees merged CORE|CONTACTS with LOCAL_DECODE only, plus contacts-only word
        let s_full = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        let mut bm = None;
        for (i, ch) in "ifmkxr".chars().enumerate() {
            bm = Some(s_full.push_key(phys(ch, i as u64), None, None).unwrap());
        }
        let bm = bm.unwrap();
        assert_eq!(bm.items[0].text, "陈明轩");
        assert_eq!(bm.items[0].source_flags, SOURCE_CORE | SOURCE_CONTACTS);
        assert_eq!(bm.items[0].allowed_flows, FLOW_LOCAL_DECODE);

        s_full.clear_composing_with_snapshot();
        let mut bc = None;
        for (i, ch) in "vhww".chars().enumerate() {
            bc = Some(s_full.push_key(phys(ch, 20 + i as u64), None, None).unwrap());
        }
        assert_eq!(bc.unwrap().items[0].text, "张伟");

        // CORE_ONLY mask MUST completely isolate CONTACTS
        let core_only_cfg = SessionConfig {
            readable_source_mask: SOURCE_CORE,
            ..SessionConfig::default()
        };
        let s_core = core.open_session(InputTarget::HostEditor, 2, core_only_cfg).unwrap();
        let mut bi = None;
        for (i, ch) in "vhww".chars().enumerate() {
            bi = Some(s_core.push_key(phys(ch, 30 + i as u64), None, None).unwrap());
        }
        assert_eq!(bi.unwrap().default_candidate_id, None);

        s_core.clear_composing_with_snapshot();
        let mut bm_core = None;
        for (i, ch) in "ifmkxr".chars().enumerate() {
            bm_core = Some(s_core.push_key(phys(ch, 40 + i as u64), None, None).unwrap());
        }
        let bm_core = bm_core.unwrap();
        assert_eq!(bm_core.items[0].source_flags, SOURCE_CORE);
        assert_eq!(bm_core.items[0].allowed_flows, FLOW_ALL);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_soft_key_and_no_solution_default_candidate_is_none() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();

        let b_single = s.push_key(soft("DF", 0.5, 1), None, None).unwrap();
        assert_eq!(b_single.default_candidate_id, None);
        assert!(b_single.has_odd_tail_key);

        // No valid Chinese word on QW QW
        s.clear_composing_with_snapshot();
        s.push_key(soft("QW", 0.5, 2), None, None).unwrap();
        let b_none = s.push_key(soft("QW", 0.5, 3), None, None).unwrap();
        assert_eq!(b_none.default_candidate_id, None);
    }

    #[test]
    fn touch_ema_staging_respects_3s_window_and_rollback_cancel() {
        let core = make_core();
        let cfg = SessionConfig::default();
        let scene = TouchSceneKey {
            layout_id: cfg.layout_id,
            hand_mode: cfg.hand_mode,
            keyboard_width_px: cfg.keyboard_width_px,
        };
        let s = core.open_session(InputTarget::HostEditor, 1, cfg).unwrap();

        let b = push_rk01(&s);
        let top1 = &b.items[0];
        let plan = s.prepare_commit(b.input_rev, b.batch_id, top1.candidate_id).unwrap();
        s.finish_commit(plan.commit_id, WriteResult::Committed, Some(Utf16Range { start: 0, end: 5 }), RangeConfidence::Verified, 1_000).unwrap();

        // Must NOT fold before 3000ms
        s.flush_matured_learning(3_999);
        assert_eq!(core.calibrated_touch_sample_count(scene), 0);

        // At exact 3000ms: folds into TouchModel (M is single-letter so skipped; 9 dual-letter keys folded)
        s.flush_matured_learning(4_000);
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);

        // Rolled-back commit must NOT fold touch samples even after 3000ms
        s.clear_composing_with_snapshot();
        let b2 = push_rk01(&s);
        let p2 = s.prepare_commit(b2.input_rev, b2.batch_id, b2.items[0].candidate_id).unwrap();
        s.finish_commit(p2.commit_id, WriteResult::Committed, Some(Utf16Range { start: 5, end: 10 }), RangeConfidence::Verified, 5_000).unwrap();
        s.on_backspace_progress(Utf16Range { start: 5, end: 10 }, true, 5_500);
        s.flush_matured_learning(9_000);
        assert_eq!(core.calibrated_touch_sample_count(scene), 9);
    }

    #[test]
    fn first_pass_decode_timing_under_5ms_for_10_and_20_keys() {
        let core = make_core();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        let seq_10: Vec<KeyInput> = [
            ("BN", 0.82), ("UI", 0.82), ("ZX", 0.18), ("DF", 0.18), ("DF", 0.32),
            ("AS", 0.18), ("UI", 0.18), ("DF", 0.82), ("M", 0.50), ("ER", 0.18),
        ]
        .iter()
        .enumerate()
        .map(|(i, (k, x))| soft(k, *x, i as u64))
        .collect();
        for k in &seq_10 {
            s.push_key(k.clone(), None, None).unwrap();
        }
        let iters = 50usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let b = s.redecode(None, None).unwrap();
            assert_eq!(b.items[0].text, "你在打什么");
        }
        let avg_10_us = t0.elapsed().as_micros() as f64 / iters as f64;

        // 20-key soft sequence (two concatenated phrases)
        s.clear_composing_with_snapshot();
        for (i, ch) in "wojbtmxxwuqujmifmkxr".chars().enumerate() {
            s.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = s.redecode(None, None).unwrap();
        }
        let avg_20_us = t1.elapsed().as_micros() as f64 / iters as f64;

        println!("TIMING: 10-key avg = {:.3} ms ({:.1} us), 20-key avg = {:.3} ms ({:.1} us)", avg_10_us / 1000.0, avg_10_us, avg_20_us / 1000.0, avg_20_us);
        assert!(avg_10_us < 5_000.0, "10-key decode exceeded 5ms: {avg_10_us} us");
        assert!(avg_20_us < 5_000.0, "20-key decode exceeded 5ms: {avg_20_us} us");
    }

    #[test]
    fn session_apply_rerank_respects_top8_pool_boundary() {
        let dir = unique_temp_dir("rerank_pool");
        let manifest_path = write_golden_disk_bundle(&dir, false, false);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();

        // Mount a shard with 10 homophone candidates for "xnhe" so pool has > 8 full-coverage items
        let entries: Vec<crate::binary_format::TnshdEntry> = (0..10)
            .map(|i| crate::binary_format::TnshdEntry {
                code: "xnhe".into(),
                word: format!("词{i}"),
                freq_score_ln: -(i as f32) * 0.1,
                source_flags: SOURCE_EXT,
                allowed_flows: FLOW_ALL,
            })
            .collect();
        let shd = crate::binary_format::TnshdFile {
            common: CommonHeader {
                magic: crate::binary_format::MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: crate::binary_format::TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 0xABCD,
            default_source_flags: SOURCE_EXT,
            default_allowed_flows: FLOW_ALL,
            entries,
        };
        let shd_path = dir.join("homophones.tnshd1");
        std::fs::write(&shd_path, shd.encode().unwrap()).unwrap();
        core.mount_shard(shd_path.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL).unwrap();

        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        for (i, ch) in "xnhe".chars().enumerate() {
            s.push_key(phys(ch, i as u64), None, None).unwrap();
        }
        let first = s.redecode(None, None).unwrap();
        let full_count = first.items.iter().filter(|c| c.is_full_coverage && !c.is_en_whitelist).count();
        assert!(full_count >= 10, "expected >= 10 full-coverage candidates, got {full_count}");

        let rank8_id = first.items[7].candidate_id;
        let rank9_id = first.items[8].candidate_id;
        let rank9_score = first.items[8].score;

        let mut neural = HashMap::new();
        for item in first.items.iter().take(8) {
            neural.insert(item.candidate_id, -30.0);
        }
        neural.insert(rank8_id, -0.1); // boost rank 8 to top 1 inside Top-8
        neural.insert(rank9_id, 50.0); // MUST be ignored outside pool!

        let reranked = s.apply_rerank_to_latest(&neural, 1.0).unwrap();
        assert!(reranked.is_reranked);
        assert_eq!(reranked.default_candidate_id, Some(rank8_id));
        assert_eq!(reranked.items[0].candidate_id, rank8_id);
        assert_eq!(reranked.items[8].candidate_id, rank9_id);
        assert_eq!(reranked.items[8].score, rank9_score);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
