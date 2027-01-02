//! C-1 domain types and Wave 0 golden-fixture skeleton engine for `TypeNeoCore`.

use crate::association::{
    blend_neural_association_score, extract_hanzi_context_tail, finalize_association_items,
    is_cjk_ideograph, recall_association_pool_with_topic, richer_neural_context,
    select_neural_pool, AssociationIndex, MAX_CONTEXT_TAIL_CHARS, MAX_NEURAL_POOL,
};
use crate::backup_crypto::{
    atomic_write_file, open_tnbak, restore_mode_label, seal_tnbak, staging_file_path, KdfParams,
    StagedRestoreFile,
};
use crate::binary_format::{
    hash_ngram_key, CommonHeader, TndatWordEntry, TnenwEntry, TnenwFile, TngmFile,
    TngmNgramRecord, TngmQuantMode, TngmUnigram, FORMAT_VERSION_V1, MAGIC_TNGM1,
    TNGM1_HEADER_SIZE,
};
use crate::decoder::{
    apply_rerank_scores, decode_beam_with_fuzzy, PersonalLookup, ScoreBreakdown, ScoringWeights,
};
use crate::fuzzy_pinyin::{expand_fuzzy_syllables, FuzzyConfigCache, FUZZY_PENALTY_LN};
use crate::dict_importer::{import_dict_to_tnshd, ImportCancellationToken, ImportLimits};
use crate::neural_rerank::{run_rerank_job, RerankBackend, RerankRequest, RerankScheduler};
use crate::overlay_trie::{CoreDict, OverlayShard, OverlayTrie};
use crate::persistence::{
    load_shards_registry, load_touch_calib, load_user_dict, read_active_restore_pointer,
    save_shards_registry, save_touch_calib, save_user_dict, touch_calib_path, user_dict_path,
    CORE_SHARD_ID,
};
use crate::personal_stats::{PendingCompound, RollbackQueue};
use crate::tngm_lm::TngmLm;
use crate::touch_model::{StagedTouchSample, TouchModel, TouchSceneKey};
use crate::user_dict::UserDict;
use crate::xiaohe_table::{
    display_pinyin, enumerate_syllable_candidates_for_key_pair, xiaohe_table_sha256, LayoutId,
    XiaoheTable,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, Weak};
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
    let core_mapped = crate::binary_format::MmapTndat::open_and_verify(
        &core_path,
        Some(manifest.core_dict.sha256.as_str()),
    )
    .map_err(|_| ImeCoreError::ShardLoadFailed)?;
    if core_mapped.common.xiaohe_table_sha256 != expected_table_sha
        || core_mapped.unk_word_id != 0
    {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    let core = CoreDict::from_mmap(core_mapped);
    let core_word_count = core.active_word_count();

    let lm_path = resolve_asset_path(base_dir, &manifest.ngram_lm.file);
    let lm_mapped = crate::binary_format::MmapTngm::open_and_verify(
        &lm_path,
        Some(manifest.ngram_lm.sha256.as_str()),
    )
    .map_err(|_| ImeCoreError::ShardLoadFailed)?;
    if lm_mapped.common.xiaohe_table_sha256 != expected_table_sha
        || lm_mapped.order != manifest.ngram_lm.order
    {
        return Err(ImeCoreError::ShardLoadFailed);
    }
    let lm = TngmLm::from_mmap(lm_mapped);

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

struct CoreState {
    data_dir: String,
    shards: BTreeMap<String, ShardInfo>,
    learning: UserDict,
    overlay: OverlayTrie,
    lm: TngmLm,
    association_index: Option<AssociationIndex>,
    scoring_weights: ScoringWeights,
    touch_model: TouchModel,
    fuzzy_cache: FuzzyConfigCache,
    import_cancels: HashMap<String, ImportCancellationToken>,
    staged_restores: HashMap<String, (u64, PathBuf)>,
    next_gen: u64,
    rerank_scheduler: RerankScheduler,
    backup_kdf_params: KdfParams,
    active_sessions: u64,
    using_disk_assets: bool,
    personal_dirty: bool,
    touch_dirty: bool,
    shards_dirty: bool,
}

impl CoreState {
    fn persist_personal_if_dirty(&mut self) -> Result<(), ImeCoreError> {
        if !self.personal_dirty {
            return Ok(());
        }
        save_user_dict(&self.data_dir, &self.learning)?;
        self.personal_dirty = false;
        Ok(())
    }

    fn persist_touch_if_dirty(&mut self) -> Result<(), ImeCoreError> {
        if !self.touch_dirty {
            return Ok(());
        }
        save_touch_calib(&self.data_dir, &self.touch_model)?;
        self.touch_dirty = false;
        Ok(())
    }

    fn persist_shards_if_dirty(&mut self) -> Result<(), ImeCoreError> {
        if !self.shards_dirty {
            return Ok(());
        }
        save_shards_registry(&self.data_dir, &self.shards)?;
        self.shards_dirty = false;
        Ok(())
    }
}

pub const MERGED_PERSONAL_SHARD_FILENAME: &str = "ext_merged_personal.tnshd1";

/// True strictly for user-imported external personal dictionary shards (`ext_*.tnshd1`),
/// excluding core, built-in domain packs, daily hotwords, contacts, and app names.
pub fn is_user_imported_ext_shard(shard_id: &str, source_flags: u32) -> bool {
    if shard_id == CORE_SHARD_ID {
        return false;
    }
    if (source_flags & SOURCE_EXT) == 0 || (source_flags & (SOURCE_CONTACTS | SOURCE_APPS)) != 0 {
        return false;
    }
    let name = Path::new(shard_id)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(shard_id);
    name.starts_with("ext_") && name.ends_with(".tnshd1")
}

fn collect_deduped_ext_words(
    overlay: &OverlayTrie,
) -> Vec<crate::user_dict::ImportedExtWordSnapshot> {
    let mut map: std::collections::BTreeMap<(String, String), crate::user_dict::ImportedExtWordSnapshot> =
        std::collections::BTreeMap::new();
    for shard in overlay.shards() {
        if !is_user_imported_ext_shard(&shard.shard_id, shard.default_source_flags) {
            continue;
        }
        for e in shard.entries() {
            if (e.source_flags & SOURCE_EXT) == 0
                || (e.source_flags & (SOURCE_CONTACTS | SOURCE_APPS)) != 0
            {
                continue;
            }
            let key = (e.word.clone(), e.code.clone());
            match map.get_mut(&key) {
                Some(cur) => {
                    if e.freq_score_ln > cur.freq_score_ln {
                        cur.freq_score_ln = e.freq_score_ln;
                    }
                    cur.source_flags |= e.source_flags;
                    cur.allowed_flows &= e.allowed_flows;
                }
                None => {
                    map.insert(
                        key,
                        crate::user_dict::ImportedExtWordSnapshot {
                            word: e.word.clone(),
                            code: e.code.clone(),
                            freq_score_ln: e.freq_score_ln,
                            source_flags: e.source_flags,
                            allowed_flows: e.allowed_flows,
                        },
                    );
                }
            }
        }
    }
    map.into_values().collect()
}

pub struct ExportSnapshotHandle {
    snapshot_ts_ms: u64,
    learning_snapshot: UserDict,
    imported_ext_words: Vec<crate::user_dict::ImportedExtWordSnapshot>,
    touch_calib_json: Option<String>,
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

const RERANK_DEBOUNCE_SHORT_MS: u64 = 50;
const RERANK_DEBOUNCE_LONG_MS: u64 = 95;
#[cfg(test)]
const RERANK_DEBOUNCE_MS: u64 = RERANK_DEBOUNCE_LONG_MS;

#[inline]
fn rerank_debounce_ms_for_batch(batch: &CandidateBatch) -> u64 {
    if batch.active_display_path.len() <= 1 {
        RERANK_DEBOUNCE_SHORT_MS
    } else {
        RERANK_DEBOUNCE_LONG_MS
    }
}

struct AsyncRerankQueue {
    pending_targets: HashMap<InputTarget, (Weak<Mutex<SessionInner>>, std::time::Instant)>,
    shutdown: bool,
}

fn display_path_for_items(
    items: &[CandidateItem],
    default_id: Option<u64>,
    fallback: &[String],
    max_slots: usize,
) -> Vec<String> {
    if max_slots == 0 {
        return Vec::new();
    }
    let picked = default_id
        .and_then(|id| items.iter().find(|c| c.candidate_id == id))
        .or_else(|| items.iter().find(|c| c.is_full_coverage && !c.is_en_whitelist))
        .or_else(|| items.iter().find(|c| !c.is_en_whitelist));
    if let Some(cand) = picked {
        if !cand.syllable_path.is_empty() && cand.syllable_path.len() <= max_slots {
            return cand
                .syllable_path
                .iter()
                .map(|s| display_pinyin(s).unwrap_or(s.as_str()).to_string())
                .collect();
        }
    }
    fallback.iter().take(max_slots).cloned().collect()
}

struct AsyncRerankDispatcher {
    core_state: Weak<Mutex<CoreState>>,
    queue: Arc<(Mutex<AsyncRerankQueue>, Condvar)>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AsyncRerankDispatcher {
    fn new(core_state: Weak<Mutex<CoreState>>) -> Self {
        Self {
            core_state,
            queue: Arc::new((
                Mutex::new(AsyncRerankQueue {
                    pending_targets: HashMap::new(),
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            worker: Mutex::new(None),
        }
    }

    fn ensure_worker_started(&self) {
        let mut guard = self.worker.lock().unwrap();
        if guard.is_some() {
            return;
        }
        let queue_arc = Arc::clone(&self.queue);
        let weak_core = self.core_state.clone();
        let handle = std::thread::Builder::new()
            .name("typeneo-rerank".into())
            .spawn(move || {
                let (lock, cvar) = &*queue_arc;
                loop {
                    let item = {
                        let mut q = lock.lock().unwrap();
                        loop {
                            if q.shutdown {
                                return;
                            }
                            if q.pending_targets.is_empty() {
                                q = cvar.wait(q).unwrap();
                                continue;
                            }
                            let now = std::time::Instant::now();
                            let earliest = q
                                .pending_targets
                                .iter()
                                .map(|(&t, (_, ready_at))| (t, *ready_at))
                                .min_by_key(|(_, ready_at)| *ready_at)
                                .unwrap();
                            if earliest.1 <= now {
                                let (weak_session, _) =
                                    q.pending_targets.remove(&earliest.0).unwrap();
                                break (earliest.0, weak_session);
                            }
                            let wait_dur = earliest.1.saturating_duration_since(now);
                            let (next_q, _) = cvar.wait_timeout(q, wait_dur).unwrap();
                            q = next_q;
                        }
                    };
                    let (target, weak_session) = item;
                    let Some(core_arc) = weak_core.upgrade() else {
                        break;
                    };
                    let maybe_job = {
                        let mut st = core_arc.lock().unwrap();
                        let stale_rev = match weak_session.upgrade() {
                            Some(session_arc) => {
                                let s = session_arc.lock().unwrap();
                                st.rerank_scheduler
                                    .pending_input_rev(target)
                                    .map(|rev| rev != s.input_rev)
                                    .unwrap_or(false)
                            }
                            None => true,
                        };
                        if stale_rev {
                            st.rerank_scheduler.cancel_target(target);
                            None
                        } else {
                            st.rerank_scheduler.take_next_job(target)
                        }
                    };
                    let Some(job) = maybe_job else {
                        continue;
                    };
                    // Run ONNX inference completely outside all core/session locks.
                    let outcome = run_rerank_job(job);
                    {
                        let mut st = core_arc.lock().unwrap();
                        st.rerank_scheduler.record_job_outcome(&outcome);
                    }
                    if outcome.tripped_guard {
                        continue;
                    }
                    let Some(items) = outcome.items else {
                        continue;
                    };
                    let Some(session_arc) = weak_session.upgrade() else {
                        continue;
                    };
                    let deliver = {
                        let mut s = session_arc.lock().unwrap();
                        if s.session_id != outcome.session_id || s.input_rev != outcome.input_rev {
                            None
                        } else {
                            let next_bid = s.next_batch_id;
                            s.next_batch_id += 1;
                            let active_display_path = display_path_for_items(
                                &items,
                                outcome.default_candidate_id,
                                &outcome.first_pass_batch.active_display_path,
                                s.keys.len() / 2,
                            );
                            let reranked = CandidateBatch {
                                batch_id: next_bid,
                                is_reranked: true,
                                default_candidate_id: outcome.default_candidate_id,
                                active_display_path,
                                items,
                                ..outcome.first_pass_batch
                            };
                            s.recent_batches.push(reranked.clone());
                            while s.recent_batches.len() > 2 {
                                let evicted = s.recent_batches.remove(0);
                                s.recent_breakdowns.remove(&evicted.batch_id);
                            }
                            s.rerank_callback.clone().map(|cb| (cb, reranked))
                        }
                    };
                    // Invoke host callback strictly outside ALL locks to prevent deadlocks.
                    if let Some((cb, reranked)) = deliver {
                        cb.on_rerank_batch(reranked);
                    }
                }
            })
            .ok();
        *guard = handle;
    }

    fn notify(&self, target: InputTarget, session: Weak<Mutex<SessionInner>>, debounce_ms: u64) {
        self.ensure_worker_started();
        let (lock, cvar) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            if q.shutdown {
                return;
            }
            let ready_at =
                std::time::Instant::now() + std::time::Duration::from_millis(debounce_ms);
            q.pending_targets.insert(target, (session, ready_at));
        }
        cvar.notify_one();
    }

    fn cancel(&self, target: InputTarget) {
        let (lock, _cvar) = &*self.queue;
        let mut q = lock.lock().unwrap();
        q.pending_targets.remove(&target);
    }

    fn shutdown(&self) {
        let (lock, cvar) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            q.shutdown = true;
            q.pending_targets.clear();
        }
        cvar.notify_all();
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
    }
}

const PERSIST_DEBOUNCE_MS: u64 = 1500;

struct AsyncPersistQueue {
    deadline: Option<std::time::Instant>,
    flush_now: bool,
    shutdown: bool,
}

struct AsyncPersistWorker {
    core_state: Weak<Mutex<CoreState>>,
    queue: Arc<(Mutex<AsyncPersistQueue>, Condvar)>,
    /// Serializes snapshot-take + disk write across background worker and sync callers.
    /// Lock ordering: ALWAYS acquire `io_lock` BEFORE `core_state` (never inside `core_state`).
    io_lock: Arc<Mutex<()>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl AsyncPersistWorker {
    fn new(core_state: Weak<Mutex<CoreState>>) -> Self {
        Self {
            core_state,
            queue: Arc::new((
                Mutex::new(AsyncPersistQueue {
                    deadline: None,
                    flush_now: false,
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            io_lock: Arc::new(Mutex::new(())),
            worker: Mutex::new(None),
        }
    }

    fn ensure_worker_started(&self) {
        let mut guard = self.worker.lock().unwrap();
        if guard.is_some() {
            return;
        }
        let queue_arc = Arc::clone(&self.queue);
        let weak_core = self.core_state.clone();
        let io_lock = Arc::clone(&self.io_lock);
        let handle = std::thread::Builder::new()
            .name("typeneo-persist".into())
            .spawn(move || {
                let (lock, cvar) = &*queue_arc;
                loop {
                    let should_flush = {
                        let mut q = lock.lock().unwrap();
                        loop {
                            if q.shutdown {
                                return;
                            }
                            if q.flush_now {
                                q.flush_now = false;
                                q.deadline = None;
                                break true;
                            }
                            if let Some(dl) = q.deadline {
                                let now = std::time::Instant::now();
                                if dl <= now {
                                    q.deadline = None;
                                    break true;
                                }
                                let wait_dur = dl.saturating_duration_since(now);
                                let (next_q, _) = cvar.wait_timeout(q, wait_dur).unwrap();
                                q = next_q;
                            } else {
                                q = cvar.wait(q).unwrap();
                            }
                        }
                    };
                    if should_flush {
                        let Some(core_arc) = weak_core.upgrade() else {
                            break;
                        };
                        let _ = Self::flush_dirty_with_io_lock(&core_arc, &io_lock);
                    }
                }
            })
            .ok();
        *guard = handle;
    }

    fn flush_dirty_with_io_lock(
        core_arc: &Arc<Mutex<CoreState>>,
        io_lock: &Mutex<()>,
    ) -> Result<(), ImeCoreError> {
        let _io_guard = io_lock.lock().unwrap();
        let (personal_snap, touch_snap, shards_snap) = {
            let mut st = match core_arc.lock() {
                Ok(g) => g,
                Err(_) => return Err(ImeCoreError::IoError),
            };
            let p_snap = if st.personal_dirty {
                st.personal_dirty = false;
                user_dict_path(&st.data_dir).map(|path| {
                    let json = st.learning.to_snapshot_json().map_err(|_| ImeCoreError::IoError);
                    (path, json)
                })
            } else {
                None
            };
            let t_snap = if st.touch_dirty {
                st.touch_dirty = false;
                touch_calib_path(&st.data_dir).map(|path| {
                    let json = st
                        .touch_model
                        .to_calibration_json()
                        .map_err(|_| ImeCoreError::IoError);
                    (path, json)
                })
            } else {
                None
            };
            let s_snap = if st.shards_dirty {
                st.shards_dirty = false;
                if st.data_dir.trim().is_empty() {
                    None
                } else {
                    Some((st.data_dir.clone(), st.shards.clone()))
                }
            } else {
                None
            };
            (p_snap, t_snap, s_snap)
        };

        // Perform all disk I/O and fsync strictly outside `core_state` lock.
        let mut r1 = Ok(());
        if let Some((path, json_res)) = personal_snap {
            r1 = json_res.and_then(|json| atomic_write_file(&path, json.as_bytes()));
            if r1.is_err() {
                if let Ok(mut st) = core_arc.lock() {
                    st.personal_dirty = true;
                }
            }
        }
        let mut r2 = Ok(());
        if let Some((path, json_res)) = touch_snap {
            r2 = json_res.and_then(|json| atomic_write_file(&path, json.as_bytes()));
            if r2.is_err() {
                if let Ok(mut st) = core_arc.lock() {
                    st.touch_dirty = true;
                }
            }
        }
        let mut r3 = Ok(());
        if let Some((data_dir, shards)) = shards_snap {
            r3 = save_shards_registry(&data_dir, &shards);
            if r3.is_err() {
                if let Ok(mut st) = core_arc.lock() {
                    st.shards_dirty = true;
                }
            }
        }
        r1.and(r2).and(r3)
    }

    /// Coalesces dirty persistence writes with ~1500 ms debounce without blocking caller.
    fn schedule(&self) {
        self.ensure_worker_started();
        let (lock, cvar) = &*self.queue;
        let mut notify = false;
        {
            let mut q = lock.lock().unwrap();
            if q.shutdown {
                return;
            }
            if q.deadline.is_none() && !q.flush_now {
                q.deadline = Some(
                    std::time::Instant::now()
                        + std::time::Duration::from_millis(PERSIST_DEBOUNCE_MS),
                );
                notify = true;
            }
        }
        if notify {
            cvar.notify_one();
        }
    }

    /// Non-blocking prompt wake for `end_session` / `flush_matured_learning` / session drop.
    fn wake_now(&self) {
        self.ensure_worker_started();
        let (lock, cvar) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            if q.shutdown {
                return;
            }
            q.flush_now = true;
            q.deadline = None;
        }
        cvar.notify_one();
    }

    fn flush_sync(&self, core_arc: &Arc<Mutex<CoreState>>) -> Result<(), ImeCoreError> {
        Self::flush_dirty_with_io_lock(core_arc, &self.io_lock)
    }

    fn shutdown_and_flush(&self, core_arc: &Arc<Mutex<CoreState>>) {
        let (lock, cvar) = &*self.queue;
        {
            let mut q = lock.lock().unwrap();
            q.shutdown = true;
            q.deadline = None;
            q.flush_now = false;
        }
        cvar.notify_all();
        if let Some(handle) = self.worker.lock().unwrap().take() {
            let _ = handle.join();
        }
        let _ = Self::flush_dirty_with_io_lock(core_arc, &self.io_lock);
    }
}

pub struct TypeNeoCore {
    state: Arc<Mutex<CoreState>>,
    async_rerank: Arc<AsyncRerankDispatcher>,
    async_persist: Arc<AsyncPersistWorker>,
}

impl TypeNeoCore {
    pub fn new(
        data_dir: String,
        core_manifest_path: String,
        active_restore_json_path: Option<String>,
    ) -> Result<Self, ImeCoreError> {
        let mut shards = BTreeMap::new();
        let (mut overlay, lm, scoring_weights, using_disk_assets) =
            if !core_manifest_path.trim().is_empty() && Path::new(&core_manifest_path).exists() {
                let (ov, lm, weights, core_wc) =
                    load_assets_from_manifest(&data_dir, Path::new(&core_manifest_path))?;
                shards.insert(
                    CORE_SHARD_ID.into(),
                    ShardInfo {
                        shard_id: CORE_SHARD_ID.into(),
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
                    CORE_SHARD_ID.into(),
                    ShardInfo {
                        shard_id: CORE_SHARD_ID.into(),
                        display_name: "Core Xiaohe Mini Fixture".into(),
                        source_flags: SOURCE_CORE,
                        allowed_flows: FLOW_ALL,
                        word_count: MINI_ZH_DICT.iter().filter(|e| !e.code.contains(' ')).count() as u32,
                        enabled: true,
                    },
                );
                (ov, lm, weights, false)
            };

        // Read-only cold-start load of personal state & shard registry (never creates dirs/files).
        let mut learning = load_user_dict(&data_dir).unwrap_or_default();
        let mut touch_model = load_touch_calib(&data_dir).unwrap_or_default();
        if let Some(reg) = load_shards_registry(&data_dir) {
            for rec in reg.shards {
                if rec.shard_id == CORE_SHARD_ID {
                    continue;
                }
                let p = Path::new(&rec.path);
                if !p.is_file() {
                    continue;
                }
                let Ok(bytes) = std::fs::read(p) else {
                    continue;
                };
                let Ok(shard) = OverlayShard::from_bytes(
                    rec.shard_id.clone(),
                    rec.path.clone(),
                    &bytes,
                    Some(rec.source_flags),
                    Some(rec.allowed_flows),
                ) else {
                    continue;
                };
                let wc = shard.word_count();
                let sanitized_flows = if rec.source_flags & SOURCE_CONTACTS != 0 {
                    rec.allowed_flows & FLOW_LOCAL_DECODE
                } else {
                    rec.allowed_flows
                };
                overlay.mount_shard_deferred(shard);
                overlay.set_shard_enabled_deferred(&rec.shard_id, rec.enabled);
                shards.insert(
                    rec.shard_id.clone(),
                    ShardInfo {
                        shard_id: rec.shard_id,
                        display_name: rec.path,
                        source_flags: rec.source_flags,
                        allowed_flows: sanitized_flows,
                        word_count: wc,
                        enabled: rec.enabled,
                    },
                );
            }
            overlay.finish_batch_shard_changes();
        }

        let mut next_gen = learning.rust_gen.saturating_add(1).max(2);
        if let Some(restore_path) = active_restore_json_path {
            if !restore_path.trim().is_empty() {
                if let Some(ptr) = read_active_restore_pointer(Path::new(&restore_path)) {
                    match ptr.state.as_deref() {
                        Some("PREPARING") => {
                            if let Some(ref rid) = ptr.restore_id {
                                if !data_dir.trim().is_empty() {
                                    let stage_path = staging_file_path(&data_dir, rid);
                                    if stage_path.is_file() {
                                        let _ = std::fs::remove_file(&stage_path);
                                    }
                                }
                            }
                        }
                        Some("COMMITTED") | None => {
                            if let Some(rg) = ptr.rust_gen {
                                if learning.rust_gen < rg {
                                    let mut replayed = false;
                                    let mut persist_failed = false;
                                    if let Some(ref rid) = ptr.restore_id {
                                        if !data_dir.trim().is_empty() {
                                            let stage_path = staging_file_path(&data_dir, rid);
                                            if stage_path.is_file() {
                                                if let Ok(raw) = std::fs::read(&stage_path) {
                                                    if let Ok(staged_file) =
                                                        serde_json::from_slice::<StagedRestoreFile>(&raw)
                                                    {
                                                        if staged_file.restore_id == *rid
                                                            && staged_file.rust_gen == rg
                                                        {
                                                            if let Ok(mut new_dict) =
                                                                UserDict::from_snapshot_json(
                                                                    &staged_file.rust_personal_db_json,
                                                                )
                                                            {
                                                                new_dict.rust_gen = rg;
                                                                new_dict.active_restore_id =
                                                                    Some(rid.clone());
                                                                let candidate_touch = if staged_file
                                                                    .import_touch_calib
                                                                {
                                                                    staged_file
                                                                        .touch_calib_json
                                                                        .as_ref()
                                                                        .and_then(|tc_json| {
                                                                            let overwrite =
                                                                                staged_file.mode
                                                                                    == "overwrite";
                                                                            let mut cloned =
                                                                                touch_model.clone();
                                                                            if cloned
                                                                                .import_calibration_json(
                                                                                    tc_json,
                                                                                    overwrite,
                                                                                )
                                                                                .is_ok()
                                                                            {
                                                                                Some(cloned)
                                                                            } else {
                                                                                None
                                                                            }
                                                                        })
                                                                } else {
                                                                    None
                                                                };
                                                                // Persist touch_calib FIRST so user_dict.rust_gen
                                                                // acts as the durable commit marker on disk.
                                                                let touch_ok = match candidate_touch
                                                                    .as_ref()
                                                                {
                                                                    Some(tc) => save_touch_calib(
                                                                        &data_dir, tc,
                                                                    )
                                                                    .is_ok(),
                                                                    None => true,
                                                                };
                                                                if touch_ok {
                                                                    if save_user_dict(
                                                                        &data_dir, &new_dict,
                                                                    )
                                                                    .is_ok()
                                                                    {
                                                                        learning = new_dict;
                                                                        if let Some(tc) =
                                                                            candidate_touch
                                                                        {
                                                                            touch_model = tc;
                                                                        }
                                                                        let _ =
                                                                            std::fs::remove_file(
                                                                                &stage_path,
                                                                            );
                                                                        replayed = true;
                                                                    } else {
                                                                        persist_failed = true;
                                                                    }
                                                                } else {
                                                                    persist_failed = true;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if !replayed && !persist_failed {
                                        learning.rust_gen = rg;
                                        if ptr.restore_id.is_some() {
                                            learning.active_restore_id = ptr.restore_id.clone();
                                        }
                                    }
                                } else if learning.rust_gen == rg {
                                    // Clean up leftover staging file if crash happened between
                                    // durable commit and unlink.
                                    if let Some(ref rid) = ptr.restore_id {
                                        if learning.active_restore_id.as_deref()
                                            == Some(rid.as_str())
                                            && !data_dir.trim().is_empty()
                                        {
                                            let stage_path = staging_file_path(&data_dir, rid);
                                            if stage_path.is_file() {
                                                let _ = std::fs::remove_file(&stage_path);
                                            }
                                        }
                                    }
                                }
                                next_gen = next_gen.max(learning.rust_gen.max(rg).saturating_add(1));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let fuzzy_cache = FuzzyConfigCache::new(&data_dir);
        let state = Arc::new(Mutex::new(CoreState {
            data_dir,
            shards,
            learning,
            overlay,
            lm,
            association_index: None,
            scoring_weights,
            touch_model,
            fuzzy_cache,
            import_cancels: HashMap::new(),
            staged_restores: HashMap::new(),
            next_gen,
            rerank_scheduler: RerankScheduler::new(),
            backup_kdf_params: KdfParams::default(),
            active_sessions: 0,
            using_disk_assets,
            personal_dirty: false,
            touch_dirty: false,
            shards_dirty: false,
        }));
        let async_rerank = Arc::new(AsyncRerankDispatcher::new(Arc::downgrade(&state)));
        let async_persist = Arc::new(AsyncPersistWorker::new(Arc::downgrade(&state)));
        Ok(Self {
            state,
            async_rerank,
            async_persist,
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
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.seed_bigram(&prev, &curr, freq);
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
    }

    /// Rust-only helper to flush all dirty personal/touch/shard persistence files atomically.
    pub fn flush_persistence(&self) -> Result<(), ImeCoreError> {
        self.async_persist.flush_sync(&self.state)
    }

    /// Overrides Argon2id parameters (primarily for fast unit tests; default is spec 65536/3/1).
    pub fn set_backup_kdf_params(&self, params: KdfParams) -> Result<(), ImeCoreError> {
        params.validate()?;
        self.state.lock().unwrap().backup_kdf_params = params;
        Ok(())
    }

    /// Installs a custom pluggable rerank backend into the core scheduler.
    pub fn set_rerank_backend(
        &self,
        backend: Arc<dyn RerankBackend>,
        gamma_neural: f64,
        latency_guard_ms: f64,
    ) {
        self.state
            .lock()
            .unwrap()
            .rerank_scheduler
            .load_backend(backend, gamma_neural, latency_guard_ms);
    }

    pub fn is_rerank_loaded(&self) -> bool {
        self.state.lock().unwrap().rerank_scheduler.is_loaded()
    }

    pub fn is_rerank_paused_for_latency(&self) -> bool {
        self.state
            .lock()
            .unwrap()
            .rerank_scheduler
            .is_paused_for_latency()
    }

    /// Applies exponential frequency decay to user unigrams and bigrams.
    pub fn apply_learning_decay(&self, now_ts_ms: u64, half_life_ms: u64) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.apply_exponential_decay(now_ts_ms, half_life_ms);
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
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
            async_rerank: Arc::clone(&self.async_rerank),
            async_persist: Arc::clone(&self.async_persist),
            inner: Arc::new(Mutex::new(SessionInner::new(target, session_id, config))),
        }))
    }

    pub fn load_rerank_model(&self, rerank_manifest_path: String) -> Result<(), ImeCoreError> {
        let warm_lm = {
            let mut st = self.state.lock().unwrap();
            st.rerank_scheduler
                .load_from_manifest_path(Path::new(&rerank_manifest_path))?;
            st.rerank_scheduler.char_lm_backend().map(|(lm, _)| lm)
        };
        if let Some(lm) = warm_lm {
            let _ = std::thread::Builder::new()
                .name("typeneo-rerank-warm".into())
                .spawn(move || {
                    let _ = crate::neural_rerank::warm_up_char_lm(&lm);
                });
        }
        Ok(())
    }

    pub fn unload_rerank_model(&self) {
        self.state.lock().unwrap().rerank_scheduler.unload();
    }

    pub fn set_active_scene(&self, scene_id: u8) {
        self.state.lock().unwrap().overlay.set_active_scene(scene_id);
    }

    pub fn on_memory_pressure(&self, level: u8) {
        let mut st = self.state.lock().unwrap();
        st.rerank_scheduler.on_memory_pressure(level);
        if level >= 1 {
            st.overlay.advise_dontneed();
            st.lm.advise_dontneed();
        }
        if level >= 2 {
            // Release lazily rebuildable ~10-13 MB reverse association index under high memory pressure.
            st.association_index = None;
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
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        if let Some(shard) = loaded_shard {
            st.overlay.mount_shard(shard);
        }
        st.shards.insert(info.shard_id.clone(), info.clone());
        st.shards_dirty = true;
        let _ = st.persist_shards_if_dirty();
        Ok(info)
    }

    pub fn set_shard_enabled(&self, shard_id: String, enabled: bool) -> Result<(), ImeCoreError> {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        let shard = st
            .shards
            .get_mut(&shard_id)
            .ok_or(ImeCoreError::ShardLoadFailed)?;
        shard.enabled = enabled;
        st.overlay.set_shard_enabled(&shard_id, enabled);
        st.shards_dirty = true;
        let _ = st.persist_shards_if_dirty();
        Ok(())
    }

    pub fn unmount_shard(
        &self,
        shard_id: String,
        purge_files: bool,
    ) -> Result<(), ImeCoreError> {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        if st.shards.remove(&shard_id).is_none() {
            return Err(ImeCoreError::ShardLoadFailed);
        }
        st.overlay.unmount_shard(&shard_id);
        if purge_files && shard_id != CORE_SHARD_ID {
            let p = Path::new(&shard_id);
            if p.is_file() {
                let _ = std::fs::remove_file(p);
            }
        }
        st.shards_dirty = true;
        let _ = st.persist_shards_if_dirty();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_dict(
        &self,
        import_id: String,
        src_path: String,
        format: DictImportFormat,
        dst_shard_path: String,
        source_flags: u32,
        allowed_flows: u32,
        progress_cb: Option<Box<dyn ImportProgressCallback>>,
    ) -> Result<ShardInfo, ImeCoreError> {
        let token = {
            let mut st = self.state.lock().unwrap();
            let tok = st
                .import_cancels
                .entry(import_id.clone())
                .or_default()
                .clone();
            if tok.is_cancelled() {
                st.import_cancels.remove(&import_id);
                return Err(ImeCoreError::ImportCancelled);
            }
            tok
        };

        let cb_ref = progress_cb.as_deref();
        let res = import_dict_to_tnshd(
            Path::new(&src_path),
            format,
            Path::new(&dst_shard_path),
            source_flags,
            allowed_flows,
            ImportLimits::default(),
            Some(&token),
            cb_ref,
        );

        {
            let mut st = self.state.lock().unwrap();
            st.import_cancels.remove(&import_id);
        }

        let _info = res?;
        self.mount_shard(dst_shard_path, source_flags, allowed_flows)
    }

    pub fn cancel_dict_import(&self, import_id: String) {
        let mut st = self.state.lock().unwrap();
        let tok = st
            .import_cancels
            .entry(import_id)
            .or_default();
        tok.cancel();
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
        self.state.lock().unwrap().learning.list_unigrams(offset, limit)
    }

    pub fn list_user_bigrams(&self, offset: u32, limit: u32) -> UserEntryPage {
        self.state.lock().unwrap().learning.list_bigrams(offset, limit)
    }

    pub fn list_staging_words(&self, offset: u32, limit: u32) -> UserEntryPage {
        self.state.lock().unwrap().learning.list_staging(offset, limit)
    }

    pub fn add_manual_user_word(&self, word: String, code: Option<String>) -> bool {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        let added = st.learning.add_manual_word(word, code);
        if added {
            st.personal_dirty = true;
            let _ = st.persist_personal_if_dirty();
        }
        added
    }

    pub fn delete_user_unigram(&self, word: String) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.delete_unigram(&word);
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
    }

    pub fn delete_user_bigram(&self, bigram_key: String) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.delete_bigram(&bigram_key);
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
    }

    pub fn delete_staging_word(&self, word: String) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.delete_staging(&word);
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
    }

    pub fn clear_staging_pool(&self) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.clear_staging();
        st.personal_dirty = true;
        let _ = st.persist_personal_if_dirty();
    }

    pub fn reset_all_learning(&self) {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.learning.clear_all();
        st.touch_model.clear_calibration();
        st.personal_dirty = true;
        st.touch_dirty = true;
        let _ = st.persist_personal_if_dirty();
        let _ = st.persist_touch_if_dirty();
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
        let touch_calib_json = if st.touch_model.has_calibration() {
            st.touch_model.to_calibration_json().ok()
        } else {
            None
        };
        let imported_ext_words = collect_deduped_ext_words(&st.overlay);
        Ok(Arc::new(ExportSnapshotHandle {
            snapshot_ts_ms: ts,
            learning_snapshot: st.learning.clone(),
            imported_ext_words,
            touch_calib_json,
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
        let kdf_params = self.state.lock().unwrap().backup_kdf_params;
        let db_json = snapshot
            .learning_snapshot
            .to_snapshot_json_with_ext(snapshot.imported_ext_words.clone())
            .map_err(|_| ImeCoreError::BackupFormatInvalid)?;
        let sealed = seal_tnbak(
            &passphrase,
            &db_json,
            &phrases_json,
            snapshot.touch_calib_json.as_deref(),
            snapshot.snapshot_ts_ms,
            kdf_params,
        )?;
        atomic_write_file(Path::new(&dst_path), &sealed)
    }

    pub fn prepare_restore_tnbak(
        &self,
        restore_id: String,
        src_path: String,
        passphrase: String,
        mode: RestoreMode,
        import_touch_calib: bool,
    ) -> Result<RestoreStageResult, ImeCoreError> {
        if passphrase.is_empty() {
            return Err(ImeCoreError::BackupCryptoFailed);
        }
        let raw = std::fs::read(&src_path).map_err(|_| ImeCoreError::IoError)?;
        let decrypted = open_tnbak(&raw, &passphrase)?;
        let incoming_snap: crate::user_dict::UserDictSnapshot =
            serde_json::from_str(&decrypted.rust_personal_db_json)
                .map_err(|_| ImeCoreError::BackupFormatInvalid)?;
        if incoming_snap.schema_version != 1 {
            return Err(ImeCoreError::BackupFormatInvalid);
        }
        let incoming_ext_words = incoming_snap.imported_ext_words.clone();
        let incoming = UserDict::from_snapshot(incoming_snap);

        let mut st = self.state.lock().unwrap();
        let rust_gen = st.next_gen;
        st.next_gen = st.next_gen.saturating_add(1);

        let mut staged_dict = match mode {
            RestoreMode::Merge => {
                let mut merged = st.learning.clone();
                merged.merge_from(&incoming);
                merged
            }
            RestoreMode::Overwrite => incoming,
        };
        staged_dict.rust_gen = rust_gen;
        let staged_db_json = staged_dict
            .to_snapshot_json()
            .map_err(|_| ImeCoreError::RestoreStageFailed)?;

        let staged_file = StagedRestoreFile {
            restore_id: restore_id.clone(),
            rust_gen,
            schema_version: decrypted.schema_version,
            mode: restore_mode_label(mode).to_string(),
            import_touch_calib,
            rust_personal_db_json: staged_db_json,
            pending_phrases_json: decrypted.phrases_json.clone(),
            touch_calib_json: if import_touch_calib {
                decrypted.touch_calib_json
            } else {
                None
            },
            imported_ext_words: incoming_ext_words,
        };
        let stage_path = staging_file_path(&st.data_dir, &restore_id);
        let stage_bytes =
            serde_json::to_vec(&staged_file).map_err(|_| ImeCoreError::RestoreStageFailed)?;
        atomic_write_file(&stage_path, &stage_bytes)
            .map_err(|_| ImeCoreError::RestoreStageFailed)?;

        st.staged_restores
            .insert(restore_id.clone(), (rust_gen, stage_path));

        Ok(RestoreStageResult {
            restore_id,
            rust_gen,
            pending_phrases_json: decrypted.phrases_json,
            schema_version: decrypted.schema_version,
        })
    }

    pub fn activate_restore_generation(
        &self,
        restore_id: String,
        rust_gen: u64,
    ) -> Result<(), ImeCoreError> {
        let _io_guard = self.async_persist.io_lock.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        // Case A: in-memory staged restore (preserve wrong-gen rejection)
        let stage_path = if let Some((staged_gen, path)) = st.staged_restores.remove(&restore_id) {
            if staged_gen != rust_gen {
                let _ = std::fs::remove_file(&path);
                return Err(ImeCoreError::RestoreStageFailed);
            }
            path
        } else if !st.data_dir.trim().is_empty()
            && staging_file_path(&st.data_dir, &restore_id).is_file()
        {
            // Case B: disk staging file (e.g. cold-start recovery activation)
            staging_file_path(&st.data_dir, &restore_id)
        } else if st.learning.rust_gen == rust_gen
            && st.learning.active_restore_id.as_deref() == Some(restore_id.as_str())
        {
            // Case C: idempotent repeat activation
            return Ok(());
        } else {
            // Case D: not found
            return Err(ImeCoreError::RestoreStageFailed);
        };

        let raw = std::fs::read(&stage_path).map_err(|_| ImeCoreError::RestoreStageFailed)?;
        let staged_file: StagedRestoreFile =
            serde_json::from_slice(&raw).map_err(|_| ImeCoreError::RestoreStageFailed)?;
        if staged_file.restore_id != restore_id || staged_file.rust_gen != rust_gen {
            return Err(ImeCoreError::RestoreStageFailed);
        }
        let mut new_dict = UserDict::from_snapshot_json(&staged_file.rust_personal_db_json)
            .map_err(|_| ImeCoreError::RestoreStageFailed)?;
        new_dict.rust_gen = rust_gen;
        new_dict.active_restore_id = Some(restore_id);

        let candidate_touch = if staged_file.import_touch_calib {
            staged_file.touch_calib_json.as_ref().and_then(|tc_json| {
                let overwrite = staged_file.mode == "overwrite";
                let mut cloned = st.touch_model.clone();
                if cloned.import_calibration_json(tc_json, overwrite).is_ok() {
                    Some(cloned)
                } else {
                    None
                }
            })
        } else {
            None
        };
        // Persist touch_calib FIRST so user_dict.rust_gen acts as the durable commit marker.
        if let Some(ref tc) = candidate_touch {
            save_touch_calib(&st.data_dir, tc).map_err(|_| ImeCoreError::RestoreStageFailed)?;
        }
        save_user_dict(&st.data_dir, &new_dict).map_err(|_| ImeCoreError::RestoreStageFailed)?;

        st.learning = new_dict;
        st.personal_dirty = false;
        if let Some(tc) = candidate_touch {
            st.touch_model = tc;
            st.touch_dirty = false;
        }
        st.next_gen = st.next_gen.max(rust_gen.saturating_add(1));

        // Consolidate imported external personal dictionary entries into a single shard (`ext_merged_personal.tnshd1`)
        // so migrating a `.tnbak` restores all learned + imported personal dictionaries in one pass.
        let is_overwrite = staged_file.mode == "overwrite";
        if (!staged_file.imported_ext_words.is_empty() || is_overwrite) && !st.data_dir.trim().is_empty() {
            let existing_ext_ids: Vec<String> = st
                .shards
                .values()
                .filter(|s| is_user_imported_ext_shard(&s.shard_id, s.source_flags))
                .map(|s| s.shard_id.clone())
                .collect();

            let mut merged_ext: std::collections::BTreeMap<(String, String), crate::binary_format::TnshdEntry> =
                std::collections::BTreeMap::new();
            if !is_overwrite {
                for e in collect_deduped_ext_words(&st.overlay) {
                    merged_ext.insert(
                        (e.word.clone(), e.code.clone()),
                        crate::binary_format::TnshdEntry {
                            code: e.code,
                            word: e.word,
                            freq_score_ln: e.freq_score_ln,
                            source_flags: e.source_flags,
                            allowed_flows: e.allowed_flows,
                        },
                    );
                }
            }
            for e in &staged_file.imported_ext_words {
                if e.word.is_empty() || e.code.is_empty() || e.code.len() % 2 != 0 {
                    continue;
                }
                let sf = e.source_flags | SOURCE_EXT;
                let af = crate::overlay_trie::sanitize_entry_flows(sf, e.allowed_flows);
                let key = (e.word.clone(), e.code.clone());
                match merged_ext.get_mut(&key) {
                    Some(cur) => {
                        if e.freq_score_ln > cur.freq_score_ln {
                            cur.freq_score_ln = e.freq_score_ln;
                        }
                        cur.source_flags |= sf;
                        cur.allowed_flows = crate::overlay_trie::sanitize_entry_flows(
                            cur.source_flags,
                            cur.allowed_flows & af,
                        );
                    }
                    None => {
                        merged_ext.insert(
                            key,
                            crate::binary_format::TnshdEntry {
                                code: e.code.clone(),
                                word: e.word.clone(),
                                freq_score_ln: e.freq_score_ln,
                                source_flags: sf,
                                allowed_flows: af,
                            },
                        );
                    }
                }
            }

            let shards_dir = existing_ext_ids
                .first()
                .and_then(|id| Path::new(id).parent().map(Path::to_path_buf))
                .unwrap_or_else(|| {
                    Path::new(&st.data_dir)
                        .parent()
                        .unwrap_or_else(|| Path::new(&st.data_dir))
                        .join("shards")
                });
            let merged_path = shards_dir.join(MERGED_PERSONAL_SHARD_FILENAME);
            let merged_id = merged_path.to_string_lossy().into_owned();

            // Unmount old individual ext_* shards and remove their files after writing consolidated shard.
            if merged_ext.is_empty() {
                if is_overwrite {
                    for old_id in &existing_ext_ids {
                        st.shards.remove(old_id);
                        st.overlay.unmount_shard(old_id);
                        let p = Path::new(old_id);
                        if p.is_file() {
                            let _ = std::fs::remove_file(p);
                        }
                    }
                    st.shards_dirty = true;
                    let _ = st.persist_shards_if_dirty();
                }
            } else {
                let mut entries: Vec<crate::binary_format::TnshdEntry> =
                    merged_ext.into_values().collect();
                entries.sort_by(|a, b| a.code.as_bytes().cmp(b.code.as_bytes()));
                let word_count = entries.len() as u32;
                let tnshd = crate::binary_format::TnshdFile {
                    common: crate::binary_format::CommonHeader {
                        magic: crate::binary_format::MAGIC_TNSHD1.into(),
                        format_version: crate::binary_format::FORMAT_VERSION_V1,
                        header_size: crate::binary_format::TNSHD1_HEADER_SIZE as u32,
                        flags: 0,
                        payload_size: 0,
                        xiaohe_table_sha256: crate::xiaohe_table::xiaohe_table_sha256(),
                    },
                    default_source_flags: SOURCE_EXT,
                    default_allowed_flows: FLOW_ALL,
                    shard_id_hash: 0,
                    entries,
                };
                if let Ok(encoded) = tnshd.encode() {
                    if let Some(parent) = merged_path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    if atomic_write_file(&merged_path, &encoded).is_ok() {
                        if let Ok(new_shard) = OverlayShard::from_bytes(
                            merged_id.clone(),
                            merged_id.clone(),
                            &encoded,
                            Some(SOURCE_EXT),
                            Some(FLOW_ALL),
                        ) {
                            for old_id in &existing_ext_ids {
                                if old_id != &merged_id {
                                    st.shards.remove(old_id);
                                    st.overlay.unmount_shard(old_id);
                                    let p = Path::new(old_id);
                                    if p.is_file() {
                                        let _ = std::fs::remove_file(p);
                                    }
                                }
                            }
                            st.overlay.mount_shard(new_shard);
                            st.shards.insert(
                                merged_id.clone(),
                                ShardInfo {
                                    shard_id: merged_id.clone(),
                                    display_name: merged_id,
                                    source_flags: SOURCE_EXT,
                                    allowed_flows: FLOW_ALL,
                                    word_count,
                                    enabled: true,
                                },
                            );
                            st.shards_dirty = true;
                            let _ = st.persist_shards_if_dirty();
                        }
                    }
                }
            }
        }

        let _ = std::fs::remove_file(&stage_path);
        Ok(())
    }

    pub fn discard_restore_staging(&self, restore_id: String) {
        let mut st = self.state.lock().unwrap();
        if let Some((_, stage_path)) = st.staged_restores.remove(&restore_id) {
            let _ = std::fs::remove_file(stage_path);
        }
        if !st.data_dir.trim().is_empty() {
            let disk_path = staging_file_path(&st.data_dir, &restore_id);
            if disk_path.is_file() {
                let _ = std::fs::remove_file(disk_path);
            }
        }
    }
}

impl Drop for TypeNeoCore {
    fn drop(&mut self) {
        self.async_rerank.shutdown();
        self.async_persist.shutdown_and_flush(&self.state);
    }
}

// ==================== EngineSession ====================

const COMPOUND_BURST_MAX_GAP_MS: u64 = 8_000;
const COMPOUND_GLUE_CHARS: &[char] = &[
    '我', '你', '他', '她', '它', '的', '了', '吗', '呢', '吧',
    '啊', '哦', '呀', '嘛', '着', '过', '在', '是', '不', '没',
    '把', '被', '给', '让', '就', '都', '也', '还', '很', '太',
];

fn is_cjk_hanzi(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}')
}

fn is_pure_hanzi_with_valid_code(text: &str, code: &str) -> bool {
    if text.is_empty() || !text.chars().all(is_cjk_hanzi) {
        return false;
    }
    let char_len = text.chars().count();
    code.len() == char_len * 2 && code.bytes().all(|b| b.is_ascii_lowercase())
}

fn contains_compound_glue_char(text: &str) -> bool {
    text.chars().any(|ch| COMPOUND_GLUE_CHARS.contains(&ch))
}

#[derive(Debug, Clone)]
struct ChainPiece {
    commit_id: u64,
    text: String,
    code: String,
    char_len: usize,
    source_flags: u32,
    allowed_flows: u32,
    written_range: Option<Utf16Range>,
    committed_ts_ms: u64,
}

fn synthesize_compound_masks(pieces: &[ChainPiece]) -> (u32, u32) {
    if pieces.is_empty() {
        return (SOURCE_USER, FLOW_LOCAL_DECODE);
    }
    let mut sf = SOURCE_USER;
    let mut af = FLOW_ALL;
    for p in pieces {
        // Strip SOURCE_CORE and SOURCE_EXT so synthesized phrases remain strictly SOURCE_USER
        // while preserving privacy-sensitive source flags and intersecting allowed_flows.
        sf |= p.source_flags & (SOURCE_CONTACTS | SOURCE_APPS);
        af &= p.allowed_flows;
    }
    if sf & SOURCE_CONTACTS != 0 {
        af &= FLOW_LOCAL_DECODE;
    }
    (sf, af)
}

const TOPIC_CACHE_CAPACITY: usize = 16;
const TOPIC_BONUS_COMMITTED_FRESH: f64 = 1.10;
const TOPIC_BONUS_COMMITTED_MID: f64 = 0.85;
const TOPIC_BONUS_COMMITTED_OLD: f64 = 0.60;
const TOPIC_BONUS_CONTEXT_SEED: f64 = 0.80;

fn is_topic_stopword(w: &str) -> bool {
    let char_count = w.chars().count();
    if !(2..=6).contains(&char_count) || !w.chars().all(is_cjk_ideograph) {
        return true;
    }
    matches!(
        w,
        "我们" | "你们" | "他们" | "她们" | "它们"
            | "这个" | "那个" | "这些" | "那些"
            | "一个" | "一些" | "一下"
            | "可以" | "没有" | "不是" | "就是"
            | "已经" | "因为" | "所以" | "如果" | "但是"
            | "还是" | "或者" | "而且"
            | "什么" | "怎么" | "为什么"
            | "今天" | "明天" | "昨天" | "现在" | "时候"
            | "自己" | "大家" | "知道" | "觉得"
            | "应该" | "需要" | "可能" | "非常" | "比较"
            | "真的" | "这样" | "那样" | "这里" | "那里"
            | "然后" | "其实" | "不过" | "虽然"
    )
}

#[derive(Debug, Default)]
struct SessionTopicCache {
    /// `(word, from_commit)` with most recent entry at front.
    entries: VecDeque<(String, bool)>,
    /// Words explicitly backspaced/rolled back in this session.
    suppressed: HashSet<String>,
    last_seeded_context: String,
}

impl SessionTopicCache {
    fn record_committed(&mut self, word: &str) {
        if is_topic_stopword(word) {
            return;
        }
        self.suppressed.remove(word);
        self.entries.retain(|(w, _)| w != word);
        self.entries.push_front((word.to_string(), true));
        while self.entries.len() > TOPIC_CACHE_CAPACITY {
            self.entries.pop_back();
        }
    }

    fn seed_from_context(&mut self, ctx: &str, overlay: &OverlayTrie) -> bool {
        if ctx == self.last_seeded_context {
            return false;
        }
        self.last_seeded_context = ctx.to_string();
        let trimmed = ctx.trim();
        if trimmed.is_empty() {
            return false;
        }
        let chars: Vec<char> = trimmed.chars().collect();
        let start = chars.len().saturating_sub(48);
        let tail = &chars[start..];

        // Scan pure-Hanzi runs allowing overlapping positions (advancing by 1) so an incidental
        // overlapping core word never swallows a real topic word; keep the rightmost matches first.
        let mut found: Vec<String> = Vec::new();
        let mut i = 0;
        while i < tail.len() {
            if !is_cjk_ideograph(tail[i]) {
                i += 1;
                continue;
            }
            let run_start = i;
            while i < tail.len() && is_cjk_ideograph(tail[i]) {
                i += 1;
            }
            let run = &tail[run_start..i];
            for pos in 0..run.len() {
                for len in [4usize, 3usize, 2usize] {
                    if pos + len > run.len() {
                        continue;
                    }
                    let word: String = run[pos..pos + len].iter().collect();
                    if overlay.core().word_id_for_text(&word).is_some()
                        && !is_topic_stopword(&word)
                        && !self.suppressed.contains(&word)
                    {
                        found.push(word);
                        break;
                    }
                }
            }
        }
        let mut added = false;
        for word in found.into_iter().rev() {
            if self.entries.iter().any(|(w, _)| w == &word) {
                continue;
            }
            self.entries.push_back((word, false));
            added = true;
            if self.entries.len() >= TOPIC_CACHE_CAPACITY {
                break;
            }
        }
        while self.entries.len() > TOPIC_CACHE_CAPACITY {
            self.entries.pop_back();
        }
        added
    }

    fn evict_and_suppress(&mut self, word: &str) {
        if word.chars().count() < 2 {
            return;
        }
        self.entries.retain(|(w, _)| w != word);
        self.suppressed.insert(word.to_string());
    }

    fn bonus_ln(&self, word: &str, base_user_freq: f64) -> f64 {
        if base_user_freq >= 2.0 || self.suppressed.contains(word) {
            return 0.0;
        }
        let Some((idx, (_, from_commit))) = self
            .entries
            .iter()
            .enumerate()
            .find(|(_, (w, _))| w == word)
        else {
            return 0.0;
        };
        let raw = if *from_commit {
            if idx < 6 {
                TOPIC_BONUS_COMMITTED_FRESH
            } else if idx < 12 {
                TOPIC_BONUS_COMMITTED_MID
            } else {
                TOPIC_BONUS_COMMITTED_OLD
            }
        } else {
            TOPIC_BONUS_CONTEXT_SEED
        };
        if base_user_freq > 0.0 {
            raw * 0.5
        } else {
            raw
        }
    }
}

struct SessionPersonalLookup<'a> {
    base: &'a UserDict,
    volatile: &'a [(String, String, u32, u32)], // (text, code, source_flags, allowed_flows)
    topic: Option<&'a SessionTopicCache>,
}

impl<'a> PersonalLookup for SessionPersonalLookup<'a> {
    fn unigram_freq(&self, word: &str) -> f64 {
        let base_f = self.base.unigram_freq(word);
        if base_f > 0.0 {
            return base_f;
        }
        if self.volatile.iter().any(|(w, _, _, _)| w == word) {
            1.0
        } else {
            0.0
        }
    }

    fn bigram_freq(&self, prev: &str, curr: &str) -> f64 {
        self.base.bigram_freq(prev, curr)
    }

    fn penalty_count(&self, word: &str) -> f64 {
        self.base.penalty_count(word)
    }

    fn user_words_for_code(&self, code: &str) -> Vec<(String, f32, u32, u32)> {
        let mut out = self.base.user_words_for_code(code);
        for (text, c, sf, af) in self.volatile {
            if c == code && !out.iter().any(|(existing, _, _, _)| existing == text) {
                out.push((text.clone(), 0.0, *sf, *af));
            }
        }
        out
    }

    fn has_user_prefix(&self, prefix: &str) -> bool {
        self.base.has_user_prefix(prefix)
            || self.volatile.iter().any(|(_, c, _, _)| c.starts_with(prefix))
    }

    fn topic_bonus_ln(&self, word: &str) -> f64 {
        match self.topic {
            Some(cache) => cache.bonus_ln(word, self.unigram_freq(word)),
            None => 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct SnapshotState {
    keys: Vec<KeyInput>,
    locked_syllables: BTreeMap<u32, String>,
    pinned_chars: BTreeMap<u32, String>,
}

struct SessionInner {
    target: InputTarget,
    session_id: u64,
    config: SessionConfig,
    rerank_callback: Option<Arc<dyn RerankCallback>>,
    keys: Vec<KeyInput>,
    locked_syllables: BTreeMap<u32, String>,
    pinned_chars: BTreeMap<u32, String>,
    prev_word: Option<String>,
    last_context_before: Option<String>,
    input_rev: u64,
    next_batch_id: u64,
    next_snapshot_id: u64,
    next_commit_id: u64,
    recent_batches: Vec<CandidateBatch>,
    recent_breakdowns: HashMap<u64, HashMap<u64, ScoreBreakdown>>,
    snapshots: HashMap<u64, SnapshotState>,
    rollback: RollbackQueue,
    active_partial_chain: Vec<ChainPiece>,
    recent_single_char_burst: Vec<ChainPiece>,
    last_even_decode_keys_len: usize,
    last_even_decode_scene_version: u64,
    last_even_decode_batch: Option<CandidateBatch>,
    last_even_decode_breakdowns: Option<HashMap<u64, ScoreBreakdown>>,
    topic_cache: SessionTopicCache,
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
            last_context_before: None,
            input_rev: 0,
            next_batch_id: 1,
            next_snapshot_id: 1,
            next_commit_id: 1,
            recent_batches: Vec::new(),
            recent_breakdowns: HashMap::new(),
            snapshots: HashMap::new(),
            rollback: RollbackQueue::new(),
            active_partial_chain: Vec::new(),
            recent_single_char_burst: Vec::new(),
            last_even_decode_keys_len: 0,
            last_even_decode_scene_version: 0,
            last_even_decode_batch: None,
            last_even_decode_breakdowns: None,
            topic_cache: SessionTopicCache::default(),
        }
    }

    fn invalidate_even_decode_cache(&mut self) {
        self.last_even_decode_keys_len = 0;
        self.last_even_decode_scene_version = 0;
        self.last_even_decode_batch = None;
        self.last_even_decode_breakdowns = None;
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
            let next = if pw.is_empty() { None } else { Some(pw) };
            if self.prev_word != next {
                self.prev_word = next;
                self.invalidate_even_decode_cache();
            }
        }
    }

    fn update_last_context_before(&mut self, context_before: Option<&str>) {
        if let Some(ctx) = context_before {
            if !ctx.trim().is_empty() {
                self.last_context_before = Some(ctx.to_string());
            }
        }
    }

    fn decode(&mut self, st: &mut CoreState) -> CandidateBatch {
        self.input_rev += 1;
        let batch_id = self.next_batch_id;
        self.next_batch_id += 1;

        // Odd-tail fast path: appending 1 unpaired key (>= 3 keys total) cannot change the
        // completed Chinese syllable lattice (keys[0..len-1]). Reuse the cached even batch
        // and only refresh the lightweight TNENW1 English whitelist branch (< 0.1 ms!).
        if self.keys.len() >= 3
            && self.keys.len() % 2 == 1
            && self.last_even_decode_keys_len == self.keys.len() - 1
            && self.last_even_decode_scene_version == st.overlay.scene_version()
            && crate::decoder::detect_repeated_h_keys(self.config.layout_id, &self.keys).is_none()
        {
            if let (Some(prev_batch), Some(prev_breakdowns)) = (
                self.last_even_decode_batch.as_ref(),
                self.last_even_decode_breakdowns.as_ref(),
            ) {
                let mut items: Vec<CandidateItem> = prev_batch
                    .items
                    .iter()
                    .filter(|c| !c.is_en_whitelist)
                    .cloned()
                    .collect();
                let mut next_cand_id = items
                    .iter()
                    .map(|c| c.candidate_id)
                    .max()
                    .unwrap_or(0)
                    + 1;
                crate::decoder::apply_en_whitelist_items(
                    &self.config,
                    &self.keys,
                    &st.overlay,
                    &mut items,
                    &mut next_cand_id,
                );
                let mut breakdowns = prev_breakdowns.clone();
                let mut active_display_path = prev_batch.active_display_path.clone();
                let mut default_candidate_id = prev_batch.default_candidate_id;
                let allow_topic = self.config.allow_personal_rank
                    && self.config.allow_learn
                    && (self.config.readable_source_mask & SOURCE_USER) != 0;
                let volatile_compounds = if allow_topic {
                    self.rollback.active_direct_compounds()
                } else {
                    Vec::new()
                };
                let personal_view = SessionPersonalLookup {
                    base: &st.learning,
                    volatile: &volatile_compounds,
                    topic: if allow_topic { Some(&self.topic_cache) } else { None },
                };
                let num_slots = self.keys.len() / 2;
                let max_cap = if !self.locked_syllables.is_empty() {
                    crate::decoder::MAX_LOCKED_CANDIDATES
                } else if num_slots == 2 {
                    crate::decoder::MAX_TWO_SYLLABLE_CANDIDATES
                } else {
                    crate::decoder::MAX_CANDIDATES
                };
                crate::decoder::apply_odd_tail_initial_lookahead(
                    &self.keys,
                    &self.config,
                    &self.locked_syllables,
                    &self.pinned_chars,
                    self.prev_word.as_deref(),
                    &st.overlay,
                    &st.lm,
                    &st.touch_model,
                    &personal_view,
                    &st.scoring_weights,
                    &mut items,
                    &mut breakdowns,
                    &mut next_cand_id,
                    &mut active_display_path,
                    &mut default_candidate_id,
                    max_cap,
                );
                let batch = CandidateBatch {
                    target: self.target,
                    session_id: self.session_id,
                    input_rev: self.input_rev,
                    batch_id,
                    is_reranked: false,
                    default_candidate_id,
                    items,
                    active_display_path,
                    has_odd_tail_key: true,
                    odd_tail_display: self.keys.last().map(|k| self.key_label(k)),
                };
                self.recent_breakdowns.insert(batch_id, breakdowns);
                self.recent_batches.push(batch.clone());
                while self.recent_batches.len() > 2 {
                    let evicted = self.recent_batches.remove(0);
                    self.recent_breakdowns.remove(&evicted.batch_id);
                }
                return batch;
            }
        }

        let fuzzy_cfg = st.fuzzy_cache.current();
        let allow_topic = self.config.allow_personal_rank
            && self.config.allow_learn
            && (self.config.readable_source_mask & SOURCE_USER) != 0;
        let volatile_compounds = if allow_topic {
            self.rollback.active_direct_compounds()
        } else {
            Vec::new()
        };
        let personal_view = SessionPersonalLookup {
            base: &st.learning,
            volatile: &volatile_compounds,
            topic: if allow_topic { Some(&self.topic_cache) } else { None },
        };

        let out = decode_beam_with_fuzzy(
            &self.keys,
            &self.config,
            &self.locked_syllables,
            &self.pinned_chars,
            self.prev_word.as_deref(),
            &st.overlay,
            &st.lm,
            &st.touch_model,
            &personal_view,
            &st.scoring_weights,
            &fuzzy_cfg,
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

        if self.keys.len() >= 2 && self.keys.len() % 2 == 0 {
            self.last_even_decode_keys_len = self.keys.len();
            self.last_even_decode_scene_version = st.overlay.scene_version();
            self.last_even_decode_batch = Some(batch.clone());
            self.last_even_decode_breakdowns = Some(out.breakdowns.clone());
        } else {
            self.invalidate_even_decode_cache();
        }

        self.recent_breakdowns.insert(batch_id, out.breakdowns);
        self.recent_batches.push(batch.clone());
        while self.recent_batches.len() > 2 {
            let evicted = self.recent_batches.remove(0);
            self.recent_breakdowns.remove(&evicted.batch_id);
        }
        batch
    }

    fn shift_constraints_after_consume(&mut self, consumed_keys: usize) {
        self.invalidate_even_decode_cache();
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
        learning: &mut UserDict,
        monotonic_ts_ms: u64,
        force_all: bool,
    ) -> bool {
        self.rollback
            .flush_matured(learning, self.config.allow_learn, monotonic_ts_ms, force_all)
    }

    fn maybe_enqueue_rerank(&self, st: &mut CoreState, batch: &CandidateBatch) -> Option<InputTarget> {
        if batch.has_odd_tail_key {
            st.rerank_scheduler.cancel_target(self.target);
            return None;
        }
        if self.config.allow_neural_rerank
            && st.rerank_scheduler.is_loaded()
            && !st.rerank_scheduler.is_paused_for_latency()
        {
            let max_prev_ctx = st.rerank_scheduler.max_prev_ctx_chars();
            let rerank_prev = if self.config.allow_personal_rank {
                richer_neural_context(
                    self.last_context_before.as_deref(),
                    self.prev_word.as_deref(),
                    max_prev_ctx,
                )
            } else {
                self.prev_word.clone()
            };
            st.rerank_scheduler.submit(RerankRequest {
                target: self.target,
                session_id: self.session_id,
                input_rev: batch.input_rev,
                prev_word: rerank_prev,
                first_pass_batch: batch.clone(),
                first_pass_breakdowns: self
                    .recent_breakdowns
                    .get(&batch.batch_id)
                    .cloned()
                    .unwrap_or_default(),
            });
            if self.rerank_callback.is_some() {
                return Some(self.target);
            }
        }
        None
    }
}

fn monotonic_ts_ms_of(key: &KeyInput) -> u64 {
    match key {
        KeyInput::SoftKeyTouch { monotonic_ts_ms, .. }
        | KeyInput::PhysicalKey { monotonic_ts_ms, .. } => *monotonic_ts_ms,
    }
}

pub struct EngineSession {
    core_state: Arc<Mutex<CoreState>>,
    async_rerank: Arc<AsyncRerankDispatcher>,
    async_persist: Arc<AsyncPersistWorker>,
    inner: Arc<Mutex<SessionInner>>,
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
        s.invalidate_even_decode_cache();
        if tightened {
            s.recent_batches.clear();
            s.recent_breakdowns.clear();
            s.input_rev += 1;
            st.rerank_scheduler.cancel_target(s.target);
        }
        if rank_tightened || mask_tightened {
            s.last_context_before = None;
        }
        if learn_tightened || mask_tightened || touch_tightened {
            s.rollback.cancel_unflushed_learning(
                &mut st.touch_model,
                learn_tightened || mask_tightened,
            );
            if learn_tightened || mask_tightened {
                s.active_partial_chain.clear();
                s.recent_single_char_burst.clear();
            }
        }
    }

    pub fn set_rerank_callback(&self, callback: Option<Box<dyn RerankCallback>>) {
        self.inner.lock().unwrap().rerank_callback = callback.map(Arc::from);
    }

    pub fn push_key(
        &self,
        key: KeyInput,
        context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let (batch, notify_target, schedule_persist) = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            let mut dirty = false;
            if monotonic_ts_ms_of(&key) > 0 {
                let ts = monotonic_ts_ms_of(&key);
                if s.flush_matured_locked(&mut st.learning, ts, false) {
                    st.personal_dirty = true;
                    dirty = true;
                }
            }
            s.update_last_context_before(context_before.as_deref());
            if s.config.allow_personal_rank
                && s.config.allow_learn
                && (s.config.readable_source_mask & SOURCE_USER) != 0
            {
                if let Some(ctx) = context_before.as_deref() {
                    if s.topic_cache.seed_from_context(ctx, &st.overlay) {
                        s.invalidate_even_decode_cache();
                    }
                }
            }
            s.sync_prev_word(prev_word);
            s.keys.push(key);
            let batch = s.decode(&mut st);
            let notify_target = s.maybe_enqueue_rerank(&mut st, &batch);
            (batch, notify_target, dirty)
        };
        if schedule_persist {
            self.async_persist.schedule();
        }
        if let Some(target) = notify_target {
            self.async_rerank
                .notify(target, Arc::downgrade(&self.inner), rerank_debounce_ms_for_batch(&batch));
        } else if batch.has_odd_tail_key {
            self.async_rerank.cancel(batch.target);
        }
        Ok(batch)
    }

    pub fn pop_key(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let (batch, notify_target) = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            s.sync_prev_word(prev_word);
            s.keys.pop();
            s.invalidate_even_decode_cache();
            if s.keys.is_empty() {
                s.active_partial_chain.clear();
                s.recent_single_char_burst.clear();
            }
            let slots = (s.keys.len() / 2) as u32;
            s.locked_syllables.retain(|&slot, _| slot < slots);
            s.pinned_chars.retain(|&slot, _| slot < slots);
            let batch = s.decode(&mut st);
            let notify_target = s.maybe_enqueue_rerank(&mut st, &batch);
            (batch, notify_target)
        };
        if let Some(target) = notify_target {
            self.async_rerank
                .notify(target, Arc::downgrade(&self.inner), rerank_debounce_ms_for_batch(&batch));
        } else if batch.has_odd_tail_key {
            self.async_rerank.cancel(batch.target);
        }
        Ok(batch)
    }

    pub fn redecode(
        &self,
        context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let has_context = context_before
            .as_deref()
            .map(|c| !c.trim().is_empty())
            .unwrap_or(false);

        if has_context {
            enum Stage1 {
                NormalDecode(CandidateBatch, Option<InputTarget>),
                AssociationEmpty(CandidateBatch),
                AssociationReady {
                    target: InputTarget,
                    session_id: u64,
                    expected_rev: u64,
                    ctx_tail: String,
                    candidates: Vec<crate::association::AssocCandidate>,
                    neural: Option<(Arc<crate::neural_rerank::CharLmOnnxBackend>, f64)>,
                },
            }

            let stage1 = {
                let mut st = self.core_state.lock().unwrap();
                let mut s = self.inner.lock().unwrap();
                s.update_last_context_before(context_before.as_deref());
                if s.config.allow_personal_rank
                    && s.config.allow_learn
                    && (s.config.readable_source_mask & SOURCE_USER) != 0
                {
                    if let Some(ctx) = context_before.as_deref() {
                        if s.topic_cache.seed_from_context(ctx, &st.overlay) {
                            s.invalidate_even_decode_cache();
                        }
                    }
                }
                s.sync_prev_word(prev_word);

                if !s.keys.is_empty() {
                    let batch = s.decode(&mut st);
                    let notify_target = s.maybe_enqueue_rerank(&mut st, &batch);
                    Stage1::NormalDecode(batch, notify_target)
                } else {
                    let ctx_str = context_before.as_deref().unwrap_or("");
                    let pool_opt =
                        if extract_hanzi_context_tail(ctx_str, MAX_CONTEXT_TAIL_CHARS).is_some() {
                            if st.association_index.is_none() {
                                let built = AssociationIndex::build(&st.overlay, &st.lm);
                                st.association_index = Some(built);
                            }
                            let idx = st.association_index.as_ref().unwrap();
                            let allow_topic = s.config.allow_personal_rank
                                && s.config.allow_learn
                                && (s.config.readable_source_mask & SOURCE_USER) != 0;
                            let topic_lookup = |word: &str, base_user_freq: f64| -> f64 {
                                s.topic_cache.bonus_ln(word, base_user_freq)
                            };
                            recall_association_pool_with_topic(
                                ctx_str,
                                s.prev_word.as_deref(),
                                &s.config,
                                idx,
                                &st.overlay,
                                &st.lm,
                                &st.learning,
                                &st.scoring_weights,
                                if allow_topic {
                                    Some(&topic_lookup)
                                } else {
                                    None
                                },
                            )
                        } else {
                            None
                        };
                    match pool_opt {
                        None => Stage1::AssociationEmpty(CandidateBatch {
                            target: s.target,
                            session_id: s.session_id,
                            input_rev: s.input_rev,
                            batch_id: 0,
                            is_reranked: false,
                            default_candidate_id: None,
                            items: Vec::new(),
                            active_display_path: Vec::new(),
                            has_odd_tail_key: false,
                            odd_tail_display: None,
                        }),
                        Some(mut pool) => {
                            let neural = if s.config.allow_neural_rerank {
                                st.rerank_scheduler.char_lm_backend()
                            } else {
                                None
                            };
                            if neural.is_some() {
                                pool.candidates =
                                    select_neural_pool(pool.candidates, MAX_NEURAL_POOL);
                            }
                            Stage1::AssociationReady {
                                target: s.target,
                                session_id: s.session_id,
                                expected_rev: s.input_rev,
                                ctx_tail: pool.ctx_tail,
                                candidates: pool.candidates,
                                neural,
                            }
                        }
                    }
                }
            };

            return match stage1 {
                Stage1::NormalDecode(batch, notify_target) => {
                    if let Some(target) = notify_target {
                        self.async_rerank
                            .notify(target, Arc::downgrade(&self.inner), rerank_debounce_ms_for_batch(&batch));
                    } else if batch.has_odd_tail_key {
                        self.async_rerank.cancel(batch.target);
                    }
                    Ok(batch)
                }
                Stage1::AssociationEmpty(empty) => Ok(empty),
                Stage1::AssociationReady {
                    target,
                    session_id,
                    expected_rev,
                    ctx_tail,
                    mut candidates,
                    neural,
                } => {
                    // Stage 2 (UNLOCKED): neural context scoring with latency guard
                    let mut used_neural = false;
                    if let Some((char_lm, guard_ms)) = neural {
                        if !candidates.is_empty() {
                            let texts: Vec<&str> =
                                candidates.iter().map(|c| c.text.as_str()).collect();
                            let t0 = std::time::Instant::now();
                            let score_res =
                                char_lm.score_candidates_masked(&texts, Some(&ctx_tail));
                            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if elapsed_ms <= guard_ms {
                                if let Ok(scores) = score_res {
                                    if scores.len() == candidates.len() {
                                        for (cand, neural_ln) in
                                            candidates.iter_mut().zip(scores)
                                        {
                                            if neural_ln.is_finite() {
                                                cand.final_score = blend_neural_association_score(
                                                    cand.base_score,
                                                    neural_ln,
                                                    cand.text.chars().count(),
                                                );
                                            }
                                        }
                                        used_neural = true;
                                    }
                                }
                            }
                        }
                    }

                    // Stage 3 (re-locked): stale-rev guard before mutating recent_batches
                    let mut s = self.inner.lock().unwrap();
                    if !s.keys.is_empty() || s.input_rev != expected_rev {
                        return Ok(CandidateBatch {
                            target,
                            session_id,
                            input_rev: expected_rev,
                            batch_id: 0,
                            is_reranked: false,
                            default_candidate_id: None,
                            items: Vec::new(),
                            active_display_path: Vec::new(),
                            has_odd_tail_key: false,
                            odd_tail_display: None,
                        });
                    }
                    let items = finalize_association_items(&candidates);
                    if items.is_empty() {
                        return Ok(CandidateBatch {
                            target,
                            session_id,
                            input_rev: expected_rev,
                            batch_id: 0,
                            is_reranked: false,
                            default_candidate_id: None,
                            items: Vec::new(),
                            active_display_path: Vec::new(),
                            has_odd_tail_key: false,
                            odd_tail_display: None,
                        });
                    }
                    let batch_id = s.next_batch_id;
                    s.next_batch_id += 1;
                    let batch = CandidateBatch {
                        target,
                        session_id,
                        input_rev: expected_rev,
                        batch_id,
                        is_reranked: used_neural,
                        default_candidate_id: None,
                        items,
                        active_display_path: Vec::new(),
                        has_odd_tail_key: false,
                        odd_tail_display: None,
                    };
                    s.recent_batches.push(batch.clone());
                    while s.recent_batches.len() > 2 {
                        let evicted = s.recent_batches.remove(0);
                        s.recent_breakdowns.remove(&evicted.batch_id);
                    }
                    Ok(batch)
                }
            };
        }

        let (batch, notify_target) = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            s.sync_prev_word(prev_word);
            let batch = s.decode(&mut st);
            let notify_target = s.maybe_enqueue_rerank(&mut st, &batch);
            (batch, notify_target)
        };
        if let Some(target) = notify_target {
            self.async_rerank
                .notify(target, Arc::downgrade(&self.inner), rerank_debounce_ms_for_batch(&batch));
        } else if batch.has_odd_tail_key {
            self.async_rerank.cancel(batch.target);
        }
        Ok(batch)
    }

    /// Executes the latest queued rerank request for this session's target (Last-Wins).
    pub fn run_pending_rerank(&self) -> Option<CandidateBatch> {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let next_bid = s.next_batch_id;
        let reranked = st.rerank_scheduler.execute_next(
            s.target,
            next_bid,
            s.rerank_callback.as_deref(),
        )?;
        if reranked.input_rev != s.input_rev {
            return None;
        }
        s.next_batch_id += 1;
        s.recent_batches.push(reranked.clone());
        while s.recent_batches.len() > 2 {
            let evicted = s.recent_batches.remove(0);
            s.recent_breakdowns.remove(&evicted.batch_id);
        }
        Some(reranked)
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
        let active_display_path = display_path_for_items(
            &items,
            default_candidate_id,
            &latest.active_display_path,
            s.keys.len() / 2,
        );
        let reranked = CandidateBatch {
            batch_id,
            is_reranked: true,
            default_candidate_id,
            active_display_path,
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
        let target = {
            let mut st = self.core_state.lock().unwrap();
            let s = self.inner.lock().unwrap();
            st.rerank_scheduler.cancel_target(s.target);
            s.target
        };
        self.async_rerank.cancel(target);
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
        s.invalidate_even_decode_cache();
        s.recent_batches.clear();
        s.recent_breakdowns.clear();
        s.active_partial_chain.clear();
        s.recent_single_char_burst.clear();
        s.input_rev += 1;
        id
    }

    pub fn restore_snapshot(
        &self,
        snapshot_id: u64,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        let snap = s
            .snapshots
            .remove(&snapshot_id)
            .ok_or(ImeCoreError::BatchNotFound)?;
        s.sync_prev_word(prev_word);
        s.keys = snap.keys;
        s.locked_syllables = snap.locked_syllables;
        s.pinned_chars = snap.pinned_chars;
        s.invalidate_even_decode_cache();
        Ok(s.decode(&mut st))
    }

    pub fn enumerate_valid_syllables(&self, slot: u32) -> Result<Vec<SyllableOption>, ImeCoreError> {
        let mut st = self.core_state.lock().unwrap();
        let fuzzy_cfg = st.fuzzy_cache.current();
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
        let raw_cands = enumerate_syllable_candidates_for_key_pair(s.config.layout_id, &k1, &k2);
        let mut best: BTreeMap<String, f64> = BTreeMap::new();
        for (code, raw_c1, raw_c2) in raw_cands {
            let lp = st.touch_model.touch_log_prob_f64(scene, k1_input, raw_c1)
                + st.touch_model.touch_log_prob_f64(scene, k2_input, raw_c2);
            let e = best.entry(code.clone()).or_insert(f64::NEG_INFINITY);
            if lp > *e {
                *e = lp;
            }
            if fuzzy_cfg.enabled {
                for alt in expand_fuzzy_syllables(&code, &fuzzy_cfg) {
                    let f_lp = lp + FUZZY_PENALTY_LN;
                    let ae = best.entry(alt).or_insert(f64::NEG_INFINITY);
                    if f_lp > *ae {
                        *ae = f_lp;
                    }
                }
            }
        }
        let mut out: Vec<SyllableOption> = best
            .into_iter()
            .map(|(code, lp)| {
                let disp = display_pinyin(&code).unwrap_or(&code).to_string();
                let is_locked = locked.as_deref() == Some(code.as_str());
                SyllableOption {
                    code,
                    display_pinyin: disp,
                    touch_log_prob: lp as f32,
                    is_locked,
                }
            })
            .collect();
        out.sort_by(|a, b| b.touch_log_prob.total_cmp(&a.touch_log_prob));
        Ok(out)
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
        let mut st = self.core_state.lock().unwrap();
        let fuzzy_cfg = st.fuzzy_cache.current();
        let mut s = self.inner.lock().unwrap();
        let start = (slot as usize) * 2;
        if start + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        let k1 = s.key_label(&s.keys[start]);
        let k2 = s.key_label(&s.keys[start + 1]);
        let mut valid_for_pair: Vec<String> = enumerate_syllable_candidates_for_key_pair(
            s.config.layout_id,
            &k1,
            &k2,
        )
        .into_iter()
        .map(|(c, _, _)| c)
        .collect();
        if fuzzy_cfg.enabled {
            let base = valid_for_pair.clone();
            for c in base {
                for alt in expand_fuzzy_syllables(&c, &fuzzy_cfg) {
                    if !valid_for_pair.contains(&alt) {
                        valid_for_pair.push(alt);
                    }
                }
            }
        }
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
        // Constrain `slot = lower` FIRST, then probe-decode jointly so all unlocked preceding
        // slots freeze to the optimal prefix reading consistent with the user's explicit lock.
        s.locked_syllables.insert(slot, lower);
        s.invalidate_even_decode_cache();
        if slot > 0 && (0..slot).any(|ps| !s.locked_syllables.contains_key(&ps)) {
            let allow_topic = s.config.allow_personal_rank
                && s.config.allow_learn
                && (s.config.readable_source_mask & SOURCE_USER) != 0;
            let volatile_compounds = if allow_topic {
                s.rollback.active_direct_compounds()
            } else {
                Vec::new()
            };
            let personal_view = SessionPersonalLookup {
                base: &st.learning,
                volatile: &volatile_compounds,
                topic: if allow_topic { Some(&s.topic_cache) } else { None },
            };
            let probe = decode_beam_with_fuzzy(
                &s.keys,
                &s.config,
                &s.locked_syllables,
                &s.pinned_chars,
                s.prev_word.as_deref(),
                &st.overlay,
                &st.lm,
                &st.touch_model,
                &personal_view,
                &st.scoring_weights,
                &fuzzy_cfg,
            );
            let probe_path: Option<Vec<String>> = probe
                .default_candidate_id
                .and_then(|id| probe.items.iter().find(|c| c.candidate_id == id))
                .or_else(|| probe.items.iter().find(|c| !c.is_en_whitelist))
                .map(|c| c.syllable_path.clone());
            let scene = crate::touch_model::TouchSceneKey {
                layout_id: s.config.layout_id,
                hand_mode: s.config.hand_mode,
                keyboard_width_px: s.config.keyboard_width_px,
            };
            for prev_slot in 0..slot {
                if s.locked_syllables.contains_key(&prev_slot) {
                    continue;
                }
                let p_start = (prev_slot as usize) * 2;
                let pk1 = &s.keys[p_start];
                let pk2 = &s.keys[p_start + 1];
                let raw_cands = enumerate_syllable_candidates_for_key_pair(
                    s.config.layout_id,
                    &s.key_label(pk1),
                    &s.key_label(pk2),
                );
                let mut best_prev_lp: BTreeMap<String, f64> = BTreeMap::new();
                for (c_code, raw_c1, raw_c2) in raw_cands {
                    let lp = st.touch_model.touch_log_prob_f64(scene, pk1, raw_c1)
                        + st.touch_model.touch_log_prob_f64(scene, pk2, raw_c2);
                    let entry = best_prev_lp
                        .entry(c_code.clone())
                        .or_insert(f64::NEG_INFINITY);
                    if lp > *entry {
                        *entry = lp;
                    }
                    if fuzzy_cfg.enabled {
                        for alt in expand_fuzzy_syllables(&c_code, &fuzzy_cfg) {
                            let f_lp = lp + FUZZY_PENALTY_LN;
                            let ae = best_prev_lp.entry(alt).or_insert(f64::NEG_INFINITY);
                            if f_lp > *ae {
                                *ae = f_lp;
                            }
                        }
                    }
                }
                let chosen = probe_path
                    .as_ref()
                    .and_then(|p| p.get(prev_slot as usize))
                    .map(|c| c.to_ascii_lowercase())
                    .filter(|c| best_prev_lp.contains_key(c))
                    .or_else(|| {
                        best_prev_lp
                            .into_iter()
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(code_k, _)| code_k)
                    });
                if let Some(code_to_lock) = chosen {
                    s.locked_syllables.insert(prev_slot, code_to_lock);
                }
            }
        }
        Ok(s.decode(&mut st))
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
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        if (slot as usize) * 2 + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        s.sync_prev_word(prev_word);
        s.pinned_chars.insert(slot, ch);
        s.invalidate_even_decode_cache();
        Ok(s.decode(&mut st))
    }

    pub fn clear_temp_filter(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.locked_syllables.clear();
        s.pinned_chars.clear();
        s.invalidate_even_decode_cache();
        Ok(s.decode(&mut st))
    }

    pub fn unlock_slot(
        &self,
        slot: u32,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        s.locked_syllables.retain(|&k, _| k < slot);
        s.pinned_chars.retain(|&k, _| k < slot);
        s.invalidate_even_decode_cache();
        Ok(s.decode(&mut st))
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
        let prev_before = s.prev_word.clone();

        s.rollback
            .insert_pending(commit_id, input_rev, batch_id, cand.clone(), prev_before);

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
        let schedule_persist = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            let scene = s.touch_scene();
            let allow_touch_stage = s.config.allow_learn && s.config.allow_touch_calib;
            let keys_snapshot = s.keys.clone();
            let rec = s
                .rollback
                .get_mut(commit_id)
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
        let remaining_keys_after = keys_snapshot.len().saturating_sub(consumed);
        let committed_text = rec.candidate.text.clone();
        let current_piece_opt = if result == WriteResult::Committed
            && !rec.segments.is_empty()
            && rec
                .segments
                .iter()
                .all(|cs| is_pure_hanzi_with_valid_code(&cs.seg.text, &cs.seg.code))
        {
            let mut text = String::new();
            let mut code = String::new();
            let mut sf = 0u32;
            let mut af = FLOW_ALL;
            for cs in &rec.segments {
                text.push_str(&cs.seg.text);
                code.push_str(&cs.seg.code);
                sf |= cs.seg.source_flags;
                af &= cs.seg.allowed_flows;
            }
            let char_len = text.chars().count();
            Some(ChainPiece {
                commit_id,
                text,
                code,
                char_len,
                source_flags: sf,
                allowed_flows: af,
                written_range,
                committed_ts_ms: monotonic_ts_ms,
            })
        } else {
            None
        };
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
            let topic_seg_texts: Vec<String> = rec.segments.iter().map(|cs| cs.seg.text.clone()).collect();
            let topic_full_text = committed_text.clone();
            let prev_before = s.prev_word.clone();
            s.rollback.push_committed(commit_id);
            if s.config.allow_personal_rank
                && s.config.allow_learn
                && (s.config.readable_source_mask & SOURCE_USER) != 0
            {
                for stxt in &topic_seg_texts {
                    s.topic_cache.record_committed(stxt);
                }
                s.topic_cache.record_committed(&topic_full_text);
            }
            s.prev_word = Some(committed_text);
            s.shift_constraints_after_consume(consumed);
            s.recent_batches.clear();
            s.recent_breakdowns.clear();
            s.input_rev += 1;
            if s.config.allow_learn {
                if remaining_keys_after > 0 {
                    // Partial commit within an active composing sequence.
                    s.recent_single_char_burst.clear();
                    if let Some(piece) = current_piece_opt {
                        s.active_partial_chain.push(piece);
                    } else {
                        s.active_partial_chain.clear();
                    }
                } else if !s.active_partial_chain.is_empty() {
                    // Composing buffer emptied at the end of a partial-commit chain.
                    let mut chain = std::mem::take(&mut s.active_partial_chain);
                    s.recent_single_char_burst.clear();
                    if let Some(piece) = current_piece_opt {
                        chain.push(piece);
                        let total_chars: usize = chain.iter().map(|p| p.char_len).sum();
                        let has_single_char = chain.iter().any(|p| p.char_len == 1);
                        if chain.len() >= 2
                            && (2..=5).contains(&total_chars)
                            && has_single_char
                        {
                            let full_text: String =
                                chain.iter().map(|p| p.text.as_str()).collect();
                            let full_code: String =
                                chain.iter().map(|p| p.code.as_str()).collect();
                            let already_in_core = st
                                .overlay
                                .core()
                                .lookup_exact(&full_code)
                                .iter()
                                .any(|e| e.text == full_text);
                            if !contains_compound_glue_char(&full_text)
                                && full_code.len() == total_chars * 2
                                && !already_in_core
                            {
                                let (sf, af) = synthesize_compound_masks(&chain);
                                let last_cid = chain.last().unwrap().commit_id;
                                let cids = chain.iter().map(|p| p.commit_id).collect();
                                s.rollback.record_pending_compound(PendingCompound {
                                    text: full_text,
                                    code: full_code,
                                    constituent_commit_ids: cids,
                                    last_commit_id: last_cid,
                                    committed_ts_ms: monotonic_ts_ms,
                                    source_flags: sf,
                                    allowed_flows: af,
                                    direct_promote: true,
                                    cancelled: false,
                                    flushed: false,
                                });
                            }
                        }
                    }
                } else {
                    // Standalone complete commit: never auto-learn multi-segment sentences;
                    // only track contiguous single-char bursts (2..=4 non-glue chars, staging >= 2x).
                    if let Some(piece) = current_piece_opt {
                        if piece.char_len == 1 && !contains_compound_glue_char(&piece.text) {
                            let is_contiguous = match s.recent_single_char_burst.last() {
                                None => false,
                                Some(prev) => {
                                    let within_gap = monotonic_ts_ms
                                        .saturating_sub(prev.committed_ts_ms)
                                        <= COMPOUND_BURST_MAX_GAP_MS;
                                    let adjacent = match (prev.written_range, piece.written_range) {
                                        (Some(pr), Some(cr)) => pr.end == cr.start,
                                        _ => prev_before.as_deref() == Some(prev.text.as_str()),
                                    };
                                    within_gap && adjacent
                                }
                            };
                            if !is_contiguous {
                                s.recent_single_char_burst.clear();
                            }
                            s.recent_single_char_burst.push(piece);
                            while s.recent_single_char_burst.len() > 4 {
                                s.recent_single_char_burst.remove(0);
                            }
                            let burst_len = s.recent_single_char_burst.len();
                            for k in 2..=burst_len {
                                let slice = &s.recent_single_char_burst[burst_len - k..];
                                let full_text: String =
                                    slice.iter().map(|p| p.text.as_str()).collect();
                                let full_code: String =
                                    slice.iter().map(|p| p.code.as_str()).collect();
                                let already_in_core = st
                                    .overlay
                                    .core()
                                    .lookup_exact(&full_code)
                                    .iter()
                                    .any(|e| e.text == full_text);
                                if full_code.len() == k * 2 && !already_in_core {
                                    let (sf, af) = synthesize_compound_masks(slice);
                                    let last_cid = slice.last().unwrap().commit_id;
                                    let cids = slice.iter().map(|p| p.commit_id).collect();
                                    s.rollback.record_pending_compound(PendingCompound {
                                        text: full_text,
                                        code: full_code,
                                        constituent_commit_ids: cids,
                                        last_commit_id: last_cid,
                                        committed_ts_ms: monotonic_ts_ms,
                                        source_flags: sf,
                                        allowed_flows: af,
                                        direct_promote: false,
                                        cancelled: false,
                                        flushed: false,
                                    });
                                }
                            }
                        } else {
                            s.recent_single_char_burst.clear();
                        }
                    } else {
                        s.recent_single_char_burst.clear();
                    }
                }
            } else {
                s.active_partial_chain.clear();
                s.recent_single_char_burst.clear();
            }
            // Automatically promote any matured (>=3s) prior commits into UserDict so repeated
            // words dynamically climb to the top during active typing without waiting for end_session.
            let mut need_persist = false;
            if s.config.allow_learn && monotonic_ts_ms > 0 {
                let wrote_personal = s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
                if wrote_personal {
                    st.personal_dirty = true;
                    need_persist = true;
                }
                if allow_touch_stage {
                    let folded = st.touch_model.flush_matured(monotonic_ts_ms, true);
                    if folded > 0 {
                        st.touch_dirty = true;
                        need_persist = true;
                    }
                }
            }
            need_persist
        } else {
            false
        }
        };
        if schedule_persist {
            self.async_persist.schedule();
        }
        Ok(())
    }

    pub fn reconcile_commit_range(
        &self,
        commit_id: u64,
        verified_range: Option<Utf16Range>,
        upgrade_prior_optimistic: bool,
        _monotonic_ts_ms: u64,
    ) {
        self.inner
            .lock()
            .unwrap()
            .rollback
            .reconcile_single(commit_id, verified_range, upgrade_prior_optimistic);
    }

    pub fn reconcile_commit_ranges_up_to(
        &self,
        up_to_commit_id: u64,
        verified_range: Option<Utf16Range>,
        _monotonic_ts_ms: u64,
    ) {
        self.inner
            .lock()
            .unwrap()
            .rollback
            .reconcile_up_to(up_to_commit_id, verified_range);
    }

    pub fn on_backspace_progress(
        &self,
        deleted_range: Utf16Range,
        is_contiguous_suffix_from_tail: bool,
        monotonic_ts_ms: u64,
    ) -> BackspaceOutcome {
        let (outcome, schedule_persist) = {
            let mut st = self.core_state.lock().unwrap();
            let st_ref = &mut *st;
            let mut s = self.inner.lock().unwrap();
            let allow_learn = s.config.allow_learn;
            let rolled_texts = s.rollback.texts_overlapping_range(deleted_range);
            let (outcome, restored_prev) = s.rollback.on_backspace_progress_with_policy(
                deleted_range,
                is_contiguous_suffix_from_tail,
                monotonic_ts_ms,
                &mut st_ref.learning,
                &mut st_ref.touch_model,
                allow_learn,
            );
            if outcome.rolled_back_words > 0 || outcome.penalized_any {
                for txt in rolled_texts {
                    s.topic_cache.evict_and_suppress(&txt);
                }
                s.invalidate_even_decode_cache();
            }
            let dirty = allow_learn && (outcome.penalized_any || outcome.rolled_back_words > 0);
            if dirty {
                st_ref.personal_dirty = true;
            }
            if let Some(pw) = restored_prev {
                s.prev_word = pw;
            }
            s.active_partial_chain.clear();
            s.recent_single_char_burst.clear();
            (outcome, dirty)
        };
        if schedule_persist {
            self.async_persist.schedule();
        }
        outcome
    }

    pub fn on_external_edit_or_insert(&self, affected_range: Utf16Range, _monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.rollback
            .on_external_edit_or_insert(affected_range, &mut st.touch_model);
        s.active_partial_chain.clear();
        s.recent_single_char_burst.clear();
    }

    pub fn abort_pending_rollbacks(&self) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.rollback.abort_all(&mut st.touch_model);
        s.active_partial_chain.clear();
        s.recent_single_char_burst.clear();
    }

    pub fn flush_matured_learning(&self, monotonic_ts_ms: u64) {
        let should_wake = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            let allow_learn = s.config.allow_learn;
            let allow_touch = allow_learn && s.config.allow_touch_calib;
            let wrote_personal = s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
            if allow_learn {
                let folded_touch = if allow_touch {
                    st.touch_model.flush_matured(monotonic_ts_ms, true)
                } else {
                    0
                };
                if wrote_personal {
                    st.personal_dirty = true;
                }
                if folded_touch > 0 {
                    st.touch_dirty = true;
                }
                st.personal_dirty || st.touch_dirty
            } else {
                false
            }
        };
        if should_wake {
            self.async_persist.wake_now();
        }
    }

    pub fn end_session(&self, monotonic_ts_ms: u64) {
        let should_wake = {
            let mut st = self.core_state.lock().unwrap();
            let mut s = self.inner.lock().unwrap();
            let allow_learn = s.config.allow_learn;
            let allow_touch = allow_learn && s.config.allow_touch_calib;
            let wrote_personal = s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
            let wake = if allow_learn {
                let folded_touch = if allow_touch {
                    st.touch_model.flush_matured(monotonic_ts_ms, true)
                } else {
                    0
                };
                if wrote_personal {
                    st.personal_dirty = true;
                }
                if folded_touch > 0 {
                    st.touch_dirty = true;
                }
                st.personal_dirty || st.touch_dirty
            } else {
                false
            };
            st.rerank_scheduler.cancel_target(s.target);
            s.keys.clear();
            s.locked_syllables.clear();
            s.pinned_chars.clear();
            s.invalidate_even_decode_cache();
            s.recent_batches.clear();
            s.recent_breakdowns.clear();
            s.active_partial_chain.clear();
            s.recent_single_char_burst.clear();
            wake
        };
        if should_wake {
            self.async_persist.wake_now();
        }
    }

    pub fn current_prev_word(&self) -> Option<String> {
        self.inner.lock().unwrap().prev_word.clone()
    }

    // Internal inspection helpers for unit tests
    #[cfg(test)]
    fn commit_confidence(&self, commit_id: u64) -> Option<RangeConfidence> {
        self.inner
            .lock()
            .unwrap()
            .rollback
            .get(commit_id)
            .map(|r| r.range_confidence)
    }

    #[cfg(test)]
    fn commit_result(&self, commit_id: u64) -> Option<WriteResult> {
        self.inner
            .lock()
            .unwrap()
            .rollback
            .get(commit_id)
            .and_then(|r| r.final_result)
    }
}

impl Drop for EngineSession {
    fn drop(&mut self) {
        let should_wake = if let Ok(mut st) = self.core_state.lock() {
            st.active_sessions = st.active_sessions.saturating_sub(1);
            if let Ok(s) = self.inner.lock() {
                s.config.allow_learn && (st.personal_dirty || st.touch_dirty)
            } else {
                false
            }
        } else {
            false
        };
        if should_wake {
            self.async_persist.wake_now();
        }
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
        TypeNeoCore::new("".into(), "manifest.json".into(), None).unwrap()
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
        assert!(!batch.items[0].is_en_whitelist);
        assert_eq!(batch.default_candidate_id, Some(batch.items[0].candidate_id));

        // Slot-2 pinning policy (`en_whitelist_slot2_policy`): for total_keys >= 3, top EN hit is pinned at index 1.
        assert_eq!(batch.items[1].text, "pdf");
        assert!(batch.items[1].is_en_whitelist);
        assert_eq!(batch.items[1].consumed_keys, KeyRange { start: 0, end: 3 });

        // Reranking MUST preserve Slot-2 EN whitelist strictly at index 1.
        let mut neural = HashMap::new();
        neural.insert(batch.items[0].candidate_id, -1.0);
        neural.insert(batch.items[2].candidate_id, 10.0);
        let reranked = s.apply_rerank_to_latest(&neural, 1.0).unwrap();
        assert!(!reranked.items[0].is_en_whitelist);
        assert_eq!(reranked.items[1].text, "pdf");
        assert!(reranked.items[1].is_en_whitelist);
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

        // IX-03: ZX BN GH odd-tail initial lookahead (Scheme B: high-confidence lookahead Top-1)
        s.push_key(soft("ZX", 0.5, 1), None, None).unwrap();
        s.push_key(soft("BN", 0.5, 2), None, None).unwrap();
        let b = s.push_key(soft("GH", 0.5, 3), None, None).unwrap();
        assert_eq!(b.items[0].text, "小河");
        assert_eq!(b.items[0].consumed_keys, KeyRange { start: 0, end: 3 });
        assert!(b.items.iter().any(|c| c.text == "小" && c.consumed_keys == KeyRange { start: 0, end: 2 }));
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
        let dir = unique_temp_dir("import_cancel");
        std::fs::create_dir_all(&dir).unwrap();
        let src_b = dir.join("b.txt");
        let dst_b = dir.join("b.tnshd1");
        std::fs::write(&src_b, "你好\tni hao\t10\n").unwrap();

        let core = make_core();
        core.cancel_dict_import("job-a".into());
        assert_eq!(
            core.import_dict("job-a".into(), "a.txt".into(), DictImportFormat::PlainTxt, "a.tnshd".into(), SOURCE_EXT, FLOW_ALL, None),
            Err(ImeCoreError::ImportCancelled)
        );
        // Unrelated job-b proceeds normally.
        assert!(
            core.import_dict(
                "job-b".into(),
                src_b.to_string_lossy().into_owned(),
                DictImportFormat::PlainTxt,
                dst_b.to_string_lossy().into_owned(),
                SOURCE_EXT,
                FLOW_ALL,
                None,
            )
            .is_ok()
        );
        let _ = std::fs::remove_dir_all(&dir);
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

        // Drop session/core before overwriting core.tndat1 (Windows forbids writes to open mmap regions).
        drop(s);
        drop(core);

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

        // Single key surfaces high-frequency quick characters and allows Space to commit items[0].
        let b_single = s.push_key(soft("L", 0.5, 1), None, None).unwrap();
        assert!(b_single.default_candidate_id.is_some());
        assert_eq!(b_single.items[0].text, "了");
        assert_eq!(b_single.items[0].consumed_keys, KeyRange { start: 0, end: 1 });
        assert!(b_single.has_odd_tail_key);

        // No valid Chinese word on QW QW
        s.clear_composing_with_snapshot();
        s.push_key(soft("QW", 0.5, 2), None, None).unwrap();
        let b_none = s.push_key(soft("QW", 0.5, 3), None, None).unwrap();
        assert_eq!(b_none.default_candidate_id, None);
    }

    #[test]
    fn contacts_shard_oov_ranks_top_and_auto_flushes_learning() {
        let dir = unique_temp_dir("contacts_oov_rank");
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("c.txt");
        let dst = dir.join("c.tnshd1");
        std::fs::write(&src, "张伟明\tvhwwmk\t10\n").unwrap();
        let core = make_core();
        core.import_dict(
            "imp_c".into(),
            src.to_string_lossy().into_owned(),
            DictImportFormat::PlainTxt,
            dst.to_string_lossy().into_owned(),
            SOURCE_CONTACTS,
            FLOW_LOCAL_DECODE,
            None,
        )
        .unwrap();
        let s = core.open_session(InputTarget::HostEditor, 1, SessionConfig::default()).unwrap();
        for (i, ch) in "vhwwmk".chars().enumerate() {
            s.push_key(phys(ch, 10_000 + i as u64), None, None).unwrap();
        }
        let b = s.redecode(None, None).unwrap();
        assert!(
            b.items.iter().take(2).any(|c| c.text == "张伟明"),
            "Expected imported contact 张伟明 in top-2, got {:?}",
            b.items.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&dir);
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

    fn write_compound_test_bundle(dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let specials = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -18.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let raw_entries: &[(&str, &str, f32)] = &[
            ("ui", "市", -9.26),
            ("ui", "是", -6.50),
            ("vg", "政", -9.38),
            ("uu", "数", -8.93),
            ("ju", "局", -9.69),
            ("uivg", "市政", -10.85),
            ("uuju", "数据", -9.20),
            ("uuju", "书局", -10.50),
            ("womktm", "我明天", -8.50),
            ("qukdhv", "去开会", -8.60),
            ("ta", "他", -7.00),
            ("limk", "李明", -9.50),
            ("taui", "他是", -8.20),
            ("uv", "水", -9.00),
            ("wu", "务", -9.30),
            ("uvwuju", "水务局", -10.20),
            ("ba", "把", -7.20),
        ];
        let lex_items: Vec<(String, TndatWordEntry)> = raw_entries
            .iter()
            .enumerate()
            .map(|(idx, (code, text, lp))| {
                (
                    (*code).to_string(),
                    TndatWordEntry {
                        word_id: (idx + 3) as u32,
                        text: (*text).to_string(),
                        syllable_count: (code.len() / 2) as u8,
                        base_log_prob_ln: *lp,
                        source_flags: SOURCE_CORE,
                        allowed_flows: FLOW_ALL,
                    },
                )
            })
            .collect();
        let tndat = CoreDict::build_tndat_file(specials, lex_items.clone());
        let tndat_bytes = tndat.encode();
        let tndat_sha = sha256_hex(&tndat_bytes);
        std::fs::write(dir.join("core.tndat1"), &tndat_bytes).unwrap();

        let mut unigrams = vec![
            TngmUnigram { prob_ln: -18.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
        ];
        for (_, e) in &lex_items {
            unigrams.push(TngmUnigram {
                prob_ln: e.base_log_prob_ln,
                bow_ln: 0.0,
            });
        }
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
            vocab_size: unigrams.len() as u32,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams,
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        };
        let tngm_bytes = tngm.encode().unwrap();
        let tngm_sha = sha256_hex(&tngm_bytes);
        std::fs::write(dir.join("lm.tngm1"), &tngm_bytes).unwrap();

        let tnenw_bytes = TnenwFile::build(xiaohe_table_sha256(), vec![]).encode();
        let tnenw_sha = sha256_hex(&tnenw_bytes);
        std::fs::write(dir.join("en_whitelist.tnenw1"), &tnenw_bytes).unwrap();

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
            "asset_release_id": "test_compound_v1",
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
                "order": 2,
                "file": "lm.tngm1",
                "sha256": tngm_sha,
                "quantization": "f32_ln"
            },
            "en_whitelist": {
                "magic": "TNENW1",
                "format_version": 1,
                "file": "en_whitelist.tnenw1",
                "sha256": tnenw_sha,
                "entry_count": 0,
                "layout_indexes": ["Standard14", "LowConflict14"]
            },
            "scoring_reference": {
                "log_base": "ln",
                "log10_to_ln_factor": crate::binary_format::LN_10,
                "alpha_touch": 0.45,
                "beta_ngram": 1.0,
                "gamma_neural": 0.0,
                "user_unigram_scale_a": 1.6,
                "user_unigram_per_syl_cap_u_max": 1.8,
                "user_long_word_bonus_ge3": 0.35,
                "user_long_word_bonus_requires_learned": true,
                "user_bigram_scale_b": 0.45,
                "user_bigram_sentence_cap_b_max": 2.5,
                "penalty_scale_c": 0.6,
                "penalty_cap_p_max": 3.0,
                "ext_bonus_sentence_cap": 2.0,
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

    fn commit_text_with_range(
        session: &EngineSession,
        batch: &CandidateBatch,
        text: &str,
        start: u32,
        ts: u64,
    ) -> (u64, u32) {
        let item = batch
            .items
            .iter()
            .find(|c| c.text == text)
            .unwrap_or_else(|| {
                panic!(
                    "expected candidate {text:?}, got {:?}",
                    batch.items.iter().take(12).map(|c| &c.text).collect::<Vec<_>>()
                )
            });
        let plan = session
            .prepare_commit(batch.input_rev, batch.batch_id, item.candidate_id)
            .unwrap();
        let end = start + text.encode_utf16().count() as u32;
        session
            .finish_commit(
                plan.commit_id,
                WriteResult::Committed,
                Some(Utf16Range { start, end }),
                RangeConfidence::Verified,
                ts,
            )
            .unwrap();
        (plan.commit_id, end)
    }

    #[test]
    fn auto_compound_uivguuju_volatile_persistent_and_soft_keys() {
        let dir = unique_temp_dir("compound_uivguuju");
        let manifest = write_compound_test_bundle(&dir);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        for (i, ch) in "uivguuju".chars().enumerate() {
            s.push_key(phys(ch, 100 + i as u64), None, None).unwrap();
        }
        let b0 = s.redecode(None, None).unwrap();
        assert_eq!(b0.items[0].text, "市政数据");

        let b1 = s.lock_syllable(0, "ui".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b1, "市", 0, 200);
        let b2 = s.lock_syllable(0, "vg".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b2, "政", pos, 300);
        let b3 = s.lock_syllable(0, "uu".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b3, "数", pos, 400);
        let b4 = s.lock_syllable(0, "ju".into(), None, None).unwrap();
        let (_, _) = commit_text_with_range(&s, &b4, "局", pos, 500);

        // Before 3s maturity: NOT yet persisted into UserDict, yet immediately visible in-session.
        assert!(
            !core
                .list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市政数局")
        );
        for (i, ch) in "uivguuju".chars().enumerate() {
            s.push_key(phys(ch, 1_000 + i as u64), None, None).unwrap();
        }
        let b_volatile = s.redecode(None, None).unwrap();
        assert_eq!(b_volatile.items[0].text, "市政数局");
        assert_eq!(b_volatile.items[0].word_segments.len(), 1);
        assert_eq!(b_volatile.items[0].word_segments[0].source_flags, SOURCE_USER);
        s.clear_composing_with_snapshot();

        // At 3s maturity (500 + 3000 = 3500): promoted into UserDict with SOURCE_USER only.
        s.flush_matured_learning(3_500);
        let promoted = core
            .list_user_unigrams(0, 100)
            .items
            .into_iter()
            .find(|e| e.key == "市政数局")
            .expect("市政数局 should be promoted into UserDict after 3s");
        assert_eq!(promoted.code, "uivguuju");
        assert_eq!(promoted.source_flags, SOURCE_USER);

        // Cross-session decode on both physical and 14-key soft keys must return 市政数局 Top-1.
        let s2 = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        for (i, ch) in "uivguuju".chars().enumerate() {
            s2.push_key(phys(ch, 4_000 + i as u64), None, None).unwrap();
        }
        assert_eq!(s2.redecode(None, None).unwrap().items[0].text, "市政数局");
        s2.clear_composing_with_snapshot();

        let soft_seq = [
            ("UI", 0.18), ("UI", 0.82),
            ("CV", 0.82), ("GH", 0.18),
            ("UI", 0.18), ("UI", 0.18),
            ("JK", 0.18), ("UI", 0.18),
        ];
        for (i, (k, x)) in soft_seq.iter().enumerate() {
            s2.push_key(soft(k, *x, 5_000 + i as u64), None, None).unwrap();
        }
        assert_eq!(s2.redecode(None, None).unwrap().items[0].text, "市政数局");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compound_rollback_and_incognito_cancel() {
        let dir = unique_temp_dir("compound_rollback_incognito");
        let manifest = write_compound_test_bundle(&dir);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        for (i, ch) in "uivguuju".chars().enumerate() {
            s.push_key(phys(ch, 100 + i as u64), None, None).unwrap();
        }
        let b1 = s.lock_syllable(0, "ui".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b1, "市", 0, 200);
        let b2 = s.lock_syllable(0, "vg".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b2, "政", pos, 300);
        let b3 = s.lock_syllable(0, "uu".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b3, "数", pos, 400);
        let b4 = s.lock_syllable(0, "ju".into(), None, None).unwrap();
        let (_, end) = commit_text_with_range(&s, &b4, "局", pos, 500);

        // Backspace final char "局" within 3s window -> compound immediately cancelled.
        s.on_backspace_progress(Utf16Range { start: end - 1, end }, true, 800);
        for (i, ch) in "uivguuju".chars().enumerate() {
            s.push_key(phys(ch, 1_000 + i as u64), None, None).unwrap();
        }
        assert_ne!(s.redecode(None, None).unwrap().items[0].text, "市政数局");
        s.flush_matured_learning(5_000);
        assert!(
            !core
                .list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市政数局")
        );

        // Incognito mode (allow_learn = false): neither volatile overlay nor persisted learning.
        let mut inc_cfg = SessionConfig::default();
        inc_cfg.allow_learn = false;
        let s_inc = core.open_session(InputTarget::HostEditor, 2, inc_cfg).unwrap();
        for (i, ch) in "uivguuju".chars().enumerate() {
            s_inc.push_key(phys(ch, 6_000 + i as u64), None, None).unwrap();
        }
        let b1 = s_inc.lock_syllable(0, "ui".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s_inc, &b1, "市", 0, 6_100);
        let b2 = s_inc.lock_syllable(0, "vg".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s_inc, &b2, "政", pos, 6_200);
        let b3 = s_inc.lock_syllable(0, "uu".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s_inc, &b3, "数", pos, 6_300);
        let b4 = s_inc.lock_syllable(0, "ju".into(), None, None).unwrap();
        let (_, _) = commit_text_with_range(&s_inc, &b4, "局", pos, 6_400);
        for (i, ch) in "uivguuju".chars().enumerate() {
            s_inc.push_key(phys(ch, 6_600 + i as u64), None, None).unwrap();
        }
        assert_ne!(s_inc.redecode(None, None).unwrap().items[0].text, "市政数局");
        s_inc.flush_matured_learning(12_000);
        assert!(
            !core
                .list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市政数局")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compound_anti_pollution_gates_reject_chunks_and_glue_chars() {
        let dir = unique_temp_dir("compound_gates");
        let manifest = write_compound_test_bundle(&dir);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        // 1. 3+3 split commit ("我明天" + "去开会") must be rejected (length 6, no 1-char piece, >2 piece).
        for (i, ch) in "womktmqukdhv".chars().enumerate() {
            s.push_key(phys(ch, 100 + i as u64), None, None).unwrap();
        }
        let b1 = s.redecode(None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b1, "我明天", 0, 200);
        let b2 = s.redecode(None, None).unwrap();
        let (_, _) = commit_text_with_range(&s, &b2, "去开会", pos, 300);

        // 2. Glue char ("他" + "是" + "李明") must be rejected.
        for (i, ch) in "tauilimk".chars().enumerate() {
            s.push_key(phys(ch, 1_000 + i as u64), None, None).unwrap();
        }
        let b3 = s.lock_syllable(0, "ta".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b3, "他", 6, 1_100);
        let b4 = s.lock_syllable(0, "ui".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b4, "是", pos, 1_200);
        let b5 = s.redecode(None, None).unwrap();
        let (_, _) = commit_text_with_range(&s, &b5, "李明", pos, 1_300);

        s.flush_matured_learning(10_000);
        let keys: Vec<String> = core
            .list_user_unigrams(0, 100)
            .items
            .into_iter()
            .map(|e| e.key)
            .collect();
        assert!(!keys.contains(&"我明天去开会".to_string()), "got {keys:?}");
        assert!(!keys.contains(&"他是李明".to_string()), "got {keys:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compound_separate_single_char_burst_requires_two_confirmations() {
        let dir = unique_temp_dir("compound_burst");
        let manifest = write_compound_test_bundle(&dir);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        let run_burst = |base_ts: u64, base_pos: u32| -> u32 {
            let mut pos = base_pos;
            let mut ts = base_ts;
            for (code, ch_text) in [("ui", "市"), ("vg", "政"), ("uu", "数"), ("ju", "局")] {
                for (i, ch) in code.chars().enumerate() {
                    s.push_key(phys(ch, ts + i as u64), None, None).unwrap();
                }
                let b = s.redecode(None, None).unwrap();
                let (_, next_pos) = commit_text_with_range(&s, &b, ch_text, pos, ts + 20);
                pos = next_pos;
                ts += 200;
            }
            pos
        };

        let pos_after_1 = run_burst(100, 0);
        s.flush_matured_learning(5_000);
        assert!(
            !core
                .list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市政数局"),
            "single burst must stay in staging until 2nd confirmation"
        );

        let _ = run_burst(10_000, pos_after_1 + 1);
        s.flush_matured_learning(15_000);
        assert!(
            core.list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市政数局"),
            "2nd confirmed burst must promote 市政数局"
        );

        let s2 = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        for (i, ch) in "uivguuju".chars().enumerate() {
            s2.push_key(phys(ch, 20_000 + i as u64), None, None).unwrap();
        }
        assert_eq!(s2.redecode(None, None).unwrap().items[0].text, "市政数局");

        // Also ensure UserDict::staging honors MAX_STAGING_ENTRIES cap.
        let mut dict = UserDict::new();
        for i in 0..(crate::user_dict::MAX_STAGING_ENTRIES + 25) {
            dict.observe_staging_word(
                &format!("词{i}"),
                "cici",
                i as u64 + 1,
                SOURCE_USER,
                FLOW_LOCAL_DECODE,
                i as u64 * 10,
            );
        }
        assert_eq!(dict.staging.len(), crate::user_dict::MAX_STAGING_ENTRIES);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_compound_uiuvwuju_one_plus_three_and_glue_rejection() {
        let dir = unique_temp_dir("compound_uiuvwuju");
        let manifest = write_compound_test_bundle(&dir);
        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        // 1 + 3 partial commit: lock "ui" -> "市" (1 char), then pick "水务局" (3 chars).
        for (i, ch) in "uiuvwuju".chars().enumerate() {
            s.push_key(phys(ch, 100 + i as u64), None, None).unwrap();
        }
        let b1 = s.lock_syllable(0, "ui".into(), None, None).unwrap();
        let (_, pos) = commit_text_with_range(&s, &b1, "市", 0, 200);
        let b2 = s.redecode(None, None).unwrap();
        let (_, _) = commit_text_with_range(&s, &b2, "水务局", pos, 300);

        // Immediately visible in-session (< 3s) without mutating UserDict yet.
        assert!(
            !core
                .list_user_unigrams(0, 100)
                .items
                .iter()
                .any(|e| e.key == "市水务局")
        );
        for (i, ch) in "uiuvwuju".chars().enumerate() {
            s.push_key(phys(ch, 800 + i as u64), None, None).unwrap();
        }
        let b_volatile = s.redecode(None, None).unwrap();
        assert_eq!(b_volatile.items[0].text, "市水务局");
        assert_eq!(b_volatile.items[0].word_segments.len(), 1);
        assert_eq!(b_volatile.items[0].word_segments[0].source_flags, SOURCE_USER);
        s.clear_composing_with_snapshot();

        // Glue-prefixed 1 + 3 ("把" + "水务局") must still be rejected.
        for (i, ch) in "bauvwuju".chars().enumerate() {
            s.push_key(phys(ch, 1_000 + i as u64), None, None).unwrap();
        }
        let bg1 = s.lock_syllable(0, "ba".into(), None, None).unwrap();
        let (_, gpos) = commit_text_with_range(&s, &bg1, "把", 4, 1_100);
        let bg2 = s.redecode(None, None).unwrap();
        let (_, _) = commit_text_with_range(&s, &bg2, "水务局", gpos, 1_200);

        // At 3s maturity: 市水务局 promoted with SOURCE_USER only; 把水务局 rejected.
        s.flush_matured_learning(4_500);
        let unigrams = core.list_user_unigrams(0, 100).items;
        let promoted = unigrams
            .iter()
            .find(|e| e.key == "市水务局")
            .expect("市水务局 should be promoted after 3s");
        assert_eq!(promoted.code, "uiuvwuju");
        assert_eq!(promoted.source_flags, SOURCE_USER);
        assert!(!unigrams.iter().any(|e| e.key == "把水务局"));

        // New session: both physical keys and 14-key soft keys surface 市水务局 Top-1.
        let s2 = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        for (i, ch) in "uiuvwuju".chars().enumerate() {
            s2.push_key(phys(ch, 5_000 + i as u64), None, None).unwrap();
        }
        assert_eq!(s2.redecode(None, None).unwrap().items[0].text, "市水务局");
        s2.clear_composing_with_snapshot();

        let soft_seq = [
            ("UI", 0.18), ("UI", 0.82),
            ("UI", 0.18), ("CV", 0.82),
            ("QW", 0.82), ("UI", 0.18),
            ("JK", 0.18), ("UI", 0.18),
        ];
        for (i, (k, x)) in soft_seq.iter().enumerate() {
            s2.push_key(soft(k, *x, 6_000 + i as u64), None, None).unwrap();
        }
        assert_eq!(s2.redecode(None, None).unwrap().items[0].text, "市水务局");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_syllable_joint_probe_and_contiguous_unlock_and_rerank_display_path() {
        let dir = unique_temp_dir("lock_joint_probe");
        std::fs::create_dir_all(&dir).unwrap();
        let specials = vec![
            TndatWordEntry { word_id: 0, text: "<unk>".into(), syllable_count: 0, base_log_prob_ln: -18.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 1, text: "<bos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
            TndatWordEntry { word_id: 2, text: "<eos>".into(), syllable_count: 0, base_log_prob_ln: 0.0, source_flags: SOURCE_CORE, allowed_flows: FLOW_LOCAL_DECODE },
        ];
        let raw_entries: &[(&str, &str, f32)] = &[
            ("hz", "后", -7.5),
            ("hx", "画", -6.0),
            ("hv", "会", -7.0),
            ("yz", "有", -6.2),
            ("qi", "期", -8.0),
            ("qu", "趣", -7.2),
            ("xv", "许", -8.1),
            ("hzhvyzqi", "后会有期", -9.5),
            ("hxhvyzqu", "画会有趣", -8.2),
            ("hzhvyz", "后会有", -12.0),
            ("hxhvyz", "画会有", -11.0),
        ];
        let lex_items: Vec<(String, TndatWordEntry)> = raw_entries
            .iter()
            .enumerate()
            .map(|(idx, (code, text, lp))| {
                (
                    (*code).to_string(),
                    TndatWordEntry {
                        word_id: (idx + 3) as u32,
                        text: (*text).to_string(),
                        syllable_count: (code.len() / 2) as u8,
                        base_log_prob_ln: *lp,
                        source_flags: SOURCE_CORE,
                        allowed_flows: FLOW_ALL,
                    },
                )
            })
            .collect();
        let tndat_bytes = CoreDict::build_tndat_file(specials, lex_items.clone()).encode();
        let tndat_sha = sha256_hex(&tndat_bytes);
        std::fs::write(dir.join("core.tndat1"), &tndat_bytes).unwrap();
        let mut unigrams = vec![
            TngmUnigram { prob_ln: -18.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
            TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
        ];
        for (_, e) in &lex_items {
            unigrams.push(TngmUnigram { prob_ln: e.base_log_prob_ln, bow_ln: 0.0 });
        }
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
            vocab_size: unigrams.len() as u32,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams,
            higher_orders: vec![vec![]],
            higher_order_counts: vec![0],
            higher_order_slot_counts: vec![0],
        };
        let tngm_bytes = tngm.encode().unwrap();
        let tngm_sha = sha256_hex(&tngm_bytes);
        std::fs::write(dir.join("lm.tngm1"), &tngm_bytes).unwrap();
        let tnenw_bytes = TnenwFile::build(xiaohe_table_sha256(), vec![]).encode();
        let tnenw_sha = sha256_hex(&tnenw_bytes);
        std::fs::write(dir.join("en_whitelist.tnenw1"), &tnenw_bytes).unwrap();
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
            "asset_release_id": "test_lock_joint_v1",
            "xiaohe_syllable_table_sha256": table_sha,
            "core_dict": {
                "magic": "TNDAT1", "format_version": 1, "file": "core.tndat1",
                "sha256": tndat_sha, "vocab_size": tngm.vocab_size, "unk_word_id": 0
            },
            "ngram_lm": {
                "magic": "TNGM1", "format_version": 1, "order": 2,
                "file": "lm.tngm1", "sha256": tngm_sha, "quantization": "f32_ln"
            },
            "en_whitelist": {
                "magic": "TNENW1", "format_version": 1, "file": "en_whitelist.tnenw1",
                "sha256": tnenw_sha, "entry_count": 0,
                "layout_indexes": ["Standard14", "LowConflict14"]
            },
            "scoring_reference": {
                "log_base": "ln", "log10_to_ln_factor": crate::binary_format::LN_10,
                "alpha_touch": 0.45, "beta_ngram": 1.0, "gamma_neural": 0.0,
                "user_unigram_scale_a": 1.6, "user_unigram_per_syl_cap_u_max": 1.8,
                "user_long_word_bonus_ge3": 0.35, "user_long_word_bonus_requires_learned": true,
                "user_bigram_scale_b": 0.45, "user_bigram_sentence_cap_b_max": 2.5,
                "penalty_scale_c": 0.6, "penalty_cap_p_max": 3.0,
                "ext_bonus_sentence_cap": 2.0, "unseen_bonus_value": 0.0
            },
            "precision_contract": {
                "same_quantized_cross_end_max_abs_err": 1e-5,
                "report_float_to_quant_loss_separately": true
            }
        });
        let manifest_path = dir.join("asset_manifest.json");
        std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        let core = TypeNeoCore::new(
            dir.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .unwrap();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();

        // Pre-lock Top-1 on soft keys GH ZX GH CV TY ZX QW UI favors "画会有趣" (hx hv yz qu),
        // NOT "后会有期" (hz hv yz qi). Locking slot 3 = "qi" MUST jointly probe and lock 0..=3 to hz hv yz qi!
        let soft_seq = [
            ("GH", 0.50), ("ZX", 0.50), // hx or hz
            ("GH", 0.50), ("CV", 0.82), // hv
            ("TY", 0.82), ("ZX", 0.18), // yz
            ("QW", 0.18), ("UI", 0.50), // qi or qu
        ];
        for (i, (k, x)) in soft_seq.iter().enumerate() {
            s.push_key(soft(k, *x, 100 + i as u64), None, None).unwrap();
        }
        let b0 = s.redecode(None, None).unwrap();
        assert_eq!(b0.items[0].text, "画会有趣");

        // Rerank promoting 后会有期 must also update active_display_path to hou hui you qi.
        let hh_id = b0.items.iter().find(|c| c.text == "后会有期").unwrap().candidate_id;
        let mut boost = HashMap::new();
        boost.insert(hh_id, 10.0);
        let reranked = s.apply_rerank_to_latest(&boost, 1.0).unwrap();
        assert_eq!(reranked.items[0].text, "后会有期");
        assert_eq!(reranked.active_display_path, vec!["hou", "hui", "you", "qi"]);

        // Now reset & lock slot 3 = "qi" straight from the initial batch where Top-1 was 好会有趣.
        let s2 = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        for (i, (k, x)) in soft_seq.iter().enumerate() {
            s2.push_key(soft(k, *x, 200 + i as u64), None, None).unwrap();
        }
        let locked = s2.lock_syllable(3, "qi".into(), None, None).unwrap();
        assert_eq!(locked.items[0].text, "后会有期");
        assert_eq!(locked.active_display_path, vec!["hou", "hui", "you", "qi"]);
        // All preceding slots 0..=3 must be locked continuously.
        let locked_slots: Vec<u32> = s2.inner.lock().unwrap().locked_syllables.keys().copied().collect();
        assert_eq!(locked_slots, vec![0, 1, 2, 3]);

        // unlock_slot(1) must unlock 1..=3 contiguously, leaving only slot 0 locked.
        let _ = s2.unlock_slot(1, None, None).unwrap();
        let after_unlock: Vec<u32> = s2.inner.lock().unwrap().locked_syllables.keys().copied().collect();
        assert_eq!(after_unlock, vec![0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_key_rerank_keeps_active_display_path_empty() {
        let core = make_core();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        let first_pass = s.push_key(soft("KL", 0.5, 1), None, None).unwrap();
        assert!(first_pass.has_odd_tail_key);
        assert!(first_pass.active_display_path.is_empty());

        let reranked = s.apply_rerank_to_latest(&HashMap::new(), 1.0).unwrap();
        assert!(reranked.is_reranked);
        assert!(reranked.has_odd_tail_key);
        assert!(reranked.active_display_path.is_empty());

        // Also verify direct helper guard against spurious non-empty candidate paths / fallback.
        let spurious = CandidateItem {
            candidate_id: 42,
            text: "了".into(),
            syllable_path: vec!["le".into()],
            alt_paths: Vec::new(),
            consumed_keys: KeyRange { start: 0, end: 1 },
            word_segments: Vec::new(),
            is_full_coverage: true,
            is_en_whitelist: false,
            source_flags: 0,
            allowed_flows: 0,
            score: 0.0,
        };
        assert!(display_path_for_items(&[spurious.clone()], Some(42), &["le".into()], 0).is_empty());
        assert_eq!(
            display_path_for_items(&[spurious], Some(42), &["ni".into(), "hz".into()], 1),
            vec!["le".to_string()]
        );
    }

    #[test]
    fn maybe_enqueue_rerank_skips_odd_tail_and_enqueues_even_keys() {
        struct DummyBackend;
        impl RerankBackend for DummyBackend {
            fn score_candidates(
                &self,
                _pool: &[CandidateItem],
                _prev_word: Option<&str>,
            ) -> HashMap<u64, f64> {
                HashMap::new()
            }
        }

        let core = make_core();
        core.set_rerank_backend(Arc::new(DummyBackend), 1.0, 500.0);
        let cfg = SessionConfig {
            allow_neural_rerank: true,
            ..SessionConfig::default()
        };
        let s = core.open_session(InputTarget::HostEditor, 7, cfg).unwrap();

        // Odd key (1st key): must NOT enqueue rerank.
        let b1 = s.push_key(phys('n', 1), None, None).unwrap();
        assert!(b1.has_odd_tail_key);
        assert!(s.run_pending_rerank().is_none());

        // Even key (2nd key = "ni"): MUST enqueue rerank.
        let b2 = s.push_key(phys('i', 2), None, None).unwrap();
        assert!(!b2.has_odd_tail_key);
        let r2 = s.run_pending_rerank().expect("even key should enqueue rerank");
        assert_eq!(r2.input_rev, b2.input_rev);
        assert!(r2.is_reranked);

        // Odd key (3rd key): must NOT enqueue rerank AND must cancel prior even-key job!
        let b2b = s.push_key(phys('n', 3), None, None).unwrap();
        assert!(b2b.has_odd_tail_key);
        assert!(s.run_pending_rerank().is_none());

        // Push even key again, verify queued, then verify an immediate odd-tail key cancels it.
        let b_even = s.push_key(phys('i', 4), None, None).unwrap();
        assert!(!b_even.has_odd_tail_key);
        let b_odd_cancel = s.push_key(phys('h', 5), None, None).unwrap();
        assert!(b_odd_cancel.has_odd_tail_key);
        assert!(
            s.run_pending_rerank().is_none(),
            "odd-tail key must cancel previously queued even-key rerank"
        );

        // Even key (6th key = "ninihc"): MUST enqueue rerank.
        let b4 = s.push_key(phys('c', 6), None, None).unwrap();
        assert!(!b4.has_odd_tail_key);
        let r4 = s.run_pending_rerank().expect("even key should enqueue rerank");
        assert_eq!(r4.input_rev, b4.input_rev);
        assert!(r4.is_reranked);
    }

    #[test]
    fn async_odd_tail_cancels_previous_even_key_without_scoring() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct CountingBackend {
            calls: Arc<AtomicUsize>,
        }
        impl RerankBackend for CountingBackend {
            fn score_candidates(
                &self,
                _pool: &[CandidateItem],
                _prev_word: Option<&str>,
            ) -> HashMap<u64, f64> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                HashMap::new()
            }
        }

        struct ChannelCallback {
            tx: mpsc::Sender<CandidateBatch>,
        }
        impl RerankCallback for ChannelCallback {
            fn on_rerank_batch(&self, batch: CandidateBatch) {
                let _ = self.tx.send(batch);
            }
        }

        let core = make_core();
        let calls = Arc::new(AtomicUsize::new(0));
        core.set_rerank_backend(
            Arc::new(CountingBackend {
                calls: Arc::clone(&calls),
            }),
            1.0,
            500.0,
        );
        let (tx, rx) = mpsc::channel();
        let cfg = SessionConfig {
            allow_neural_rerank: true,
            ..SessionConfig::default()
        };
        let s = core.open_session(InputTarget::HostEditor, 11, cfg).unwrap();
        s.set_rerank_callback(Some(Box::new(ChannelCallback { tx })));

        // Type even syllable "ni", then immediately odd key "h" before the 45ms debounce matures.
        s.push_key(phys('n', 1), None, None).unwrap();
        s.push_key(phys('i', 2), None, None).unwrap();
        let odd = s.push_key(phys('h', 3), None, None).unwrap();
        assert!(odd.has_odd_tail_key);

        // Wait well past debounce window; neither callback nor scoring should fire.
        assert!(rx.recv_timeout(Duration::from_millis(120)).is_err());
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "odd-tail key must cancel even-key rerank before ONNX scoring runs"
        );
    }

    #[test]
    fn async_rerank_dispatcher_coalesces_rapid_bursts_and_delivers_latest_rev() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        struct CountingBackend {
            calls: Arc<AtomicUsize>,
        }
        impl RerankBackend for CountingBackend {
            fn score_candidates(
                &self,
                _pool: &[CandidateItem],
                _prev_word: Option<&str>,
            ) -> HashMap<u64, f64> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                HashMap::new()
            }
        }

        struct ChannelCallback {
            tx: mpsc::Sender<CandidateBatch>,
        }
        impl RerankCallback for ChannelCallback {
            fn on_rerank_batch(&self, batch: CandidateBatch) {
                let _ = self.tx.send(batch);
            }
        }

        let core = make_core();
        let calls = Arc::new(AtomicUsize::new(0));
        core.set_rerank_backend(
            Arc::new(CountingBackend {
                calls: Arc::clone(&calls),
            }),
            1.0,
            500.0,
        );
        let (tx, rx) = mpsc::channel();
        let cfg = SessionConfig {
            allow_neural_rerank: true,
            ..SessionConfig::default()
        };
        let s = core.open_session(InputTarget::HostEditor, 9, cfg).unwrap();
        s.set_rerank_callback(Some(Box::new(ChannelCallback { tx })));

        // Rapidly type 8 keys ("xnheulpb" -> "小鹤双拼") well inside the 45ms debounce window.
        let started = Instant::now();
        let mut latest_rev = 0u64;
        for (i, ch) in "xnheulpb".chars().enumerate() {
            let b = s.push_key(phys(ch, i as u64), None, None).unwrap();
            latest_rev = b.input_rev;
        }

        let delivered = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("expected debounced rerank callback");
        let elapsed = started.elapsed();
        assert_eq!(delivered.input_rev, latest_rev);
        assert!(delivered.is_reranked);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "rapid 8-key burst should coalesce into a single rerank pass"
        );
        assert!(
            elapsed >= Duration::from_millis(RERANK_DEBOUNCE_MS.saturating_sub(15)),
            "expected debounce delay before firing, got {elapsed:?}"
        );

        // No trailing stale callbacks should arrive.
        assert!(rx.recv_timeout(Duration::from_millis(120)).is_err());
    }

    #[test]
    fn real_prod_v2_lm20m_and_rerank_v5_ctx24_e2e_stats_and_delete_cascade() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .expect("typeneo repo root");
        let core_manifest = repo_root.join("app/src/main/assets/core_assets/asset_manifest.json");
        let rerank_src = repo_root.join("assets-prebuilt/rerank_v5_ctx24");
        if !core_manifest.is_file() || !rerank_src.join("rerank_manifest.json").is_file() {
            return;
        }

        let tmp = std::env::temp_dir().join(format!(
            "typeneo_full_e2e_v5_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let data_dir = tmp.join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let rerank_dir = tmp.join("rerank_v5_ctx24");
        std::fs::create_dir_all(&rerank_dir).unwrap();
        for f in [
            "rerank_fp16.onnx",
            "char_vocab.json",
            "rerank_manifest.json",
            "fusion_head_unified_pmi_mlp.onnx",
            "fusion_head_unified_pmi_linear.json",
        ] {
            std::fs::copy(rerank_src.join(f), rerank_dir.join(f)).unwrap();
        }

        let core = TypeNeoCore::new(
            data_dir.to_string_lossy().into_owned(),
            core_manifest.to_string_lossy().into_owned(),
            None,
        )
        .expect("load real prod_v2_lm20m core assets");

        // Load real rerank_v5_ctx24 into core scheduler (isolated copy so repo assets stay untouched)
        core.load_rerank_model(
            rerank_dir
                .join("rerank_manifest.json")
                .to_string_lossy()
                .into_owned(),
        )
        .expect("load real rerank_v5_ctx24");
        assert!(core.is_rerank_loaded());
        {
            let mut st = core.state.lock().unwrap();
            assert_eq!(st.rerank_scheduler.max_prev_ctx_chars(), 24);
            if cfg!(debug_assertions) {
                st.rerank_scheduler.set_latency_guard_override_ms(Some(5000.0));
            }
        }

        let before_stats = core.state.lock().unwrap().rerank_scheduler.stats_snapshot();
        let cfg = SessionConfig {
            allow_neural_rerank: true,
            allow_learn: true,
            ..SessionConfig::default()
        };
        let session = core.open_session(InputTarget::HostEditor, 1, cfg).unwrap();

        // Real 24-char context decode + P3.5 rerank via scheduler
        let ctx_24 = "今天天气确实不错我们吃完午饭准备一起去公园";
        let mut last_batch = None;
        for (i, ch) in "sjbu".chars().enumerate() {
            let b = session
                .push_key(phys(ch, i as u64), Some(ctx_24.into()), None)
                .expect("push_key with 24-char context");
            last_batch = Some(b);
        }
        let batch = last_batch.expect("candidate batch");
        assert!(!batch.items.is_empty(), "expected real candidates for sjbu");

        // Run pending rerank synchronously and verify stats increment
        let outcome = {
            let mut st = core.state.lock().unwrap();
            let job = st
                .rerank_scheduler
                .take_next_job(InputTarget::HostEditor)
                .expect("rerank job must be queued for 24-char context decode");
            let out = crate::neural_rerank::run_rerank_job(job);
            st.rerank_scheduler.record_job_outcome(&out);
            out
        };
        assert!(outcome.items.is_some(), "P3.5 rerank must return scored candidates (tripped_guard={}, elapsed_ms={:.1})", outcome.tripped_guard, outcome.elapsed_ms);
        let after_stats = core.state.lock().unwrap().rerank_scheduler.stats_snapshot();
        assert!(
            after_stats.calls > before_stats.calls,
            "RerankStats.calls must increment (before={}, after={})",
            before_stats.calls,
            after_stats.calls
        );

        // Verify delete_user_unigram cascades associated user bigrams
        {
            let mut st = core.state.lock().unwrap();
            st.learning.record_unigram("测词甲", "cecj", SOURCE_USER, FLOW_ALL);
            st.learning.record_unigram("测词乙", "cecy", SOURCE_USER, FLOW_ALL);
            st.learning.record_bigram("测词甲", "测词乙", SOURCE_USER, FLOW_ALL);
            st.learning.record_bigram("测词乙", "测词甲", SOURCE_USER, FLOW_ALL);
            st.learning.record_bigram("其他甲", "其他乙", SOURCE_USER, FLOW_ALL);
        }
        assert!(core.list_user_bigrams(0, 20).total_count >= 3);
        core.delete_user_unigram("测词甲".into());
        let remaining_bigrams = core.list_user_bigrams(0, 20);
        assert!(
            remaining_bigrams.items.iter().all(|e| !e.key.contains("测词甲")),
            "delete_user_unigram must cascade deleting bigrams containing 测词甲, got {:?}",
            remaining_bigrams.items.iter().map(|e| &e.key).collect::<Vec<_>>()
        );
        assert!(
            remaining_bigrams.items.iter().any(|e| e.key.contains("其他甲")),
            "unrelated bigram must remain after deleting 测词甲"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn real_prod_v3_colloquial_and_rerank_v6_ctx24_e2e_colloquial_ranking() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .expect("typeneo repo root");
        let core_manifest = repo_root.join("app/src/main/assets/core_assets/asset_manifest.json");
        let rerank_src = repo_root.join("assets-prebuilt/rerank_v6_ctx24");
        let colloquial_txt =
            repo_root.join("app/src/main/assets/builtin_dicts/builtin_daily_colloquial.txt");
        if !core_manifest.is_file()
            || !rerank_src.join("rerank_manifest.json").is_file()
            || !colloquial_txt.is_file()
        {
            return;
        }

        let tmp = std::env::temp_dir().join(format!(
            "typeneo_full_e2e_v6_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let data_dir = tmp.join("data");
        std::fs::create_dir_all(&data_dir).unwrap();
        let rerank_dir = tmp.join("rerank_v6_ctx24");
        std::fs::create_dir_all(&rerank_dir).unwrap();
        for f in [
            "rerank_fp16.onnx",
            "char_vocab.json",
            "rerank_manifest.json",
            "fusion_head_unified_pmi_mlp.onnx",
            "fusion_head_unified_pmi_linear.json",
        ] {
            std::fs::copy(rerank_src.join(f), rerank_dir.join(f)).unwrap();
        }

        let core = TypeNeoCore::new(
            data_dir.to_string_lossy().into_owned(),
            core_manifest.to_string_lossy().into_owned(),
            None,
        )
        .expect("load real prod_v3_colloquial core assets");

        let shard_dst = tmp.join("builtin_daily_colloquial.tnshd1");
        core.import_dict(
            "builtin-colloquial".into(),
            colloquial_txt.to_string_lossy().into_owned(),
            DictImportFormat::PlainTxt,
            shard_dst.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_ALL,
            None,
        )
        .expect("import builtin_daily_colloquial.txt");
        core.mount_shard(
            shard_dst.to_string_lossy().into_owned(),
            SOURCE_EXT,
            FLOW_ALL,
        )
        .expect("mount builtin_daily_colloquial.tnshd1");

        core.load_rerank_model(
            rerank_dir
                .join("rerank_manifest.json")
                .to_string_lossy()
                .into_owned(),
        )
        .expect("load real rerank_v6_ctx24");
        assert!(core.is_rerank_loaded());
        {
            let mut st = core.state.lock().unwrap();
            assert_eq!(st.rerank_scheduler.max_prev_ctx_chars(), 24);
            if cfg!(debug_assertions) {
                st.rerank_scheduler.set_latency_guard_override_ms(Some(5000.0));
            }
        }

        let cfg = SessionConfig {
            allow_neural_rerank: true,
            allow_learn: true,
            ..SessionConfig::default()
        };

        let mk_s14_keys = |key_ids: &[&str], norm_x_vals: &[f64]| -> Vec<KeyInput> {
            key_ids
                .iter()
                .zip(norm_x_vals.iter())
                .enumerate()
                .map(|(i, (kid, nx))| KeyInput::SoftKeyTouch {
                    key_id: (*kid).to_string(),
                    norm_x: (*nx) as f32,
                    norm_y: 0.5,
                    monotonic_ts_ms: (i + 1) as u64,
                })
                .collect()
        };

        // A. Physical 26-key checks WITH daily_colloquial mounted
        for (code, expected_word, max_rank) in [
            ("rfgsving", "人工智能", 1usize),
            ("uhgebjxm", "上个班先", 1usize),
            ("mogeyuxm", "摸个鱼先", 1usize),
            ("uvgejnba", "睡个觉吧", 1usize),
            ("xmuvjnba", "先睡觉吧", 1usize),
        ] {
            let session = core.open_session(InputTarget::HostEditor, 1, cfg.clone()).unwrap();
            let mut last_batch = None;
            for (i, ch) in code.chars().enumerate() {
                last_batch = Some(
                    session
                        .push_key(phys(ch, i as u64), None, None)
                        .expect("push_key"),
                );
            }
            let batch = last_batch.expect("candidate batch");
            let l1_top: Vec<String> = batch
                .items
                .iter()
                .filter(|c| !c.is_en_whitelist)
                .take(8)
                .map(|c| c.text.clone())
                .collect();

            let outcome = {
                let mut st = core.state.lock().unwrap();
                let job = st
                    .rerank_scheduler
                    .take_next_job(InputTarget::HostEditor)
                    .expect("rerank job must be queued");
                let out = crate::neural_rerank::run_rerank_job(job);
                st.rerank_scheduler.record_job_outcome(&out);
                out
            };
            assert!(
                outcome.items.is_some(),
                "v6 rerank must return scored candidates for {code} (tripped_guard={}, elapsed_ms={:.1})",
                outcome.tripped_guard,
                outcome.elapsed_ms
            );
            let l2_top: Vec<String> = outcome
                .items
                .unwrap()
                .into_iter()
                .filter(|c| !c.is_en_whitelist)
                .take(8)
                .map(|c| c.text)
                .collect();

            eprintln!("[E2E v6 PHYS {code}] L1={l1_top:?} | L2={l2_top:?} ({:.1}ms)", outcome.elapsed_ms);
            let pos = l2_top
                .iter()
                .position(|w| w == expected_word)
                .unwrap_or_else(|| panic!("{expected_word} missing in L2 top8 for {code}: {l2_top:?}"));
            assert!(
                pos < max_rank,
                "Expected {expected_word} in L2 Top-{max_rank} for PHYS {code}, got rank {} ({l2_top:?})",
                pos + 1
            );
        }

        // B. Standard14 (center 0.50 AND centroid 0.25/0.75) checks WITH daily_colloquial mounted
        let s14_cases: Vec<(&str, &[&str], &[f64], &str, usize, usize)> = vec![
            (
                "uvgejnba_center",
                &["UI", "CV", "GH", "ER", "JK", "BN", "BN", "AS"],
                &[0.5; 8],
                "睡个觉吧",
                3,
                1,
            ),
            (
                "uvgejnba_centroid",
                &["UI", "CV", "GH", "ER", "JK", "BN", "BN", "AS"],
                &[0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.25],
                "睡个觉吧",
                3,
                1,
            ),
            (
                "xmuvjnba_center",
                &["ZX", "M", "UI", "CV", "JK", "BN", "BN", "AS"],
                &[0.5; 8],
                "先睡觉吧",
                1,
                1,
            ),
            (
                "xmuvjnba_centroid",
                &["ZX", "M", "UI", "CV", "JK", "BN", "BN", "AS"],
                &[0.75, 0.5, 0.25, 0.75, 0.25, 0.75, 0.25, 0.25],
                "先睡觉吧",
                1,
                1,
            ),
        ];
        for (label, kids, nxs, expected_word, max_l1, max_l2) in s14_cases {
            let session = core.open_session(InputTarget::HostEditor, 1, cfg.clone()).unwrap();
            let keys = mk_s14_keys(kids, nxs);
            let mut last_batch = None;
            for k in keys {
                last_batch = Some(session.push_key(k, None, None).expect("push_key s14"));
            }
            let batch = last_batch.unwrap();
            let l1_top: Vec<String> = batch
                .items
                .iter()
                .filter(|c| !c.is_en_whitelist)
                .take(8)
                .map(|c| c.text.clone())
                .collect();
            let l1_pos = l1_top
                .iter()
                .position(|w| w == expected_word)
                .unwrap_or_else(|| panic!("{expected_word} missing in L1 top8 for {label}: {l1_top:?}"));
            assert!(
                l1_pos < max_l1,
                "Expected {expected_word} in L1 Top-{max_l1} for {label}, got rank {} ({l1_top:?})",
                l1_pos + 1
            );

            let outcome = {
                let mut st = core.state.lock().unwrap();
                let job = st
                    .rerank_scheduler
                    .take_next_job(InputTarget::HostEditor)
                    .expect("rerank job must be queued");
                let out = crate::neural_rerank::run_rerank_job(job);
                st.rerank_scheduler.record_job_outcome(&out);
                out
            };
            let l2_top: Vec<String> = outcome
                .items
                .unwrap()
                .into_iter()
                .filter(|c| !c.is_en_whitelist)
                .take(8)
                .map(|c| c.text)
                .collect();
            eprintln!("[E2E v6 S14 {label}] L1={l1_top:?} | L2={l2_top:?} ({:.1}ms)", outcome.elapsed_ms);
            let l2_pos = l2_top
                .iter()
                .position(|w| w == expected_word)
                .unwrap_or_else(|| panic!("{expected_word} missing in L2 top8 for {label}: {l2_top:?}"));
            assert!(
                l2_pos < max_l2,
                "Expected {expected_word} in L2 Top-{max_l2} for {label}, got rank {} ({l2_top:?})",
                l2_pos + 1
            );
        }

        // C. Verify uvgejnba STILL works Top-1 WITHOUT daily_colloquial (thanks to P1-2 d2a_clean 觉(jn) bigrams!)
        let core_no_dict = TypeNeoCore::new(
            tmp.join("data_nodict").to_string_lossy().into_owned(),
            core_manifest.to_string_lossy().into_owned(),
            None,
        )
        .expect("load core without daily_colloquial");
        let s_nd = core_no_dict
            .open_session(
                InputTarget::HostEditor,
                1,
                SessionConfig { allow_neural_rerank: false, ..SessionConfig::default() },
            )
            .unwrap();
        let mut last_nd = None;
        for k in mk_s14_keys(&["UI", "CV", "GH", "ER", "JK", "BN", "BN", "AS"], &[0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.25]) {
            last_nd = Some(s_nd.push_key(k, None, None).unwrap());
        }
        let nd_top: Vec<String> = last_nd
            .unwrap()
            .items
            .iter()
            .filter(|c| !c.is_en_whitelist)
            .take(5)
            .map(|c| c.text.clone())
            .collect();
        eprintln!("[E2E v6 S14 uvgejnba NO_DICT] L1={nd_top:?}");
        assert_eq!(nd_top[0], "睡个觉吧", "P1-2 d2a_clean must keep 睡个觉吧 #1 even without daily_colloquial: {nd_top:?}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tnbak_merges_user_imported_ext_shards_and_excludes_builtin_and_contacts() {
        let tmp = std::env::temp_dir().join(format!("typeneo_tnbak_ext_merge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let data_src = tmp.join("src_data");
        let shards_src = tmp.join("shards_src");
        let data_dst = tmp.join("dst_data");
        let shards_dst = tmp.join("shards_dst");
        std::fs::create_dir_all(&data_src).unwrap();
        std::fs::create_dir_all(&shards_src).unwrap();
        std::fs::create_dir_all(&data_dst).unwrap();
        std::fs::create_dir_all(&shards_dst).unwrap();

        let mk_tnshd = |path: &Path, entries: Vec<(&str, &str, f32, u32, u32)>, def_sf: u32, def_af: u32| {
            let tnshd = crate::binary_format::TnshdFile {
                common: crate::binary_format::CommonHeader {
                    magic: crate::binary_format::MAGIC_TNSHD1.into(),
                    format_version: crate::binary_format::FORMAT_VERSION_V1,
                    header_size: crate::binary_format::TNSHD1_HEADER_SIZE as u32,
                    flags: 0,
                    payload_size: 0,
                    xiaohe_table_sha256: crate::xiaohe_table::xiaohe_table_sha256(),
                },
                default_source_flags: def_sf,
                default_allowed_flows: def_af,
                shard_id_hash: 0,
                entries: entries
                    .into_iter()
                    .map(|(code, word, freq, sf, af)| crate::binary_format::TnshdEntry {
                        code: code.into(),
                        word: word.into(),
                        freq_score_ln: freq,
                        source_flags: sf,
                        allowed_flows: af,
                    })
                    .collect(),
            };
            std::fs::write(path, tnshd.encode().unwrap()).unwrap();
        };

        let ext1 = shards_src.join("ext_imp_1_dictA.tnshd1");
        let ext2 = shards_src.join("ext_imp_2_dictB.tnshd1");
        let builtin = shards_src.join("builtin_daily_colloquial.tnshd1");
        let contacts = shards_src.join("contacts.tnshd1");
        mk_tnshd(&ext1, vec![("ceui", "测试甲", 2.0, SOURCE_EXT, FLOW_ALL), ("gdxy", "共有词", 1.5, SOURCE_EXT, FLOW_ALL)], SOURCE_EXT, FLOW_ALL);
        mk_tnshd(&ext2, vec![("ceyc", "测试乙", 2.5, SOURCE_EXT, FLOW_ALL), ("gdxy", "共有词", 3.0, SOURCE_EXT, FLOW_ALL)], SOURCE_EXT, FLOW_ALL);
        mk_tnshd(&builtin, vec![("nwbu", "内置词", 2.0, SOURCE_EXT, FLOW_ALL)], SOURCE_EXT, FLOW_ALL);
        mk_tnshd(&contacts, vec![("tslx", "张三", 3.0, SOURCE_CONTACTS, FLOW_LOCAL_DECODE)], SOURCE_CONTACTS, FLOW_LOCAL_DECODE);

        let src_core = TypeNeoCore::new(data_src.to_string_lossy().into_owned(), String::new(), None).unwrap();
        src_core.mount_shard(ext1.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL).unwrap();
        src_core.mount_shard(ext2.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL).unwrap();
        src_core.mount_shard(builtin.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL).unwrap();
        src_core.mount_shard(contacts.to_string_lossy().into_owned(), SOURCE_CONTACTS, FLOW_LOCAL_DECODE).unwrap();
        src_core.add_manual_user_word("自学习词".into(), Some("zixx".into()));

        let bak_path = tmp.join("merged.tnbak");
        src_core
            .export_tnbak("pw123456".into(), "[]".into(), bak_path.to_string_lossy().into_owned())
            .unwrap();

        // Restore in MERGE mode into dst_core which already has its own ext_imp_9_existing.tnshd1
        let existing_ext = shards_dst.join("ext_imp_9_existing.tnshd1");
        mk_tnshd(&existing_ext, vec![("yiyz", "已有词", 2.2, SOURCE_EXT, FLOW_ALL)], SOURCE_EXT, FLOW_ALL);
        let dst_core = TypeNeoCore::new(data_dst.to_string_lossy().into_owned(), String::new(), None).unwrap();
        dst_core.mount_shard(existing_ext.to_string_lossy().into_owned(), SOURCE_EXT, FLOW_ALL).unwrap();

        let staged = dst_core
            .prepare_restore_tnbak("r_merge".into(), bak_path.to_string_lossy().into_owned(), "pw123456".into(), RestoreMode::Merge, false)
            .unwrap();
        dst_core.activate_restore_generation(staged.restore_id, staged.rust_gen).unwrap();

        let dst_ext_shards: Vec<ShardInfo> = dst_core
            .list_shards()
            .into_iter()
            .filter(|s| is_user_imported_ext_shard(&s.shard_id, s.source_flags))
            .collect();
        assert_eq!(dst_ext_shards.len(), 1, "should consolidate into ONE ext_merged_personal.tnshd1: {:?}", dst_ext_shards);
        assert!(dst_ext_shards[0].shard_id.ends_with(MERGED_PERSONAL_SHARD_FILENAME));
        // 4 unique words: 测试甲, 测试乙, 共有词 (deduped), 已有词; built-in & contacts excluded!
        assert_eq!(dst_ext_shards[0].word_count, 4);
        assert!(!existing_ext.exists(), "old ext shard should be consolidated away");
        let ov_words: Vec<String> = dst_core
            .state
            .lock()
            .unwrap()
            .overlay
            .shards()
            .iter()
            .flat_map(|s| s.entries().iter().map(|e| e.word.clone()))
            .collect();
        assert!(ov_words.contains(&"测试甲".to_string()) && ov_words.contains(&"测试乙".to_string()) && ov_words.contains(&"共有词".to_string()) && ov_words.contains(&"已有词".to_string()));
        assert!(!ov_words.contains(&"内置词".to_string()), "builtin shard must NOT leak into .tnbak");
        assert!(!ov_words.contains(&"张三".to_string()), "contacts shard must NOT leak into .tnbak");

        // Restore in OVERWRITE mode -> drops 已有词, keeps only 3 backup words
        let staged_ow = dst_core
            .prepare_restore_tnbak("r_ow".into(), bak_path.to_string_lossy().into_owned(), "pw123456".into(), RestoreMode::Overwrite, false)
            .unwrap();
        dst_core.activate_restore_generation(staged_ow.restore_id, staged_ow.rust_gen).unwrap();
        let ow_ext: Vec<ShardInfo> = dst_core
            .list_shards()
            .into_iter()
            .filter(|s| is_user_imported_ext_shard(&s.shard_id, s.source_flags))
            .collect();
        assert_eq!(ow_ext.len(), 1);
        assert_eq!(ow_ext[0].word_count, 3);

        // Verify memory pressure level 2 clears association_index cleanly
        {
            let mut st = dst_core.state.lock().unwrap();
            st.association_index = Some(AssociationIndex::build(&st.overlay, &st.lm));
            assert!(st.association_index.is_some());
        }
        dst_core.on_memory_pressure(2);
        assert!(dst_core.state.lock().unwrap().association_index.is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn odd_tail_fast_path_matches_full_decode_and_repeated_h() {
        let core = make_core();
        let s = core
            .open_session(InputTarget::HostEditor, 1, SessionConfig::default())
            .unwrap();
        // Build 4 even keys ("nihc") -> caches even batch
        let _ = s.push_key(phys('n', 1), None, None).unwrap();
        let _ = s.push_key(phys('i', 2), None, None).unwrap();
        let _ = s.push_key(phys('h', 3), None, None).unwrap();
        let b4 = s.push_key(phys('c', 4), None, None).unwrap();
        assert!(!b4.has_odd_tail_key);
        // Push 5th (odd) key -> triggers odd-tail fast path
        let b5_fast = s.push_key(phys('w', 5), None, None).unwrap();
        assert!(b5_fast.has_odd_tail_key);
        assert_eq!(b5_fast.odd_tail_display.as_deref(), Some("w"));
        assert_eq!(b5_fast.default_candidate_id, b4.default_candidate_id);
        assert_eq!(b5_fast.active_display_path, b4.active_display_path);
        // Compare against fresh full decode with invalidated cache
        {
            let mut st = core.state.lock().unwrap();
            let mut inner = s.inner.lock().unwrap();
            inner.invalidate_even_decode_cache();
            let b5_full = inner.decode(&mut st);
            let fast_zh: Vec<&str> = b5_fast.items.iter().filter(|c| !c.is_en_whitelist).map(|c| c.text.as_str()).collect();
            let full_zh: Vec<&str> = b5_full.items.iter().filter(|c| !c.is_en_whitelist).map(|c| c.text.as_str()).collect();
            assert_eq!(fast_zh, full_zh);
            assert_eq!(b5_fast.active_display_path, b5_full.active_display_path);
        }
        // Verify repeated 'h' bypasses fast path and produces exact-length "哈哈哈"
        let s_h = core
            .open_session(InputTarget::HostEditor, 2, SessionConfig::default())
            .unwrap();
        let _ = s_h.push_key(phys('h', 10), None, None).unwrap();
        let _ = s_h.push_key(phys('h', 11), None, None).unwrap();
        let b3_h = s_h.push_key(phys('h', 12), None, None).unwrap();
        assert_eq!(b3_h.items[0].text, "哈哈哈");
    }

    #[test]
    fn real_core_odd_tail_initial_lookahead_scheme_b() {
        let manifest_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let core = TypeNeoCore::new(
            "".into(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .expect("load real core_assets");

        // 1. Physical `ulp` -> "双拼" promoted via Scheme B, consumes [0, 3), display_path len == 1
        let s1 = core
            .open_session(InputTarget::HostEditor, 10, SessionConfig::default())
            .unwrap();
        let _ = s1.push_key(phys('u', 1), None, None).unwrap();
        let _ = s1.push_key(phys('l', 2), None, None).unwrap();
        let b_ulp = s1.push_key(phys('p', 3), None, None).unwrap();
        assert!(b_ulp.has_odd_tail_key);
        assert_eq!(b_ulp.active_display_path.len(), 1);
        assert_eq!(b_ulp.items[0].consumed_keys, KeyRange { start: 0, end: 3 });
        assert!(
            b_ulp.items.iter().take(4).any(|c| c.text == "双拼" && c.consumed_keys == KeyRange { start: 0, end: 3 }),
            "expected 双拼 in top-4 for ulp, got: {:?}",
            b_ulp.items.iter().take(6).map(|c| (&c.text, c.consumed_keys)).collect::<Vec<_>>()
        );
        // Commit top candidate consumes all 3 keys cleanly
        let top_cid = b_ulp.default_candidate_id.unwrap();
        let plan = s1.prepare_commit(b_ulp.input_rev, b_ulp.batch_id, top_cid).unwrap();
        assert_eq!(plan.consumed_keys, KeyRange { start: 0, end: 3 });
        assert_eq!(plan.word_segments[0].code.len(), 4);

        // 2. 14-key `UI L OP` (`ulp`) -> "双拼" surfaced in top-4
        let s1_soft = core
            .open_session(InputTarget::HostEditor, 11, SessionConfig::default())
            .unwrap();
        let _ = s1_soft.push_key(soft("UI", 0.5, 1), None, None).unwrap();
        let _ = s1_soft.push_key(soft("L", 0.5, 2), None, None).unwrap();
        let b_soft = s1_soft.push_key(soft("OP", 0.5, 3), None, None).unwrap();
        assert!(b_soft.has_odd_tail_key);
        assert_eq!(b_soft.active_display_path.len(), 1);
        assert!(
            b_soft.items.iter().take(4).any(|c| c.text == "双拼" && c.consumed_keys == KeyRange { start: 0, end: 3 }),
            "expected 双拼 in top-4 for UI L OP, got: {:?}",
            b_soft.items.iter().take(6).map(|c| (&c.text, c.consumed_keys)).collect::<Vec<_>>()
        );

        // 3. Physical `hzhvyzq` -> "后会有期" at Top-1 with consumed_keys 0..7
        let s2 = core
            .open_session(InputTarget::HostEditor, 12, SessionConfig::default())
            .unwrap();
        let mut last_b = None;
        for (i, ch) in "hzhvyzq".chars().enumerate() {
            last_b = Some(s2.push_key(phys(ch, 10 + i as u64), None, None).unwrap());
        }
        let b_hz = last_b.unwrap();
        assert!(b_hz.has_odd_tail_key);
        assert_eq!(b_hz.active_display_path.len(), 3);
        assert!(
            b_hz.items.iter().take(4).any(|c| c.text == "后会有期" && c.consumed_keys == KeyRange { start: 0, end: 7 }),
            "expected 后会有期 in top-4 for hzhvyzq, got: {:?}",
            b_hz.items.iter().take(6).map(|c| (&c.text, c.consumed_keys)).collect::<Vec<_>>()
        );

        // 4. `OP DF DF` (pdf EN whitelist) keeps Slot-1 even ZH + Slot-2 "PDF"
        let s3 = core
            .open_session(InputTarget::HostEditor, 13, SessionConfig::default())
            .unwrap();
        let _ = s3.push_key(soft("OP", 0.5, 1), None, None).unwrap();
        let _ = s3.push_key(soft("DF", 0.5, 2), None, None).unwrap();
        let b_pdf = s3.push_key(soft("DF", 0.5, 3), None, None).unwrap();
        assert!(b_pdf.items[1].text.eq_ignore_ascii_case("pdf"), "got {}", b_pdf.items[1].text);
        assert!(b_pdf.items[1].is_en_whitelist);
        assert_eq!(b_pdf.items[0].consumed_keys, KeyRange { start: 0, end: 2 });
        println!(
            "ODD_TAIL real: ulp={:?} | UI_L_OP={:?} | hzhvyzq={:?} | OP_DF_DF={:?}",
            b_ulp.items.iter().take(4).map(|c| &c.text).collect::<Vec<_>>(),
            b_soft.items.iter().take(4).map(|c| &c.text).collect::<Vec<_>>(),
            b_hz.items.iter().take(4).map(|c| &c.text).collect::<Vec<_>>(),
            b_pdf.items.iter().take(4).map(|c| &c.text).collect::<Vec<_>>(),
        );

        // 5. `hhh` repeated-h stays "哈哈哈"
        let s4 = core
            .open_session(InputTarget::HostEditor, 14, SessionConfig::default())
            .unwrap();
        let _ = s4.push_key(phys('h', 1), None, None).unwrap();
        let _ = s4.push_key(phys('h', 2), None, None).unwrap();
        let b_hhh = s4.push_key(phys('h', 3), None, None).unwrap();
        assert_eq!(b_hhh.items[0].text, "哈哈哈");
    }

    #[test]
    fn real_core_l1_diversity_prevents_homogeneous_top8() {
        let manifest_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let core = TypeNeoCore::new(
            "".into(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .expect("load real core_assets");

        let s = core
            .open_session(InputTarget::HostEditor, 20, SessionConfig::default())
            .unwrap();
        let keys_14 = ["UI", "UI", "DF", "AS", "GH", "DF", "JK", "UI"];
        let mut last = None;
        for (i, k) in keys_14.iter().enumerate() {
            last = Some(s.push_key(soft(k, 0.5, 10 + i as u64), None, None).unwrap());
        }
        let batch = last.unwrap();
        let top8_zh: Vec<&CandidateItem> = batch
            .items
            .iter()
            .filter(|c| c.is_full_coverage && !c.is_en_whitelist)
            .take(8)
            .collect();
        let top8_texts: Vec<&str> = top8_zh.iter().map(|c| c.text.as_str()).collect();
        println!("L1_DIV uifagdju soft top8={top8_texts:?}");
        assert_eq!(top8_zh[0].text, "市发改局");
        let mut tail_counts: HashMap<String, usize> = HashMap::new();
        let mut last_word_counts: HashMap<String, usize> = HashMap::new();
        for c in &top8_zh {
            let chars: Vec<char> = c.text.chars().collect();
            if chars.len() >= 3 {
                let tail: String = chars[1..].iter().collect();
                *tail_counts.entry(tail).or_insert(0) += 1;
            }
            if c.word_segments.len() >= 2 {
                if let Some(lw) = c.word_segments.last() {
                    if lw.text.chars().count() >= 2 {
                        *last_word_counts.entry(lw.text.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        assert!(
            tail_counts.values().all(|&n| n <= 2),
            "expected max 2 same tail suffixes in top-8, got {tail_counts:?} for {top8_texts:?}"
        );
        assert!(
            last_word_counts.values().all(|&n| n <= 3),
            "expected max 3 same last multi-char word in top-8, got {last_word_counts:?} for {top8_texts:?}"
        );
    }

    #[test]
    fn real_core_session_topic_cache_commit_rollback_context_and_incognito() {
        let manifest_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../app/src/main/assets/core_assets/asset_manifest.json");
        if !manifest_path.is_file() {
            return;
        }
        let core = TypeNeoCore::new(
            "".into(),
            manifest_path.to_string_lossy().into_owned(),
            None,
        )
        .expect("load real core_assets");

        let pos_of = |b: &CandidateBatch, target: &str| -> Option<usize> {
            b.items.iter().position(|c| c.text == target)
        };
        let push_str = |s: &EngineSession, code: &str, ctx: Option<&str>, ts_base: u64| -> CandidateBatch {
            let mut last = None;
            for (i, ch) in code.chars().enumerate() {
                last = Some(
                    s.push_key(
                        phys(ch, ts_base + i as u64),
                        ctx.map(String::from),
                        None,
                    )
                    .unwrap(),
                );
            }
            last.unwrap()
        };

        // Baseline: fresh session position of "疏理" for `uuli`
        let s_base = core.open_session(InputTarget::HostEditor, 30, SessionConfig::default()).unwrap();
        let b_base = push_str(&s_base, "uuli", None, 10);
        let base_pos = pos_of(&b_base, "疏理").expect("疏理 must exist for uuli");
        let base_sl_pos = pos_of(&b_base, "疏离").expect("疏离 must exist for uuli");
        let bd_sl_base = s_base.candidate_score_breakdown(b_base.batch_id, b_base.items[base_sl_pos].candidate_id).unwrap();
        let bd_base = s_base.candidate_score_breakdown(b_base.batch_id, b_base.items[base_pos].candidate_id).unwrap();
        let bd_top0 = s_base.candidate_score_breakdown(b_base.batch_id, b_base.items[0].candidate_id).unwrap();
        println!(
            "TOPIC_DIAG base 疏理: pos={base_pos} segs={:?} total={:.3} ext={:.3} | top0={} total={:.3}",
            b_base.items[base_pos].word_segments.iter().map(|w| (&w.text, &w.code)).collect::<Vec<_>>(),
            bd_base.total_score, bd_base.ext_bonus_ln, b_base.items[0].text, bd_top0.total_score
        );

        // 1. Commit "疏理" ONCE -> same session boosts "疏理" sharply
        let cid_sl = b_base.items[base_pos].candidate_id;
        let plan = s_base.prepare_commit(b_base.input_rev, b_base.batch_id, cid_sl).unwrap();
        s_base
            .finish_commit(
                plan.commit_id,
                WriteResult::Committed,
                Some(Utf16Range { start: 0, end: 2 }),
                RangeConfidence::Verified,
                100,
            )
            .unwrap();
        let b_boosted = push_str(&s_base, "uuli", None, 200);
        let boosted_pos = pos_of(&b_boosted, "疏理").expect("疏理 must exist");
        println!("TOPIC uuli: base_pos={base_pos} boosted_pos={boosted_pos}");
        assert!(
            boosted_pos < base_pos,
            "expected session topic cache to boost 疏理 ({base_pos} -> {boosted_pos})"
        );

        // Fresh session must NOT inherit unpromoted topic cache
        let s_fresh = core.open_session(InputTarget::HostEditor, 31, SessionConfig::default()).unwrap();
        let b_fresh = push_str(&s_fresh, "uuli", None, 300);
        let fresh_pos = pos_of(&b_fresh, "疏理").expect("疏理 must exist");
        assert_eq!(fresh_pos, base_pos);

        // 2. Backspace/rollback immediately evicts & suppresses "疏理"
        let rb = s_base.on_backspace_progress(Utf16Range { start: 0, end: 2 }, true, 150);
        assert!(rb.rolled_back_words > 0);
        s_base.clear_composing_with_snapshot();
        let b_after_rb = push_str(&s_base, "uuli", None, 400);
        let after_rb_pos = pos_of(&b_after_rb, "疏理").expect("疏理 must exist");
        assert!(
            after_rb_pos >= base_pos,
            "expected rollback to evict 疏理 from topic cache (base={base_pos}, after_rb={after_rb_pos})"
        );

        // 3. Context seeding boosts real dict word "疏离" in normal session, disabled in incognito (`allow_learn = false`)
        let s_ctx = core.open_session(InputTarget::HostEditor, 32, SessionConfig::default()).unwrap();
        let b_ctx = push_str(&s_ctx, "uuli", Some("我们需要避免彼此疏离"), 500);
        let ctx_pos = pos_of(&b_ctx, "疏离").expect("疏离 must exist");
        let bd_sl_ctx = s_ctx.candidate_score_breakdown(b_ctx.batch_id, b_ctx.items[ctx_pos].candidate_id).unwrap();
        println!(
            "TOPIC ctx uuli(疏离): base_pos={base_sl_pos}({:.3}, ext={:.2}) ctx_pos={ctx_pos}({:.3}, ext={:.2}) top4={:?}",
            bd_sl_base.total_score, bd_sl_base.ext_bonus_ln,
            bd_sl_ctx.total_score, bd_sl_ctx.ext_bonus_ln,
            b_ctx.items.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
        );
        assert!(
            bd_sl_ctx.ext_bonus_ln >= 0.79 && bd_sl_ctx.total_score > bd_sl_base.total_score + 0.79,
            "expected context seeding to apply 0.80 ln bonus to 疏离 (base={:.3} ext={:.2}, ctx={:.3} ext={:.2})",
            bd_sl_base.total_score, bd_sl_base.ext_bonus_ln, bd_sl_ctx.total_score, bd_sl_ctx.ext_bonus_ln
        );
        assert!(ctx_pos <= base_sl_pos);

        let inc_cfg = SessionConfig {
            allow_learn: false,
            ..SessionConfig::default()
        };
        let s_inc = core.open_session(InputTarget::HostEditor, 33, inc_cfg).unwrap();
        let b_inc = push_str(&s_inc, "uuli", Some("我们需要避免彼此疏离"), 600);
        let inc_pos = pos_of(&b_inc, "疏离").expect("疏离 must exist");
        let bd_sl_inc = s_inc.candidate_score_breakdown(b_inc.batch_id, b_inc.items[inc_pos].candidate_id).unwrap();
        assert_eq!(bd_sl_inc.ext_bonus_ln, 0.0, "incognito session must not apply topic bonus");
        assert_eq!(
            inc_pos, base_sl_pos,
            "incognito session must not activate session topic cache"
        );
    }
}
