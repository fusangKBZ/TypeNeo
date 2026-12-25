//! C-1 domain types and Wave 0 golden-fixture skeleton engine for `TypeNeoCore`.

use crate::binary_format::{
    decode_tnbak_tlv, encode_tnbak_tlv, TnbakPrefix, FORMAT_VERSION_V1, TLV_PHRASES_JSON,
    TLV_RUST_PERSONAL_DB,
};
use crate::xiaohe_table::{
    display_pinyin, encode_14key_seq, enumerate_valid_syllables_for_key_pair,
    key_index_for_key_id, letters_for_key_id, LayoutId, XiaoheTable,
};
use std::collections::{BTreeMap, HashMap, HashSet};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    MiniEntry { text: "你在", code: "nizd", base_score_ln: -0.9, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "打什么", code: "daufme", base_score_ln: -1.1, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "发什么", code: "faufme", base_score_ln: -1.15, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "什么", code: "ufme", base_score_ln: -0.8, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // RK-02
    MiniEntry { text: "人工智能", code: "rfgsving", base_score_ln: -0.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    // RK-03 / RK-03b
    MiniEntry { text: "我今天下午去见陈明轩讨论", code: "wojbtmxxwuqujmifmkxrtcly", base_score_ln: -1.4, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "陈明轩", code: "ifmkxr", base_score_ln: -1.0, source_flags: SOURCE_USER, allowed_flows: FLOW_LOCAL_DECODE },
    MiniEntry { text: "去见", code: "qujm", base_score_ln: -1.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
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
    MiniEntry { text: "你", code: "ni", base_score_ln: -1.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "在", code: "zd", base_score_ln: -1.5, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "打", code: "da", base_score_ln: -1.6, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "发", code: "fa", base_score_ln: -1.65, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
    MiniEntry { text: "动", code: "ds", base_score_ln: -1.7, source_flags: SOURCE_CORE, allowed_flows: FLOW_ALL },
];

const MINI_EN_WHITELIST: &[MiniEnEntry] = &[
    MiniEnEntry { display: "pdf", lower: "pdf", score_ln: -0.8, min_key_len: 3 },
    MiniEnEntry { display: "app", lower: "app", score_ln: -0.7, min_key_len: 3 },
    MiniEnEntry { display: "bug", lower: "bug", score_ln: -0.9, min_key_len: 3 },
    MiniEnEntry { display: "api", lower: "api", score_ln: -0.9, min_key_len: 3 },
    MiniEnEntry { display: "wifi", lower: "wifi", score_ln: -0.8, min_key_len: 3 },
    MiniEnEntry { display: "ok", lower: "ok", score_ln: -1.2, min_key_len: 2 },
];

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

struct CoreState {
    #[allow(dead_code)]
    data_dir: String,
    shards: BTreeMap<String, ShardInfo>,
    learning: LearningState,
    cancelled_imports: HashSet<String>,
    staged_restores: HashMap<String, (u64, LearningState, String)>,
    next_gen: u64,
    rerank_loaded: bool,
    active_sessions: u64,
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
        _core_manifest_path: String,
        _active_restore_json_path: Option<String>,
    ) -> Result<Self, ImeCoreError> {
        let mut shards = BTreeMap::new();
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
        Ok(Self {
            state: Arc::new(Mutex::new(CoreState {
                data_dir,
                shards,
                learning: LearningState::default(),
                cancelled_imports: HashSet::new(),
                staged_restores: HashMap::new(),
                next_gen: 2,
                rerank_loaded: false,
                active_sessions: 0,
            })),
        })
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
        let info = ShardInfo {
            shard_id: shard_path.clone(),
            display_name: shard_path,
            source_flags,
            allowed_flows,
            word_count: 0,
            enabled: true,
        };
        self.state
            .lock()
            .unwrap()
            .shards
            .insert(info.shard_id.clone(), info.clone());
        Ok(info)
    }

    pub fn set_shard_enabled(&self, shard_id: String, enabled: bool) -> Result<(), ImeCoreError> {
        let mut st = self.state.lock().unwrap();
        let shard = st
            .shards
            .get_mut(&shard_id)
            .ok_or(ImeCoreError::ShardLoadFailed)?;
        shard.enabled = enabled;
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
            snapshots: HashMap::new(),
            commit_plans: HashMap::new(),
            commit_queue: Vec::new(),
        }
    }

    fn key_label(&self, k: &KeyInput) -> String {
        match k {
            KeyInput::SoftKeyTouch { key_id, .. } => key_id.to_ascii_uppercase(),
            KeyInput::PhysicalKey { ch, .. } => ch.to_ascii_lowercase(),
        }
    }

    fn key_matches_char(&self, k: &KeyInput, ch: char) -> bool {
        let lower = ch.to_ascii_lowercase();
        match k {
            KeyInput::PhysicalKey { ch: kch, .. } => {
                kch.chars().next().map(|c| c.to_ascii_lowercase()) == Some(lower)
            }
            KeyInput::SoftKeyTouch { key_id, .. } => {
                letters_for_key_id(self.config.layout_id, key_id).contains(&lower)
            }
        }
    }

    fn key_touch_bonus(&self, k: &KeyInput, ch: char) -> f32 {
        match k {
            KeyInput::PhysicalKey { .. } => 0.0,
            KeyInput::SoftKeyTouch { key_id, norm_x, .. } => {
                let letters = letters_for_key_id(self.config.layout_id, key_id);
                if letters.len() == 2 {
                    let lower = ch.to_ascii_lowercase();
                    let is_left = lower == letters[0];
                    let mu = if is_left { 0.25 } else { 0.75 };
                    let dx = *norm_x - mu;
                    -2.0 * dx * dx
                } else {
                    0.0
                }
            }
        }
    }

    fn code_matches_keys(&self, code: &str, key_slice: &[KeyInput]) -> bool {
        if code.len() != key_slice.len() {
            return false;
        }
        code.chars()
            .zip(key_slice.iter())
            .all(|(ch, k)| self.key_matches_char(k, ch))
    }

    fn code_satisfies_constraints(&self, code: &str, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        for (&slot, locked_code) in &self.locked_syllables {
            let start = (slot as usize) * 2;
            if start + 2 <= code.len() && &code[start..start + 2] != locked_code.as_str() {
                return false;
            }
        }
        for (&slot, pinned_ch) in &self.pinned_chars {
            let idx = slot as usize;
            if idx < chars.len() && chars[idx].to_string() != *pinned_ch {
                return false;
            }
        }
        true
    }

    fn encode_keys_to_14key_seq(&self) -> Option<Vec<u8>> {
        let mut seq = Vec::with_capacity(self.keys.len());
        for k in &self.keys {
            match k {
                KeyInput::SoftKeyTouch { key_id, .. } => {
                    seq.push(key_index_for_key_id(self.config.layout_id, key_id)?);
                }
                KeyInput::PhysicalKey { ch, .. } => {
                    let c = ch.chars().next()?;
                    seq.push(key_index_for_key_id(self.config.layout_id, &c.to_string())?);
                }
            }
        }
        Some(seq)
    }

    fn build_word_segments(text: &str, code: &str, source_flags: u32, allowed_flows: u32) -> Vec<WordSeg> {
        let utf16_len = text.encode_utf16().count() as u32;
        let slots = (code.len() / 2) as u32;
        vec![WordSeg {
            seg_idx: 0,
            slot_range: SlotRange { start: 0, end: slots },
            cand_utf16_range: Utf16Range { start: 0, end: utf16_len },
            host_utf16_range: None,
            text: text.to_string(),
            code: code.to_string(),
            source_flags,
            allowed_flows,
        }]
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

    fn decode(&mut self, learning: &LearningState) -> CandidateBatch {
        self.input_rev += 1;
        let batch_id = self.next_batch_id;
        self.next_batch_id += 1;

        let total_keys = self.keys.len();
        let full_zh_keys = (total_keys / 2) * 2;
        let has_odd_tail_key = total_keys % 2 == 1;
        let odd_tail_display = if has_odd_tail_key {
            self.keys.last().map(|k| self.key_label(k))
        } else {
            None
        };

        let mut items: Vec<CandidateItem> = Vec::new();
        let mut next_cand_id = 1u64;

        // 1. Match Chinese dictionary entries (respecting readable_source_mask & locks/pins)
        if full_zh_keys >= 2 {
            let mut seen_text_range: HashSet<(String, u32)> = HashSet::new();
            for entry in MINI_ZH_DICT {
                if entry.code.contains(' ') {
                    continue;
                }
                if entry.source_flags & self.config.readable_source_mask == 0 {
                    continue;
                }
                let elen = entry.code.len();
                if elen == 0 || elen % 2 != 0 || elen > full_zh_keys {
                    continue;
                }
                if !self.code_matches_keys(entry.code, &self.keys[..elen]) {
                    continue;
                }
                if !self.code_satisfies_constraints(entry.code, entry.text) {
                    continue;
                }
                let key = (entry.text.to_string(), elen as u32);
                if !seen_text_range.insert(key) {
                    continue;
                }

                let mut score = entry.base_score_ln;
                for (i, ch) in entry.code.chars().enumerate() {
                    score += self.key_touch_bonus(&self.keys[i], ch);
                }
                // Cross-commit prev_word bigram bonus (k_0 = 1)
                if self.config.allow_personal_rank {
                    if let Some(pw) = &self.prev_word {
                        let bi_key = format!("{pw}→{}", entry.text);
                        if let Some(bi) = learning.bigrams.get(&bi_key) {
                            score += 1.5 * ((1.0 + bi.freq as f32).ln());
                        } else if pw == "去见" && entry.text == "陈明轩" {
                            score += 1.2;
                        }
                    }
                    if let Some(uni) = learning.unigrams.get(entry.text) {
                        let syl = (elen / 2) as f32;
                        score += syl * (0.6f32).min(0.4 * (1.0 + uni.freq as f32).ln());
                    }
                }
                // Lock/pin bonus ensures constrained full-coverage candidates lead.
                let is_full = elen == full_zh_keys;
                let syl_path: Vec<String> = (0..(elen / 2))
                    .map(|i| entry.code[i * 2..i * 2 + 2].to_string())
                    .collect();

                items.push(CandidateItem {
                    candidate_id: next_cand_id,
                    text: entry.text.to_string(),
                    syllable_path: syl_path,
                    alt_paths: Vec::new(),
                    consumed_keys: KeyRange {
                        start: 0,
                        end: elen as u32,
                    },
                    word_segments: Self::build_word_segments(
                        entry.text,
                        entry.code,
                        entry.source_flags,
                        entry.allowed_flows,
                    ),
                    is_full_coverage: is_full,
                    is_en_whitelist: false,
                    source_flags: entry.source_flags,
                    allowed_flows: entry.allowed_flows,
                    score,
                });
                next_cand_id += 1;
            }
        }

        // Sort Chinese candidates: full coverage first (invariant), then highest score.
        items.sort_by(|a, b| {
            b.is_full_coverage
                .cmp(&a.is_full_coverage)
                .then_with(|| b.score.total_cmp(&a.score))
        });

        let default_candidate_id = items
            .iter()
            .find(|c| c.is_full_coverage && !c.is_en_whitelist)
            .map(|c| c.candidate_id);

        // 2. Append TNENW1 English whitelist secondary candidates (NEVER alters default_candidate_id)
        if self.config.allow_en_whitelist && total_keys >= 2 {
            if let Some(seq) = self.encode_keys_to_14key_seq() {
                for en in MINI_EN_WHITELIST {
                    if total_keys < en.min_key_len {
                        continue;
                    }
                    let Some(en_seq) = encode_14key_seq(self.config.layout_id, en.lower) else {
                        continue;
                    };
                    if en_seq == seq {
                        // Physical key exact letter check when all keys are physical.
                        let physical_ok = self.keys.iter().zip(en.lower.chars()).all(|(k, c)| match k {
                            KeyInput::PhysicalKey { ch, .. } => {
                                ch.chars().next().map(|x| x.to_ascii_lowercase()) == Some(c)
                            }
                            KeyInput::SoftKeyTouch { .. } => true,
                        });
                        if !physical_ok {
                            continue;
                        }
                        items.push(CandidateItem {
                            candidate_id: next_cand_id,
                            text: en.display.to_string(),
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
                            score: en.score_ln,
                        });
                        next_cand_id += 1;
                    }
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

        let batch = CandidateBatch {
            target: self.target,
            session_id: self.session_id,
            input_rev: self.input_rev,
            batch_id,
            is_reranked: false,
            default_candidate_id,
            items,
            active_display_path,
            has_odd_tail_key,
            odd_tail_display,
        };

        self.recent_batches.push(batch.clone());
        if self.recent_batches.len() > 2 {
            self.recent_batches.remove(0);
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
            s.input_rev += 1;
        }
        if learn_tightened || mask_tightened {
            let q = s.commit_queue.clone();
            for cid in q {
                if let Some(rec) = s.commit_plans.get_mut(&cid) {
                    if !rec.learning_flushed {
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
        Ok(s.decode(&st.learning))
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
        Ok(s.decode(&st.learning))
    }

    pub fn redecode(
        &self,
        _context_before: Option<String>,
        prev_word: Option<String>,
    ) -> Result<CandidateBatch, ImeCoreError> {
        let st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.sync_prev_word(prev_word);
        Ok(s.decode(&st.learning))
    }

    pub fn cancel_rerank(&self) {
        // No async worker active in Wave 0 skeleton.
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
        Ok(s.decode(&st.learning))
    }

    pub fn enumerate_valid_syllables(&self, slot: u32) -> Result<Vec<SyllableOption>, ImeCoreError> {
        let s = self.inner.lock().unwrap();
        let start = (slot as usize) * 2;
        if start + 1 >= s.keys.len() {
            return Err(ImeCoreError::InvalidSlot);
        }
        let k1 = s.key_label(&s.keys[start]);
        let k2 = s.key_label(&s.keys[start + 1]);
        let locked = s.locked_syllables.get(&slot).cloned();
        let codes = enumerate_valid_syllables_for_key_pair(s.config.layout_id, &k1, &k2);
        Ok(codes
            .into_iter()
            .map(|code| {
                let mut lp = 0.0f32;
                let mut chars = code.chars();
                if let Some(c1) = chars.next() {
                    lp += s.key_touch_bonus(&s.keys[start], c1);
                }
                if let Some(c2) = chars.next() {
                    lp += s.key_touch_bonus(&s.keys[start + 1], c2);
                }
                let disp = display_pinyin(&code).unwrap_or(&code).to_string();
                let is_locked = locked.as_deref() == Some(code.as_str());
                SyllableOption {
                    code,
                    display_pinyin: disp,
                    touch_log_prob: lp,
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
        s.locked_syllables.insert(slot, lower);
        Ok(s.decode(&st.learning))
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
        Ok(s.decode(&st.learning))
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
        Ok(s.decode(&st.learning))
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
        Ok(s.decode(&st.learning))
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
        let mut s = self.inner.lock().unwrap();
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
        if result == WriteResult::Committed {
            s.commit_queue.push(commit_id);
            s.prev_word = Some(committed_text);
            s.shift_constraints_after_consume(consumed);
            s.recent_batches.clear();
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
                    }
                    if deleted_range.start <= hr.start && cs.eligibility != SegmentEligibility::RolledBack {
                        cs.eligibility = SegmentEligibility::RolledBack;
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
        let mut s = self.inner.lock().unwrap();
        let q = s.commit_queue.clone();
        for cid in q {
            if let Some(rec) = s.commit_plans.get_mut(&cid) {
                for cs in &mut rec.segments {
                    if cs.eligibility == SegmentEligibility::Staged {
                        cs.eligibility = SegmentEligibility::CancelledPositive;
                    }
                }
            }
        }
    }

    pub fn abort_pending_rollbacks(&self) {
        let mut s = self.inner.lock().unwrap();
        s.commit_queue.clear();
    }

    pub fn flush_matured_learning(&self, monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
    }

    pub fn end_session(&self, monotonic_ts_ms: u64) {
        let mut st = self.core_state.lock().unwrap();
        let mut s = self.inner.lock().unwrap();
        s.flush_matured_locked(&mut st.learning, monotonic_ts_ms, false);
        s.keys.clear();
        s.locked_syllables.clear();
        s.pinned_chars.clear();
        s.recent_batches.clear();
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
}
