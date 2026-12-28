pub mod association;
pub mod backup_crypto;
pub mod binary_format;
pub mod decoder;
pub mod dict_importer;
pub mod engine;
pub mod fuzzy_pinyin;
pub mod neural_rerank;
pub mod overlay_trie;
pub mod persistence;
pub mod personal_stats;
pub mod tngm_lm;
pub mod touch_model;
pub mod user_dict;
pub mod xiaohe_table;

pub use backup_crypto::{
    open_tnbak, seal_tnbak, DecryptedTnbak, KdfParams, AEAD_ID_AES_256_GCM,
    DEFAULT_ARGON2_M_KIB, DEFAULT_ARGON2_P_COST, DEFAULT_ARGON2_T_COST, KDF_ID_ARGON2ID,
};
pub use decoder::{
    apply_fusion_rerank_scores, apply_rerank_scores, compute_path_score_breakdown, decode_beam,
    decode_beam_with_fuzzy, DecodeOutput, PersonalLookup, ScoreBreakdown, ScoringWeights,
    BEAM_WIDTH, RERANK_POOL_TOP_K,
};
pub use fuzzy_pinyin::{
    expand_fuzzy_syllables, fuzzy_config_path, load_fuzzy_config, FuzzyConfigCache,
    FuzzyPinyinConfig, FUZZY_CONFIG_FILE, FUZZY_PENALTY_LN,
};
pub use dict_importer::{
    import_dict_to_tnshd, ImportCancellationToken, ImportLimits, DEFAULT_MAX_ENTRIES,
    DEFAULT_MAX_FILE_BYTES,
};
pub use engine::*;
pub use neural_rerank::{
    extract_rerank_features, extract_unified_pmi_features, ManifestRerankBackend,
    OnnxRerankBackend, P35FusionHead, P35HeadSpec, P35UnifiedFusionSpec, RerankBackend,
    RerankModelManifest, RerankRequest, RerankScheduler, DEFAULT_LATENCY_GUARD_MS,
    DEFAULT_RERANK_INPUT_DIM, MAX_RERANK_CACHE_ENTRIES, P35_FEATURE_COUNT,
};
pub use persistence::{
    load_shards_registry, load_touch_calib, load_user_dict, read_active_restore_pointer,
    save_shards_registry, save_touch_calib, save_user_dict, shards_registry_path,
    touch_calib_path, user_dict_path, ActiveRestorePointer, PersistedShardRecord,
    ShardsRegistryFile, CORE_SHARD_ID, PERSONAL_DIR_NAME, SHARDS_REGISTRY_FILE, TOUCH_CALIB_FILE,
    USER_DICT_FILE,
};
pub use overlay_trie::{
    merge_entry_masks, sanitize_entry_flows, CoreDict, MergedLexEntry, OverlayShard, OverlayTrie,
};
pub use personal_stats::{CommittedSeg, PendingCommitRecord, RollbackQueue, SegmentEligibility};
pub use tngm_lm::TngmLm;
pub use touch_model::{GaussianParams2D, StagedTouchSample, TouchModel, TouchSceneKey};
pub use user_dict::{
    StagingRecord, UserDict, UserDictSnapshot, UserEntrySnapshot, DEFAULT_DECAY_HALF_LIFE_MS,
    PROMOTION_COMMIT_THRESHOLD,
};
pub use xiaohe_table::{
    display_pinyin, encode_14key_seq, enumerate_syllable_candidates_for_key_pair,
    enumerate_valid_syllables_for_key_pair, full_pinyin_to_code, is_valid_syllable,
    key_id_for_char, letters_for_key_id, resolve_ascii_alias, xiaohe_table_sha256, LayoutId,
    XiaoheTable, XIAOHE_SYLLABLE_COUNT,
};

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
