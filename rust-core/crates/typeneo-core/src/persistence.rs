//! Atomic local persistence under `<data_dir>/personal/` and read-only cold-start loading.
//!
//! Files persisted (all skipped as no-ops when `data_dir.trim().is_empty()`):
//! - `<data_dir>/personal/user_dict.json`
//! - `<data_dir>/personal/touch_calib.json`
//! - `<data_dir>/personal/shards_registry.json`
//!
//! All `load_*` and `read_*` functions are strictly read-only: they never create directories
//! or files and ignore missing/corrupt files gracefully.

use crate::backup_crypto::atomic_write_file;
use crate::engine::{ImeCoreError, ShardInfo};
use crate::touch_model::TouchModel;
use crate::user_dict::UserDict;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const PERSONAL_DIR_NAME: &str = "personal";
pub const USER_DICT_FILE: &str = "user_dict.json";
pub const TOUCH_CALIB_FILE: &str = "touch_calib.json";
pub const SHARDS_REGISTRY_FILE: &str = "shards_registry.json";
pub const CORE_SHARD_ID: &str = "core_zh_v1";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PersistedShardRecord {
    pub shard_id: String,
    pub path: String,
    pub source_flags: u32,
    pub allowed_flows: u32,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardsRegistryFile {
    pub schema_version: u32,
    #[serde(default)]
    pub shards: Vec<PersistedShardRecord>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ActiveRestorePointer {
    pub restore_id: Option<String>,
    pub rust_gen: Option<u64>,
    pub state: Option<String>,
}

fn personal_dir(data_dir: &str) -> Option<PathBuf> {
    if data_dir.trim().is_empty() {
        return None;
    }
    Some(Path::new(data_dir).join(PERSONAL_DIR_NAME))
}

pub fn user_dict_path(data_dir: &str) -> Option<PathBuf> {
    personal_dir(data_dir).map(|d| d.join(USER_DICT_FILE))
}

pub fn touch_calib_path(data_dir: &str) -> Option<PathBuf> {
    personal_dir(data_dir).map(|d| d.join(TOUCH_CALIB_FILE))
}

pub fn shards_registry_path(data_dir: &str) -> Option<PathBuf> {
    personal_dir(data_dir).map(|d| d.join(SHARDS_REGISTRY_FILE))
}

pub fn load_user_dict(data_dir: &str) -> Option<UserDict> {
    let path = user_dict_path(data_dir)?;
    let raw = std::fs::read_to_string(path).ok()?;
    UserDict::from_snapshot_json(&raw).ok()
}

pub fn save_user_dict(data_dir: &str, dict: &UserDict) -> Result<(), ImeCoreError> {
    let Some(path) = user_dict_path(data_dir) else {
        return Ok(());
    };
    let json = dict.to_snapshot_json().map_err(|_| ImeCoreError::IoError)?;
    atomic_write_file(&path, json.as_bytes())
}

pub fn load_touch_calib(data_dir: &str) -> Option<TouchModel> {
    let path = touch_calib_path(data_dir)?;
    let raw = std::fs::read_to_string(path).ok()?;
    let mut tm = TouchModel::new();
    tm.import_calibration_json(&raw, true).ok()?;
    Some(tm)
}

pub fn save_touch_calib(data_dir: &str, touch_model: &TouchModel) -> Result<(), ImeCoreError> {
    let Some(path) = touch_calib_path(data_dir) else {
        return Ok(());
    };
    let json = touch_model
        .to_calibration_json()
        .map_err(|_| ImeCoreError::IoError)?;
    atomic_write_file(&path, json.as_bytes())
}

pub fn load_shards_registry(data_dir: &str) -> Option<ShardsRegistryFile> {
    let path = shards_registry_path(data_dir)?;
    let raw = std::fs::read_to_string(path).ok()?;
    let reg: ShardsRegistryFile = serde_json::from_str(&raw).ok()?;
    if reg.schema_version != 1 {
        return None;
    }
    Some(reg)
}

pub fn save_shards_registry(
    data_dir: &str,
    shards: &BTreeMap<String, ShardInfo>,
) -> Result<(), ImeCoreError> {
    let Some(path) = shards_registry_path(data_dir) else {
        return Ok(());
    };
    let records: Vec<PersistedShardRecord> = shards
        .values()
        .filter(|info| info.shard_id != CORE_SHARD_ID)
        .map(|info| PersistedShardRecord {
            shard_id: info.shard_id.clone(),
            path: info.shard_id.clone(),
            source_flags: info.source_flags,
            allowed_flows: info.allowed_flows,
            enabled: info.enabled,
        })
        .collect();
    let file = ShardsRegistryFile {
        schema_version: 1,
        shards: records,
    };
    let bytes = serde_json::to_vec(&file).map_err(|_| ImeCoreError::IoError)?;
    atomic_write_file(&path, &bytes)
}

pub fn read_active_restore_pointer(path: &Path) -> Option<ActiveRestorePointer> {
    if !path.is_file() {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<ActiveRestorePointer>(&raw).ok()
}
