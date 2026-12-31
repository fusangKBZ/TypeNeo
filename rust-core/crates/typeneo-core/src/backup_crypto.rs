//! Real `TNBAK1` encrypted backup container matching `contracts/binary_format_spec.md` §6.
//!
//! Layout:
//! - 54B compact little-endian prefix (`TNBAK1`, version 1, `kdf_id=1` Argon2id,
//!   `aead_id=1` AES-256-GCM, `m_kib=65536`, `t=3`, `p=1`, random 16B salt, random 12B nonce,
//!   `aad_json_len`) + `aad_json_utf8`.
//! - AES-256-GCM ciphertext + 16B tag authenticating the ENTIRE unencrypted header + AAD bytes.
//! - Decrypted TLV stream: `0x01` rust personal snapshot, `0x02` `phrases_json`,
//!   optional `0x03` `touch_calib_json`, `0xFF` SHA-256 checksum.
//!
//! Pure-Rust dependencies only (`argon2`, `aes-gcm`, `rand`) for clean Android cross-compile.

use crate::binary_format::{
    decode_tnbak_tlv, encode_tnbak_tlv, TnbakPrefix, FORMAT_VERSION_V1, TLV_PHRASES_JSON,
    TLV_RUST_PERSONAL_DB, TLV_TOUCH_CALIB_JSON,
};
use crate::engine::{ImeCoreError, RestoreMode};
use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use argon2::{Algorithm, Argon2, Params, Version};
use rand::rngs::OsRng;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const KDF_ID_ARGON2ID: u8 = 1;
pub const AEAD_ID_AES_256_GCM: u8 = 1;
pub const DEFAULT_ARGON2_M_KIB: u32 = 65_536;
pub const DEFAULT_ARGON2_T_COST: u32 = 3;
pub const DEFAULT_ARGON2_P_COST: u32 = 1;
pub const GCM_TAG_LEN: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdfParams {
    pub m_kib: u32,
    pub t_cost: u32,
    pub p_cost: u32,
}

impl Default for KdfParams {
    fn default() -> Self {
        Self {
            m_kib: DEFAULT_ARGON2_M_KIB,
            t_cost: DEFAULT_ARGON2_T_COST,
            p_cost: DEFAULT_ARGON2_P_COST,
        }
    }
}

impl KdfParams {
    pub fn validate(self) -> Result<(), ImeCoreError> {
        if !(8..=512 * 1024).contains(&self.m_kib)
            || !(1..=32).contains(&self.t_cost)
            || !(1..=16).contains(&self.p_cost)
        {
            return Err(ImeCoreError::BackupFormatInvalid);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecryptedTnbak {
    pub schema_version: u32,
    pub created_epoch_ms: u64,
    pub includes_touch_calib: bool,
    pub rust_personal_db_json: String,
    pub phrases_json: String,
    pub touch_calib_json: Option<String>,
}

/// Persisted staging payload written atomically during `prepare_restore_tnbak`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StagedRestoreFile {
    pub restore_id: String,
    pub rust_gen: u64,
    pub schema_version: u32,
    pub mode: String,
    pub import_touch_calib: bool,
    pub rust_personal_db_json: String,
    pub pending_phrases_json: String,
    pub touch_calib_json: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub imported_ext_words: Vec<crate::user_dict::ImportedExtWordSnapshot>,
}

pub fn restore_mode_label(mode: RestoreMode) -> &'static str {
    match mode {
        RestoreMode::Merge => "merge",
        RestoreMode::Overwrite => "overwrite",
    }
}

fn derive_key_argon2id(
    passphrase: &[u8],
    salt: &[u8; 16],
    params: KdfParams,
) -> Result<[u8; 32], ImeCoreError> {
    params.validate()?;
    let a2_params = Params::new(params.m_kib, params.t_cost, params.p_cost, Some(32))
        .map_err(|_| ImeCoreError::BackupCryptoFailed)?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, a2_params);
    let mut key = [0u8; 32];
    argon2
        .hash_password_into(passphrase, salt, &mut key)
        .map_err(|_| ImeCoreError::BackupCryptoFailed)?;
    Ok(key)
}

/// Seals a `TNBAK1` backup container with Argon2id + AES-256-GCM authenticating the full header + AAD.
pub fn seal_tnbak(
    passphrase: &str,
    rust_personal_db_json: &str,
    phrases_json: &str,
    touch_calib_json: Option<&str>,
    created_epoch_ms: u64,
    kdf_params: KdfParams,
) -> Result<Vec<u8>, ImeCoreError> {
    if passphrase.is_empty() {
        return Err(ImeCoreError::BackupCryptoFailed);
    }
    kdf_params.validate()?;

    let mut salt = [0u8; 16];
    let mut nonce_bytes = [0u8; 12];
    OsRng.fill_bytes(&mut salt);
    OsRng.fill_bytes(&mut nonce_bytes);

    let key_bytes = derive_key_argon2id(passphrase.as_bytes(), &salt, kdf_params)?;
    let includes_touch_calib = touch_calib_json.is_some();

    let mut records: Vec<(u8, &[u8])> = vec![
        (TLV_RUST_PERSONAL_DB, rust_personal_db_json.as_bytes()),
        (TLV_PHRASES_JSON, phrases_json.as_bytes()),
    ];
    if let Some(tc) = touch_calib_json {
        records.push((TLV_TOUCH_CALIB_JSON, tc.as_bytes()));
    }
    let tlv = encode_tnbak_tlv(&records);

    let aad_json_utf8 = serde_json::json!({
        "schema_version": 1u32,
        "created_epoch_ms": created_epoch_ms,
        "includes_touch_calib": includes_touch_calib,
    })
    .to_string();

    let prefix = TnbakPrefix {
        format_version: FORMAT_VERSION_V1,
        kdf_id: KDF_ID_ARGON2ID,
        aead_id: AEAD_ID_AES_256_GCM,
        argon2_m_kib: kdf_params.m_kib,
        argon2_t_cost: kdf_params.t_cost,
        argon2_p_cost: kdf_params.p_cost,
        salt,
        nonce: nonce_bytes,
        aad_json_utf8,
    };

    let mut out = prefix.write_header();
    let aad_len = out.len();
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key_bytes));
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(
            nonce,
            Payload {
                msg: &tlv,
                aad: &out[..aad_len],
            },
        )
        .map_err(|_| ImeCoreError::BackupCryptoFailed)?;

    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Verifies header/AAD, derives key with Argon2id, decrypts AES-256-GCM, and verifies TLV checksum.
///
/// Any wrong passphrase or tampering of header/AAD/salt/nonce/ciphertext/tag returns
/// `Err(ImeCoreError::BackupCryptoFailed)`.
pub fn open_tnbak(raw: &[u8], passphrase: &str) -> Result<DecryptedTnbak, ImeCoreError> {
    if passphrase.is_empty() {
        return Err(ImeCoreError::BackupCryptoFailed);
    }
    let (prefix, aad_header, body) =
        TnbakPrefix::parse_and_verify_aad(raw).map_err(|_| ImeCoreError::BackupFormatInvalid)?;
    if prefix.kdf_id != KDF_ID_ARGON2ID || prefix.aead_id != AEAD_ID_AES_256_GCM {
        return Err(ImeCoreError::BackupFormatInvalid);
    }
    let kdf_params = KdfParams {
        m_kib: prefix.argon2_m_kib,
        t_cost: prefix.argon2_t_cost,
        p_cost: prefix.argon2_p_cost,
    };
    kdf_params.validate()?;
    if body.len() < GCM_TAG_LEN {
        return Err(ImeCoreError::BackupFormatInvalid);
    }

    let aad_val: serde_json::Value =
        serde_json::from_str(&prefix.aad_json_utf8).map_err(|_| ImeCoreError::BackupFormatInvalid)?;
    let schema_version = aad_val["schema_version"]
        .as_u64()
        .ok_or(ImeCoreError::BackupFormatInvalid)? as u32;
    let created_epoch_ms = aad_val["created_epoch_ms"]
        .as_u64()
        .ok_or(ImeCoreError::BackupFormatInvalid)?;
    let includes_touch_calib = aad_val["includes_touch_calib"]
        .as_bool()
        .ok_or(ImeCoreError::BackupFormatInvalid)?;

    let key_bytes = derive_key_argon2id(passphrase.as_bytes(), &prefix.salt, kdf_params)?;
    let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(&key_bytes));
    let nonce = Nonce::from_slice(&prefix.nonce);
    let plaintext = cipher
        .decrypt(
            nonce,
            Payload {
                msg: body,
                aad: aad_header,
            },
        )
        .map_err(|_| ImeCoreError::BackupCryptoFailed)?;

    let records = decode_tnbak_tlv(&plaintext).map_err(|_| ImeCoreError::BackupFormatInvalid)?;
    let rust_personal_db_json = records
        .iter()
        .find(|(t, _)| *t == TLV_RUST_PERSONAL_DB)
        .and_then(|(_, v)| String::from_utf8(v.clone()).ok())
        .ok_or(ImeCoreError::BackupFormatInvalid)?;
    let phrases_json = records
        .iter()
        .find(|(t, _)| *t == TLV_PHRASES_JSON)
        .and_then(|(_, v)| String::from_utf8(v.clone()).ok())
        .ok_or(ImeCoreError::BackupFormatInvalid)?;
    let touch_calib_json = if includes_touch_calib {
        records
            .iter()
            .find(|(t, _)| *t == TLV_TOUCH_CALIB_JSON)
            .and_then(|(_, v)| String::from_utf8(v.clone()).ok())
    } else {
        None
    };

    Ok(DecryptedTnbak {
        schema_version,
        created_epoch_ms,
        includes_touch_calib,
        rust_personal_db_json,
        phrases_json,
        touch_calib_json,
    })
}

pub fn atomic_write_file(dst_path: &Path, bytes: &[u8]) -> Result<(), ImeCoreError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|_| ImeCoreError::IoError)?;
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = dst_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("backup.tmp");
    let tmp_name = format!(".{fname}.{}.{nanos}.{seq}.tmp", std::process::id());
    let tmp_path = dst_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));
    let res = (|| -> Result<(), ImeCoreError> {
        let mut f = File::create(&tmp_path).map_err(|_| ImeCoreError::IoError)?;
        f.write_all(bytes).map_err(|_| ImeCoreError::IoError)?;
        f.sync_all().map_err(|_| ImeCoreError::IoError)?;
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if std::fs::rename(&tmp_path, dst_path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ImeCoreError::IoError);
    }
    #[cfg(unix)]
    if let Some(parent) = dst_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

pub fn staging_file_path(data_dir: &str, restore_id: &str) -> PathBuf {
    let safe_id: String = restore_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Path::new(data_dir)
        .join("restore_staging")
        .join(format!("{safe_id}.json"))
}
