//! Streaming/bounded dictionary importer converting `.scel`, `.dict.yaml`, `.txt`, and `.csv`
//! into atomically replaced `TNSHD1` overlay shards.
//!
//! Enforces:
//! - Maximum input file size & maximum expanded entry count caps.
//! - Safe UTF-8 / UTF-16LE decoding with explicit error handling (never panics on corrupt input).
//! - `import_id`-keyed cooperative cancellation via `AtomicBool`.
//! - Atomic output emission via temp file + `sync_all()` + rename.
//! - Progress callback reporting via `ImportProgressCallback`.

use crate::binary_format::{
    CommonHeader, TnshdEntry, TnshdFile, FORMAT_VERSION_V1, MAGIC_TNSHD1, TNSHD1_HEADER_SIZE,
};
use crate::engine::{
    DictImportFormat, ImeCoreError, ImportProgressCallback, ShardInfo, FLOW_LOCAL_DECODE,
    SOURCE_CONTACTS,
};
use crate::xiaohe_table::{full_pinyin_to_code, is_valid_syllable, xiaohe_table_sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_64;

pub const DEFAULT_MAX_FILE_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB
pub const DEFAULT_MAX_ENTRIES: usize = 500_000;
pub const DEFAULT_MAX_SYLLABLES: usize = 16;
pub const DEFAULT_MAX_WORD_BYTES: usize = 128;
pub const DEFAULT_PROGRESS_INTERVAL: usize = 512;

const SCEL_HEADER_MAGIC_LEN: usize = 8;
const SCEL_MAGIC_DCS: [u8; 8] = [0x40, 0x15, 0x00, 0x00, 0x44, 0x43, 0x53, 0x01];
const SCEL_MAGIC_ECS: [u8; 8] = [0x40, 0x15, 0x00, 0x00, 0x45, 0x43, 0x53, 0x01];
const SCEL_PINYIN_OFFSET: usize = 0x1540;
const SCEL_WORD_OFFSET: usize = 0x2628;
const SCEL_PINYIN_MAGIC: [u8; 4] = [0x9D, 0x01, 0x00, 0x00];

#[derive(Debug, Clone, Copy)]
pub struct ImportLimits {
    pub max_file_bytes: u64,
    pub max_entries: usize,
    pub max_syllables: usize,
    pub max_word_bytes: usize,
    pub progress_interval: usize,
}

impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_syllables: DEFAULT_MAX_SYLLABLES,
            max_word_bytes: DEFAULT_MAX_WORD_BYTES,
            progress_interval: DEFAULT_PROGRESS_INTERVAL,
        }
    }
}

/// Cooperative cancellation handle keyed by `import_id`.
#[derive(Debug, Clone, Default)]
pub struct ImportCancellationToken {
    flag: Arc<AtomicBool>,
}

impl ImportCancellationToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

fn sanitize_flows(source_flags: u32, allowed_flows: u32) -> u32 {
    if source_flags & SOURCE_CONTACTS != 0 {
        allowed_flows & FLOW_LOCAL_DECODE
    } else {
        allowed_flows
    }
}

fn check_cancelled(token: Option<&ImportCancellationToken>) -> Result<(), ImeCoreError> {
    if token.map(|t| t.is_cancelled()).unwrap_or(false) {
        Err(ImeCoreError::ImportCancelled)
    } else {
        Ok(())
    }
}

fn convert_pinyin_field_to_xiaohe(pinyin_raw: &str, max_syllables: usize) -> Option<String> {
    let trimmed = pinyin_raw.trim().trim_start_matches('\'');
    if trimmed.is_empty() {
        return None;
    }

    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_ascii_whitespace() || c == '\'' || c == '-' || c == '_')
        .filter(|t| !t.is_empty())
        .collect();
    if tokens.is_empty() || tokens.len() > max_syllables {
        return None;
    }

    // Standard case: space/apostrophe-separated full pinyin tokens.
    let mut code = String::with_capacity(tokens.len() * 2);
    let mut all_ok = true;
    for tok in &tokens {
        let lower = tok.to_ascii_lowercase();
        let cleaned: String = lower
            .chars()
            .filter(|c| c.is_ascii_lowercase() || *c == 'ü')
            .collect();
        if let Some(c) = full_pinyin_to_code(&cleaned) {
            code.push_str(c);
        } else {
            all_ok = false;
            break;
        }
    }
    if all_ok && !code.is_empty() && code.len() % 2 == 0 {
        return Some(code);
    }

    // Fallback: single compact pre-encoded Xiaohe ASCII token (even length, all valid 410 codes).
    if tokens.len() == 1 {
        let lower = tokens[0].to_ascii_lowercase();
        if lower.is_ascii()
            && lower.len() >= 2
            && lower.len() % 2 == 0
            && lower.len() / 2 <= max_syllables
        {
            let mut valid = true;
            for chunk in lower.as_bytes().chunks_exact(2) {
                let s = std::str::from_utf8(chunk).ok()?;
                if !is_valid_syllable(s) {
                    valid = false;
                    break;
                }
            }
            if valid {
                return Some(lower);
            }
        }
    }

    None
}

fn freq_to_score_ln(raw_freq: f64) -> f32 {
    if !raw_freq.is_finite() || raw_freq <= 0.0 {
        0.0
    } else {
        (1.0 + raw_freq).ln() as f32
    }
}

fn validate_and_insert_entry(
    dedup: &mut BTreeMap<(String, String), TnshdEntry>,
    word: &str,
    code: String,
    raw_freq: f64,
    source_flags: u32,
    allowed_flows: u32,
    limits: ImportLimits,
) -> Result<bool, ImeCoreError> {
    let w = word.trim();
    if w.is_empty() || w.len() > limits.max_word_bytes {
        return Ok(false);
    }
    let syl_count = code.len() / 2;
    if syl_count == 0 || syl_count > limits.max_syllables || code.len() % 2 != 0 {
        return Ok(false);
    }
    // Enforce cap before inserting a brand-new unique entry.
    let key = (code.clone(), w.to_string());
    let score_ln = freq_to_score_ln(raw_freq);
    let safe_flows = sanitize_flows(source_flags, allowed_flows);
    if let Some(existing) = dedup.get_mut(&key) {
        if score_ln > existing.freq_score_ln {
            existing.freq_score_ln = score_ln;
        }
        existing.source_flags |= source_flags;
        existing.allowed_flows = sanitize_flows(existing.source_flags, existing.allowed_flows & safe_flows);
        return Ok(false);
    }
    if dedup.len() >= limits.max_entries {
        return Err(ImeCoreError::ImportFailed);
    }
    dedup.insert(
        key,
        TnshdEntry {
            code,
            word: w.to_string(),
            freq_score_ln: score_ln,
            source_flags,
            allowed_flows: safe_flows,
        },
    );
    Ok(true)
}

fn decode_utf16le_slice(bytes: &[u8]) -> Result<String, ImeCoreError> {
    if bytes.len() % 2 != 0 {
        return Err(ImeCoreError::ImportFailed);
    }
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let s = String::from_utf16(&units).map_err(|_| ImeCoreError::ImportFailed)?;
    Ok(s.trim_end_matches('\0').to_string())
}

fn decode_text_bytes(bytes: &[u8]) -> Result<String, ImeCoreError> {
    if bytes.starts_with(&[0xFF, 0xFE]) {
        return decode_utf16le_slice(&bytes[2..]);
    }
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let rest = &bytes[2..];
        if rest.len() % 2 != 0 {
            return Err(ImeCoreError::ImportFailed);
        }
        let units: Vec<u16> = rest
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16(&units).map_err(|_| ImeCoreError::ImportFailed);
    }
    let stripped = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if let Ok(s) = std::str::from_utf8(stripped) {
        return Ok(s.to_string());
    }
    // Reject invalid encoding safely rather than silently mangling bytes.
    Err(ImeCoreError::ImportFailed)
}

fn read_file_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, ImeCoreError> {
    let meta = std::fs::metadata(path).map_err(|_| ImeCoreError::IoError)?;
    if !meta.is_file() {
        return Err(ImeCoreError::ImportFailed);
    }
    if meta.len() > max_bytes {
        return Err(ImeCoreError::ImportFailed);
    }
    let f = File::open(path).map_err(|_| ImeCoreError::IoError)?;
    let cap = meta.len() as usize;
    let mut buf = Vec::with_capacity(cap.min(4 * 1024 * 1024));
    f.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|_| ImeCoreError::IoError)?;
    if buf.len() as u64 > max_bytes {
        return Err(ImeCoreError::ImportFailed);
    }
    Ok(buf)
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, ImeCoreError> {
    let end = off.checked_add(2).ok_or(ImeCoreError::ImportFailed)?;
    let slice = buf.get(off..end).ok_or(ImeCoreError::ImportFailed)?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn parse_scel(
    bytes: &[u8],
    source_flags: u32,
    allowed_flows: u32,
    limits: ImportLimits,
    cancel_token: Option<&ImportCancellationToken>,
    progress_cb: Option<&dyn ImportProgressCallback>,
) -> Result<BTreeMap<(String, String), TnshdEntry>, ImeCoreError> {
    if bytes.len() < SCEL_WORD_OFFSET {
        return Err(ImeCoreError::ImportFailed);
    }
    let magic = &bytes[..SCEL_HEADER_MAGIC_LEN];
    if magic != SCEL_MAGIC_DCS && magic != SCEL_MAGIC_ECS {
        return Err(ImeCoreError::ImportFailed);
    }
    if &bytes[SCEL_PINYIN_OFFSET..SCEL_PINYIN_OFFSET + 4] != &SCEL_PINYIN_MAGIC {
        return Err(ImeCoreError::ImportFailed);
    }

    // 1. Parse pinyin table between 0x1544 and 0x2628.
    let mut py_table: BTreeMap<u16, String> = BTreeMap::new();
    let mut pos = SCEL_PINYIN_OFFSET + 4;
    while pos + 4 <= SCEL_WORD_OFFSET {
        let idx = read_u16_le(bytes, pos)?;
        let len = read_u16_le(bytes, pos + 2)? as usize;
        if idx == 0 && len == 0 && !py_table.is_empty() {
            break;
        }
        pos += 4;
        let end = pos.checked_add(len).ok_or(ImeCoreError::ImportFailed)?;
        if end > SCEL_WORD_OFFSET || len == 0 {
            return Err(ImeCoreError::ImportFailed);
        }
        let py_str = decode_utf16le_slice(&bytes[pos..end])?;
        py_table.insert(idx, py_str);
        pos = end;
    }
    if py_table.is_empty() {
        return Err(ImeCoreError::ImportFailed);
    }

    // 2. Parse word blocks starting at 0x2628.
    let mut dedup = BTreeMap::new();
    let mut parsed_total = 0usize;
    pos = SCEL_WORD_OFFSET;
    let total_hint = (bytes.len().saturating_sub(SCEL_WORD_OFFSET) / 16).min(limits.max_entries) as u32;

    while pos < bytes.len() {
        check_cancelled(cancel_token)?;
        if pos + 4 > bytes.len() {
            return Err(ImeCoreError::ImportFailed);
        }
        let same_count = read_u16_le(bytes, pos)? as usize;
        let py_byte_len = read_u16_le(bytes, pos + 2)? as usize;
        pos += 4;
        if py_byte_len % 2 != 0 {
            return Err(ImeCoreError::ImportFailed);
        }
        let py_end = pos.checked_add(py_byte_len).ok_or(ImeCoreError::ImportFailed)?;
        if py_end > bytes.len() {
            return Err(ImeCoreError::ImportFailed);
        }

        let mut py_tokens = Vec::with_capacity(py_byte_len / 2);
        let mut py_valid = true;
        for off in (pos..py_end).step_by(2) {
            let idx = read_u16_le(bytes, off)?;
            if let Some(tok) = py_table.get(&idx) {
                py_tokens.push(tok.as_str());
            } else {
                py_valid = false;
            }
        }
        pos = py_end;

        let xiaohe_code = if py_valid && !py_tokens.is_empty() {
            convert_pinyin_field_to_xiaohe(&py_tokens.join(" "), limits.max_syllables)
        } else {
            None
        };

        for _ in 0..same_count {
            check_cancelled(cancel_token)?;
            let word_len = read_u16_le(bytes, pos)? as usize;
            pos += 2;
            let word_end = pos.checked_add(word_len).ok_or(ImeCoreError::ImportFailed)?;
            if word_end > bytes.len() {
                return Err(ImeCoreError::ImportFailed);
            }
            let word = decode_utf16le_slice(&bytes[pos..word_end])?;
            pos = word_end;

            let ext_len = read_u16_le(bytes, pos)? as usize;
            pos += 2;
            let ext_end = pos.checked_add(ext_len).ok_or(ImeCoreError::ImportFailed)?;
            if ext_end > bytes.len() {
                return Err(ImeCoreError::ImportFailed);
            }
            let raw_freq = if ext_len >= 2 {
                read_u16_le(bytes, pos)? as f64
            } else {
                1.0
            };
            pos = ext_end;

            if let Some(ref code) = xiaohe_code {
                if validate_and_insert_entry(
                    &mut dedup,
                    &word,
                    code.clone(),
                    raw_freq,
                    source_flags,
                    allowed_flows,
                    limits,
                )? {
                    parsed_total += 1;
                    if parsed_total % limits.progress_interval.max(1) == 0 {
                        if let Some(cb) = progress_cb {
                            cb.on_progress(parsed_total as u32, total_hint.max(parsed_total as u32));
                        }
                    }
                }
            }
        }
    }

    if let Some(cb) = progress_cb {
        cb.on_progress(dedup.len() as u32, dedup.len() as u32);
    }
    Ok(dedup)
}

fn parse_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn parse_text_entries<R: BufRead>(
    reader: R,
    format: DictImportFormat,
    source_flags: u32,
    allowed_flows: u32,
    limits: ImportLimits,
    total_hint: u32,
    cancel_token: Option<&ImportCancellationToken>,
    progress_cb: Option<&dyn ImportProgressCallback>,
) -> Result<BTreeMap<(String, String), TnshdEntry>, ImeCoreError> {
    let mut dedup = BTreeMap::new();
    let mut parsed_total = 0usize;
    let mut in_yaml_header = false;
    let mut seen_yaml_ellipsis = false;
    let mut csv_checked_header = false;
    let mut csv_pinyin_first = false;

    for (line_idx, line_res) in reader.lines().enumerate() {
        if line_idx % 64 == 0 {
            check_cancelled(cancel_token)?;
        }
        let line = line_res.map_err(|_| ImeCoreError::ImportFailed)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if format == DictImportFormat::RimeYaml {
            if !seen_yaml_ellipsis {
                if line_idx == 0 && trimmed == "---" {
                    in_yaml_header = true;
                    continue;
                }
                if trimmed == "..." {
                    in_yaml_header = false;
                    seen_yaml_ellipsis = true;
                    continue;
                }
                if in_yaml_header {
                    continue;
                }
            }
            if trimmed.starts_with('#') {
                continue;
            }
        } else if trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }

        let (word, pinyin_field, raw_freq): (String, String, f64) = match format {
            DictImportFormat::RimeYaml => {
                let parts: Vec<&str> = trimmed.split('\t').collect();
                if parts.len() < 2 {
                    continue;
                }
                let freq = parts
                    .get(2)
                    .and_then(|s| s.trim().trim_end_matches('%').parse::<f64>().ok())
                    .unwrap_or(1.0);
                (parts[0].to_string(), parts[1].to_string(), freq)
            }
            DictImportFormat::Csv => {
                let fields = parse_csv_fields(trimmed);
                if fields.len() < 2 {
                    continue;
                }
                if !csv_checked_header {
                    csv_checked_header = true;
                    let f0 = fields[0].to_ascii_lowercase();
                    let f1 = fields[1].to_ascii_lowercase();
                    if (f0 == "word" || f0 == "text" || f0 == "词" || f0 == "词条")
                        && (f1.contains("pinyin") || f1.contains("code") || f1 == "拼音")
                    {
                        continue;
                    }
                    if (f0.contains("pinyin") || f0.contains("code") || f0 == "拼音")
                        && (f1 == "word" || f1 == "text" || f1 == "词" || f1 == "词条")
                    {
                        csv_pinyin_first = true;
                        continue;
                    }
                }
                let (w, p) = if csv_pinyin_first {
                    (&fields[1], &fields[0])
                } else {
                    (&fields[0], &fields[1])
                };
                let freq = fields
                    .get(2)
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(1.0);
                (w.clone(), p.clone(), freq)
            }
            DictImportFormat::PlainTxt => {
                if trimmed.contains('\t') {
                    let parts: Vec<&str> = trimmed.split('\t').collect();
                    if parts.len() < 2 {
                        continue;
                    }
                    let freq = parts
                        .get(2)
                        .and_then(|s| s.trim().parse::<f64>().ok())
                        .unwrap_or(1.0);
                    (parts[0].to_string(), parts[1].to_string(), freq)
                } else if trimmed.starts_with('\'') {
                    // Sogou plain-text export format: 'ni'hao 你好
                    let mut it = trimmed.split_whitespace();
                    let Some(py) = it.next() else { continue };
                    let Some(w) = it.next() else { continue };
                    let freq = it.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
                    (w.to_string(), py.to_string(), freq)
                } else if trimmed.contains(',') {
                    let fields = parse_csv_fields(trimmed);
                    if fields.len() < 2 {
                        continue;
                    }
                    let freq = fields
                        .get(2)
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(1.0);
                    (fields[0].clone(), fields[1].clone(), freq)
                } else {
                    // Whitespace-separated: word pinyin1 [pinyin2 ...] [freq]
                    let parts: Vec<&str> = trimmed.split_whitespace().collect();
                    if parts.len() < 2 {
                        continue;
                    }
                    let word = parts[0];
                    let last_is_freq = parts.len() >= 3 && parts.last().unwrap().parse::<f64>().is_ok();
                    let py_end = if last_is_freq { parts.len() - 1 } else { parts.len() };
                    let freq = if last_is_freq {
                        parts.last().unwrap().parse::<f64>().unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    (word.to_string(), parts[1..py_end].join(" "), freq)
                }
            }
            DictImportFormat::SogouScel | DictImportFormat::BaiduBdict => unreachable!(),
        };

        let Some(code) = convert_pinyin_field_to_xiaohe(&pinyin_field, limits.max_syllables) else {
            continue;
        };
        if validate_and_insert_entry(
            &mut dedup,
            &word,
            code,
            raw_freq,
            source_flags,
            allowed_flows,
            limits,
        )? {
            parsed_total += 1;
            if parsed_total % limits.progress_interval.max(1) == 0 {
                if let Some(cb) = progress_cb {
                    cb.on_progress(parsed_total as u32, total_hint.max(parsed_total as u32));
                }
            }
        }
    }

    if let Some(cb) = progress_cb {
        cb.on_progress(dedup.len() as u32, dedup.len() as u32);
    }
    Ok(dedup)
}

fn atomic_write_bytes(dst_path: &Path, bytes: &[u8], cancel_token: Option<&ImportCancellationToken>) -> Result<(), ImeCoreError> {
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|_| ImeCoreError::IoError)?;
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let fname = dst_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shard.tnshd1");
    let tmp_name = format!(".{fname}.{}.{nanos}.tmp", std::process::id());
    let tmp_path: PathBuf = dst_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));

    let write_res = (|| -> Result<(), ImeCoreError> {
        let mut f = File::create(&tmp_path).map_err(|_| ImeCoreError::IoError)?;
        f.write_all(bytes).map_err(|_| ImeCoreError::IoError)?;
        f.sync_all().map_err(|_| ImeCoreError::IoError)?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = check_cancelled(cancel_token) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    if std::fs::rename(&tmp_path, dst_path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(ImeCoreError::IoError);
    }
    Ok(())
}

/// Converts a supported dictionary file into an atomically-written `TNSHD1` overlay shard.
#[allow(clippy::too_many_arguments)]
pub fn import_dict_to_tnshd(
    src_path: &Path,
    format: DictImportFormat,
    dst_shard_path: &Path,
    source_flags: u32,
    allowed_flows: u32,
    limits: ImportLimits,
    cancel_token: Option<&ImportCancellationToken>,
    progress_cb: Option<&dyn ImportProgressCallback>,
) -> Result<ShardInfo, ImeCoreError> {
    check_cancelled(cancel_token)?;

    let safe_flows = sanitize_flows(source_flags, allowed_flows);
    let dedup = match format {
        DictImportFormat::SogouScel => {
            let bytes = read_file_bounded(src_path, limits.max_file_bytes)?;
            parse_scel(
                &bytes,
                source_flags,
                safe_flows,
                limits,
                cancel_token,
                progress_cb,
            )?
        }
        DictImportFormat::RimeYaml | DictImportFormat::PlainTxt | DictImportFormat::Csv => {
            let bytes = read_file_bounded(src_path, limits.max_file_bytes)?;
            let text = decode_text_bytes(&bytes)?;
            let total_hint = (text.lines().count().min(limits.max_entries)) as u32;
            parse_text_entries(
                BufReader::new(text.as_bytes()),
                format,
                source_flags,
                safe_flows,
                limits,
                total_hint,
                cancel_token,
                progress_cb,
            )?
        }
        DictImportFormat::BaiduBdict => return Err(ImeCoreError::ImportFailed),
    };

    check_cancelled(cancel_token)?;

    let entries: Vec<TnshdEntry> = dedup.into_values().collect();
    let word_count = entries.len() as u32;
    let shard_id_str = dst_shard_path.to_string_lossy().into_owned();
    let shard_file = TnshdFile {
        common: CommonHeader {
            magic: MAGIC_TNSHD1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNSHD1_HEADER_SIZE as u32,
            flags: 0,
            payload_size: 0,
            xiaohe_table_sha256: xiaohe_table_sha256(),
        },
        shard_id_hash: xxh3_64(shard_id_str.as_bytes()),
        default_source_flags: source_flags,
        default_allowed_flows: safe_flows,
        entries,
    };

    let encoded = shard_file.encode().map_err(|_| ImeCoreError::ImportFailed)?;
    atomic_write_bytes(dst_shard_path, &encoded, cancel_token)?;

    Ok(ShardInfo {
        shard_id: shard_id_str.clone(),
        display_name: shard_id_str,
        source_flags,
        allowed_flows: safe_flows,
        word_count,
        enabled: true,
    })
}

/// Builds a synthetic valid Sogou `.scel` binary buffer (used by tests and tooling).
#[cfg(test)]
pub fn build_test_scel(entries: &[(&[&str], &str, u16)]) -> Vec<u8> {
    let mut buf = vec![0u8; SCEL_WORD_OFFSET];
    buf[..SCEL_HEADER_MAGIC_LEN].copy_from_slice(&SCEL_MAGIC_DCS);
    buf[SCEL_PINYIN_OFFSET..SCEL_PINYIN_OFFSET + 4].copy_from_slice(&SCEL_PINYIN_MAGIC);

    // Collect unique pinyin tokens
    let mut py_to_idx: BTreeMap<String, u16> = BTreeMap::new();
    let mut py_list: Vec<(u16, String)> = Vec::new();
    for (pys, _, _) in entries {
        for &py in *pys {
            if !py_to_idx.contains_key(py) {
                let idx = py_list.len() as u16;
                py_to_idx.insert(py.to_string(), idx);
                py_list.push((idx, py.to_string()));
            }
        }
    }
    let mut p = SCEL_PINYIN_OFFSET + 4;
    for (idx, py) in py_list {
        let utf16: Vec<u8> = py.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        buf[p..p + 2].copy_from_slice(&idx.to_le_bytes());
        buf[p + 2..p + 4].copy_from_slice(&(utf16.len() as u16).to_le_bytes());
        buf[p + 4..p + 4 + utf16.len()].copy_from_slice(&utf16);
        p += 4 + utf16.len();
    }

    // Group entries by pinyin sequence
    let mut grouped: BTreeMap<Vec<u16>, Vec<(&str, u16)>> = BTreeMap::new();
    for (pys, word, freq) in entries {
        let idxs: Vec<u16> = pys.iter().map(|&py| py_to_idx[py]).collect();
        grouped.entry(idxs).or_default().push((*word, *freq));
    }

    for (idxs, words) in grouped {
        buf.extend_from_slice(&(words.len() as u16).to_le_bytes());
        buf.extend_from_slice(&((idxs.len() * 2) as u16).to_le_bytes());
        for idx in idxs {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        for (word, freq) in words {
            let utf16: Vec<u8> = word.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
            buf.extend_from_slice(&(utf16.len() as u16).to_le_bytes());
            buf.extend_from_slice(&utf16);
            // ext_len = 10 (freq u16 + 8 zero padding bytes)
            buf.extend_from_slice(&10u16.to_le_bytes());
            buf.extend_from_slice(&freq.to_le_bytes());
            buf.extend_from_slice(&[0u8; 8]);
        }
    }
    buf
}
