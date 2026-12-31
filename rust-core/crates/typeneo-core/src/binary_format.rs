//! Binary format readers & writers strictly matching `contracts/binary_format_spec.md` (C-5c v1).
//! All multi-byte integers and IEEE-754 floats are little-endian; all sections are 8-byte aligned.

use crate::xiaohe_table::{encode_14key_seq, LayoutId};
use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub const FORMAT_VERSION_V1: u16 = 1;
pub const COMMON_HEADER_SIZE: usize = 64;
pub const TNDAT1_HEADER_SIZE: usize = 144;
pub const TNGM1_HEADER_SIZE: usize = 216;
pub const TNSHD1_HEADER_SIZE: usize = 112;
pub const TNENW1_HEADER_SIZE: usize = 120;
pub const TNBAK1_FIXED_PREFIX_SIZE: usize = 54;

pub const TNDAT1_POSTING_INDEX_SIZE: usize = 16;
pub const TNDAT1_WORD_ENTRY_SIZE: usize = 24;
pub const TNGM1_NGRAM_RECORD_SIZE: usize = 16;
pub const TNSHD1_RECORD_SIZE: usize = 32;
pub const TNENW1_INDEX_RECORD_SIZE: usize = 16;
pub const TNENW1_ENTRY_RECORD_SIZE: usize = 20;

pub const TNGM1_XXH3_SEED: u64 = 0x544E_474D_3030_3031_u64;
pub const TNGM1_EMPTY_SENTINEL: u64 = 0xFFFF_FFFF_FFFF_FFFF_u64;
pub const TNGM1_REMAPPED_KEY: u64 = 0xFFFF_FFFF_FFFF_FFFE_u64;
pub const LN_10: f64 = std::f64::consts::LN_10;

pub const MAGIC_TNDAT1: &str = "TNDAT1";
pub const MAGIC_TNGM1: &str = "TNGM1";
pub const MAGIC_TNSHD1: &str = "TNSHD1";
pub const MAGIC_TNENW1: &str = "TNENW1";
pub const MAGIC_TNBAK1: &str = "TNBAK1";

pub const TLV_RUST_PERSONAL_DB: u8 = 0x01;
pub const TLV_PHRASES_JSON: u8 = 0x02;
pub const TLV_TOUCH_CALIB_JSON: u8 = 0x03;
pub const TLV_END_CHECKSUM: u8 = 0xFF;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BinaryFormatError {
    #[error("buffer too short: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    #[error("invalid magic: expected {expected:?}, got {actual:?}")]
    InvalidMagic { expected: String, actual: String },
    #[error("unsupported format_version: {0}")]
    UnsupportedVersion(u16),
    #[error("invalid header_size: expected {expected}, got {actual}")]
    InvalidHeaderSize { expected: usize, actual: usize },
    #[error("unknown flags: {0:#x}")]
    UnknownFlags(u32),
    #[error("payload size mismatch: header={header_total}, file={file_len}")]
    PayloadSizeMismatch { header_total: usize, file_len: usize },
    #[error("section offset unaligned (not 8-byte aligned): {0}")]
    UnalignedOffset(u64),
    #[error("invalid UTF-8 string pool slice")]
    InvalidUtf8,
    #[error("invalid field value: {0}")]
    InvalidField(String),
    #[error("TLV checksum mismatch")]
    ChecksumMismatch,
}

fn align8(n: usize) -> usize {
    (n + 7) & !7
}

fn pad_to_align8(buf: &mut Vec<u8>) {
    let target = align8(buf.len());
    if target > buf.len() {
        buf.resize(target, 0);
    }
}

fn read_u8(buf: &[u8], off: usize) -> Result<u8, BinaryFormatError> {
    buf.get(off).copied().ok_or(BinaryFormatError::Truncated {
        expected: off + 1,
        actual: buf.len(),
    })
}

fn read_u16(buf: &[u8], off: usize) -> Result<u16, BinaryFormatError> {
    let end = off + 2;
    let slice = buf.get(off..end).ok_or(BinaryFormatError::Truncated {
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u16::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u32(buf: &[u8], off: usize) -> Result<u32, BinaryFormatError> {
    let end = off + 4;
    let slice = buf.get(off..end).ok_or(BinaryFormatError::Truncated {
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_i32(buf: &[u8], off: usize) -> Result<i32, BinaryFormatError> {
    let end = off + 4;
    let slice = buf.get(off..end).ok_or(BinaryFormatError::Truncated {
        expected: end,
        actual: buf.len(),
    })?;
    Ok(i32::from_le_bytes(slice.try_into().unwrap()))
}

fn read_u64(buf: &[u8], off: usize) -> Result<u64, BinaryFormatError> {
    let end = off + 8;
    let slice = buf.get(off..end).ok_or(BinaryFormatError::Truncated {
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

fn read_f32(buf: &[u8], off: usize) -> Result<f32, BinaryFormatError> {
    Ok(f32::from_bits(read_u32(buf, off)?))
}

fn write_magic(out: &mut Vec<u8>, magic: &str) {
    let mut raw = [0u8; 6];
    let bytes = magic.as_bytes();
    let copy_len = bytes.len().min(6);
    raw[..copy_len].copy_from_slice(&bytes[..copy_len]);
    out.extend_from_slice(&raw);
}

fn strip_magic(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

fn check_align8(off: u64) -> Result<(), BinaryFormatError> {
    if off % 8 != 0 {
        return Err(BinaryFormatError::UnalignedOffset(off));
    }
    Ok(())
}

// ==================== 1. Common 64-byte Header ====================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommonHeader {
    pub magic: String,
    pub format_version: u16,
    pub header_size: u32,
    pub flags: u32,
    pub payload_size: u64,
    pub xiaohe_table_sha256: [u8; 32],
}

impl CommonHeader {
    pub fn write_into(&self, out: &mut Vec<u8>) {
        write_magic(out, &self.magic);
        out.extend_from_slice(&self.format_version.to_le_bytes());
        out.extend_from_slice(&self.header_size.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.payload_size.to_le_bytes());
        out.extend_from_slice(&self.xiaohe_table_sha256);
        out.extend_from_slice(&[0u8; 8]); // reserved_common
    }

    pub fn parse(
        buf: &[u8],
        expected_magic: &str,
        expected_header_size: usize,
        allowed_flags_mask: u32,
    ) -> Result<Self, BinaryFormatError> {
        if buf.len() < COMMON_HEADER_SIZE {
            return Err(BinaryFormatError::Truncated {
                expected: COMMON_HEADER_SIZE,
                actual: buf.len(),
            });
        }
        let magic = strip_magic(&buf[0..6]);
        if magic != expected_magic {
            return Err(BinaryFormatError::InvalidMagic {
                expected: expected_magic.to_string(),
                actual: magic,
            });
        }
        let format_version = read_u16(buf, 0x06)?;
        if format_version != FORMAT_VERSION_V1 {
            return Err(BinaryFormatError::UnsupportedVersion(format_version));
        }
        let header_size = read_u32(buf, 0x08)?;
        if header_size as usize != expected_header_size {
            return Err(BinaryFormatError::InvalidHeaderSize {
                expected: expected_header_size,
                actual: header_size as usize,
            });
        }
        let flags = read_u32(buf, 0x0C)?;
        if flags & !allowed_flags_mask != 0 {
            return Err(BinaryFormatError::UnknownFlags(flags));
        }
        let payload_size = read_u64(buf, 0x10)?;
        let payload_usize = usize::try_from(payload_size).map_err(|_| {
            BinaryFormatError::PayloadSizeMismatch {
                header_total: usize::MAX,
                file_len: buf.len(),
            }
        })?;
        let header_total = (header_size as usize)
            .checked_add(payload_usize)
            .ok_or(BinaryFormatError::PayloadSizeMismatch {
                header_total: usize::MAX,
                file_len: buf.len(),
            })?;
        if header_total != buf.len() {
            return Err(BinaryFormatError::PayloadSizeMismatch {
                header_total,
                file_len: buf.len(),
            });
        }
        let mut xiaohe_table_sha256 = [0u8; 32];
        xiaohe_table_sha256.copy_from_slice(&buf[0x18..0x38]);

        Ok(Self {
            magic,
            format_version,
            header_size,
            flags,
            payload_size,
            xiaohe_table_sha256,
        })
    }
}

// ==================== 2. TNDAT1 Core Dictionary ====================

#[derive(Debug, Clone, PartialEq)]
pub struct TndatSyllable {
    pub syllable_id: u16,
    pub code_ascii: [u8; 2],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TndatPostingIndex {
    pub offset: u64,
    pub count: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TndatWordEntry {
    pub word_id: u32,
    pub text: String,
    pub syllable_count: u8,
    pub base_log_prob_ln: f32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TndatFile {
    pub common: CommonHeader,
    pub vocab_size: u32,
    pub unk_word_id: u32,
    pub syllables: Vec<TndatSyllable>,
    pub dat_base: Vec<i32>,
    pub dat_check: Vec<i32>,
    pub posting_index: Vec<TndatPostingIndex>,
    pub posting_word_ids: Vec<u32>,
    pub word_entries: Vec<TndatWordEntry>,
}

impl TndatFile {
    pub fn encode(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        let use_indirect = self.common.flags & 0x01 != 0;

        let syllable_table_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        for s in &self.syllables {
            payload.extend_from_slice(&s.syllable_id.to_le_bytes());
            payload.extend_from_slice(&s.code_ascii);
        }
        pad_to_align8(&mut payload);

        let dat_base_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        for &b in &self.dat_base {
            payload.extend_from_slice(&b.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let dat_check_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        for &c in &self.dat_check {
            payload.extend_from_slice(&c.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let posting_index_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        for p in &self.posting_index {
            payload.extend_from_slice(&p.offset.to_le_bytes());
            payload.extend_from_slice(&p.count.to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let posting_word_ids_offset = if use_indirect {
            let off = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
            for &id in &self.posting_word_ids {
                payload.extend_from_slice(&id.to_le_bytes());
            }
            pad_to_align8(&mut payload);
            off
        } else {
            0
        };

        let mut string_pool = Vec::new();
        let word_entries_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        for w in &self.word_entries {
            let utf8_offset = string_pool.len() as u32;
            let bytes = w.text.as_bytes();
            let utf8_len = bytes.len() as u16;
            string_pool.extend_from_slice(bytes);

            payload.extend_from_slice(&w.word_id.to_le_bytes());
            payload.extend_from_slice(&utf8_offset.to_le_bytes());
            payload.extend_from_slice(&utf8_len.to_le_bytes());
            payload.push(w.syllable_count);
            payload.push(0u8); // reserved
            payload.extend_from_slice(&w.base_log_prob_ln.to_le_bytes());
            payload.extend_from_slice(&w.source_flags.to_le_bytes());
            payload.extend_from_slice(&w.allowed_flows.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let string_pool_offset = (TNDAT1_HEADER_SIZE + payload.len()) as u64;
        payload.extend_from_slice(&string_pool);
        pad_to_align8(&mut payload);

        let mut out = Vec::with_capacity(TNDAT1_HEADER_SIZE + payload.len());
        let header = CommonHeader {
            magic: MAGIC_TNDAT1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNDAT1_HEADER_SIZE as u32,
            flags: self.common.flags,
            payload_size: payload.len() as u64,
            xiaohe_table_sha256: self.common.xiaohe_table_sha256,
        };
        header.write_into(&mut out);

        out.extend_from_slice(&(self.word_entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.unk_word_id.to_le_bytes());
        out.extend_from_slice(&(self.syllables.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.dat_base.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.posting_index.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved0
        out.extend_from_slice(&syllable_table_offset.to_le_bytes());
        out.extend_from_slice(&dat_base_offset.to_le_bytes());
        out.extend_from_slice(&dat_check_offset.to_le_bytes());
        out.extend_from_slice(&posting_index_offset.to_le_bytes());
        out.extend_from_slice(&posting_word_ids_offset.to_le_bytes());
        out.extend_from_slice(&word_entries_offset.to_le_bytes());
        out.extend_from_slice(&string_pool_offset.to_le_bytes());
        debug_assert_eq!(out.len(), TNDAT1_HEADER_SIZE);

        out.extend_from_slice(&payload);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let common = CommonHeader::parse(buf, MAGIC_TNDAT1, TNDAT1_HEADER_SIZE, 0x01)?;
        let vocab_size = read_u32(buf, 0x40)?;
        let unk_word_id = read_u32(buf, 0x44)?;
        let syllable_count = read_u32(buf, 0x48)?;
        let dat_node_count = read_u32(buf, 0x4C)?;
        let posting_index_count = read_u32(buf, 0x50)?;
        let syllable_table_offset = read_u64(buf, 0x58)?;
        let dat_base_offset = read_u64(buf, 0x60)?;
        let dat_check_offset = read_u64(buf, 0x68)?;
        let posting_index_offset = read_u64(buf, 0x70)?;
        let posting_word_ids_offset = read_u64(buf, 0x78)?;
        let word_entries_offset = read_u64(buf, 0x80)?;
        let string_pool_offset = read_u64(buf, 0x88)?;

        for off in [
            syllable_table_offset,
            dat_base_offset,
            dat_check_offset,
            posting_index_offset,
            word_entries_offset,
            string_pool_offset,
        ] {
            check_align8(off)?;
        }
        if common.flags & 0x01 != 0 {
            check_align8(posting_word_ids_offset)?;
        } else if posting_word_ids_offset != 0 {
            return Err(BinaryFormatError::InvalidField(
                "posting_word_ids_offset must be 0 when flags & 0x01 == 0".into(),
            ));
        }

        let mut syllables = Vec::with_capacity(syllable_count as usize);
        for i in 0..syllable_count as usize {
            let off = syllable_table_offset as usize + i * 4;
            let syllable_id = read_u16(buf, off)?;
            let code_ascii = [read_u8(buf, off + 2)?, read_u8(buf, off + 3)?];
            syllables.push(TndatSyllable {
                syllable_id,
                code_ascii,
            });
        }

        let mut dat_base = Vec::with_capacity(dat_node_count as usize);
        for i in 0..dat_node_count as usize {
            dat_base.push(read_i32(buf, dat_base_offset as usize + i * 4)?);
        }
        let mut dat_check = Vec::with_capacity(dat_node_count as usize);
        for i in 0..dat_node_count as usize {
            dat_check.push(read_i32(buf, dat_check_offset as usize + i * 4)?);
        }

        let mut posting_index = Vec::with_capacity(posting_index_count as usize);
        for i in 0..posting_index_count as usize {
            let off = posting_index_offset as usize + i * TNDAT1_POSTING_INDEX_SIZE;
            posting_index.push(TndatPostingIndex {
                offset: read_u64(buf, off)?,
                count: read_u32(buf, off + 8)?,
            });
        }

        let mut posting_word_ids = Vec::new();
        if common.flags & 0x01 != 0 {
            let start = usize::try_from(posting_word_ids_offset).map_err(|_| {
                BinaryFormatError::InvalidField("posting_word_ids_offset overflow".into())
            })?;
            let needed = posting_index
                .iter()
                .try_fold(0usize, |acc, p| {
                    let off = usize::try_from(p.offset).map_err(|_| {
                        BinaryFormatError::InvalidField("posting_index.offset overflow".into())
                    })?;
                    let end = off.checked_add(p.count as usize).ok_or_else(|| {
                        BinaryFormatError::InvalidField("posting_index range overflow".into())
                    })?;
                    Ok(acc.max(end))
                })?;
            let byte_len = needed.checked_mul(4).ok_or_else(|| {
                BinaryFormatError::InvalidField("posting_word_ids byte length overflow".into())
            })?;
            let end = start.checked_add(byte_len).ok_or_else(|| {
                BinaryFormatError::InvalidField("posting_word_ids end offset overflow".into())
            })?;
            if end > buf.len() {
                return Err(BinaryFormatError::InvalidField(
                    "posting_word_ids exceeds buffer bounds".into(),
                ));
            }
            posting_word_ids.reserve(needed);
            for i in 0..needed {
                posting_word_ids.push(read_u32(buf, start + i * 4)?);
            }
        }

        let pool_start = string_pool_offset as usize;
        if pool_start > buf.len() {
            return Err(BinaryFormatError::Truncated {
                expected: pool_start,
                actual: buf.len(),
            });
        }
        let pool = &buf[pool_start..];

        let mut word_entries = Vec::with_capacity(vocab_size as usize);
        for i in 0..vocab_size as usize {
            let off = word_entries_offset as usize + i * TNDAT1_WORD_ENTRY_SIZE;
            let word_id = read_u32(buf, off)?;
            let utf8_offset = read_u32(buf, off + 4)? as usize;
            let utf8_len = read_u16(buf, off + 8)? as usize;
            let syllable_count = read_u8(buf, off + 10)?;
            let base_log_prob_ln = read_f32(buf, off + 12)?;
            let source_flags = read_u32(buf, off + 16)?;
            let allowed_flows = read_u32(buf, off + 20)?;
            let text_end = utf8_offset
                .checked_add(utf8_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let text_bytes = pool
                .get(utf8_offset..text_end)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let text = std::str::from_utf8(text_bytes)
                .map_err(|_| BinaryFormatError::InvalidUtf8)?
                .to_string();
            word_entries.push(TndatWordEntry {
                word_id,
                text,
                syllable_count,
                base_log_prob_ln,
                source_flags,
                allowed_flows,
            });
        }

        Ok(Self {
            common,
            vocab_size,
            unk_word_id,
            syllables,
            dat_base,
            dat_check,
            posting_index,
            posting_word_ids,
            word_entries,
        })
    }
}

// ==================== 3. TNGM1 N-Gram Language Model ====================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TngmQuantMode {
    F32Ln = 0,
    Q16Ln = 1,
    Q8Ln = 2,
    F32Log10 = 3,
    Q16Log10 = 4,
    Q8Log10 = 5,
}

impl TngmQuantMode {
    pub fn from_u8(v: u8) -> Result<Self, BinaryFormatError> {
        match v {
            0 => Ok(Self::F32Ln),
            1 => Ok(Self::Q16Ln),
            2 => Ok(Self::Q8Ln),
            3 => Ok(Self::F32Log10),
            4 => Ok(Self::Q16Log10),
            5 => Ok(Self::Q8Log10),
            _ => Err(BinaryFormatError::InvalidField(format!(
                "invalid quant_mode: {v}"
            ))),
        }
    }

    pub fn is_log10(self) -> bool {
        matches!(self, Self::F32Log10 | Self::Q16Log10 | Self::Q8Log10)
    }

    pub fn scale_to_ln(self, val: f64) -> f32 {
        if self.is_log10() {
            (val * LN_10) as f32
        } else {
            val as f32
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TngmQuantParams {
    pub prob_min: f32,
    pub prob_scale: f32,
    pub bow_min: f32,
    pub bow_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TngmUnigram {
    pub prob_ln: f32,
    pub bow_ln: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TngmNgramRecord {
    pub key: u64,
    pub prob_ln: f32,
    pub bow_ln: f32,
}

#[inline]
pub fn remap_sentinel_key(raw_key: u64) -> u64 {
    if raw_key == TNGM1_EMPTY_SENTINEL {
        TNGM1_REMAPPED_KEY
    } else {
        raw_key
    }
}

#[inline]
pub fn pack_bigram_key(w1: u32, w2: u32) -> u64 {
    remap_sentinel_key((w1 as u64) | ((w2 as u64) << 32))
}

pub fn hash_ngram_key(words: &[u32]) -> u64 {
    if words.len() == 2 {
        return pack_bigram_key(words[0], words[1]);
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    remap_sentinel_key(xxh3_64_with_seed(&bytes, TNGM1_XXH3_SEED))
}

#[derive(Debug, Clone, PartialEq)]
pub struct TngmFile {
    pub common: CommonHeader,
    pub order: u8,
    pub quant_mode: TngmQuantMode,
    pub vocab_size: u32,
    pub unk_word_id: u32,
    pub bos_word_id: u32,
    pub eos_word_id: u32,
    pub quant_params: Vec<TngmQuantParams>,
    pub unigrams: Vec<TngmUnigram>,
    /// Higher-order tables (index 0 => 2-gram, index 1 => 3-gram, ...).
    /// Values are ALWAYS stored in memory as natural log `ln`.
    pub higher_orders: Vec<Vec<TngmNgramRecord>>,
    pub higher_order_counts: Vec<u64>,
    pub higher_order_slot_counts: Vec<u64>,
}

impl TngmFile {
    pub fn is_hash_table(&self) -> bool {
        self.common.flags & 0x01 != 0
    }

    pub fn lookup_ngram(&self, words: &[u32]) -> Option<TngmNgramRecord> {
        if words.len() < 2 || words.len() > self.order as usize {
            return None;
        }
        let table = self.higher_orders.get(words.len() - 2)?;
        let key = hash_ngram_key(words);
        if self.is_hash_table() {
            let len = table.len();
            if len == 0 {
                return None;
            }
            let mut idx = (key as usize) % len;
            for _ in 0..len {
                let rec = table[idx];
                if rec.key == key {
                    return Some(rec);
                }
                if rec.key == TNGM1_EMPTY_SENTINEL {
                    return None;
                }
                idx = (idx + 1) % len;
            }
            None
        } else {
            table
                .binary_search_by_key(&key, |r| r.key)
                .ok()
                .map(|i| table[i])
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, BinaryFormatError> {
        if !(2..=5).contains(&self.order) {
            return Err(BinaryFormatError::InvalidField(format!(
                "TNGM1 order must be 2..=5, got {}",
                self.order
            )));
        }
        let is_hash = self.is_hash_table();
        let to_stored = |ln_val: f32| -> f64 {
            if self.quant_mode.is_log10() {
                (ln_val as f64) / LN_10
            } else {
                ln_val as f64
            }
        };

        let mut payload = Vec::new();
        let mut order_counts = [0u64; 5];
        let mut order_slot_counts = [0u64; 5];
        let mut order_offsets = [0u64; 5];
        let mut quant_table_offset = 0u64;

        let needs_quant = matches!(
            self.quant_mode,
            TngmQuantMode::Q16Ln
                | TngmQuantMode::Q8Ln
                | TngmQuantMode::Q16Log10
                | TngmQuantMode::Q8Log10
        );
        let q_max: f64 = match self.quant_mode {
            TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => u16::MAX as f64,
            TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => u8::MAX as f64,
            _ => 1.0,
        };

        let mut computed_quant = Vec::with_capacity(self.order as usize);
        if needs_quant {
            let compute_range = |vals: &[f64]| -> (f32, f32) {
                if vals.is_empty() {
                    return (0.0, 1.0);
                }
                let mut min_v = vals[0];
                let mut max_v = vals[0];
                for &v in vals.iter().skip(1) {
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
                let scale = if (max_v - min_v).abs() < f64::EPSILON {
                    1.0 / q_max
                } else {
                    (max_v - min_v) / q_max
                };
                (min_v as f32, scale as f32)
            };

            let uni_probs: Vec<f64> = self.unigrams.iter().map(|u| to_stored(u.prob_ln)).collect();
            let uni_bows: Vec<f64> = self.unigrams.iter().map(|u| to_stored(u.bow_ln)).collect();
            let (pmin, pscale) = compute_range(&uni_probs);
            let (bmin, bscale) = compute_range(&uni_bows);
            computed_quant.push(TngmQuantParams {
                prob_min: pmin,
                prob_scale: pscale,
                bow_min: bmin,
                bow_scale: bscale,
            });

            for ord in 2..=self.order as usize {
                let table = self.higher_orders.get(ord - 2).map(Vec::as_slice).unwrap_or(&[]);
                let probs: Vec<f64> = table
                    .iter()
                    .filter(|r| !is_hash || r.key != TNGM1_EMPTY_SENTINEL)
                    .map(|r| to_stored(r.prob_ln))
                    .collect();
                let bows: Vec<f64> = if ord < self.order as usize {
                    table
                        .iter()
                        .filter(|r| !is_hash || r.key != TNGM1_EMPTY_SENTINEL)
                        .map(|r| to_stored(r.bow_ln))
                        .collect()
                } else {
                    Vec::new()
                };
                let (pmin, pscale) = compute_range(&probs);
                let (bmin, bscale) = if ord < self.order as usize {
                    compute_range(&bows)
                } else {
                    (0.0, 0.0)
                };
                computed_quant.push(TngmQuantParams {
                    prob_min: pmin,
                    prob_scale: pscale,
                    bow_min: bmin,
                    bow_scale: bscale,
                });
            }

            quant_table_offset = (TNGM1_HEADER_SIZE + payload.len()) as u64;
            for q in &computed_quant {
                payload.extend_from_slice(&q.prob_min.to_le_bytes());
                payload.extend_from_slice(&q.prob_scale.to_le_bytes());
                payload.extend_from_slice(&q.bow_min.to_le_bytes());
                payload.extend_from_slice(&q.bow_scale.to_le_bytes());
            }
            pad_to_align8(&mut payload);
        }

        // Order 1 table
        order_counts[0] = self.unigrams.len() as u64;
        order_slot_counts[0] = self.unigrams.len() as u64;
        order_offsets[0] = (TNGM1_HEADER_SIZE + payload.len()) as u64;
        for u in &self.unigrams {
            let p = to_stored(u.prob_ln);
            let b = to_stored(u.bow_ln);
            match self.quant_mode {
                TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                    payload.extend_from_slice(&(p as f32).to_le_bytes());
                    payload.extend_from_slice(&(b as f32).to_le_bytes());
                }
                TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                    let qp = computed_quant[0];
                    let pq = (((p - qp.prob_min as f64) / qp.prob_scale as f64)
                        .round()
                        .clamp(0.0, u16::MAX as f64)) as u16;
                    let bq = (((b - qp.bow_min as f64) / qp.bow_scale as f64)
                        .round()
                        .clamp(0.0, u16::MAX as f64)) as u16;
                    payload.extend_from_slice(&pq.to_le_bytes());
                    payload.extend_from_slice(&bq.to_le_bytes());
                }
                TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                    let qp = computed_quant[0];
                    let pq = (((p - qp.prob_min as f64) / qp.prob_scale as f64)
                        .round()
                        .clamp(0.0, u8::MAX as f64)) as u8;
                    let bq = (((b - qp.bow_min as f64) / qp.bow_scale as f64)
                        .round()
                        .clamp(0.0, u8::MAX as f64)) as u8;
                    payload.push(pq);
                    payload.push(bq);
                }
            }
        }
        pad_to_align8(&mut payload);

        // Orders 2..=order
        for ord in 2..=self.order as usize {
            let mut owned_sorted;
            let raw_table = self.higher_orders.get(ord - 2).map(Vec::as_slice).unwrap_or(&[]);
            let table: &[TngmNgramRecord] = if !is_hash {
                owned_sorted = raw_table.to_vec();
                owned_sorted.sort_by_key(|r| r.key);
                &owned_sorted
            } else {
                raw_table
            };
            let valid_count = table
                .iter()
                .filter(|r| !is_hash || r.key != TNGM1_EMPTY_SENTINEL)
                .count() as u64;
            order_counts[ord - 1] = valid_count;
            order_slot_counts[ord - 1] = table.len() as u64;
            order_offsets[ord - 1] = (TNGM1_HEADER_SIZE + payload.len()) as u64;
            let is_highest = ord == self.order as usize;

            for rec in table {
                let start_len = payload.len();
                payload.extend_from_slice(&rec.key.to_le_bytes());
                if is_hash && rec.key == TNGM1_EMPTY_SENTINEL {
                    payload.resize(start_len + TNGM1_NGRAM_RECORD_SIZE, 0);
                    continue;
                }
                let p = to_stored(rec.prob_ln);
                let b = to_stored(rec.bow_ln);
                match self.quant_mode {
                    TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                        payload.extend_from_slice(&(p as f32).to_le_bytes());
                        if !is_highest {
                            payload.extend_from_slice(&(b as f32).to_le_bytes());
                        } else {
                            payload.extend_from_slice(&0u32.to_le_bytes());
                        }
                    }
                    TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                        let qp = computed_quant[ord - 1];
                        let pq = (((p - qp.prob_min as f64) / qp.prob_scale as f64)
                            .round()
                            .clamp(0.0, u16::MAX as f64)) as u16;
                        payload.extend_from_slice(&pq.to_le_bytes());
                        if !is_highest {
                            let bq = (((b - qp.bow_min as f64) / qp.bow_scale as f64)
                                .round()
                                .clamp(0.0, u16::MAX as f64)) as u16;
                            payload.extend_from_slice(&bq.to_le_bytes());
                        } else {
                            payload.extend_from_slice(&0u16.to_le_bytes());
                        }
                        payload.extend_from_slice(&0u32.to_le_bytes());
                    }
                    TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                        let qp = computed_quant[ord - 1];
                        let pq = (((p - qp.prob_min as f64) / qp.prob_scale as f64)
                            .round()
                            .clamp(0.0, u8::MAX as f64)) as u8;
                        payload.push(pq);
                        if !is_highest {
                            let bq = (((b - qp.bow_min as f64) / qp.bow_scale as f64)
                                .round()
                                .clamp(0.0, u8::MAX as f64)) as u8;
                            payload.push(bq);
                        } else {
                            payload.push(0);
                        }
                        payload.extend_from_slice(&[0u8; 6]);
                    }
                }
                debug_assert_eq!(payload.len() - start_len, TNGM1_NGRAM_RECORD_SIZE);
            }
            pad_to_align8(&mut payload);
        }

        let mut out = Vec::with_capacity(TNGM1_HEADER_SIZE + payload.len());
        let header = CommonHeader {
            magic: MAGIC_TNGM1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNGM1_HEADER_SIZE as u32,
            flags: self.common.flags,
            payload_size: payload.len() as u64,
            xiaohe_table_sha256: self.common.xiaohe_table_sha256,
        };
        header.write_into(&mut out);

        out.push(self.order);
        out.push(self.quant_mode as u8);
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved0
        out.extend_from_slice(&(self.unigrams.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.unk_word_id.to_le_bytes());
        out.extend_from_slice(&self.bos_word_id.to_le_bytes());
        out.extend_from_slice(&self.eos_word_id.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
        for c in order_counts {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for s in order_slot_counts {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for o in order_offsets {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&quant_table_offset.to_le_bytes());
        debug_assert_eq!(out.len(), TNGM1_HEADER_SIZE);

        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let common = CommonHeader::parse(buf, MAGIC_TNGM1, TNGM1_HEADER_SIZE, 0x01)?;
        let order = read_u8(buf, 0x40)?;
        if !(2..=5).contains(&order) {
            return Err(BinaryFormatError::InvalidField(format!(
                "invalid TNGM1 order: {order}"
            )));
        }
        let quant_mode = TngmQuantMode::from_u8(read_u8(buf, 0x41)?)?;
        let vocab_size = read_u32(buf, 0x44)?;
        let unk_word_id = read_u32(buf, 0x48)?;
        let bos_word_id = read_u32(buf, 0x4C)?;
        let eos_word_id = read_u32(buf, 0x50)?;

        let mut order_counts = [0u64; 5];
        let mut order_slot_counts = [0u64; 5];
        let mut order_offsets = [0u64; 5];
        for i in 0..5 {
            order_counts[i] = read_u64(buf, 0x58 + i * 8)?;
            order_slot_counts[i] = read_u64(buf, 0x80 + i * 8)?;
            order_offsets[i] = read_u64(buf, 0xA8 + i * 8)?;
        }
        let quant_table_offset = read_u64(buf, 0xD0)?;

        let needs_quant = matches!(
            quant_mode,
            TngmQuantMode::Q16Ln
                | TngmQuantMode::Q8Ln
                | TngmQuantMode::Q16Log10
                | TngmQuantMode::Q8Log10
        );
        let mut quant_params = Vec::new();
        if needs_quant {
            check_align8(quant_table_offset)?;
            for i in 0..order as usize {
                let off = quant_table_offset as usize + i * 16;
                quant_params.push(TngmQuantParams {
                    prob_min: read_f32(buf, off)?,
                    prob_scale: read_f32(buf, off + 4)?,
                    bow_min: read_f32(buf, off + 8)?,
                    bow_scale: read_f32(buf, off + 12)?,
                });
            }
        }

        // Order 1
        if order_counts[0] != vocab_size as u64 || order_slot_counts[0] != vocab_size as u64 {
            return Err(BinaryFormatError::InvalidField(
                "TNGM1 order 1 counts must equal vocab_size".into(),
            ));
        }
        check_align8(order_offsets[0])?;
        let mut unigrams = Vec::with_capacity(vocab_size as usize);
        let uni_base = order_offsets[0] as usize;
        for i in 0..vocab_size as usize {
            let (raw_p, raw_b): (f64, f64) = match quant_mode {
                TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                    let off = uni_base + i * 8;
                    (read_f32(buf, off)? as f64, read_f32(buf, off + 4)? as f64)
                }
                TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                    let off = uni_base + i * 4;
                    let qp = quant_params[0];
                    let p = qp.prob_min as f64 + (read_u16(buf, off)? as f64) * qp.prob_scale as f64;
                    let b = qp.bow_min as f64 + (read_u16(buf, off + 2)? as f64) * qp.bow_scale as f64;
                    (p, b)
                }
                TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                    let off = uni_base + i * 2;
                    let qp = quant_params[0];
                    let p = qp.prob_min as f64 + (read_u8(buf, off)? as f64) * qp.prob_scale as f64;
                    let b = qp.bow_min as f64 + (read_u8(buf, off + 1)? as f64) * qp.bow_scale as f64;
                    (p, b)
                }
            };
            unigrams.push(TngmUnigram {
                prob_ln: quant_mode.scale_to_ln(raw_p),
                bow_ln: quant_mode.scale_to_ln(raw_b),
            });
        }

        // Higher orders 2..=order
        let is_hash = common.flags & 0x01 != 0;
        let mut higher_orders = Vec::with_capacity((order - 1) as usize);
        let mut higher_order_counts = Vec::with_capacity((order - 1) as usize);
        let mut higher_order_slot_counts = Vec::with_capacity((order - 1) as usize);
        for ord in 2..=order as usize {
            let slots = order_slot_counts[ord - 1] as usize;
            let count = order_counts[ord - 1];
            if is_hash && slots <= count as usize && count > 0 {
                return Err(BinaryFormatError::InvalidField(
                    "hash table slot_count must be > order_count".into(),
                ));
            }
            if !is_hash && slots != count as usize {
                return Err(BinaryFormatError::InvalidField(
                    "sorted array slot_count must equal order_count".into(),
                ));
            }
            check_align8(order_offsets[ord - 1])?;
            let base = order_offsets[ord - 1] as usize;
            let is_highest = ord == order as usize;
            let mut table = Vec::with_capacity(slots);
            for i in 0..slots {
                let off = base + i * TNGM1_NGRAM_RECORD_SIZE;
                let key = read_u64(buf, off)?;
                if is_hash && key == TNGM1_EMPTY_SENTINEL {
                    table.push(TngmNgramRecord {
                        key,
                        prob_ln: 0.0,
                        bow_ln: 0.0,
                    });
                    continue;
                }
                let (raw_p, raw_b): (f64, f64) = match quant_mode {
                    TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                        let p = read_f32(buf, off + 8)? as f64;
                        let b = if !is_highest {
                            read_f32(buf, off + 12)? as f64
                        } else {
                            0.0
                        };
                        (p, b)
                    }
                    TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                        let qp = quant_params[ord - 1];
                        let p = qp.prob_min as f64
                            + (read_u16(buf, off + 8)? as f64) * qp.prob_scale as f64;
                        let b = if !is_highest {
                            qp.bow_min as f64
                                + (read_u16(buf, off + 10)? as f64) * qp.bow_scale as f64
                        } else {
                            0.0
                        };
                        (p, b)
                    }
                    TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                        let qp = quant_params[ord - 1];
                        let p = qp.prob_min as f64
                            + (read_u8(buf, off + 8)? as f64) * qp.prob_scale as f64;
                        let b = if !is_highest {
                            qp.bow_min as f64
                                + (read_u8(buf, off + 9)? as f64) * qp.bow_scale as f64
                        } else {
                            0.0
                        };
                        (p, b)
                    }
                };
                table.push(TngmNgramRecord {
                    key,
                    prob_ln: quant_mode.scale_to_ln(raw_p),
                    bow_ln: quant_mode.scale_to_ln(raw_b),
                });
            }
            higher_orders.push(table);
            higher_order_counts.push(count);
            higher_order_slot_counts.push(slots as u64);
        }

        Ok(Self {
            common,
            order,
            quant_mode,
            vocab_size,
            unk_word_id,
            bos_word_id,
            eos_word_id,
            quant_params,
            unigrams,
            higher_orders,
            higher_order_counts,
            higher_order_slot_counts,
        })
    }
}

// ==================== 4. TNSHD1 Overlay Shard ====================

#[derive(Debug, Clone, PartialEq)]
pub struct TnshdEntry {
    pub code: String,
    pub word: String,
    pub freq_score_ln: f32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TnshdFile {
    pub common: CommonHeader,
    pub shard_id_hash: u64,
    pub default_source_flags: u32,
    pub default_allowed_flows: u32,
    pub entries: Vec<TnshdEntry>,
}

impl TnshdFile {
    pub fn encode(&self) -> Result<Vec<u8>, BinaryFormatError> {
        let mut sorted = self.entries.clone();
        sorted.sort_by(|a, b| a.code.as_bytes().cmp(b.code.as_bytes()));

        let mut payload = Vec::new();
        let mut string_pool = Vec::new();
        let index_offset = (TNSHD1_HEADER_SIZE + payload.len()) as u64;

        for e in &sorted {
            if e.code.len() % 2 != 0 {
                return Err(BinaryFormatError::InvalidField(format!(
                    "TNSHD1 code length must be even: {:?}",
                    e.code
                )));
            }
            let start_len = payload.len();
            let code_offset = string_pool.len() as u32;
            let code_len = e.code.len() as u16;
            string_pool.extend_from_slice(e.code.as_bytes());

            let word_offset = string_pool.len() as u32;
            let word_len = e.word.len() as u16;
            string_pool.extend_from_slice(e.word.as_bytes());

            payload.extend_from_slice(&code_offset.to_le_bytes());
            payload.extend_from_slice(&code_len.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&word_offset.to_le_bytes());
            payload.extend_from_slice(&word_len.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
            payload.extend_from_slice(&e.freq_score_ln.to_le_bytes());
            payload.extend_from_slice(&e.source_flags.to_le_bytes());
            payload.extend_from_slice(&e.allowed_flows.to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
            debug_assert_eq!(payload.len() - start_len, TNSHD1_RECORD_SIZE);
        }
        pad_to_align8(&mut payload);

        let string_pool_offset = (TNSHD1_HEADER_SIZE + payload.len()) as u64;
        payload.extend_from_slice(&string_pool);
        pad_to_align8(&mut payload);

        let mut out = Vec::with_capacity(TNSHD1_HEADER_SIZE + payload.len());
        let header = CommonHeader {
            magic: MAGIC_TNSHD1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNSHD1_HEADER_SIZE as u32,
            flags: self.common.flags,
            payload_size: payload.len() as u64,
            xiaohe_table_sha256: self.common.xiaohe_table_sha256,
        };
        header.write_into(&mut out);

        out.extend_from_slice(&self.shard_id_hash.to_le_bytes());
        out.extend_from_slice(&self.default_source_flags.to_le_bytes());
        out.extend_from_slice(&self.default_allowed_flows.to_le_bytes());
        out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&index_offset.to_le_bytes());
        out.extend_from_slice(&string_pool_offset.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        debug_assert_eq!(out.len(), TNSHD1_HEADER_SIZE);

        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let common = CommonHeader::parse(buf, MAGIC_TNSHD1, TNSHD1_HEADER_SIZE, 0)?;
        let shard_id_hash = read_u64(buf, 0x40)?;
        let default_source_flags = read_u32(buf, 0x48)?;
        let default_allowed_flows = read_u32(buf, 0x4C)?;
        let entry_count = read_u32(buf, 0x50)?;
        let index_offset = read_u64(buf, 0x58)?;
        let string_pool_offset = read_u64(buf, 0x60)?;
        check_align8(index_offset)?;
        check_align8(string_pool_offset)?;

        let pool = buf
            .get(string_pool_offset as usize..)
            .ok_or(BinaryFormatError::Truncated {
                expected: string_pool_offset as usize,
                actual: buf.len(),
            })?;

        let mut entries = Vec::with_capacity(entry_count as usize);
        for i in 0..entry_count as usize {
            let off = index_offset as usize + i * TNSHD1_RECORD_SIZE;
            let code_offset = read_u32(buf, off)? as usize;
            let code_len = read_u16(buf, off + 4)? as usize;
            if code_len % 2 != 0 {
                return Err(BinaryFormatError::InvalidField(format!(
                    "TNSHD1 code_len must be even, got {code_len}"
                )));
            }
            let word_offset = read_u32(buf, off + 8)? as usize;
            let word_len = read_u16(buf, off + 12)? as usize;
            let freq_score_ln = read_f32(buf, off + 16)?;
            let source_flags = read_u32(buf, off + 20)?;
            let allowed_flows = read_u32(buf, off + 24)?;
            let code_end = code_offset
                .checked_add(code_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let code = std::str::from_utf8(
                pool.get(code_offset..code_end)
                    .ok_or(BinaryFormatError::InvalidUtf8)?,
            )
            .map_err(|_| BinaryFormatError::InvalidUtf8)?
            .to_string();
            let word_end = word_offset
                .checked_add(word_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let word = std::str::from_utf8(
                pool.get(word_offset..word_end)
                    .ok_or(BinaryFormatError::InvalidUtf8)?,
            )
            .map_err(|_| BinaryFormatError::InvalidUtf8)?
            .to_string();
            entries.push(TnshdEntry {
                code,
                word,
                freq_score_ln,
                source_flags,
                allowed_flows,
            });
        }

        Ok(Self {
            common,
            shard_id_hash,
            default_source_flags,
            default_allowed_flows,
            entries,
        })
    }
}

// ==================== 5. TNENW1 Dual-Layout English Whitelist ====================

#[derive(Debug, Clone, PartialEq)]
pub struct TnenwEntry {
    pub display: String,
    pub lower: String,
    pub freq_prior_ln: f32,
    pub min_key_len: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TnenwIndexRecord {
    pub key_seq: Vec<u8>,
    pub posting_id_offset: u32,
    pub posting_count: u16,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TnenwFile {
    pub common: CommonHeader,
    pub entries: Vec<TnenwEntry>,
    pub std14_index: Vec<TnenwIndexRecord>,
    pub lowconflict14_index: Vec<TnenwIndexRecord>,
    pub posting_ids: Vec<u32>,
}

impl TnenwFile {
    pub fn build(xiaohe_table_sha256: [u8; 32], entries: Vec<TnenwEntry>) -> Self {
        let mut posting_ids = Vec::new();
        let build_layout_index = |layout: LayoutId, pids: &mut Vec<u32>| -> Vec<TnenwIndexRecord> {
            let mut map: std::collections::BTreeMap<Vec<u8>, Vec<u32>> =
                std::collections::BTreeMap::new();
            for (idx, e) in entries.iter().enumerate() {
                if let Some(seq) = encode_14key_seq(layout, &e.lower) {
                    if (2..=24).contains(&seq.len()) {
                        map.entry(seq).or_default().push(idx as u32);
                    }
                }
            }
            let mut records = Vec::with_capacity(map.len());
            for (seq, ids) in map {
                let off = pids.len() as u32;
                let count = ids.len() as u16;
                pids.extend(ids);
                records.push(TnenwIndexRecord {
                    key_seq: seq,
                    posting_id_offset: off,
                    posting_count: count,
                });
            }
            records
        };

        let std14_index = build_layout_index(LayoutId::Standard14, &mut posting_ids);
        let lowconflict14_index = build_layout_index(LayoutId::LowConflict14, &mut posting_ids);

        Self {
            common: CommonHeader {
                magic: MAGIC_TNENW1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNENW1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256,
            },
            entries,
            std14_index,
            lowconflict14_index,
            posting_ids,
        }
    }

    pub fn lookup(&self, layout: LayoutId, key_seq: &[u8]) -> Vec<&TnenwEntry> {
        let index = match layout {
            LayoutId::Standard14 => &self.std14_index,
            LayoutId::LowConflict14 => &self.lowconflict14_index,
        };
        let Ok(pos) = index.binary_search_by(|rec| rec.key_seq.as_slice().cmp(key_seq)) else {
            return Vec::new();
        };
        let rec = &index[pos];
        let start = rec.posting_id_offset as usize;
        let end = start + rec.posting_count as usize;
        self.posting_ids
            .get(start..end)
            .map(|ids| {
                ids.iter()
                    .filter_map(|&id| self.entries.get(id as usize))
                    .filter(|e| key_seq.len() >= e.min_key_len as usize)
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut payload = Vec::new();
        let mut string_pool = Vec::new();

        let std14_index_offset = (TNENW1_HEADER_SIZE + payload.len()) as u64;
        for r in &self.std14_index {
            let seq_off = string_pool.len() as u32;
            string_pool.extend_from_slice(&r.key_seq);
            payload.extend_from_slice(&seq_off.to_le_bytes());
            payload.push(r.key_seq.len() as u8);
            payload.extend_from_slice(&[0u8; 3]);
            payload.extend_from_slice(&r.posting_id_offset.to_le_bytes());
            payload.extend_from_slice(&r.posting_count.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let lowconflict14_index_offset = (TNENW1_HEADER_SIZE + payload.len()) as u64;
        for r in &self.lowconflict14_index {
            let seq_off = string_pool.len() as u32;
            string_pool.extend_from_slice(&r.key_seq);
            payload.extend_from_slice(&seq_off.to_le_bytes());
            payload.push(r.key_seq.len() as u8);
            payload.extend_from_slice(&[0u8; 3]);
            payload.extend_from_slice(&r.posting_id_offset.to_le_bytes());
            payload.extend_from_slice(&r.posting_count.to_le_bytes());
            payload.extend_from_slice(&0u16.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let entry_array_offset = (TNENW1_HEADER_SIZE + payload.len()) as u64;
        for e in &self.entries {
            let display_off = string_pool.len() as u32;
            let display_len = e.display.len() as u16;
            string_pool.extend_from_slice(e.display.as_bytes());
            let lower_off = string_pool.len() as u32;
            let lower_len = e.lower.len() as u16;
            string_pool.extend_from_slice(e.lower.as_bytes());

            payload.extend_from_slice(&display_off.to_le_bytes());
            payload.extend_from_slice(&lower_off.to_le_bytes());
            payload.extend_from_slice(&e.freq_prior_ln.to_le_bytes());
            payload.extend_from_slice(&display_len.to_le_bytes());
            payload.extend_from_slice(&lower_len.to_le_bytes());
            payload.push(e.min_key_len);
            payload.extend_from_slice(&[0u8; 3]);
        }
        pad_to_align8(&mut payload);

        let posting_ids_offset = (TNENW1_HEADER_SIZE + payload.len()) as u64;
        for &id in &self.posting_ids {
            payload.extend_from_slice(&id.to_le_bytes());
        }
        pad_to_align8(&mut payload);

        let string_pool_offset = (TNENW1_HEADER_SIZE + payload.len()) as u64;
        payload.extend_from_slice(&string_pool);
        pad_to_align8(&mut payload);

        let mut out = Vec::with_capacity(TNENW1_HEADER_SIZE + payload.len());
        let header = CommonHeader {
            magic: MAGIC_TNENW1.to_string(),
            format_version: FORMAT_VERSION_V1,
            header_size: TNENW1_HEADER_SIZE as u32,
            flags: self.common.flags,
            payload_size: payload.len() as u64,
            xiaohe_table_sha256: self.common.xiaohe_table_sha256,
        };
        header.write_into(&mut out);

        out.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.std14_index.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.lowconflict14_index.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&std14_index_offset.to_le_bytes());
        out.extend_from_slice(&lowconflict14_index_offset.to_le_bytes());
        out.extend_from_slice(&entry_array_offset.to_le_bytes());
        out.extend_from_slice(&posting_ids_offset.to_le_bytes());
        out.extend_from_slice(&string_pool_offset.to_le_bytes());
        debug_assert_eq!(out.len(), TNENW1_HEADER_SIZE);

        out.extend_from_slice(&payload);
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let common = CommonHeader::parse(buf, MAGIC_TNENW1, TNENW1_HEADER_SIZE, 0)?;
        let entry_count = read_u32(buf, 0x40)?;
        let std14_index_count = read_u32(buf, 0x44)?;
        let lc14_index_count = read_u32(buf, 0x48)?;
        let std14_index_offset = read_u64(buf, 0x50)?;
        let lc14_index_offset = read_u64(buf, 0x58)?;
        let entry_array_offset = read_u64(buf, 0x60)?;
        let posting_ids_offset = read_u64(buf, 0x68)?;
        let string_pool_offset = read_u64(buf, 0x70)?;

        for off in [
            std14_index_offset,
            lc14_index_offset,
            entry_array_offset,
            posting_ids_offset,
            string_pool_offset,
        ] {
            check_align8(off)?;
        }

        let pool = buf
            .get(string_pool_offset as usize..)
            .ok_or(BinaryFormatError::Truncated {
                expected: string_pool_offset as usize,
                actual: buf.len(),
            })?;

        let read_index = |base: u64, count: u32| -> Result<Vec<TnenwIndexRecord>, BinaryFormatError> {
            let mut out = Vec::with_capacity(count as usize);
            for i in 0..count as usize {
                let off = base as usize + i * TNENW1_INDEX_RECORD_SIZE;
                let seq_off = read_u32(buf, off)? as usize;
                let seq_len = read_u8(buf, off + 4)? as usize;
                let posting_id_offset = read_u32(buf, off + 8)?;
                let posting_count = read_u16(buf, off + 12)?;
                let seq_end = seq_off.checked_add(seq_len).ok_or(BinaryFormatError::Truncated {
                    expected: usize::MAX,
                    actual: pool.len(),
                })?;
                let key_seq = pool
                    .get(seq_off..seq_end)
                    .ok_or(BinaryFormatError::Truncated {
                        expected: seq_end,
                        actual: pool.len(),
                    })?
                    .to_vec();
                out.push(TnenwIndexRecord {
                    key_seq,
                    posting_id_offset,
                    posting_count,
                });
            }
            Ok(out)
        };

        let std14_index = read_index(std14_index_offset, std14_index_count)?;
        let lowconflict14_index = read_index(lc14_index_offset, lc14_index_count)?;

        let mut entries = Vec::with_capacity(entry_count as usize);
        for i in 0..entry_count as usize {
            let off = entry_array_offset as usize + i * TNENW1_ENTRY_RECORD_SIZE;
            let display_off = read_u32(buf, off)? as usize;
            let lower_off = read_u32(buf, off + 4)? as usize;
            let freq_prior_ln = read_f32(buf, off + 8)?;
            let display_len = read_u16(buf, off + 12)? as usize;
            let lower_len = read_u16(buf, off + 14)? as usize;
            let min_key_len = read_u8(buf, off + 16)?;
            let display_end = display_off
                .checked_add(display_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let display = std::str::from_utf8(
                pool.get(display_off..display_end)
                    .ok_or(BinaryFormatError::InvalidUtf8)?,
            )
            .map_err(|_| BinaryFormatError::InvalidUtf8)?
            .to_string();
            let lower_end = lower_off
                .checked_add(lower_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let lower = std::str::from_utf8(
                pool.get(lower_off..lower_end)
                    .ok_or(BinaryFormatError::InvalidUtf8)?,
            )
            .map_err(|_| BinaryFormatError::InvalidUtf8)?
            .to_string();
            entries.push(TnenwEntry {
                display,
                lower,
                freq_prior_ln,
                min_key_len,
            });
        }

        let pid_start = usize::try_from(posting_ids_offset).map_err(|_| {
            BinaryFormatError::InvalidField("TNENW1 posting_ids_offset overflow".into())
        })?;
        let needed = std14_index
            .iter()
            .chain(lowconflict14_index.iter())
            .try_fold(0usize, |acc, r| {
                let end = (r.posting_id_offset as usize)
                    .checked_add(r.posting_count as usize)
                    .ok_or_else(|| {
                        BinaryFormatError::InvalidField("TNENW1 posting range overflow".into())
                    })?;
                Ok(acc.max(end))
            })?;
        let byte_len = needed.checked_mul(4).ok_or_else(|| {
            BinaryFormatError::InvalidField("TNENW1 posting_ids byte length overflow".into())
        })?;
        let pid_end = pid_start.checked_add(byte_len).ok_or_else(|| {
            BinaryFormatError::InvalidField("TNENW1 posting_ids end offset overflow".into())
        })?;
        if pid_end > buf.len() {
            return Err(BinaryFormatError::InvalidField(
                "TNENW1 posting_ids exceeds buffer bounds".into(),
            ));
        }
        let mut posting_ids = Vec::with_capacity(needed);
        for i in 0..needed {
            posting_ids.push(read_u32(buf, pid_start + i * 4)?);
        }

        Ok(Self {
            common,
            entries,
            std14_index,
            lowconflict14_index,
            posting_ids,
        })
    }
}

// ==================== 6. TNBAK1 Encrypted Container Framing ====================

/// Exact 54-byte sequential byte-packed prefix + variable UTF-8 AAD JSON + ciphertext/tag.
/// Note: Wave 0 implements header/AAD framing and TLV checksum verification only;
/// Argon2id + AES-256-GCM cryptographic sealing lands in Wave 2 (A2-05a).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TnbakPrefix {
    pub format_version: u16,
    pub kdf_id: u8,
    pub aead_id: u8,
    pub argon2_m_kib: u32,
    pub argon2_t_cost: u32,
    pub argon2_p_cost: u32,
    pub salt: [u8; 16],
    pub nonce: [u8; 12],
    pub aad_json_utf8: String,
}

impl TnbakPrefix {
    pub fn write_header(&self) -> Vec<u8> {
        let aad_bytes = self.aad_json_utf8.as_bytes();
        let mut out = Vec::with_capacity(TNBAK1_FIXED_PREFIX_SIZE + aad_bytes.len());
        write_magic(&mut out, MAGIC_TNBAK1); // 0x00..0x06
        out.extend_from_slice(&self.format_version.to_le_bytes()); // 0x06..0x08
        out.push(self.kdf_id); // 0x08
        out.push(self.aead_id); // 0x09
        out.extend_from_slice(&self.argon2_m_kib.to_le_bytes()); // 0x0A..0x0E
        out.extend_from_slice(&self.argon2_t_cost.to_le_bytes()); // 0x0E..0x12
        out.extend_from_slice(&self.argon2_p_cost.to_le_bytes()); // 0x12..0x16
        out.extend_from_slice(&self.salt); // 0x16..0x26
        out.extend_from_slice(&self.nonce); // 0x26..0x32
        out.extend_from_slice(&(aad_bytes.len() as u32).to_le_bytes()); // 0x32..0x36 (54B)
        debug_assert_eq!(out.len(), TNBAK1_FIXED_PREFIX_SIZE);
        out.extend_from_slice(aad_bytes);
        out
    }

    pub fn parse_and_verify_aad(buf: &[u8]) -> Result<(Self, &[u8], &[u8]), BinaryFormatError> {
        if buf.len() < TNBAK1_FIXED_PREFIX_SIZE {
            return Err(BinaryFormatError::Truncated {
                expected: TNBAK1_FIXED_PREFIX_SIZE,
                actual: buf.len(),
            });
        }
        let magic = strip_magic(&buf[0..6]);
        if magic != MAGIC_TNBAK1 {
            return Err(BinaryFormatError::InvalidMagic {
                expected: MAGIC_TNBAK1.to_string(),
                actual: magic,
            });
        }
        let format_version = read_u16(buf, 0x06)?;
        if format_version != FORMAT_VERSION_V1 {
            return Err(BinaryFormatError::UnsupportedVersion(format_version));
        }
        let kdf_id = read_u8(buf, 0x08)?;
        let aead_id = read_u8(buf, 0x09)?;
        let argon2_m_kib = read_u32(buf, 0x0A)?;
        let argon2_t_cost = read_u32(buf, 0x0E)?;
        let argon2_p_cost = read_u32(buf, 0x12)?;
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&buf[0x16..0x26]);
        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&buf[0x26..0x32]);
        let aad_json_len = read_u32(buf, 0x32)? as usize;

        let aad_end = TNBAK1_FIXED_PREFIX_SIZE
            .checked_add(aad_json_len)
            .ok_or(BinaryFormatError::Truncated {
                expected: usize::MAX,
                actual: buf.len(),
            })?;
        if buf.len() < aad_end {
            return Err(BinaryFormatError::Truncated {
                expected: aad_end,
                actual: buf.len(),
            });
        }
        let aad_json_utf8 = std::str::from_utf8(&buf[TNBAK1_FIXED_PREFIX_SIZE..aad_end])
            .map_err(|_| BinaryFormatError::InvalidUtf8)?
            .to_string();

        // Verify required AAD metadata keys exist and JSON is valid.
        let v: serde_json::Value = serde_json::from_str(&aad_json_utf8)
            .map_err(|e| BinaryFormatError::InvalidField(format!("invalid AAD JSON: {e}")))?;
        for key in ["schema_version", "created_epoch_ms", "includes_touch_calib"] {
            if v.get(key).is_none() {
                return Err(BinaryFormatError::InvalidField(format!(
                    "AAD JSON missing required key: {key}"
                )));
            }
        }

        let aad_header_slice = &buf[0..aad_end];
        let body = &buf[aad_end..];
        Ok((
            Self {
                format_version,
                kdf_id,
                aead_id,
                argon2_m_kib,
                argon2_t_cost,
                argon2_p_cost,
                salt,
                nonce,
                aad_json_utf8,
            },
            aad_header_slice,
            body,
        ))
    }
}

pub fn encode_tnbak_tlv(records: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(tag, val) in records {
        out.push(tag);
        out.extend_from_slice(&(val.len() as u32).to_le_bytes());
        out.extend_from_slice(val);
    }
    let mut hasher = Sha256::new();
    hasher.update(&out);
    let digest = hasher.finalize();
    out.push(TLV_END_CHECKSUM);
    out.extend_from_slice(&32u32.to_le_bytes());
    out.extend_from_slice(&digest);
    out
}

pub fn decode_tnbak_tlv(buf: &[u8]) -> Result<Vec<(u8, Vec<u8>)>, BinaryFormatError> {
    let mut off = 0usize;
    let mut out = Vec::new();
    let mut found_end = false;
    while off < buf.len() {
        let tag_start = off;
        let tag = read_u8(buf, off)?;
        let len = read_u32(buf, off + 1)? as usize;
        off += 5;
        let end = off.checked_add(len).ok_or(BinaryFormatError::Truncated {
            expected: usize::MAX,
            actual: buf.len(),
        })?;
        let val = buf
            .get(off..end)
            .ok_or(BinaryFormatError::Truncated {
                expected: end,
                actual: buf.len(),
            })?;
        off = end;
        if tag == TLV_END_CHECKSUM {
            if len != 32 {
                return Err(BinaryFormatError::InvalidField(
                    "TLV end checksum length must be 32".into(),
                ));
            }
            let mut hasher = Sha256::new();
            hasher.update(&buf[0..tag_start]);
            let expected: [u8; 32] = hasher.finalize().into();
            if val != expected {
                return Err(BinaryFormatError::ChecksumMismatch);
            }
            if off != buf.len() {
                return Err(BinaryFormatError::InvalidField(
                    "unexpected trailing bytes after TLV 0xFF end_checksum".into(),
                ));
            }
            found_end = true;
            break;
        }
        out.push((tag, val.to_vec()));
    }
    if !found_end {
        return Err(BinaryFormatError::InvalidField(
            "missing TLV 0xFF end_checksum sentinel".into(),
        ));
    }
    Ok(out)
}

// ==================== 6. Zero-Copy Mmap Backends (TNDAT1 / TNGM1) ====================

fn verify_mmap_sha256(bytes: &[u8], expected_sha256: Option<&str>) -> Result<(), BinaryFormatError> {
    let Some(expected) = expected_sha256 else {
        return Ok(());
    };
    let trimmed = expected.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let actual_bytes = hasher.finalize();
    let mut actual_hex = String::with_capacity(64);
    for b in actual_bytes {
        use std::fmt::Write;
        let _ = write!(&mut actual_hex, "{b:02x}");
    }
    if !actual_hex.eq_ignore_ascii_case(trimmed) {
        return Err(BinaryFormatError::InvalidField(format!(
            "sha256 mismatch: expected {trimmed}, got {actual_hex}"
        )));
    }
    Ok(())
}

/// Zero-copy view of a single `TNDAT1` word entry backed by either an owned `TndatFile` or `MmapTndat`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TndatWordEntryRef<'a> {
    pub word_id: u32,
    pub text: &'a str,
    pub syllable_count: u8,
    pub base_log_prob_ln: f32,
    pub source_flags: u32,
    pub allowed_flows: u32,
}

impl<'a> From<&'a TndatWordEntry> for TndatWordEntryRef<'a> {
    #[inline]
    fn from(e: &'a TndatWordEntry) -> Self {
        Self {
            word_id: e.word_id,
            text: e.text.as_str(),
            syllable_count: e.syllable_count,
            base_log_prob_ln: e.base_log_prob_ln,
            source_flags: e.source_flags,
            allowed_flows: e.allowed_flows,
        }
    }
}

/// Read-only memory-mapped `TNDAT1` dictionary (zero heap `String` duplication).
#[derive(Clone)]
pub struct MmapTndat {
    mmap: Arc<Mmap>,
    pub common: CommonHeader,
    pub vocab_size: u32,
    pub unk_word_id: u32,
    syllable_count: u32,
    dat_node_count: u32,
    posting_index_count: u32,
    posting_word_ids_count: usize,
    dat_base_offset: usize,
    dat_check_offset: usize,
    posting_index_offset: usize,
    posting_word_ids_offset: usize,
    word_entries_offset: usize,
    string_pool_offset: usize,
    use_indirect: bool,
}

impl std::fmt::Debug for MmapTndat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapTndat")
            .field("vocab_size", &self.vocab_size)
            .field("dat_node_count", &self.dat_node_count)
            .field("posting_index_count", &self.posting_index_count)
            .field("use_indirect", &self.use_indirect)
            .field("len_bytes", &self.mmap.len())
            .finish()
    }
}

impl MmapTndat {
    pub fn open_and_verify(
        path: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<Self, BinaryFormatError> {
        let file = File::open(path)
            .map_err(|e| BinaryFormatError::InvalidField(format!("open failed: {e}")))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| BinaryFormatError::InvalidField(format!("mmap failed: {e}")))?;
        let buf: &[u8] = &mmap;
        verify_mmap_sha256(buf, expected_sha256)?;

        let common = CommonHeader::parse(buf, MAGIC_TNDAT1, TNDAT1_HEADER_SIZE, 0x01)?;
        let vocab_size = read_u32(buf, 0x40)?;
        let unk_word_id = read_u32(buf, 0x44)?;
        let syllable_count = read_u32(buf, 0x48)?;
        let dat_node_count = read_u32(buf, 0x4C)?;
        let posting_index_count = read_u32(buf, 0x50)?;
        let syllable_table_offset = read_u64(buf, 0x58)?;
        let dat_base_offset = read_u64(buf, 0x60)?;
        let dat_check_offset = read_u64(buf, 0x68)?;
        let posting_index_offset = read_u64(buf, 0x70)?;
        let posting_word_ids_offset = read_u64(buf, 0x78)?;
        let word_entries_offset = read_u64(buf, 0x80)?;
        let string_pool_offset = read_u64(buf, 0x88)?;

        for off in [
            syllable_table_offset,
            dat_base_offset,
            dat_check_offset,
            posting_index_offset,
            word_entries_offset,
            string_pool_offset,
        ] {
            check_align8(off)?;
        }
        let use_indirect = common.flags & 0x01 != 0;
        if use_indirect {
            check_align8(posting_word_ids_offset)?;
        } else if posting_word_ids_offset != 0 {
            return Err(BinaryFormatError::InvalidField(
                "posting_word_ids_offset must be 0 when flags & 0x01 == 0".into(),
            ));
        }

        let check_range = |off: u64, count: usize, stride: usize| -> Result<usize, BinaryFormatError> {
            let start = usize::try_from(off).map_err(|_| {
                BinaryFormatError::InvalidField("section offset overflow".into())
            })?;
            let bytes = count.checked_mul(stride).ok_or_else(|| {
                BinaryFormatError::InvalidField("section length overflow".into())
            })?;
            let end = start.checked_add(bytes).ok_or_else(|| {
                BinaryFormatError::InvalidField("section end overflow".into())
            })?;
            if end > buf.len() {
                return Err(BinaryFormatError::Truncated {
                    expected: end,
                    actual: buf.len(),
                });
            }
            Ok(start)
        };

        let _ = check_range(syllable_table_offset, syllable_count as usize, 4)?;
        let dat_base_off = check_range(dat_base_offset, dat_node_count as usize, 4)?;
        let dat_check_off = check_range(dat_check_offset, dat_node_count as usize, 4)?;
        let posting_idx_off =
            check_range(posting_index_offset, posting_index_count as usize, TNDAT1_POSTING_INDEX_SIZE)?;
        let word_entries_off =
            check_range(word_entries_offset, vocab_size as usize, TNDAT1_WORD_ENTRY_SIZE)?;

        let mut posting_word_ids_count = 0usize;
        let posting_ids_off = if use_indirect {
            let mut needed = 0usize;
            for i in 0..posting_index_count as usize {
                let off = posting_idx_off + i * TNDAT1_POSTING_INDEX_SIZE;
                let p_off = usize::try_from(read_u64(buf, off)?).map_err(|_| {
                    BinaryFormatError::InvalidField("posting_index.offset overflow".into())
                })?;
                let p_cnt = read_u32(buf, off + 8)? as usize;
                let end = p_off.checked_add(p_cnt).ok_or_else(|| {
                    BinaryFormatError::InvalidField("posting_index range overflow".into())
                })?;
                needed = needed.max(end);
            }
            posting_word_ids_count = needed;
            check_range(posting_word_ids_offset, needed, 4)?
        } else {
            0usize
        };

        let pool_start = usize::try_from(string_pool_offset).map_err(|_| {
            BinaryFormatError::InvalidField("string_pool_offset overflow".into())
        })?;
        if pool_start > buf.len() {
            return Err(BinaryFormatError::Truncated {
                expected: pool_start,
                actual: buf.len(),
            });
        }
        let pool = &buf[pool_start..];
        for i in 0..vocab_size as usize {
            let off = word_entries_off + i * TNDAT1_WORD_ENTRY_SIZE;
            let utf8_offset = read_u32(buf, off + 4)? as usize;
            let utf8_len = read_u16(buf, off + 8)? as usize;
            let text_end = utf8_offset
                .checked_add(utf8_len)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            let text_bytes = pool
                .get(utf8_offset..text_end)
                .ok_or(BinaryFormatError::InvalidUtf8)?;
            std::str::from_utf8(text_bytes).map_err(|_| BinaryFormatError::InvalidUtf8)?;
        }

        #[cfg(unix)]
        {
            let _ = unsafe { mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }

        Ok(Self {
            mmap: Arc::new(mmap),
            common,
            vocab_size,
            unk_word_id,
            syllable_count,
            dat_node_count,
            posting_index_count,
            posting_word_ids_count,
            dat_base_offset: dat_base_off,
            dat_check_offset: dat_check_off,
            posting_index_offset: posting_idx_off,
            posting_word_ids_offset: posting_ids_off,
            word_entries_offset: word_entries_off,
            string_pool_offset: pool_start,
            use_indirect,
        })
    }

    pub fn advise_dontneed(&self) {
        #[cfg(unix)]
        {
            let _ = unsafe { self.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
    }

    #[inline]
    pub fn is_empty_dat(&self) -> bool {
        self.dat_node_count == 0
    }

    #[inline]
    pub fn dat_len(&self) -> usize {
        self.dat_node_count as usize
    }

    #[inline]
    pub fn use_indirect(&self) -> bool {
        self.use_indirect
    }

    #[inline]
    pub fn word_entry_count(&self) -> usize {
        self.vocab_size as usize
    }

    #[inline]
    pub fn syllable_count(&self) -> u32 {
        self.syllable_count
    }

    #[inline]
    pub fn dat_base(&self, idx: usize) -> Option<i32> {
        if idx >= self.dat_node_count as usize {
            return None;
        }
        let off = self.dat_base_offset + idx * 4;
        let bytes: [u8; 4] = self.mmap.get(off..off + 4)?.try_into().ok()?;
        Some(i32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn dat_check(&self, idx: usize) -> Option<i32> {
        if idx >= self.dat_node_count as usize {
            return None;
        }
        let off = self.dat_check_offset + idx * 4;
        let bytes: [u8; 4] = self.mmap.get(off..off + 4)?.try_into().ok()?;
        Some(i32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn posting_index(&self, idx: usize) -> Option<TndatPostingIndex> {
        if idx >= self.posting_index_count as usize {
            return None;
        }
        let off = self.posting_index_offset + idx * TNDAT1_POSTING_INDEX_SIZE;
        let buf = self.mmap.as_ref();
        let offset = u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?);
        let count = u32::from_le_bytes(buf.get(off + 8..off + 12)?.try_into().ok()?);
        Some(TndatPostingIndex { offset, count })
    }

    #[inline]
    pub fn posting_word_id(&self, idx: usize) -> Option<u32> {
        if !self.use_indirect || idx >= self.posting_word_ids_count {
            return None;
        }
        let off = self.posting_word_ids_offset + idx * 4;
        let bytes: [u8; 4] = self.mmap.get(off..off + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    }

    #[inline]
    pub fn word_entry_ref(&self, idx: usize) -> Option<TndatWordEntryRef<'_>> {
        if idx >= self.vocab_size as usize {
            return None;
        }
        let off = self.word_entries_offset + idx * TNDAT1_WORD_ENTRY_SIZE;
        let buf = self.mmap.as_ref();
        let word_id = u32::from_le_bytes(buf.get(off..off + 4)?.try_into().ok()?);
        let utf8_offset = u32::from_le_bytes(buf.get(off + 4..off + 8)?.try_into().ok()?) as usize;
        let utf8_len = u16::from_le_bytes(buf.get(off + 8..off + 10)?.try_into().ok()?) as usize;
        let syllable_count = *buf.get(off + 10)?;
        let base_log_prob_ln =
            f32::from_bits(u32::from_le_bytes(buf.get(off + 12..off + 16)?.try_into().ok()?));
        let source_flags = u32::from_le_bytes(buf.get(off + 16..off + 20)?.try_into().ok()?);
        let allowed_flows = u32::from_le_bytes(buf.get(off + 20..off + 24)?.try_into().ok()?);
        let text_start = self.string_pool_offset.checked_add(utf8_offset)?;
        let text_end = text_start.checked_add(utf8_len)?;
        let text = std::str::from_utf8(buf.get(text_start..text_end)?).ok()?;
        Some(TndatWordEntryRef {
            word_id,
            text,
            syllable_count,
            base_log_prob_ln,
            source_flags,
            allowed_flows,
        })
    }
}

/// Read-only memory-mapped `TNGM1` N-gram language model (zero-copy direct lookup & dequantization).
#[derive(Clone)]
pub struct MmapTngm {
    mmap: Arc<Mmap>,
    pub common: CommonHeader,
    pub order: u8,
    pub quant_mode: TngmQuantMode,
    pub vocab_size: u32,
    pub unk_word_id: u32,
    pub bos_word_id: u32,
    pub eos_word_id: u32,
    quant_params: Vec<TngmQuantParams>,
    order_offsets: [usize; 5],
    order_counts: [u64; 5],
    order_slot_counts: [usize; 5],
    is_hash: bool,
}

impl std::fmt::Debug for MmapTngm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapTngm")
            .field("order", &self.order)
            .field("quant_mode", &self.quant_mode)
            .field("vocab_size", &self.vocab_size)
            .field("is_hash", &self.is_hash)
            .field("len_bytes", &self.mmap.len())
            .finish()
    }
}

impl MmapTngm {
    pub fn advise_dontneed(&self) {
        #[cfg(unix)]
        {
            let _ = unsafe { self.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
    }

    pub fn open_and_verify(
        path: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<Self, BinaryFormatError> {
        let file = File::open(path)
            .map_err(|e| BinaryFormatError::InvalidField(format!("open failed: {e}")))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| BinaryFormatError::InvalidField(format!("mmap failed: {e}")))?;
        let buf: &[u8] = &mmap;
        verify_mmap_sha256(buf, expected_sha256)?;

        let common = CommonHeader::parse(buf, MAGIC_TNGM1, TNGM1_HEADER_SIZE, 0x01)?;
        let order = read_u8(buf, 0x40)?;
        if !(2..=5).contains(&order) {
            return Err(BinaryFormatError::InvalidField(format!(
                "invalid TNGM1 order: {order}"
            )));
        }
        let quant_mode = TngmQuantMode::from_u8(read_u8(buf, 0x41)?)?;
        let vocab_size = read_u32(buf, 0x44)?;
        let unk_word_id = read_u32(buf, 0x48)?;
        let bos_word_id = read_u32(buf, 0x4C)?;
        let eos_word_id = read_u32(buf, 0x50)?;

        let mut order_counts = [0u64; 5];
        let mut raw_slots = [0u64; 5];
        let mut raw_offsets = [0u64; 5];
        for i in 0..5 {
            order_counts[i] = read_u64(buf, 0x58 + i * 8)?;
            raw_slots[i] = read_u64(buf, 0x80 + i * 8)?;
            raw_offsets[i] = read_u64(buf, 0xA8 + i * 8)?;
        }
        let quant_table_offset = read_u64(buf, 0xD0)?;

        let needs_quant = matches!(
            quant_mode,
            TngmQuantMode::Q16Ln
                | TngmQuantMode::Q8Ln
                | TngmQuantMode::Q16Log10
                | TngmQuantMode::Q8Log10
        );
        let mut quant_params = Vec::new();
        if needs_quant {
            check_align8(quant_table_offset)?;
            for i in 0..order as usize {
                let off = usize::try_from(quant_table_offset)
                    .ok()
                    .and_then(|base| base.checked_add(i * 16))
                    .ok_or_else(|| BinaryFormatError::InvalidField("quant offset overflow".into()))?;
                quant_params.push(TngmQuantParams {
                    prob_min: read_f32(buf, off)?,
                    prob_scale: read_f32(buf, off + 4)?,
                    bow_min: read_f32(buf, off + 8)?,
                    bow_scale: read_f32(buf, off + 12)?,
                });
            }
        }

        if order_counts[0] != vocab_size as u64 || raw_slots[0] != vocab_size as u64 {
            return Err(BinaryFormatError::InvalidField(
                "TNGM1 order 1 counts must equal vocab_size".into(),
            ));
        }
        check_align8(raw_offsets[0])?;
        let uni_stride = match quant_mode {
            TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => 8usize,
            TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => 4usize,
            TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => 2usize,
        };
        let mut order_offsets = [0usize; 5];
        let mut order_slot_counts = [0usize; 5];
        order_offsets[0] = usize::try_from(raw_offsets[0])
            .map_err(|_| BinaryFormatError::InvalidField("order 1 offset overflow".into()))?;
        order_slot_counts[0] = vocab_size as usize;
        let uni_end = order_offsets[0]
            .checked_add(order_slot_counts[0].checked_mul(uni_stride).ok_or_else(|| {
                BinaryFormatError::InvalidField("order 1 byte length overflow".into())
            })?)
            .ok_or_else(|| BinaryFormatError::InvalidField("order 1 end overflow".into()))?;
        if uni_end > buf.len() {
            return Err(BinaryFormatError::Truncated {
                expected: uni_end,
                actual: buf.len(),
            });
        }

        let is_hash = common.flags & 0x01 != 0;
        for ord in 2..=order as usize {
            let slots = usize::try_from(raw_slots[ord - 1])
                .map_err(|_| BinaryFormatError::InvalidField("slot_count overflow".into()))?;
            let count = order_counts[ord - 1];
            if is_hash && slots <= count as usize && count > 0 {
                return Err(BinaryFormatError::InvalidField(
                    "hash table slot_count must be > order_count".into(),
                ));
            }
            if !is_hash && slots != count as usize {
                return Err(BinaryFormatError::InvalidField(
                    "sorted array slot_count must equal order_count".into(),
                ));
            }
            check_align8(raw_offsets[ord - 1])?;
            let base = usize::try_from(raw_offsets[ord - 1])
                .map_err(|_| BinaryFormatError::InvalidField("order offset overflow".into()))?;
            let end = base
                .checked_add(slots.checked_mul(TNGM1_NGRAM_RECORD_SIZE).ok_or_else(|| {
                    BinaryFormatError::InvalidField("order byte length overflow".into())
                })?)
                .ok_or_else(|| BinaryFormatError::InvalidField("order end overflow".into()))?;
            if end > buf.len() {
                return Err(BinaryFormatError::Truncated {
                    expected: end,
                    actual: buf.len(),
                });
            }
            order_offsets[ord - 1] = base;
            order_slot_counts[ord - 1] = slots;
        }

        #[cfg(unix)]
        {
            let _ = unsafe { mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }

        Ok(Self {
            mmap: Arc::new(mmap),
            common,
            order,
            quant_mode,
            vocab_size,
            unk_word_id,
            bos_word_id,
            eos_word_id,
            quant_params,
            order_offsets,
            order_counts,
            order_slot_counts,
            is_hash,
        })
    }

    #[inline]
    pub fn is_hash_table(&self) -> bool {
        self.is_hash
    }

    #[inline]
    pub fn unigram_at(&self, word_id: usize) -> Option<TngmUnigram> {
        if word_id >= self.vocab_size as usize {
            return None;
        }
        let buf = self.mmap.as_ref();
        let uni_base = self.order_offsets[0];
        let (raw_p, raw_b): (f64, f64) = match self.quant_mode {
            TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                let off = uni_base + word_id * 8;
                let p = f32::from_bits(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())) as f64;
                let b = f32::from_bits(u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap())) as f64;
                (p, b)
            }
            TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                let off = uni_base + word_id * 4;
                let qp = self.quant_params[0];
                let pq = u16::from_le_bytes(buf[off..off + 2].try_into().unwrap()) as f64;
                let bq = u16::from_le_bytes(buf[off + 2..off + 4].try_into().unwrap()) as f64;
                (
                    qp.prob_min as f64 + pq * qp.prob_scale as f64,
                    qp.bow_min as f64 + bq * qp.bow_scale as f64,
                )
            }
            TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                let off = uni_base + word_id * 2;
                let qp = self.quant_params[0];
                let pq = buf[off] as f64;
                let bq = buf[off + 1] as f64;
                (
                    qp.prob_min as f64 + pq * qp.prob_scale as f64,
                    qp.bow_min as f64 + bq * qp.bow_scale as f64,
                )
            }
        };
        Some(TngmUnigram {
            prob_ln: self.quant_mode.scale_to_ln(raw_p),
            bow_ln: self.quant_mode.scale_to_ln(raw_b),
        })
    }

    #[inline]
    fn read_slot_key(&self, ord_idx: usize, slot: usize) -> u64 {
        let off = self.order_offsets[ord_idx] + slot * TNGM1_NGRAM_RECORD_SIZE;
        let buf = self.mmap.as_ref();
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    #[inline]
    fn decode_slot_record(&self, ord: usize, slot: usize, key: u64) -> TngmNgramRecord {
        let ord_idx = ord - 1;
        let off = self.order_offsets[ord_idx] + slot * TNGM1_NGRAM_RECORD_SIZE;
        let is_highest = ord == self.order as usize;
        let buf = self.mmap.as_ref();
        let (raw_p, raw_b): (f64, f64) = match self.quant_mode {
            TngmQuantMode::F32Ln | TngmQuantMode::F32Log10 => {
                let p = f32::from_bits(u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap())) as f64;
                let b = if !is_highest {
                    f32::from_bits(u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap())) as f64
                } else {
                    0.0
                };
                (p, b)
            }
            TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => {
                let qp = self.quant_params[ord_idx];
                let pq = u16::from_le_bytes(buf[off + 8..off + 10].try_into().unwrap()) as f64;
                let p = qp.prob_min as f64 + pq * qp.prob_scale as f64;
                let b = if !is_highest {
                    let bq = u16::from_le_bytes(buf[off + 10..off + 12].try_into().unwrap()) as f64;
                    qp.bow_min as f64 + bq * qp.bow_scale as f64
                } else {
                    0.0
                };
                (p, b)
            }
            TngmQuantMode::Q8Ln | TngmQuantMode::Q8Log10 => {
                let qp = self.quant_params[ord_idx];
                let p = qp.prob_min as f64 + (buf[off + 8] as f64) * qp.prob_scale as f64;
                let b = if !is_highest {
                    qp.bow_min as f64 + (buf[off + 9] as f64) * qp.bow_scale as f64
                } else {
                    0.0
                };
                (p, b)
            }
        };
        TngmNgramRecord {
            key,
            prob_ln: self.quant_mode.scale_to_ln(raw_p),
            bow_ln: self.quant_mode.scale_to_ln(raw_b),
        }
    }

    #[inline]
    pub fn lookup_key(&self, ord: usize, key: u64) -> Option<TngmNgramRecord> {
        if ord < 2 || ord > self.order as usize {
            return None;
        }
        let ord_idx = ord - 1;
        let slots = self.order_slot_counts[ord_idx];
        if slots == 0 {
            return None;
        }
        if self.is_hash {
            let mut idx = (key as usize) % slots;
            for _ in 0..slots {
                let k = self.read_slot_key(ord_idx, idx);
                if k == key {
                    return Some(self.decode_slot_record(ord, idx, k));
                }
                if k == TNGM1_EMPTY_SENTINEL {
                    return None;
                }
                idx += 1;
                if idx == slots {
                    idx = 0;
                }
            }
            None
        } else {
            let mut lo = 0usize;
            let mut hi = slots;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let k = self.read_slot_key(ord_idx, mid);
                match k.cmp(&key) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Some(self.decode_slot_record(ord, mid, k)),
                }
            }
            None
        }
    }

    pub fn for_each_bigram(&self, mut f: impl FnMut(TngmNgramRecord)) {
        if self.order < 2 {
            return;
        }
        let slots = self.order_slot_counts[1];
        for i in 0..slots {
            let key = self.read_slot_key(1, i);
            if self.is_hash && key == TNGM1_EMPTY_SENTINEL {
                continue;
            }
            f(self.decode_slot_record(2, i, key));
        }
    }

    pub fn order_count(&self, ord: usize) -> u64 {
        if (1..=5).contains(&ord) {
            self.order_counts[ord - 1]
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xiaohe_table::xiaohe_table_sha256;

    #[test]
    fn tndat1_round_trip_and_exact_sizes() {
        assert_eq!(TNDAT1_HEADER_SIZE, 144);
        assert_eq!(TNDAT1_POSTING_INDEX_SIZE, 16);
        assert_eq!(TNDAT1_WORD_ENTRY_SIZE, 24);

        let file = TndatFile {
            common: CommonHeader {
                magic: MAGIC_TNDAT1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNDAT1_HEADER_SIZE as u32,
                flags: 1,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            vocab_size: 4,
            unk_word_id: 0,
            syllables: vec![
                TndatSyllable {
                    syllable_id: 1,
                    code_ascii: *b"ni",
                },
                TndatSyllable {
                    syllable_id: 2,
                    code_ascii: *b"zd",
                },
            ],
            dat_base: vec![1, 2, -1],
            dat_check: vec![0, 0, 1],
            posting_index: vec![TndatPostingIndex { offset: 0, count: 1 }],
            posting_word_ids: vec![3],
            word_entries: vec![
                TndatWordEntry {
                    word_id: 0,
                    text: "<unk>".into(),
                    syllable_count: 0,
                    base_log_prob_ln: -10.0,
                    source_flags: 1,
                    allowed_flows: 1,
                },
                TndatWordEntry {
                    word_id: 1,
                    text: "<bos>".into(),
                    syllable_count: 0,
                    base_log_prob_ln: 0.0,
                    source_flags: 1,
                    allowed_flows: 1,
                },
                TndatWordEntry {
                    word_id: 2,
                    text: "<eos>".into(),
                    syllable_count: 0,
                    base_log_prob_ln: 0.0,
                    source_flags: 1,
                    allowed_flows: 1,
                },
                TndatWordEntry {
                    word_id: 3,
                    text: "你在".into(),
                    syllable_count: 2,
                    base_log_prob_ln: -2.5,
                    source_flags: 1,
                    allowed_flows: 0x0F,
                },
            ],
        };

        let bytes = file.encode();
        let decoded = TndatFile::decode(&bytes).unwrap();
        assert_eq!(decoded.common.header_size as usize, 144);
        assert_eq!(decoded.word_entries, file.word_entries);
        assert_eq!(decoded.posting_index, file.posting_index);
        assert_eq!(decoded.posting_word_ids, file.posting_word_ids);
        assert_eq!(decoded.dat_base, file.dat_base);
    }

    #[test]
    fn tngm1_round_trip_log10_to_ln_and_hash_sentinel() {
        assert_eq!(TNGM1_HEADER_SIZE, 216);
        assert_eq!(TNGM1_NGRAM_RECORD_SIZE, 16);

        let k2 = pack_bigram_key(3, 4);
        let k3 = hash_ngram_key(&[3, 4, 5]);
        assert_ne!(k3, TNGM1_EMPTY_SENTINEL);
        assert_eq!(remap_sentinel_key(TNGM1_EMPTY_SENTINEL), TNGM1_REMAPPED_KEY);

        // Verify f32_log10 round-trip converts log10 -> ln within 1e-6
        let expected_ln_p = -3.456_789_f32;
        let expected_ln_b = -0.812_345_f32;
        let mut bi_records = vec![TngmNgramRecord {
            key: k2,
            prob_ln: expected_ln_p,
            bow_ln: expected_ln_b,
        }];
        bi_records.sort_by_key(|r| r.key);

        let file_log10 = TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: 0, // sorted array
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            order: 3,
            quant_mode: TngmQuantMode::F32Log10,
            vocab_size: 6,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: vec![
                TngmUnigram { prob_ln: -10.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: 0.0, bow_ln: -0.5 },
                TngmUnigram { prob_ln: -1.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: -2.0, bow_ln: -0.2 },
                TngmUnigram { prob_ln: -3.0, bow_ln: -0.1 },
                TngmUnigram { prob_ln: -4.0, bow_ln: 0.0 },
            ],
            higher_orders: vec![
                bi_records,
                vec![TngmNgramRecord {
                    key: k3,
                    prob_ln: -4.25,
                    bow_ln: 0.0,
                }],
            ],
            higher_order_counts: vec![1, 1],
            higher_order_slot_counts: vec![1, 1],
        };

        let bytes = file_log10.encode().unwrap();
        // Verify null-stripped magic "TNGM1\0"
        assert_eq!(&bytes[0..6], b"TNGM1\0");
        let decoded = TngmFile::decode(&bytes).unwrap();
        let bi = decoded.lookup_ngram(&[3, 4]).unwrap();
        assert!((bi.prob_ln - expected_ln_p).abs() < 1e-6);
        assert!((bi.bow_ln - expected_ln_b).abs() < 1e-6);
        let tri = decoded.lookup_ngram(&[3, 4, 5]).unwrap();
        assert!((tri.prob_ln - (-4.25)).abs() < 1e-6);

        // Verify q16_log10 and q8_log10 round-trip
        for mode in [
            TngmQuantMode::Q16Ln,
            TngmQuantMode::Q16Log10,
            TngmQuantMode::Q8Ln,
            TngmQuantMode::Q8Log10,
        ] {
            let mut f = file_log10.clone();
            f.quant_mode = mode;
            let b = f.encode().unwrap();
            let d = TngmFile::decode(&b).unwrap();
            let tol = match mode {
                TngmQuantMode::Q16Ln | TngmQuantMode::Q16Log10 => 1e-3,
                _ => 0.05,
            };
            let hit = d.lookup_ngram(&[3, 4]).unwrap();
            assert!((hit.prob_ln - expected_ln_p).abs() < tol, "mode={mode:?}");
        }

        // Verify open-addressing hash table lookup
        let slots = 8;
        let mut table = vec![
            TngmNgramRecord {
                key: TNGM1_EMPTY_SENTINEL,
                prob_ln: 0.0,
                bow_ln: 0.0,
            };
            slots
        ];
        table[(k2 as usize) % slots] = TngmNgramRecord {
            key: k2,
            prob_ln: -1.5,
            bow_ln: -0.25,
        };
        let mut hf = file_log10.clone();
        hf.order = 2;
        hf.common.flags = 1;
        hf.higher_orders = vec![table];
        let hb = hf.encode().unwrap();
        let hd = TngmFile::decode(&hb).unwrap();
        assert!(hd.is_hash_table());
        let hit = hd.lookup_ngram(&[3, 4]).unwrap();
        assert!((hit.prob_ln - (-1.5)).abs() < 1e-6);
        assert!(hd.lookup_ngram(&[5, 5]).is_none());
    }

    #[test]
    fn tnshd1_round_trip() {
        assert_eq!(TNSHD1_HEADER_SIZE, 112);
        assert_eq!(TNSHD1_RECORD_SIZE, 32);

        let shard = TnshdFile {
            common: CommonHeader {
                magic: MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 0xDEAD_BEEF_CAFE_BABE,
            default_source_flags: 1 << 2,
            default_allowed_flows: 1 << 0,
            entries: vec![
                TnshdEntry {
                    code: "xnhe".into(),
                    word: "小鹤".into(),
                    freq_score_ln: -1.2,
                    source_flags: 1 << 2,
                    allowed_flows: 1 << 0,
                },
                TnshdEntry {
                    code: "ifmkxr".into(),
                    word: "陈明轩".into(),
                    freq_score_ln: -0.8,
                    source_flags: 1 << 2,
                    allowed_flows: 1 << 0,
                },
            ],
        };
        let bytes = shard.encode().unwrap();
        let decoded = TnshdFile::decode(&bytes).unwrap();
        assert_eq!(decoded.shard_id_hash, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(decoded.entries.len(), 2);
        // Sorted by code ASCII bytes
        assert_eq!(decoded.entries[0].code, "ifmkxr");
        assert_eq!(decoded.entries[1].code, "xnhe");
    }

    #[test]
    fn tnenw1_dual_layout_round_trip() {
        assert_eq!(TNENW1_HEADER_SIZE, 120);
        assert_eq!(TNENW1_INDEX_RECORD_SIZE, 16);
        assert_eq!(TNENW1_ENTRY_RECORD_SIZE, 20);

        let file = TnenwFile::build(
            xiaohe_table_sha256(),
            vec![
                TnenwEntry {
                    display: "PDF".into(),
                    lower: "pdf".into(),
                    freq_prior_ln: -1.0,
                    min_key_len: 3,
                },
                TnenwEntry {
                    display: "app".into(),
                    lower: "app".into(),
                    freq_prior_ln: -0.5,
                    min_key_len: 3,
                },
            ],
        );
        let bytes = file.encode();
        let decoded = TnenwFile::decode(&bytes).unwrap();

        let std_hits = decoded.lookup(LayoutId::Standard14, &[4, 6, 6]);
        assert_eq!(std_hits.len(), 1);
        assert_eq!(std_hits[0].lower, "pdf");

        // In LowConflict14, 'f' moves from key 6 (DF) to key 7 (FH)
        assert!(decoded.lookup(LayoutId::LowConflict14, &[4, 6, 6]).is_empty());
        let lc_hits = decoded.lookup(LayoutId::LowConflict14, &[4, 6, 7]);
        assert_eq!(lc_hits.len(), 1);
        assert_eq!(lc_hits[0].display, "PDF");
    }

    #[test]
    fn tnbak1_prefix_aad_and_tlv_round_trip() {
        assert_eq!(TNBAK1_FIXED_PREFIX_SIZE, 54);
        let prefix = TnbakPrefix {
            format_version: FORMAT_VERSION_V1,
            kdf_id: 1,
            aead_id: 1,
            argon2_m_kib: 65536,
            argon2_t_cost: 3,
            argon2_p_cost: 1,
            salt: [7u8; 16],
            nonce: [9u8; 12],
            aad_json_utf8: r#"{"schema_version":1,"created_epoch_ms":1700000000000,"includes_touch_calib":true}"#.into(),
        };
        let tlv = encode_tnbak_tlv(&[
            (TLV_RUST_PERSONAL_DB, b"{}"),
            (TLV_PHRASES_JSON, r#"["你好"]"#.as_bytes()),
        ]);
        let mut container = prefix.write_header();
        container.extend_from_slice(&tlv);

        let (parsed, aad_slice, body) = TnbakPrefix::parse_and_verify_aad(&container).unwrap();
        assert_eq!(parsed, prefix);
        assert_eq!(aad_slice.len(), 54 + prefix.aad_json_utf8.len());
        let records = decode_tnbak_tlv(body).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].0, TLV_RUST_PERSONAL_DB);
        assert_eq!(records[1].0, TLV_PHRASES_JSON);

        // Tamper one byte in TLV payload -> checksum mismatch
        let mut tampered = body.to_vec();
        tampered[5] ^= 0x01;
        assert_eq!(decode_tnbak_tlv(&tampered), Err(BinaryFormatError::ChecksumMismatch));

        // Trailing bytes after 0xFF sentinel must be rejected.
        let mut with_trailing = body.to_vec();
        with_trailing.push(0x00);
        assert!(matches!(
            decode_tnbak_tlv(&with_trailing),
            Err(BinaryFormatError::InvalidField(_))
        ));
    }

    #[test]
    fn binary_format_edge_cases_and_hash_collisions() {
        // TNGM1 open-addressing hash table linear probing + sentinel key remapping
        let k_sentinel = pack_bigram_key(u32::MAX, u32::MAX);
        assert_eq!(k_sentinel, TNGM1_REMAPPED_KEY);
        let k_a = pack_bigram_key(1, 2);
        let slots = 8usize;
        let mut table = vec![
            TngmNgramRecord {
                key: TNGM1_EMPTY_SENTINEL,
                prob_ln: 0.0,
                bow_ln: 0.0,
            };
            slots
        ];
        // Force k_a to collide at slot (k_sentinel % slots) by placing k_sentinel first and k_a at next slot.
        let home = (k_sentinel as usize) % slots;
        table[home] = TngmNgramRecord {
            key: k_sentinel,
            prob_ln: -2.0,
            bow_ln: 0.0,
        };
        let collide_pos = (home + 1) % slots;
        table[collide_pos] = TngmNgramRecord {
            key: k_a,
            prob_ln: -3.0,
            bow_ln: 0.0,
        };
        let mut hash_file = TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: 1,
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
                TngmUnigram { prob_ln: -10.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: 0.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: -1.0, bow_ln: 0.0 },
            ],
            higher_orders: vec![table],
            higher_order_counts: vec![2],
            higher_order_slot_counts: vec![slots as u64],
        };
        let hb = hash_file.encode().unwrap();
        let hd = TngmFile::decode(&hb).unwrap();
        assert!((hd.lookup_ngram(&[u32::MAX, u32::MAX]).unwrap().prob_ln - (-2.0)).abs() < 1e-6);
        assert!(hd.lookup_ngram(&[1, 2]).is_none()); // placed at wrong slot intentionally not found via hash probe
        // Now place a second key colliding with k_sentinel properly.
        let k_collide = (0..1000u32)
            .find(|&w| (pack_bigram_key(w, 99) as usize) % slots == home)
            .unwrap();
        let mut table2 = vec![
            TngmNgramRecord {
                key: TNGM1_EMPTY_SENTINEL,
                prob_ln: 0.0,
                bow_ln: 0.0,
            };
            slots
        ];
        table2[home] = TngmNgramRecord {
            key: k_sentinel,
            prob_ln: -2.0,
            bow_ln: 0.0,
        };
        table2[(home + 1) % slots] = TngmNgramRecord {
            key: pack_bigram_key(k_collide, 99),
            prob_ln: -3.5,
            bow_ln: 0.0,
        };
        hash_file.higher_orders = vec![table2];
        let hd2 = TngmFile::decode(&hash_file.encode().unwrap()).unwrap();
        assert!((hd2.lookup_ngram(&[k_collide, 99]).unwrap().prob_ln - (-3.5)).abs() < 1e-6);

        // Unsorted records in sorted-array mode are automatically sorted on encode().
        let mut sorted_file = hash_file;
        sorted_file.common.flags = 0;
        let hi_k = pack_bigram_key(20, 30);
        let lo_k = pack_bigram_key(1, 2);
        assert!(hi_k > lo_k);
        sorted_file.higher_orders = vec![vec![
            TngmNgramRecord { key: hi_k, prob_ln: -1.1, bow_ln: 0.0 },
            TngmNgramRecord { key: lo_k, prob_ln: -2.2, bow_ln: 0.0 },
        ]];
        let sd = TngmFile::decode(&sorted_file.encode().unwrap()).unwrap();
        assert!((sd.lookup_ngram(&[1, 2]).unwrap().prob_ln - (-2.2)).abs() < 1e-6);
        assert!((sd.lookup_ngram(&[20, 30]).unwrap().prob_ln - (-1.1)).abs() < 1e-6);

        // TNDAT1 malformed overflow utf8_offset/len must return Err, not panic.
        let mut bad_tndat = TndatFile {
            common: CommonHeader {
                magic: MAGIC_TNDAT1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNDAT1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            vocab_size: 1,
            unk_word_id: 0,
            syllables: vec![],
            dat_base: vec![],
            dat_check: vec![],
            posting_index: vec![],
            posting_word_ids: vec![],
            word_entries: vec![TndatWordEntry {
                word_id: 0,
                text: "a".into(),
                syllable_count: 0,
                base_log_prob_ln: 0.0,
                source_flags: 1,
                allowed_flows: 1,
            }],
        }
        .encode();
        let entries_off = u64::from_le_bytes(bad_tndat[0x80..0x88].try_into().unwrap()) as usize;
        // Set utf8_offset = u32::MAX, utf8_len = 10
        bad_tndat[entries_off + 4..entries_off + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        bad_tndat[entries_off + 8..entries_off + 10].copy_from_slice(&10u16.to_le_bytes());
        assert_eq!(TndatFile::decode(&bad_tndat), Err(BinaryFormatError::InvalidUtf8));

        // Non-zero posting_word_ids_offset when flags & 0x01 == 0 must be rejected.
        let mut bad_indirect = TndatFile {
            common: CommonHeader {
                magic: MAGIC_TNDAT1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNDAT1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            vocab_size: 0,
            unk_word_id: 0,
            syllables: vec![],
            dat_base: vec![],
            dat_check: vec![],
            posting_index: vec![],
            posting_word_ids: vec![],
            word_entries: vec![],
        }
        .encode();
        bad_indirect[0x78..0x80].copy_from_slice(&144u64.to_le_bytes());
        assert!(matches!(
            TndatFile::decode(&bad_indirect),
            Err(BinaryFormatError::InvalidField(_))
        ));

        // TNSHD1 odd code_len rejected on decode.
        let mut bad_shd = TnshdFile {
            common: CommonHeader {
                magic: MAGIC_TNSHD1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNSHD1_HEADER_SIZE as u32,
                flags: 0,
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            shard_id_hash: 1,
            default_source_flags: 1,
            default_allowed_flows: 1,
            entries: vec![TnshdEntry {
                code: "da".into(),
                word: "打".into(),
                freq_score_ln: -1.0,
                source_flags: 1,
                allowed_flows: 1,
            }],
        }
        .encode()
        .unwrap();
        let shd_idx_off = u64::from_le_bytes(bad_shd[0x58..0x60].try_into().unwrap()) as usize;
        bad_shd[shd_idx_off + 4..shd_idx_off + 6].copy_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            TnshdFile::decode(&bad_shd),
            Err(BinaryFormatError::InvalidField(_))
        ));

        // TNBAK1 missing required AAD field rejected.
        let bad_prefix = TnbakPrefix {
            format_version: FORMAT_VERSION_V1,
            kdf_id: 1,
            aead_id: 1,
            argon2_m_kib: 65536,
            argon2_t_cost: 3,
            argon2_p_cost: 1,
            salt: [0u8; 16],
            nonce: [0u8; 12],
            aad_json_utf8: r#"{"schema_version":1}"#.into(),
        };
        assert!(matches!(
            TnbakPrefix::parse_and_verify_aad(&bad_prefix.write_header()),
            Err(BinaryFormatError::InvalidField(_))
        ));
    }
}
