//! Real `TNGM1` N-gram LM scorer supporting orders 2..=5, sorted-array AND
//! open-addressing XXH3-64 hash tables (seed `0x544E_474D_3030_3031_u64`),
//! recursive backoff strictly in unified natural log (`ln`), and automatic
//! `log10 -> ln` (`LN_10`) conversion on load.

use crate::binary_format::{
    pack_bigram_key, remap_sentinel_key, BinaryFormatError, MmapTngm, TngmFile, TngmNgramRecord,
    TNGM1_EMPTY_SENTINEL, TNGM1_XXH3_SEED,
};
use xxhash_rust::xxh3::xxh3_64_with_seed;

#[derive(Debug, Clone)]
enum TngmStorage {
    Owned(TngmFile),
    Mapped(MmapTngm),
}

#[derive(Debug, Clone)]
pub struct TngmLm {
    storage: TngmStorage,
    order: u8,
    vocab_size: u32,
    unk_word_id: u32,
    bos_word_id: u32,
    eos_word_id: u32,
    is_hash: bool,
    /// Fallback unigram log-prob (ln) when an index is completely out of bounds.
    default_unk_ln: f64,
}

impl TngmLm {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, BinaryFormatError> {
        let file = TngmFile::decode(buf)?;
        Ok(Self::from_file(file))
    }

    pub fn from_file(file: TngmFile) -> Self {
        let unk_idx = file.unk_word_id as usize;
        let default_unk_ln = file
            .unigrams
            .get(unk_idx)
            .map(|u| u.prob_ln as f64)
            .unwrap_or(-12.0);
        let order = file.order;
        let vocab_size = file.vocab_size;
        let unk_word_id = file.unk_word_id;
        let bos_word_id = file.bos_word_id;
        let eos_word_id = file.eos_word_id;
        let is_hash = file.is_hash_table();
        Self {
            storage: TngmStorage::Owned(file),
            order,
            vocab_size,
            unk_word_id,
            bos_word_id,
            eos_word_id,
            is_hash,
            default_unk_ln,
        }
    }

    pub fn from_mmap(mapped: MmapTngm) -> Self {
        let unk_idx = mapped.unk_word_id as usize;
        let default_unk_ln = mapped
            .unigram_at(unk_idx)
            .map(|u| u.prob_ln as f64)
            .unwrap_or(-12.0);
        let order = mapped.order;
        let vocab_size = mapped.vocab_size;
        let unk_word_id = mapped.unk_word_id;
        let bos_word_id = mapped.bos_word_id;
        let eos_word_id = mapped.eos_word_id;
        let is_hash = mapped.is_hash_table();
        Self {
            storage: TngmStorage::Mapped(mapped),
            order,
            vocab_size,
            unk_word_id,
            bos_word_id,
            eos_word_id,
            is_hash,
            default_unk_ln,
        }
    }

    /// Returns the owned `TngmFile` (only valid for `from_file` / `from_bytes` instances).
    pub fn file(&self) -> &TngmFile {
        match &self.storage {
            TngmStorage::Owned(f) => f,
            TngmStorage::Mapped(_) => panic!("TngmLm::file() called on mmap-backed LM"),
        }
    }

    pub fn order(&self) -> u8 {
        self.order
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn advise_dontneed(&self) {
        if let TngmStorage::Mapped(mapped) = &self.storage {
            mapped.advise_dontneed();
        }
    }

    pub fn unk_word_id(&self) -> u32 {
        self.unk_word_id
    }

    pub fn bos_word_id(&self) -> u32 {
        self.bos_word_id
    }

    pub fn eos_word_id(&self) -> u32 {
        self.eos_word_id
    }

    pub fn is_hash_table(&self) -> bool {
        self.is_hash
    }

    pub fn for_each_bigram(&self, mut f: impl FnMut(TngmNgramRecord)) {
        match &self.storage {
            TngmStorage::Owned(file) => {
                if let Some(bigrams) = file.higher_orders.first() {
                    for &rec in bigrams {
                        if rec.key == TNGM1_EMPTY_SENTINEL {
                            continue;
                        }
                        f(rec);
                    }
                }
            }
            TngmStorage::Mapped(mapped) => mapped.for_each_bigram(f),
        }
    }

    /// Zero-allocation stack-buffered N-gram key hash matching `binary_format_spec.md` §3.3.
    #[inline]
    fn hash_key_stack(words: &[u32]) -> u64 {
        if words.len() == 2 {
            return pack_bigram_key(words[0], words[1]);
        }
        debug_assert!(words.len() <= 5);
        let mut buf = [0u8; 20];
        let mut off = 0usize;
        for &w in words {
            buf[off..off + 4].copy_from_slice(&w.to_le_bytes());
            off += 4;
        }
        remap_sentinel_key(xxh3_64_with_seed(&buf[..off], TNGM1_XXH3_SEED))
    }

    #[inline]
    pub fn lookup_record(&self, words: &[u32]) -> Option<TngmNgramRecord> {
        let len = words.len();
        if len < 2 || len > self.order as usize {
            return None;
        }
        let key = Self::hash_key_stack(words);
        match &self.storage {
            TngmStorage::Owned(file) => {
                let table = file.higher_orders.get(len - 2)?;
                if table.is_empty() {
                    return None;
                }
                if self.is_hash {
                    let tlen = table.len();
                    let mut idx = (key as usize) % tlen;
                    for _ in 0..tlen {
                        let rec = table[idx];
                        if rec.key == key {
                            return Some(rec);
                        }
                        if rec.key == TNGM1_EMPTY_SENTINEL {
                            return None;
                        }
                        idx += 1;
                        if idx == tlen {
                            idx = 0;
                        }
                    }
                    None
                } else {
                    table
                        .binary_search_by_key(&key, |r| r.key)
                        .ok()
                        .map(|i| table[i])
                }
            }
            TngmStorage::Mapped(mapped) => mapped.lookup_key(len, key),
        }
    }

    #[inline]
    pub fn unigram_ln(&self, word_id: u32) -> f64 {
        let idx = if word_id < self.vocab_size {
            word_id as usize
        } else {
            self.unk_word_id as usize
        };
        match &self.storage {
            TngmStorage::Owned(file) => file
                .unigrams
                .get(idx)
                .map(|u| u.prob_ln as f64)
                .unwrap_or(self.default_unk_ln),
            TngmStorage::Mapped(mapped) => mapped
                .unigram_at(idx)
                .map(|u| u.prob_ln as f64)
                .unwrap_or(self.default_unk_ln),
        }
    }

    #[inline]
    fn backoff_weight_ln(&self, history: &[u32]) -> f64 {
        match history.len() {
            0 => 0.0,
            1 => match &self.storage {
                TngmStorage::Owned(file) => file
                    .unigrams
                    .get(history[0] as usize)
                    .map(|u| u.bow_ln as f64)
                    .unwrap_or(0.0),
                TngmStorage::Mapped(mapped) => mapped
                    .unigram_at(history[0] as usize)
                    .map(|u| u.bow_ln as f64)
                    .unwrap_or(0.0),
            },
            _ => self
                .lookup_record(history)
                .map(|r| r.bow_ln as f64)
                .unwrap_or(0.0),
        }
    }

    /// Computes `ln P(word | history)` via exact recursive backoff in unified natural log `ln`.
    /// Truncates `history` to at most `order - 1` trailing tokens.
    pub fn score_ln(&self, history: &[u32], word: u32) -> f64 {
        let max_hist = (self.order as usize).saturating_sub(1);
        let h = if history.len() > max_hist {
            &history[history.len() - max_hist..]
        } else {
            history
        };
        self.score_recursive(h, word)
    }

    fn score_recursive(&self, history: &[u32], word: u32) -> f64 {
        if history.is_empty() {
            return self.unigram_ln(word);
        }
        let mut stack = [0u32; 5];
        let n = history.len() + 1;
        stack[..history.len()].copy_from_slice(history);
        stack[history.len()] = word;

        if let Some(rec) = self.lookup_record(&stack[..n]) {
            return rec.prob_ln as f64;
        }
        self.backoff_weight_ln(history) + self.score_recursive(&history[1..], word)
    }

    /// Computes full sequence log-probability `sum ln P(w_i | prefix, w_{<i})`.
    pub fn score_sequence_ln(&self, prefix_history: &[u32], words: &[u32]) -> f64 {
        let max_hist = (self.order as usize).saturating_sub(1);
        let mut hist: Vec<u32> = if prefix_history.len() > max_hist {
            prefix_history[prefix_history.len() - max_hist..].to_vec()
        } else {
            prefix_history.to_vec()
        };
        let mut total = 0.0f64;
        for &w in words {
            total += self.score_ln(&hist, w);
            hist.push(w);
            if hist.len() > max_hist {
                hist.remove(0);
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binary_format::{
        hash_ngram_key, CommonHeader, TngmQuantMode, TngmUnigram, FORMAT_VERSION_V1,
        MAGIC_TNGM1, TNGM1_HEADER_SIZE,
    };
    use crate::xiaohe_table::xiaohe_table_sha256;

    fn make_sample_lm(use_hash: bool, quant_mode: TngmQuantMode) -> TngmLm {
        let k_1_3 = hash_ngram_key(&[1, 3]);
        let k_3_4 = hash_ngram_key(&[3, 4]);
        let k_1_3_4 = hash_ngram_key(&[1, 3, 4]);
        let k_3_4_5 = hash_ngram_key(&[3, 4, 5]);
        let k_1_3_4_5 = hash_ngram_key(&[1, 3, 4, 5]);
        let k_1_3_4_5_6 = hash_ngram_key(&[1, 3, 4, 5, 6]);

        let build_tbl = |recs: Vec<TngmNgramRecord>| -> Vec<TngmNgramRecord> {
            if !use_hash {
                let mut v = recs;
                v.sort_by_key(|r| r.key);
                v
            } else {
                let slots = 16usize;
                let mut t = vec![
                    TngmNgramRecord {
                        key: TNGM1_EMPTY_SENTINEL,
                        prob_ln: 0.0,
                        bow_ln: 0.0,
                    };
                    slots
                ];
                for r in recs {
                    let mut idx = (r.key as usize) % slots;
                    while t[idx].key != TNGM1_EMPTY_SENTINEL {
                        idx = (idx + 1) % slots;
                    }
                    t[idx] = r;
                }
                t
            }
        };

        let bi = build_tbl(vec![
            TngmNgramRecord { key: k_1_3, prob_ln: -1.5, bow_ln: -0.2 },
            TngmNgramRecord { key: k_3_4, prob_ln: -1.2, bow_ln: -0.3 },
        ]);
        let tri = build_tbl(vec![
            TngmNgramRecord { key: k_1_3_4, prob_ln: -0.8, bow_ln: -0.1 },
            TngmNgramRecord { key: k_3_4_5, prob_ln: -0.9, bow_ln: -0.4 },
        ]);
        let four = build_tbl(vec![
            TngmNgramRecord { key: k_1_3_4_5, prob_ln: -0.6, bow_ln: -0.15 },
        ]);
        let five = build_tbl(vec![
            TngmNgramRecord { key: k_1_3_4_5_6, prob_ln: -0.5, bow_ln: 0.0 },
        ]);

        let file = TngmFile {
            common: CommonHeader {
                magic: MAGIC_TNGM1.to_string(),
                format_version: FORMAT_VERSION_V1,
                header_size: TNGM1_HEADER_SIZE as u32,
                flags: if use_hash { 1 } else { 0 },
                payload_size: 0,
                xiaohe_table_sha256: xiaohe_table_sha256(),
            },
            order: 5,
            quant_mode,
            vocab_size: 7,
            unk_word_id: 0,
            bos_word_id: 1,
            eos_word_id: 2,
            quant_params: vec![],
            unigrams: vec![
                TngmUnigram { prob_ln: -10.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: 0.0, bow_ln: -0.5 },
                TngmUnigram { prob_ln: -2.0, bow_ln: 0.0 },
                TngmUnigram { prob_ln: -2.5, bow_ln: -0.25 },
                TngmUnigram { prob_ln: -3.0, bow_ln: -0.35 },
                TngmUnigram { prob_ln: -3.5, bow_ln: -0.1 },
                TngmUnigram { prob_ln: -4.0, bow_ln: 0.0 },
            ],
            higher_orders: vec![bi, tri, four, five],
            higher_order_counts: vec![2, 2, 1, 1],
            higher_order_slot_counts: vec![16, 16, 16, 16],
        };
        let bytes = file.encode().unwrap();
        TngmLm::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn order5_sorted_and_hash_recursive_backoff_and_log10_to_ln() {
        for use_hash in [false, true] {
            for mode in [TngmQuantMode::F32Ln, TngmQuantMode::F32Log10] {
                let lm = make_sample_lm(use_hash, mode);
                // Direct 5-gram hit
                assert!((lm.score_ln(&[1, 3, 4, 5], 6) - (-0.5)).abs() < 1e-5);
                // Direct 4-gram hit
                assert!((lm.score_ln(&[1, 3, 4], 5) - (-0.6)).abs() < 1e-5);
                // Direct 3-gram hit
                assert!((lm.score_ln(&[3, 4], 5) - (-0.9)).abs() < 1e-5);
                // Backoff from 4-gram [1, 3, 4] -> 6: bow([1,3,4]) + bow([3,4]) + bow([4]) + P(6)
                // = -0.1 + -0.3 + -0.35 + -4.0 = -4.75
                let backed_off = lm.score_ln(&[1, 3, 4], 6);
                assert!(
                    (backed_off - (-4.75)).abs() < 1e-5,
                    "hash={use_hash} mode={mode:?} got={backed_off}"
                );
                // Backoff from unseen bigram [5] -> 6: bow([5]) + P(6) = -0.1 + -4.0 = -4.1
                assert!((lm.score_ln(&[5], 6) - (-4.1)).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn mmap_tngm_and_tndat_match_owned_bit_exactly_on_real_assets() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../..")
            .join("app/src/main/assets/core_assets");
        let lm_path = base.join("lm.tngm1");
        let core_path = base.join("core.tndat1");
        if !lm_path.is_file() || !core_path.is_file() {
            return;
        }

        let lm_bytes = std::fs::read(&lm_path).unwrap();
        let owned_lm = TngmLm::from_bytes(&lm_bytes).unwrap();
        let mapped_lm = TngmLm::from_mmap(
            crate::binary_format::MmapTngm::open_and_verify(&lm_path, None).unwrap(),
        );
        assert_eq!(owned_lm.order(), mapped_lm.order());
        assert_eq!(owned_lm.vocab_size(), mapped_lm.vocab_size());
        assert_eq!(owned_lm.is_hash_table(), mapped_lm.is_hash_table());

        // Check unigrams & backoff scores bit-identically across a wide stride
        for wid in (0..owned_lm.vocab_size()).step_by(97) {
            assert_eq!(
                owned_lm.unigram_ln(wid).to_bits(),
                mapped_lm.unigram_ln(wid).to_bits(),
                "unigram mismatch at wid={wid}"
            );
        }
        let mut checked_bigrams = 0usize;
        owned_lm.for_each_bigram(|rec| {
            if checked_bigrams < 5000 {
                let w1 = (rec.key & 0xFFFF_FFFF) as u32;
                let w2 = (rec.key >> 32) as u32;
                let got = mapped_lm.lookup_record(&[w1, w2]).expect("missing mapped bigram");
                assert_eq!(rec.prob_ln.to_bits(), got.prob_ln.to_bits());
                assert_eq!(rec.bow_ln.to_bits(), got.bow_ln.to_bits());
                checked_bigrams += 1;
            }
        });
        assert!(checked_bigrams > 0);
        let mut owned_bi_count = 0usize;
        let mut mapped_bi_count = 0usize;
        owned_lm.for_each_bigram(|_| owned_bi_count += 1);
        mapped_lm.for_each_bigram(|_| mapped_bi_count += 1);
        assert_eq!(owned_bi_count, mapped_bi_count);

        // Check CoreDict owned vs mmap bit-identically
        let core_bytes = std::fs::read(&core_path).unwrap();
        let owned_core = crate::overlay_trie::CoreDict::from_bytes(&core_bytes).unwrap();
        let mapped_core = crate::overlay_trie::CoreDict::from_mmap(
            crate::binary_format::MmapTndat::open_and_verify(&core_path, None).unwrap(),
        );
        assert_eq!(owned_core.vocab_size(), mapped_core.vocab_size());
        assert_eq!(owned_core.active_word_count(), mapped_core.active_word_count());
        for wid in (0..owned_core.vocab_size()).step_by(193) {
            let oe = owned_core.word_entry(wid);
            let me = mapped_core.word_entry(wid);
            assert_eq!(oe, me, "word_entry mismatch at wid={wid}");
            if let Some(e) = oe {
                if e.syllable_count > 0 {
                    assert_eq!(
                        owned_core.word_id_for_text(e.text),
                        mapped_core.word_id_for_text(e.text)
                    );
                }
            }
        }
        for code in ["ni", "hd", "uuli", "ulpb", "hzhvyzqi"] {
            assert_eq!(owned_core.lookup_exact(code), mapped_core.lookup_exact(code));
        }
    }
}
