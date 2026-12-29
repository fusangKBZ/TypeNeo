use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

pub const XIAOHE_SYLLABLE_COUNT: usize = 410;
pub const FULL_PINYIN_MAP_COUNT: usize = 411;

const XIAOHE_TABLE_JSON: &str =
    include_str!("../../../../contracts/xiaohe_syllable_table.json");

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayoutId {
    Standard14,
    LowConflict14,
}

#[derive(Debug, Deserialize)]
struct RawXiaoheTable {
    syllable_count: usize,
    canonical_syllables_by_initial: HashMap<String, Vec<String>>,
    code_to_display_pinyin: HashMap<String, String>,
    full_pinyin_to_code: HashMap<String, String>,
    ascii_pinyin_aliases: HashMap<String, String>,
    forbidden_errata_assert: Vec<ForbiddenErrata>,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct ForbiddenErrata {
    bad_code: String,
    word: String,
    correct_code: String,
}

pub struct XiaoheTable {
    canonical_codes: BTreeSet<String>,
    canonical_by_initial: [Vec<String>; 26],
    code_to_display: HashMap<String, String>,
    full_to_code: HashMap<String, String>,
    ascii_aliases: HashMap<String, String>,
    sha256: [u8; 32],
}

const STANDARD_14_KEYS: [(&str, u8, &str); 14] = [
    ("QW", 0, "qw"),
    ("ER", 1, "er"),
    ("TY", 2, "ty"),
    ("UI", 3, "ui"),
    ("OP", 4, "op"),
    ("AS", 5, "as"),
    ("DF", 6, "df"),
    ("GH", 7, "gh"),
    ("JK", 8, "jk"),
    ("L", 9, "l"),
    ("ZX", 10, "zx"),
    ("CV", 11, "cv"),
    ("BN", 12, "bn"),
    ("M", 13, "m"),
];

const LOW_CONFLICT_14_KEYS: [(&str, u8, &str); 14] = [
    ("QW", 0, "qw"),
    ("ER", 1, "er"),
    ("TY", 2, "ty"),
    ("UI", 3, "ui"),
    ("OP", 4, "op"),
    ("AS", 5, "as"),
    ("DG", 6, "dg"),
    ("FH", 7, "fh"),
    ("JK", 8, "jk"),
    ("L", 9, "l"),
    ("ZX", 10, "zx"),
    ("CV", 11, "cv"),
    ("BN", 12, "bn"),
    ("M", 13, "m"),
];

fn layout_keys(layout: LayoutId) -> &'static [(&'static str, u8, &'static str); 14] {
    match layout {
        LayoutId::Standard14 => &STANDARD_14_KEYS,
        LayoutId::LowConflict14 => &LOW_CONFLICT_14_KEYS,
    }
}

impl XiaoheTable {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let raw: RawXiaoheTable =
            serde_json::from_str(json).map_err(|e| format!("Invalid xiaohe JSON: {e}"))?;

        if raw.syllable_count != XIAOHE_SYLLABLE_COUNT {
            return Err(format!(
                "Expected syllable_count={XIAOHE_SYLLABLE_COUNT}, got {}",
                raw.syllable_count
            ));
        }

        let mut canonical_codes = BTreeSet::new();
        for codes in raw.canonical_syllables_by_initial.values() {
            for code in codes {
                if code.len() != 2 || !code.bytes().all(|b| b.is_ascii_lowercase()) {
                    return Err(format!("Invalid canonical code: {code:?}"));
                }
                canonical_codes.insert(code.clone());
            }
        }
        if canonical_codes.len() != XIAOHE_SYLLABLE_COUNT {
            return Err(format!(
                "Expected {XIAOHE_SYLLABLE_COUNT} canonical codes, got {}",
                canonical_codes.len()
            ));
        }
        if raw.code_to_display_pinyin.len() != XIAOHE_SYLLABLE_COUNT {
            return Err(format!(
                "Expected {XIAOHE_SYLLABLE_COUNT} code_to_display_pinyin entries, got {}",
                raw.code_to_display_pinyin.len()
            ));
        }
        for code in &canonical_codes {
            if !raw.code_to_display_pinyin.contains_key(code) {
                return Err(format!("Missing display pinyin for code: {code}"));
            }
        }
        if raw.full_pinyin_to_code.len() != FULL_PINYIN_MAP_COUNT {
            return Err(format!(
                "Expected {FULL_PINYIN_MAP_COUNT} full_pinyin_to_code entries, got {}",
                raw.full_pinyin_to_code.len()
            ));
        }
        for errata in &raw.forbidden_errata_assert {
            if !canonical_codes.contains(&errata.correct_code) {
                return Err(format!(
                    "Errata correct_code {} is not canonical",
                    errata.correct_code
                ));
            }
        }

        let mut canonical_by_initial: [Vec<String>; 26] = std::array::from_fn(|_| Vec::new());
        for code in &canonical_codes {
            let b0 = code.as_bytes()[0];
            if b0.is_ascii_lowercase() {
                canonical_by_initial[(b0 - b'a') as usize].push(code.clone());
            }
        }

        let mut hasher = Sha256::new();
        hasher.update(json.as_bytes());
        let sha256: [u8; 32] = hasher.finalize().into();

        Ok(Self {
            canonical_codes,
            canonical_by_initial,
            code_to_display: raw.code_to_display_pinyin,
            full_to_code: raw.full_pinyin_to_code,
            ascii_aliases: raw.ascii_pinyin_aliases,
            sha256,
        })
    }

    pub fn global() -> &'static Self {
        static TABLE: OnceLock<XiaoheTable> = OnceLock::new();
        TABLE.get_or_init(|| {
            XiaoheTable::from_json(XIAOHE_TABLE_JSON)
                .expect("embedded contracts/xiaohe_syllable_table.json must be valid")
        })
    }

    pub fn canonical_codes(&self) -> &BTreeSet<String> {
        &self.canonical_codes
    }

    pub fn canonical_codes_for_initial(&self, initial: char) -> &[String] {
        let lower = initial.to_ascii_lowercase();
        if !lower.is_ascii_lowercase() {
            return &[];
        }
        &self.canonical_by_initial[(lower as u8 - b'a') as usize]
    }

    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    pub fn is_valid_syllable(&self, code: &str) -> bool {
        code.len() == 2 && self.canonical_codes.contains(&code.to_ascii_lowercase())
    }

    pub fn display_pinyin(&self, code: &str) -> Option<&str> {
        self.code_to_display
            .get(&code.to_ascii_lowercase())
            .map(String::as_str)
    }

    pub fn full_pinyin_to_code(&self, pinyin: &str) -> Option<&str> {
        let lower = pinyin.to_ascii_lowercase();
        if let Some(code) = self.full_to_code.get(&lower) {
            return Some(code.as_str());
        }
        self.ascii_aliases.get(&lower).map(String::as_str)
    }

    pub fn resolve_ascii_alias(&self, alias: &str) -> Option<&str> {
        self.ascii_aliases
            .get(&alias.to_ascii_lowercase())
            .map(String::as_str)
    }

    pub fn enumerate_valid_syllables_for_key_pair(
        &self,
        layout: LayoutId,
        key1: &str,
        key2: &str,
    ) -> Vec<String> {
        let c1s = letters_for_key_id(layout, key1);
        let c2s = letters_for_key_id(layout, key2);
        let mut out = Vec::new();
        for c1 in &c1s {
            for c2 in &c2s {
                let code = format!("{c1}{c2}");
                if self.canonical_codes.contains(&code) {
                    out.push(code);
                }
            }
        }
        out
    }

    /// Enumerates `(canonical_xiaohe_code, raw_c1, raw_c2)` for a key pair.
    /// Supports `v = ü` input alias on `j/q/x/y` (`jv→ju`, `qv→qu`, `xv→xu`, `yv→yu`)
    /// while preserving `raw_c2 = 'v'` so `TouchModel` scores the actual pressed letter.
    pub fn enumerate_syllable_candidates_for_key_pair(
        &self,
        layout: LayoutId,
        key1: &str,
        key2: &str,
    ) -> Vec<(String, char, char)> {
        let c1s = letters_for_key_id(layout, key1);
        let c2s = letters_for_key_id(layout, key2);
        let mut out = Vec::new();
        for c1 in &c1s {
            for c2 in &c2s {
                let code = format!("{c1}{c2}");
                if self.canonical_codes.contains(&code) {
                    out.push((code, *c1, *c2));
                } else if *c2 == 'v' && matches!(*c1, 'j' | 'q' | 'x' | 'y') {
                    let alias = format!("{c1}u");
                    if self.canonical_codes.contains(&alias) {
                        out.push((alias, *c1, *c2));
                    }
                }
            }
        }
        out
    }
}

pub fn is_valid_syllable(code: &str) -> bool {
    XiaoheTable::global().is_valid_syllable(code)
}

pub fn display_pinyin(code: &str) -> Option<&'static str> {
    XiaoheTable::global().display_pinyin(code)
}

pub fn full_pinyin_to_code(pinyin: &str) -> Option<&'static str> {
    XiaoheTable::global().full_pinyin_to_code(pinyin)
}

pub fn canonical_codes_for_initial(initial: char) -> &'static [String] {
    XiaoheTable::global().canonical_codes_for_initial(initial)
}

pub fn resolve_ascii_alias(alias: &str) -> Option<&'static str> {
    XiaoheTable::global().resolve_ascii_alias(alias)
}

pub fn xiaohe_table_sha256() -> [u8; 32] {
    XiaoheTable::global().sha256()
}

pub fn letters_for_key_id(layout: LayoutId, key_id: &str) -> Vec<char> {
    let upper = key_id.to_ascii_uppercase();
    for &(id, _, letters) in layout_keys(layout) {
        if id == upper {
            return letters.chars().collect();
        }
    }
    // Accept a single physical ASCII letter as exact match.
    if upper.len() == 1 {
        let ch = key_id.chars().next().unwrap().to_ascii_lowercase();
        if ch.is_ascii_lowercase() {
            return vec![ch];
        }
    }
    Vec::new()
}

pub fn key_index_for_char(layout: LayoutId, ch: char) -> Option<u8> {
    let lower = ch.to_ascii_lowercase();
    for &(_, idx, letters) in layout_keys(layout) {
        if letters.contains(lower) {
            return Some(idx);
        }
    }
    None
}

pub fn key_id_for_char(layout: LayoutId, ch: char) -> Option<&'static str> {
    let lower = ch.to_ascii_lowercase();
    for &(id, _, letters) in layout_keys(layout) {
        if letters.contains(lower) {
            return Some(id);
        }
    }
    None
}

pub fn key_index_for_key_id(layout: LayoutId, key_id: &str) -> Option<u8> {
    let upper = key_id.to_ascii_uppercase();
    for &(id, idx, _) in layout_keys(layout) {
        if id == upper {
            return Some(idx);
        }
    }
    if key_id.len() == 1 {
        let ch = key_id.chars().next()?;
        return key_index_for_char(layout, ch);
    }
    None
}

pub fn encode_14key_seq(layout: LayoutId, text: &str) -> Option<Vec<u8>> {
    let mut seq = Vec::with_capacity(text.len());
    for ch in text.chars() {
        seq.push(key_index_for_char(layout, ch)?);
    }
    Some(seq)
}

pub fn enumerate_valid_syllables_for_key_pair(
    layout: LayoutId,
    key1: &str,
    key2: &str,
) -> Vec<String> {
    XiaoheTable::global().enumerate_valid_syllables_for_key_pair(layout, key1, key2)
}

pub fn enumerate_syllable_candidates_for_key_pair(
    layout: LayoutId,
    key1: &str,
    key2: &str,
) -> Vec<(String, char, char)> {
    XiaoheTable::global().enumerate_syllable_candidates_for_key_pair(layout, key1, key2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_embedded_table_counts_and_mappings() {
        let table = XiaoheTable::global();
        assert_eq!(table.canonical_codes().len(), 410);
        assert_eq!(table.code_to_display.len(), 410);
        assert_eq!(table.full_to_code.len(), 411);
        assert_eq!(table.display_pinyin("dp"), Some("die"));
        assert_eq!(table.display_pinyin("aa"), Some("a"));
        assert_eq!(table.display_pinyin("ff"), Some("fen"));
        assert_eq!(table.display_pinyin("fw"), Some("fei"));
        assert_eq!(table.display_pinyin("uh"), Some("shang"));
        assert_eq!(table.full_pinyin_to_code("die"), Some("dp"));
        assert_eq!(table.full_pinyin_to_code("lo"), Some("lo"));
        assert_eq!(table.full_pinyin_to_code("nve"), Some("nt"));
        assert_eq!(table.resolve_ascii_alias("lue"), Some("lt"));
        assert!(table.is_valid_syllable("da"));
        assert!(table.is_valid_syllable("fa"));
        assert!(table.is_valid_syllable("ds"));
        assert!(!table.is_valid_syllable("qqq"));
        assert!(!table.is_valid_syllable("dt")); // errata: die is dp, not dt
    }

    #[test]
    fn enumerates_dual_14key_layouts() {
        let std_pair = enumerate_valid_syllables_for_key_pair(LayoutId::Standard14, "DF", "AS");
        assert!(std_pair.contains(&"da".to_string()));
        assert!(std_pair.contains(&"fa".to_string()));
        assert!(std_pair.contains(&"ds".to_string()));

        // LowConflict14 separates G/H onto DG and FH
        let lc_da = enumerate_valid_syllables_for_key_pair(LayoutId::LowConflict14, "DG", "AS");
        assert!(lc_da.contains(&"da".to_string()));
        assert!(!lc_da.contains(&"fa".to_string()));

        let lc_fa = enumerate_valid_syllables_for_key_pair(LayoutId::LowConflict14, "FH", "AS");
        assert!(lc_fa.contains(&"fa".to_string()));
        assert!(!lc_fa.contains(&"da".to_string()));

        assert_eq!(encode_14key_seq(LayoutId::Standard14, "pdf"), Some(vec![4, 6, 6]));
        assert_eq!(encode_14key_seq(LayoutId::LowConflict14, "pdf"), Some(vec![4, 6, 7]));
    }

    #[test]
    fn maps_v_to_umlaut_u_for_jqxy() {
        let xv = enumerate_syllable_candidates_for_key_pair(LayoutId::Standard14, "x", "v");
        assert_eq!(xv, vec![("xu".to_string(), 'x', 'v')]);
        let jv = enumerate_syllable_candidates_for_key_pair(LayoutId::Standard14, "j", "v");
        assert_eq!(jv, vec![("ju".to_string(), 'j', 'v')]);
        let qv = enumerate_syllable_candidates_for_key_pair(LayoutId::Standard14, "q", "v");
        assert_eq!(qv, vec![("qu".to_string(), 'q', 'v')]);
        let yv = enumerate_syllable_candidates_for_key_pair(LayoutId::Standard14, "y", "v");
        assert_eq!(yv, vec![("yu".to_string(), 'y', 'v')]);

        // 14-key soft key ZX + CV must expose canonical "xu" with raw ('x', 'v')
        let soft = enumerate_syllable_candidates_for_key_pair(LayoutId::Standard14, "ZX", "CV");
        assert!(soft.iter().any(|(c, r1, r2)| c == "xu" && *r1 == 'x' && *r2 == 'v'));
    }
}
