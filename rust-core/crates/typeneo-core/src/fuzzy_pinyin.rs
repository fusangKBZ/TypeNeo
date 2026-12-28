use crate::xiaohe_table::XiaoheTable;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Mild natural-log penalty applied to fuzzy-expanded syllable candidates so
/// exact typed syllables always win ties while fuzzy syllables surface naturally.
pub const FUZZY_PENALTY_LN: f64 = -0.45;

pub const FUZZY_CONFIG_FILE: &str = "fuzzy_pinyin.json";

fn default_true() -> bool {
    true
}

/// Fuzzy pinyin configuration persisted at `<data_dir>/fuzzy_pinyin.json`.
/// Defaults enable `in ↔ ing` per user preference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzyPinyinConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub in_ing: bool,
    #[serde(default)]
    pub en_eng: bool,
    #[serde(default)]
    pub an_ang: bool,
    #[serde(default)]
    pub ian_iang: bool,
    #[serde(default)]
    pub uan_uang: bool,
    #[serde(default)]
    pub z_zh: bool,
    #[serde(default)]
    pub c_ch: bool,
    #[serde(default)]
    pub s_sh: bool,
    #[serde(default)]
    pub l_n: bool,
    #[serde(default)]
    pub f_h: bool,
    #[serde(default)]
    pub r_l: bool,
}

impl Default for FuzzyPinyinConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            in_ing: true,
            en_eng: false,
            an_ang: false,
            ian_iang: false,
            uan_uang: false,
            z_zh: false,
            c_ch: false,
            s_sh: false,
            l_n: false,
            f_h: false,
            r_l: false,
        }
    }
}

impl FuzzyPinyinConfig {
    pub fn none() -> Self {
        Self {
            enabled: false,
            in_ing: false,
            en_eng: false,
            an_ang: false,
            ian_iang: false,
            uan_uang: false,
            z_zh: false,
            c_ch: false,
            s_sh: false,
            l_n: false,
            f_h: false,
            r_l: false,
        }
    }
}

pub fn fuzzy_config_path(data_dir: &str) -> PathBuf {
    Path::new(data_dir).join(FUZZY_CONFIG_FILE)
}

pub fn load_fuzzy_config(data_dir: &str) -> FuzzyPinyinConfig {
    if data_dir.trim().is_empty() {
        return FuzzyPinyinConfig::default();
    }
    let path = fuzzy_config_path(data_dir);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return FuzzyPinyinConfig::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

/// Lightweight mtime-based hot-reload cache so changing `<data_dir>/fuzzy_pinyin.json`
/// from Android Settings takes effect immediately on the very next keystroke without
/// changing the frozen UniFFI contract.
pub struct FuzzyConfigCache {
    path: Option<PathBuf>,
    last_mtime: Option<SystemTime>,
    cached: FuzzyPinyinConfig,
}

impl FuzzyConfigCache {
    pub fn new(data_dir: &str) -> Self {
        let path = if data_dir.trim().is_empty() {
            None
        } else {
            Some(fuzzy_config_path(data_dir))
        };
        let (last_mtime, cached) = match &path {
            Some(p) => {
                let mt = std::fs::metadata(p).and_then(|m| m.modified()).ok();
                let cfg = std::fs::read_to_string(p)
                    .ok()
                    .and_then(|s| serde_json::from_str(&s).ok())
                    .unwrap_or_default();
                (mt, cfg)
            }
            None => (None, FuzzyPinyinConfig::default()),
        };
        Self {
            path,
            last_mtime,
            cached,
        }
    }

    pub fn current(&mut self) -> FuzzyPinyinConfig {
        let Some(path) = &self.path else {
            return self.cached.clone();
        };
        let cur_mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if cur_mtime != self.last_mtime {
            self.last_mtime = cur_mtime;
            self.cached = match std::fs::read_to_string(path) {
                Ok(text) => serde_json::from_str(&text).unwrap_or_default(),
                Err(_) => FuzzyPinyinConfig::default(),
            };
        }
        self.cached.clone()
    }
}

/// Expands a canonical 2-char Xiaohe code into valid alternate canonical codes
/// permitted by `cfg`. Strictly validated against `XiaoheTable::global()` and
/// `display_pinyin` (to distinguish `iang` vs `uang` which share Xiaohe final `l`).
pub fn expand_fuzzy_syllables(code: &str, cfg: &FuzzyPinyinConfig) -> Vec<String> {
    if !cfg.enabled || code.len() != 2 {
        return Vec::new();
    }
    let table = XiaoheTable::global();
    let lower = code.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let i0 = bytes[0] as char;
    let f0 = bytes[1] as char;
    let disp = table.display_pinyin(&lower).unwrap_or("");

    // Step 1: initial alternatives (Xiaohe: z↔v(zh), c↔i(ch), s↔u(sh), l↔n, f↔h, r↔l)
    let mut initials = BTreeSet::new();
    initials.insert(i0);
    // Avoid transforming zero-initial syllables (aa, ai, an, ah, ao, ee, ei, en, eg, er, oo, ou)
    let is_zero_initial = matches!(
        lower.as_str(),
        "aa" | "ai" | "an" | "ah" | "ao" | "ee" | "ei" | "en" | "eg" | "er" | "oo" | "ou"
    );
    if !is_zero_initial {
        let mut changed = true;
        while changed {
            changed = false;
            let snapshot: Vec<char> = initials.iter().copied().collect();
            for c in snapshot {
                let mut add_pair = |a: char, b: char| {
                    if (c == a && initials.insert(b)) || (c == b && initials.insert(a)) {
                        changed = true;
                    }
                };
                if cfg.z_zh {
                    add_pair('z', 'v');
                }
                if cfg.c_ch {
                    add_pair('c', 'i');
                }
                if cfg.s_sh {
                    add_pair('s', 'u');
                }
                if cfg.l_n {
                    add_pair('l', 'n');
                }
                if cfg.f_h {
                    add_pair('f', 'h');
                }
                if cfg.r_l {
                    add_pair('r', 'l');
                }
            }
        }
    }

    // Step 2: final alternatives (Xiaohe exact map from contracts/xiaohe_syllable_table.json):
    //   in=b <-> ing=k
    //   en=f <-> eng=g (zero-initial: en <-> eg)
    //   an=j <-> ang=h (zero-initial: an <-> ah)
    //   ian=m <-> iang=l
    //   uan=r <-> uang=l
    let mut out = BTreeSet::new();
    if is_zero_initial {
        if cfg.en_eng {
            if lower == "en" {
                out.insert("eg".to_string());
            } else if lower == "eg" {
                out.insert("en".to_string());
            }
        }
        if cfg.an_ang {
            if lower == "an" {
                out.insert("ah".to_string());
            } else if lower == "ah" {
                out.insert("an".to_string());
            }
        }
        out.remove(&lower);
        return out
            .into_iter()
            .filter(|c| table.is_valid_syllable(c))
            .collect();
    }

    let mut finals = BTreeSet::new();
    finals.insert(f0);
    if cfg.in_ing {
        if f0 == 'b' {
            finals.insert('k');
        } else if f0 == 'k' && disp.ends_with("ing") {
            finals.insert('b');
        }
    }
    if cfg.en_eng {
        if f0 == 'f' {
            finals.insert('g');
        } else if f0 == 'g' {
            finals.insert('f');
        }
    }
    if cfg.an_ang {
        if f0 == 'j' {
            finals.insert('h');
        } else if f0 == 'h' {
            finals.insert('j');
        }
    }
    if cfg.ian_iang {
        if f0 == 'm' {
            finals.insert('l');
        } else if f0 == 'l' && disp.ends_with("iang") {
            finals.insert('m');
        }
    }
    if cfg.uan_uang {
        if f0 == 'r' {
            finals.insert('l');
        } else if f0 == 'l' && disp.ends_with("uang") {
            finals.insert('r');
        }
    }

    for init in &initials {
        for fin in &finals {
            let cand = format!("{init}{fin}");
            if cand != lower && table.is_valid_syllable(&cand) {
                // Guard against cross-family collision on Xiaohe `l` (iang vs uang) and `k` (ing vs uai)
                let cand_disp = table.display_pinyin(&cand).unwrap_or("");
                let fin_ok = if *fin == f0 {
                    true
                } else if cfg.in_ing && ((f0 == 'b' && *fin == 'k') || (f0 == 'k' && *fin == 'b')) {
                    cand_disp.ends_with("in") || cand_disp.ends_with("ing")
                } else if cfg.ian_iang && ((f0 == 'm' && *fin == 'l') || (f0 == 'l' && *fin == 'm')) {
                    cand_disp.ends_with("ian") || cand_disp.ends_with("iang")
                } else if cfg.uan_uang && ((f0 == 'r' && *fin == 'l') || (f0 == 'l' && *fin == 'r')) {
                    cand_disp.ends_with("uan") || cand_disp.ends_with("uang")
                } else {
                    true
                };
                if fin_ok {
                    out.insert(cand);
                }
            }
        }
    }

    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_enables_in_ing_only() {
        let cfg = FuzzyPinyinConfig::default();
        assert!(cfg.enabled);
        assert!(cfg.in_ing);
        assert!(!cfg.en_eng);
        assert!(!cfg.an_ang);
        assert!(!cfg.z_zh);

        // lin (lb) <-> ling (lk)
        assert_eq!(expand_fuzzy_syllables("lb", &cfg), vec!["lk"]);
        assert_eq!(expand_fuzzy_syllables("lk", &cfg), vec!["lb"]);
        // jin (jb) <-> jing (jk)
        assert_eq!(expand_fuzzy_syllables("jb", &cfg), vec!["jk"]);
        assert_eq!(expand_fuzzy_syllables("jk", &cfg), vec!["jb"]);
        // kuai (kk) must NOT fuzzy-expand to kuin!
        assert!(expand_fuzzy_syllables("kk", &cfg).is_empty());
        // fen (ff) must NOT expand when en_eng is off
        assert!(expand_fuzzy_syllables("ff", &cfg).is_empty());
    }

    #[test]
    fn expands_other_pairs_when_enabled() {
        let mut cfg = FuzzyPinyinConfig::default();
        cfg.en_eng = true;
        cfg.an_ang = true;
        cfg.ian_iang = true;
        cfg.uan_uang = true;
        cfg.z_zh = true;
        cfg.c_ch = true;
        cfg.s_sh = true;
        cfg.l_n = true;
        cfg.f_h = true;
        cfg.r_l = true;

        assert!(expand_fuzzy_syllables("ff", &cfg).contains(&"fg".to_string()));
        assert!(expand_fuzzy_syllables("en", &cfg).contains(&"eg".to_string()));
        assert!(expand_fuzzy_syllables("an", &cfg).contains(&"ah".to_string()));
        assert!(expand_fuzzy_syllables("zh", &cfg).contains(&"vh".to_string()));
        assert!(expand_fuzzy_syllables("za", &cfg).contains(&"va".to_string()));
        assert!(expand_fuzzy_syllables("ca", &cfg).contains(&"ia".to_string()));
        assert!(expand_fuzzy_syllables("sa", &cfg).contains(&"ua".to_string()));
        assert!(expand_fuzzy_syllables("jm", &cfg).contains(&"jl".to_string())); // jian <-> jiang
        assert!(expand_fuzzy_syllables("gr", &cfg).contains(&"gl".to_string())); // guan <-> guang
        assert!(!expand_fuzzy_syllables("gr", &cfg).contains(&"gm".to_string())); // guan must NOT hit gian
        assert!(expand_fuzzy_syllables("la", &cfg).contains(&"na".to_string()));
        assert!(expand_fuzzy_syllables("fa", &cfg).contains(&"ha".to_string()));
        assert!(expand_fuzzy_syllables("ru", &cfg).contains(&"lu".to_string()));
    }

    #[test]
    fn disabled_config_returns_empty() {
        let mut cfg = FuzzyPinyinConfig::default();
        cfg.enabled = false;
        assert!(expand_fuzzy_syllables("lb", &cfg).is_empty());
        assert!(expand_fuzzy_syllables("lk", &cfg).is_empty());
    }
}
