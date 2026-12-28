//! Per-scene 2D Gaussian touch log-probability (`ln`) model for 14-key soft keys,
//! exact `PhysicalKey` zero-ambiguity path, and 3-second unified EMA staging buffer.
//!
//! All returned probabilities are strictly in natural log (`ln`).

use crate::engine::{HandMode, KeyInput, ROLLBACK_WINDOW_MS};
use crate::xiaohe_table::{letters_for_key_id, LayoutId};
use std::collections::HashMap;

pub const DEFAULT_SIGMA_X: f64 = 0.25;
pub const DEFAULT_SIGMA_Y: f64 = 0.35;
pub const MIN_SIGMA: f64 = 0.14;
pub const MAX_SIGMA: f64 = 0.60;
pub const DEFAULT_EMA_ALPHA: f64 = 0.08;

/// Clamps horizontal centroid `mu_x` strictly to its letter's half of the key so left/right
/// letters on dual-letter 14-key keys can never cross or invert during EMA calibration.
#[inline]
pub fn clamp_mu_x_for_side(mu_x: f64, letter_idx: usize, key_letter_count: usize) -> f64 {
    if key_letter_count >= 2 {
        if letter_idx == 0 {
            mu_x.clamp(0.08, 0.45)
        } else {
            mu_x.clamp(0.55, 0.92)
        }
    } else {
        mu_x.clamp(0.15, 0.85)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TouchSceneKey {
    pub layout_id: LayoutId,
    pub hand_mode: HandMode,
    pub keyboard_width_px: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianParams2D {
    pub mu_x: f64,
    pub mu_y: f64,
    pub sigma_x: f64,
    pub sigma_y: f64,
    pub sample_count: u64,
}

impl GaussianParams2D {
    pub fn default_for_slot(letter_idx: usize, letter_count: usize) -> Self {
        let mu_x = if letter_count == 2 {
            if letter_idx == 0 {
                0.25
            } else {
                0.75
            }
        } else {
            0.50
        };
        Self {
            mu_x,
            mu_y: 0.50,
            sigma_x: DEFAULT_SIGMA_X,
            sigma_y: DEFAULT_SIGMA_Y,
            sample_count: 0,
        }
    }

    /// Unnormalized 2D Gaussian log-likelihood (natural log `ln`).
    #[inline]
    pub fn log_likelihood_ln(&self, norm_x: f64, norm_y: f64) -> f64 {
        let dx = (norm_x - self.mu_x) / self.sigma_x;
        let dy = (norm_y - self.mu_y) / self.sigma_y;
        -0.5 * (dx * dx + dy * dy)
            - (2.0 * std::f64::consts::PI * self.sigma_x * self.sigma_y).ln()
    }

    pub fn update_ema_for_side(
        &mut self,
        norm_x: f64,
        norm_y: f64,
        alpha: f64,
        letter_idx: usize,
        key_letter_count: usize,
    ) {
        let x = norm_x.clamp(0.0, 1.0);
        let y = norm_y.clamp(0.0, 1.0);
        let prev_var_x = self.sigma_x * self.sigma_x;
        let prev_var_y = self.sigma_y * self.sigma_y;

        let new_mu_x =
            clamp_mu_x_for_side((1.0 - alpha) * self.mu_x + alpha * x, letter_idx, key_letter_count);
        let new_mu_y = ((1.0 - alpha) * self.mu_y + alpha * y).clamp(0.10, 0.90);

        let dx = x - new_mu_x;
        let dy = y - new_mu_y;
        let new_var_x = (1.0 - alpha) * prev_var_x + alpha * dx * dx;
        let new_var_y = (1.0 - alpha) * prev_var_y + alpha * dy * dy;

        self.mu_x = new_mu_x;
        self.mu_y = new_mu_y;
        self.sigma_x = new_var_x.sqrt().clamp(MIN_SIGMA, MAX_SIGMA);
        self.sigma_y = new_var_y.sqrt().clamp(MIN_SIGMA, MAX_SIGMA);
        self.sample_count += 1;
    }
}

#[derive(Debug, Clone)]
pub struct StagedTouchSample {
    pub seg_idx: u32,
    pub key_id: String,
    pub ch: char,
    pub norm_x: f32,
    pub norm_y: f32,
    pub eligible: bool,
}

#[derive(Debug, Clone)]
struct StagedCommitTouches {
    commit_id: u64,
    scene: TouchSceneKey,
    committed_ts_ms: u64,
    samples: Vec<StagedTouchSample>,
    cancelled: bool,
    flushed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct KeyCharKey {
    scene: TouchSceneKey,
    key_id: String,
    ch: char,
}

/// 2D Gaussian touch model with per-scene EMA calibration and a strict 3-second staging buffer.
#[derive(Debug, Default, Clone)]
pub struct TouchModel {
    params: HashMap<KeyCharKey, GaussianParams2D>,
    staged: Vec<StagedCommitTouches>,
    ema_alpha: f64,
}

impl TouchModel {
    pub fn new() -> Self {
        Self {
            params: HashMap::new(),
            staged: Vec::new(),
            ema_alpha: DEFAULT_EMA_ALPHA,
        }
    }

    pub fn params_for(&self, scene: TouchSceneKey, key_id: &str, ch: char) -> Option<GaussianParams2D> {
        let lower = ch.to_ascii_lowercase();
        let upper_key = key_id.to_ascii_uppercase();
        let letters = letters_for_key_id(scene.layout_id, &upper_key);
        let idx = letters.iter().position(|&c| c == lower)?;
        let lookup = KeyCharKey {
            scene,
            key_id: upper_key,
            ch: lower,
        };
        Some(
            self.params
                .get(&lookup)
                .copied()
                .unwrap_or_else(|| GaussianParams2D::default_for_slot(idx, letters.len())),
        )
    }

    /// Computes normalized conditional natural-log probability `ln P(ch | key)` for a single input.
    ///
    /// - `PhysicalKey(c)`: exact match => `0.0`, mismatch => `f64::NEG_INFINITY`.
    /// - `SoftKeyTouch`: 2D Gaussian log-softmax over all letters on `key_id` for `scene`.
    pub fn touch_log_prob_f64(&self, scene: TouchSceneKey, key: &KeyInput, ch: char) -> f64 {
        let target = ch.to_ascii_lowercase();
        match key {
            KeyInput::PhysicalKey { ch: kch, .. } => {
                if kch.chars().next().map(|c| c.to_ascii_lowercase()) == Some(target) {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            KeyInput::SoftKeyTouch {
                key_id,
                norm_x,
                norm_y,
                ..
            } => {
                let upper_key = key_id.to_ascii_uppercase();
                let letters = letters_for_key_id(scene.layout_id, &upper_key);
                if letters.is_empty() || !letters.contains(&target) {
                    return f64::NEG_INFINITY;
                }
                if letters.len() == 1 {
                    return 0.0;
                }
                let x = (*norm_x as f64).clamp(0.0, 1.0);
                let y = (*norm_y as f64).clamp(0.0, 1.0);

                let mut lls = [0.0f64; 4];
                let mut target_ll = f64::NEG_INFINITY;
                let mut max_ll = f64::NEG_INFINITY;
                for (i, &c) in letters.iter().enumerate() {
                    let p = self
                        .params_for(scene, &upper_key, c)
                        .unwrap_or_else(|| GaussianParams2D::default_for_slot(i, letters.len()));
                    let ll = p.log_likelihood_ln(x, y);
                    if i < lls.len() {
                        lls[i] = ll;
                    }
                    if ll > max_ll {
                        max_ll = ll;
                    }
                    if c == target {
                        target_ll = ll;
                    }
                }
                // Numerically stable log-sum-exp normalization -> ln P(ch | t) <= 0.0
                let mut sum_exp = 0.0f64;
                for (i, _) in letters.iter().enumerate() {
                    if i < lls.len() {
                        sum_exp += (lls[i] - max_ll).exp();
                    }
                }
                let lse = max_ll + sum_exp.ln();
                target_ll - lse
            }
        }
    }

    pub fn touch_log_prob(&self, scene: TouchSceneKey, key: &KeyInput, ch: char) -> f32 {
        self.touch_log_prob_f64(scene, key, ch) as f32
    }

    /// Stages soft-key touch samples for a committed candidate.
    /// Samples NEVER fold into EMA until `flush_matured` sees `ts - committed_ts_ms >= 3000 ms`
    /// and the sample/commit remains eligible.
    pub fn stage_commit_touches(
        &mut self,
        commit_id: u64,
        scene: TouchSceneKey,
        committed_ts_ms: u64,
        samples: Vec<StagedTouchSample>,
    ) {
        if samples.is_empty() {
            return;
        }
        self.staged.push(StagedCommitTouches {
            commit_id,
            scene,
            committed_ts_ms,
            samples,
            cancelled: false,
            flushed: false,
        });
    }

    /// Marks touch samples belonging to a specific segment of a commit ineligible.
    pub fn cancel_commit_segment(&mut self, commit_id: u64, seg_idx: u32) {
        for entry in &mut self.staged {
            if entry.commit_id == commit_id && !entry.flushed {
                for s in &mut entry.samples {
                    if s.seg_idx == seg_idx {
                        s.eligible = false;
                    }
                }
            }
        }
    }

    /// Marks all staged touch samples for a commit ineligible (e.g., policy tightening / external edit).
    pub fn cancel_commit(&mut self, commit_id: u64) {
        for entry in &mut self.staged {
            if entry.commit_id == commit_id && !entry.flushed {
                entry.cancelled = true;
            }
        }
    }

    /// Folds matured (`>= ROLLBACK_WINDOW_MS`) and still-eligible touch samples into EMA.
    /// Returns the number of samples actually folded into the model.
    pub fn flush_matured(&mut self, monotonic_ts_ms: u64, allow_touch_calib: bool) -> usize {
        let mut folded = 0usize;
        let alpha = self.ema_alpha;

        for entry in &mut self.staged {
            if entry.flushed {
                continue;
            }
            if monotonic_ts_ms.saturating_sub(entry.committed_ts_ms) < ROLLBACK_WINDOW_MS {
                continue;
            }
            entry.flushed = true;
            if entry.cancelled || !allow_touch_calib {
                continue;
            }
            for s in &entry.samples {
                if !s.eligible {
                    continue;
                }
                let lower = s.ch.to_ascii_lowercase();
                let upper_key = s.key_id.to_ascii_uppercase();
                let letters = letters_for_key_id(entry.scene.layout_id, &upper_key);
                let Some(idx) = letters.iter().position(|&c| c == lower) else {
                    continue;
                };
                if letters.len() <= 1 {
                    continue; // single-letter keys carry zero horizontal ambiguity
                }
                let key = KeyCharKey {
                    scene: entry.scene,
                    key_id: upper_key,
                    ch: lower,
                };
                let p = self
                    .params
                    .entry(key)
                    .or_insert_with(|| GaussianParams2D::default_for_slot(idx, letters.len()));
                p.update_ema_for_side(s.norm_x as f64, s.norm_y as f64, alpha, idx, letters.len());
                folded += 1;
            }
        }

        // Retain only unflushed entries.
        self.staged.retain(|e| !e.flushed);
        folded
    }

    pub fn calibrated_sample_count(&self, scene: TouchSceneKey) -> u64 {
        self.params
            .iter()
            .filter(|(k, _)| k.scene == scene)
            .map(|(_, p)| p.sample_count)
            .sum()
    }

    pub fn clear_calibration(&mut self) {
        self.params.clear();
        self.staged.clear();
    }

    pub fn has_calibration(&self) -> bool {
        !self.params.is_empty()
    }

    /// Exports calibrated 2D Gaussian offsets as versioned JSON for optional `.tnbak` TLV `0x03`.
    pub fn to_calibration_json(&self) -> Result<String, String> {
        let mut buckets: Vec<serde_json::Value> = Vec::with_capacity(self.params.len());
        for (k, p) in &self.params {
            let layout = match k.scene.layout_id {
                LayoutId::Standard14 => "Standard14",
                LayoutId::LowConflict14 => "LowConflict14",
            };
            let hand = match k.scene.hand_mode {
                HandMode::Standard => "Standard",
                HandMode::LeftHand => "LeftHand",
                HandMode::RightHand => "RightHand",
            };
            buckets.push(serde_json::json!({
                "layout_id": layout,
                "hand_mode": hand,
                "keyboard_width_px": k.scene.keyboard_width_px,
                "key_id": k.key_id,
                "ch": k.ch.to_string(),
                "mu_x": p.mu_x,
                "mu_y": p.mu_y,
                "sigma_x": p.sigma_x,
                "sigma_y": p.sigma_y,
                "sample_count": p.sample_count,
            }));
        }
        serde_json::to_string(&serde_json::json!({
            "schema_version": 1,
            "buckets": buckets,
        }))
        .map_err(|e| format!("serialize touch calib: {e}"))
    }

    /// Imports calibrated 2D Gaussian offsets from JSON (`overwrite == true` clears existing first).
    pub fn import_calibration_json(&mut self, json: &str, overwrite: bool) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("invalid touch calib JSON: {e}"))?;
        if val.get("schema_version").and_then(|v| v.as_u64()) != Some(1) {
            return Err("unsupported touch calib schema_version".into());
        }
        let buckets = val
            .get("buckets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing buckets array".to_string())?;
        if overwrite {
            self.params.clear();
        }
        for b in buckets {
            let layout_id = match b.get("layout_id").and_then(|v| v.as_str()) {
                Some("Standard14") => LayoutId::Standard14,
                Some("LowConflict14") => LayoutId::LowConflict14,
                _ => continue,
            };
            let hand_mode = match b.get("hand_mode").and_then(|v| v.as_str()) {
                Some("Standard") => HandMode::Standard,
                Some("LeftHand") => HandMode::LeftHand,
                Some("RightHand") => HandMode::RightHand,
                _ => continue,
            };
            let Some(width) = b.get("keyboard_width_px").and_then(|v| v.as_u64()) else {
                continue;
            };
            let Some(key_id) = b.get("key_id").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(ch_s) = b.get("ch").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(ch) = ch_s.chars().next() else {
                continue;
            };
            let (Some(mu_x), Some(mu_y), Some(sigma_x), Some(sigma_y), Some(sample_count)) = (
                b.get("mu_x").and_then(|v| v.as_f64()),
                b.get("mu_y").and_then(|v| v.as_f64()),
                b.get("sigma_x").and_then(|v| v.as_f64()),
                b.get("sigma_y").and_then(|v| v.as_f64()),
                b.get("sample_count").and_then(|v| v.as_u64()),
            ) else {
                continue;
            };
            if !mu_x.is_finite() || !mu_y.is_finite() || !sigma_x.is_finite() || !sigma_y.is_finite() {
                continue;
            }
            let scene = TouchSceneKey {
                layout_id,
                hand_mode,
                keyboard_width_px: width as u32,
            };
            let upper_key = key_id.to_ascii_uppercase();
            let lower_ch = ch.to_ascii_lowercase();
            let letters = letters_for_key_id(scene.layout_id, &upper_key);
            let (letter_idx, letter_count) = match letters.iter().position(|&c| c == lower_ch) {
                Some(idx) => (idx, letters.len()),
                None => continue,
            };
            self.params.insert(
                KeyCharKey {
                    scene,
                    key_id: upper_key,
                    ch: lower_ch,
                },
                GaussianParams2D {
                    mu_x: clamp_mu_x_for_side(mu_x, letter_idx, letter_count),
                    mu_y: mu_y.clamp(0.10, 0.90),
                    sigma_x: sigma_x.clamp(MIN_SIGMA, MAX_SIGMA),
                    sigma_y: sigma_y.clamp(MIN_SIGMA, MAX_SIGMA),
                    sample_count,
                },
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(layout: LayoutId, hand: HandMode, width: u32) -> TouchSceneKey {
        TouchSceneKey {
            layout_id: layout,
            hand_mode: hand,
            keyboard_width_px: width,
        }
    }

    #[test]
    fn physical_key_is_zero_ambiguity_and_soft_key_is_gaussian_ln() {
        let m = TouchModel::new();
        let sc = scene(LayoutId::Standard14, HandMode::Standard, 1080);

        let pk = KeyInput::PhysicalKey { ch: "d".into(), monotonic_ts_ms: 0 };
        assert_eq!(m.touch_log_prob_f64(sc, &pk, 'd'), 0.0);
        assert_eq!(m.touch_log_prob_f64(sc, &pk, 'f'), f64::NEG_INFINITY);

        let sk = KeyInput::SoftKeyTouch {
            key_id: "DF".into(),
            norm_x: 0.32,
            norm_y: 0.50,
            monotonic_ts_ms: 0,
        };
        let lp_d = m.touch_log_prob_f64(sc, &sk, 'd');
        let lp_f = m.touch_log_prob_f64(sc, &sk, 'f');
        assert!(lp_d <= 0.0 && lp_f <= 0.0);
        assert!(lp_d > lp_f);
        // Normalized conditional posterior sums to 1.0
        assert!((lp_d.exp() + lp_f.exp() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ema_staging_enforces_3s_maturity_and_scene_isolation() {
        let mut m = TouchModel::new();
        let sc_std = scene(LayoutId::Standard14, HandMode::Standard, 1080);
        let sc_left = scene(LayoutId::Standard14, HandMode::LeftHand, 1080);
        let sc_wide = scene(LayoutId::Standard14, HandMode::Standard, 1440);

        m.stage_commit_touches(
            1,
            sc_std,
            1_000,
            vec![StagedTouchSample {
                seg_idx: 0,
                key_id: "DF".into(),
                ch: 'd',
                norm_x: 0.40,
                norm_y: 0.55,
                eligible: true,
            }],
        );
        // Before 3000ms: MUST NOT fold
        assert_eq!(m.flush_matured(3_999, true), 0);
        assert_eq!(m.calibrated_sample_count(sc_std), 0);
        // At exact 3000ms: folds into sc_std ONLY
        assert_eq!(m.flush_matured(4_000, true), 1);
        assert_eq!(m.calibrated_sample_count(sc_std), 1);
        assert_eq!(m.calibrated_sample_count(sc_left), 0);
        assert_eq!(m.calibrated_sample_count(sc_wide), 0);
        let p = m.params_for(sc_std, "DF", 'd').unwrap();
        assert!(p.mu_x > 0.25);

        // Cancelled segment never folds even after 3s
        m.stage_commit_touches(
            2,
            sc_std,
            5_000,
            vec![StagedTouchSample {
                seg_idx: 0,
                key_id: "DF".into(),
                ch: 'f',
                norm_x: 0.85,
                norm_y: 0.50,
                eligible: true,
            }],
        );
        m.cancel_commit_segment(2, 0);
        assert_eq!(m.flush_matured(9_000, true), 0);
        assert_eq!(m.calibrated_sample_count(sc_std), 1);
    }

    #[test]
    fn ema_bounds_prevent_left_right_inversion_and_clamp_legacy_json() {
        let mut m = TouchModel::new();
        let sc = scene(LayoutId::Standard14, HandMode::Standard, 1080);

        // Repeatedly feed extreme corrupted normX=1.0 samples for left-side letter 'q' on QW
        // and normX=0.0 samples for right-side letter 'w' on QW.
        for i in 0..40u64 {
            m.stage_commit_touches(
                i + 1,
                sc,
                100 + i,
                vec![
                    StagedTouchSample { seg_idx: 0, key_id: "QW".into(), ch: 'q', norm_x: 1.0, norm_y: 0.5, eligible: true },
                    StagedTouchSample { seg_idx: 1, key_id: "QW".into(), ch: 'w', norm_x: 0.0, norm_y: 0.5, eligible: true },
                ],
            );
        }
        assert_eq!(m.flush_matured(5_000, true), 80);
        let pq = m.params_for(sc, "QW", 'q').unwrap();
        let pw = m.params_for(sc, "QW", 'w').unwrap();
        assert!(pq.mu_x <= 0.45 && pq.mu_x >= 0.08, "pq.mu_x={}", pq.mu_x);
        assert!(pw.mu_x >= 0.55 && pw.mu_x <= 0.92, "pw.mu_x={}", pw.mu_x);
        assert!(pq.mu_x < pw.mu_x);
        assert!(pq.sigma_x >= MIN_SIGMA && pw.sigma_x >= MIN_SIGMA);

        // Legacy skewed JSON with inverted centroids and tiny sigma self-heals on import.
        let legacy_json = serde_json::json!({
            "schema_version": 1,
            "buckets": [
                {
                    "layout_id": "Standard14", "hand_mode": "Standard", "keyboard_width_px": 1080,
                    "key_id": "CV", "ch": "c", "mu_x": 0.91, "mu_y": 0.50,
                    "sigma_x": 0.05, "sigma_y": 0.06, "sample_count": 20
                },
                {
                    "layout_id": "Standard14", "hand_mode": "Standard", "keyboard_width_px": 1080,
                    "key_id": "CV", "ch": "v", "mu_x": 0.12, "mu_y": 0.50,
                    "sigma_x": 0.04, "sigma_y": 0.05, "sample_count": 20
                }
            ]
        })
        .to_string();
        m.import_calibration_json(&legacy_json, true).unwrap();
        let pc = m.params_for(sc, "CV", 'c').unwrap();
        let pv = m.params_for(sc, "CV", 'v').unwrap();
        assert!((pc.mu_x - 0.45).abs() < 1e-9);
        assert!((pv.mu_x - 0.55).abs() < 1e-9);
        assert!((pc.sigma_x - MIN_SIGMA).abs() < 1e-9);
        assert!((pv.sigma_x - MIN_SIGMA).abs() < 1e-9);
    }
}
