"""Step 4 (A1-03): L1-L4 Diagnostic Funnel Benchmark & Non-Gaussian Touch Simulator.

Implements Wave 2A evaluation contracts from `typeneo_wave_0_p0.md` §4.1-4.2:
1. Non-Gaussian touch noise simulator alongside 2D Gaussian noise:
   - `gaussian_2d`: anisotropic 2D Gaussian around target letter center
   - `one_hand_fan_drift`: systematic thumb-arc/fan drift bias + mild jitter
   - `hand_switch_jump`: bimodal jump-spike mixture simulating hand-switch shifts
   - `neutral_click`: clicks collapsing toward key center `norm_x = 0.50`
2. L1 metrics: slot syllable recall, full-path Top-K, UI first-screen visibility hook,
   and correction ops accounting.
3. L2 metrics: first-pass Top-1 / Top-3 / Top-8 (full-coverage vs prefix) bucketed by
   `short` / `3-4char` / `long` / `names` / `low-freq`, plus theoretical rerank ceiling
   `Top8_full - Top1_full`.
4. L3 metrics: unified full-sample denominator `delta_top1 = (N_rescued - N_regressed) / N_total`,
   conditional rescue/regression side metrics, paired exact McNemar test & paired Bootstrap
   test (`p < 0.05`), short-word tolerance guard, and `PendingInputIntent` fast-space primary
   table scoring final actual commit WITHOUT dropping timeout/unshown/uncommitted samples.
5. L4 metrics: single-variable ablation for `touch` / `user_unigram` / `user_bigram` / `rerank`
   plus KSPC (keystrokes per character).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import DEFAULT_SCORING_REFERENCE
from build_golden_assets import (
    TOUCH_SIGMA_X,
    TOUCH_SIGMA_Y,
    compute_total_score_ln,
    score_touch_ln,
    score_user_bonus_ln,
)
from xiaohe_encoder import (
    DEFAULT_XIAOHE_TABLE_PATH,
    LAYOUT_LOW_CONFLICT_14,
    LAYOUT_STANDARD_14,
    XiaoheTable,
    get_layout_keys,
    letters_for_key_id,
)

NOISE_GAUSSIAN_2D = "gaussian_2d"
NOISE_ONE_HAND_FAN_DRIFT = "one_hand_fan_drift"
NOISE_HAND_SWITCH_JUMP = "hand_switch_jump"
NOISE_NEUTRAL_CLICK = "neutral_click"
ALL_NOISE_MODES = (
    NOISE_GAUSSIAN_2D,
    NOISE_ONE_HAND_FAN_DRIFT,
    NOISE_HAND_SWITCH_JUMP,
    NOISE_NEUTRAL_CLICK,
)

BUCKET_SHORT = "short"
BUCKET_3_4CHAR = "3-4char"
BUCKET_LONG = "long"
BUCKET_NAMES = "names"
BUCKET_LOW_FREQ = "low-freq"
ALL_BUCKETS = (
    BUCKET_SHORT,
    BUCKET_3_4CHAR,
    BUCKET_LONG,
    BUCKET_NAMES,
    BUCKET_LOW_FREQ,
)

# 14-key grid row/column coordinates used by one-hand fan drift geometry
_KEY_ROW_COL: dict[str, tuple[int, int]] = {
    "QW": (0, 0), "ER": (0, 1), "TY": (0, 2), "UI": (0, 3), "OP": (0, 4),
    "AS": (1, 0), "DF": (1, 1), "DG": (1, 1), "GH": (1, 2), "FH": (1, 2), "JK": (1, 3), "L": (1, 4),
    "ZX": (2, 0), "CV": (2, 1), "BN": (2, 2), "M": (2, 3),
}


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _find_key_for_letter(layout_id: str, ch: str) -> tuple[str, str]:
    ch_l = ch.lower()
    for key_id, _kid_num, letters in get_layout_keys(layout_id):
        if ch_l in letters:
            return key_id, letters
    raise ValueError(f"Letter {ch!r} not mapped in layout {layout_id!r}")


# ==================== Touch Noise Simulator ====================


@dataclass(frozen=True)
class TouchNoiseConfig:
    mode: str = NOISE_GAUSSIAN_2D
    sigma_x: float = TOUCH_SIGMA_X
    sigma_y: float = TOUCH_SIGMA_Y
    # One-hand fan drift parameters: thumb pivots from bottom corner
    hand: str = "right"  # "left" or "right"
    fan_drift_x_bias: float = 0.09
    fan_drift_y_bias: float = 0.05
    fan_row_slope: float = 0.025
    # Hand-switch jump parameters: mixture probability of sudden offset jump
    jump_prob: float = 0.18
    jump_magnitude_x: float = 0.28
    jump_magnitude_y: float = 0.14
    # Neutral click parameters: tight cluster centered at (0.50, 0.50)
    neutral_sigma_x: float = 0.04
    neutral_sigma_y: float = 0.08


def simulate_touch_point(
    layout_id: str,
    ch: str,
    rng: random.Random,
    config: TouchNoiseConfig | None = None,
) -> dict[str, object]:
    """Simulate a single 14-key `SoftKeyTouch` sample under Gaussian or non-Gaussian noise."""
    cfg = config or TouchNoiseConfig()
    if cfg.mode not in ALL_NOISE_MODES:
        raise ValueError(f"Unsupported touch noise mode: {cfg.mode!r}")

    key_id, letters = _find_key_for_letter(layout_id, ch)
    ch_l = ch.lower()
    if len(letters) == 1:
        base_x = 0.50
    else:
        base_x = 0.25 if ch_l == letters[0] else 0.75
    base_y = 0.50

    row, col = _KEY_ROW_COL.get(key_id, (1, 2))
    jumped = False

    if cfg.mode == NOISE_GAUSSIAN_2D:
        nx = base_x + rng.gauss(0.0, cfg.sigma_x)
        ny = base_y + rng.gauss(0.0, cfg.sigma_y)
    elif cfg.mode == NOISE_ONE_HAND_FAN_DRIFT:
        # Systematic thumb-arc drift depending on hand side and key position
        sign = -1.0 if cfg.hand == "left" else 1.0
        col_norm = (col - 2.0) / 2.0  # -1..+1
        row_norm = (1.0 - row)  # +1 top, 0 mid, -1 bottom
        drift_x = sign * (cfg.fan_drift_x_bias + cfg.fan_row_slope * row_norm) + 0.03 * col_norm
        drift_y = cfg.fan_drift_y_bias * row_norm
        # Slightly skewed non-Gaussian tail via sum of Gaussian and small exponential pull
        skew = sign * rng.expovariate(35.0)
        nx = base_x + drift_x + skew + rng.gauss(0.0, cfg.sigma_x * 0.75)
        ny = base_y + drift_y + rng.gauss(0.0, cfg.sigma_y * 0.75)
    elif cfg.mode == NOISE_HAND_SWITCH_JUMP:
        if rng.random() < cfg.jump_prob:
            jumped = True
            direction = -1.0 if rng.random() < 0.5 else 1.0
            nx = base_x + direction * cfg.jump_magnitude_x + rng.gauss(0.0, cfg.sigma_x * 0.5)
            ny = base_y + (rng.random() - 0.5) * 2.0 * cfg.jump_magnitude_y
        else:
            nx = base_x + rng.gauss(0.0, cfg.sigma_x * 0.65)
            ny = base_y + rng.gauss(0.0, cfg.sigma_y * 0.65)
    else:  # NOISE_NEUTRAL_CLICK
        nx = 0.50 + rng.gauss(0.0, cfg.neutral_sigma_x)
        ny = 0.50 + rng.gauss(0.0, cfg.neutral_sigma_y)

    return {
        "kind": "SoftKeyTouch",
        "key_id": key_id,
        "norm_x": round(_clamp01(nx), 6),
        "norm_y": round(_clamp01(ny), 6),
        "target_ch": ch_l,
        "noise_type": cfg.mode,
        "jumped": jumped,
    }


def simulate_touch_sequence(
    layout_id: str,
    xiaohe_code: str,
    rng: random.Random,
    config: TouchNoiseConfig | None = None,
) -> list[dict[str, object]]:
    """Simulate a full `SoftKeyTouch` sequence for an ASCII Xiaohe code string."""
    return [simulate_touch_point(layout_id, ch, rng, config) for ch in xiaohe_code]


# ==================== Data Structures ====================


@dataclass(frozen=True)
class CandidateRecord:
    text: str
    segments: tuple[str, ...]
    syllable_path: tuple[str, ...]
    is_full_coverage: bool
    first_pass_score: float
    ngram_ln: float
    touch_ln: float = 0.0
    user_bonus_ln: float = 0.0
    ext_bonus_ln: float = 0.0
    neural_ln: float = 0.0
    consumed_keys: int = 0


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    target_text: str
    target_segments: tuple[str, ...]
    target_syllables: tuple[str, ...]
    bucket: str
    candidates: tuple[CandidateRecord, ...]
    # Valid syllable sets enumerated per slot (for L1 slot syllable recall)
    slot_valid_syllables: tuple[tuple[str, ...], ...] = ()
    # Key events (SoftKeyTouch / PhysicalKey) for touch ablation & KSPC
    keys: tuple[Mapping[str, object], ...] = ()
    # Correction operations taken during typing this sample
    correction_ops: int = 0
    # Optional user state / prev_word for L4 ablation
    user_state: Mapping[str, object] | None = None
    prev_word: str | None = None
    # Keystrokes total including manual corrections/selection taps (defaults to len(keys))
    actual_keystrokes: int | None = None


@dataclass(frozen=True)
class PendingIntentEvent:
    """`PendingInputIntent` fast-space event recorded from real/simulated timeline."""

    intent_id: str
    target_text: str
    input_rev: int
    pressed_visible_rev: int | None  # None if nothing visible at ACTION_DOWN
    pressed_visible_text: str | None
    final_outcome: str  # "committed" | "timeout" | "unshown" | "cancelled" | "failed"
    final_committed_text: str | None
    wait_ms: float
    stale_batch_rejected: bool = False


def classify_bucket(
    target_text: str,
    *,
    is_name: bool = False,
    is_low_freq: bool = False,
) -> str:
    if is_name:
        return BUCKET_NAMES
    if is_low_freq:
        return BUCKET_LOW_FREQ
    n = len(target_text)
    if n <= 2:
        return BUCKET_SHORT
    if n <= 4:
        return BUCKET_3_4CHAR
    return BUCKET_LONG


# ==================== L1 Funnel ====================


def default_first_screen_hook(
    sample: BenchmarkSample,
    ranked_candidates: Sequence[CandidateRecord],
    timeline_entry: Mapping[str, object] | None = None,
    first_screen_size: int = 5,
) -> bool:
    """Default UI first-screen visibility hook (replaceable by Agent-3/6 device timeline)."""
    if timeline_entry is not None and "target_visible_first_screen" in timeline_entry:
        return bool(timeline_entry["target_visible_first_screen"])
    top_n = ranked_candidates[: max(1, first_screen_size)]
    return any(c.text == sample.target_text for c in top_n)


def compute_l1_metrics(
    samples: Sequence[BenchmarkSample],
    *,
    first_screen_size: int = 5,
    first_screen_hook: Callable[
        [BenchmarkSample, Sequence[CandidateRecord], Mapping[str, object] | None, int], bool
    ] = default_first_screen_hook,
    device_timeline: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Compute L1 slot syllable recall, full-path Top-K, UI first-screen visibility, correction ops."""
    if not samples:
        raise ValueError("samples must be non-empty")
    total_slots = 0
    recalled_slots = 0
    top1 = top3 = top8 = 0
    visible_first = 0
    total_corrections = 0

    for s in samples:
        for slot_idx, target_syl in enumerate(s.target_syllables):
            total_slots += 1
            if slot_idx < len(s.slot_valid_syllables):
                valid_set = s.slot_valid_syllables[slot_idx]
            else:
                valid_set = tuple(
                    c.syllable_path[slot_idx]
                    for c in s.candidates
                    if c.is_full_coverage and slot_idx < len(c.syllable_path)
                )
            if target_syl in valid_set:
                recalled_slots += 1

        ranked_full = sorted(
            (c for c in s.candidates if c.is_full_coverage),
            key=lambda c: -c.first_pass_score,
        )
        ranked_all = sorted(s.candidates, key=lambda c: -c.first_pass_score)

        full_texts = [c.text for c in ranked_full]
        if s.target_text in full_texts[:1]:
            top1 += 1
        if s.target_text in full_texts[:3]:
            top3 += 1
        if s.target_text in full_texts[:8]:
            top8 += 1

        tl_entry = device_timeline.get(s.sample_id) if device_timeline else None
        if first_screen_hook(s, ranked_all, tl_entry, first_screen_size):
            visible_first += 1
        total_corrections += max(0, int(s.correction_ops))

    n = len(samples)
    return {
        "n_samples": n,
        "slot_syllable_recall": recalled_slots / total_slots if total_slots else 0.0,
        "total_slots": total_slots,
        "recalled_slots": recalled_slots,
        "full_path_top1": top1 / n,
        "full_path_top3": top3 / n,
        "full_path_top8": top8 / n,
        "first_screen_size": first_screen_size,
        "ui_first_screen_visibility": visible_first / n,
        "timeline_source": "device_timeline" if device_timeline else "simulated_hook",
        "correction_ops_total": total_corrections,
        "correction_ops_mean": total_corrections / n,
    }


# ==================== L2 Funnel ====================


def _bucket_ranking_stats(samples: Sequence[BenchmarkSample]) -> dict[str, object]:
    n = len(samples)
    if n == 0:
        return {
            "n_samples": 0,
            "top1_full": 0.0,
            "top3_full": 0.0,
            "top8_full": 0.0,
            "top1_prefix": 0.0,
            "top3_prefix": 0.0,
            "top8_prefix": 0.0,
            "rerank_ceiling_top8_minus_top1_full": 0.0,
        }
    f1 = f3 = f8 = 0
    p1 = p3 = p8 = 0
    for s in samples:
        full_ranked = sorted(
            (c for c in s.candidates if c.is_full_coverage),
            key=lambda c: -c.first_pass_score,
        )
        prefix_ranked = sorted(
            (c for c in s.candidates if not c.is_full_coverage),
            key=lambda c: -c.first_pass_score,
        )
        full_texts = [c.text for c in full_ranked]
        prefix_texts = [c.text for c in prefix_ranked]

        if s.target_text in full_texts[:1]:
            f1 += 1
        if s.target_text in full_texts[:3]:
            f3 += 1
        if s.target_text in full_texts[:8]:
            f8 += 1

        # Prefix hit checks whether any top-K prefix candidate is a strict prefix of target_text
        def _is_prefix_hit(cands: Sequence[str]) -> bool:
            return any(s.target_text.startswith(t) and 0 < len(t) <= len(s.target_text) for t in cands)

        if _is_prefix_hit(prefix_texts[:1]):
            p1 += 1
        if _is_prefix_hit(prefix_texts[:3]):
            p3 += 1
        if _is_prefix_hit(prefix_texts[:8]):
            p8 += 1

    top1_full = f1 / n
    top8_full = f8 / n
    return {
        "n_samples": n,
        "top1_full": top1_full,
        "top3_full": f3 / n,
        "top8_full": top8_full,
        "top1_prefix": p1 / n,
        "top3_prefix": p3 / n,
        "top8_prefix": p8 / n,
        "rerank_ceiling_top8_minus_top1_full": top8_full - top1_full,
    }


def compute_l2_metrics(samples: Sequence[BenchmarkSample]) -> dict[str, object]:
    """Compute L2 first-pass Top-1/3/8 full vs prefix by bucket + `Top8_full - Top1_full` ceiling."""
    if not samples:
        raise ValueError("samples must be non-empty")
    grouped: dict[str, list[BenchmarkSample]] = {b: [] for b in ALL_BUCKETS}
    for s in samples:
        grouped.setdefault(s.bucket, []).append(s)

    by_bucket: dict[str, dict[str, object]] = {}
    for bucket_name, items in grouped.items():
        by_bucket[bucket_name] = _bucket_ranking_stats(items)

    return {
        "overall": _bucket_ranking_stats(samples),
        "by_bucket": by_bucket,
    }


# ==================== L3 Statistics & Funnel ====================


def mcnemar_exact_test(n_rescued: int, n_regressed: int) -> dict[str, object]:
    """Paired exact two-sided McNemar test on discordant counts `(n_rescued, n_regressed)`."""
    if n_rescued < 0 or n_regressed < 0:
        raise ValueError("Discordant counts must be non-negative")
    n = n_rescued + n_regressed
    if n == 0:
        return {
            "n_discordant": 0,
            "n_rescued": 0,
            "n_regressed": 0,
            "method": "exact_binomial",
            "p_value": 1.0,
            "significant_p_lt_0_05": False,
        }
    k = min(n_rescued, n_regressed)
    if n <= 1000:
        # Exact two-sided binomial p = 2 * sum_{i=0..k} C(n, i) * 0.5^n, clamped to 1.0
        log_half_n = -n * math.log(2.0)
        prob_tail = 0.0
        for i in range(k + 1):
            log_p = (
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + log_half_n
            )
            prob_tail += math.exp(log_p)
        p_val = min(1.0, 2.0 * prob_tail)
        method = "exact_binomial"
    else:
        # Edwards continuity-corrected chi-squared approximation for large discordant counts
        stat = ((abs(n_rescued - n_regressed) - 1.0) ** 2) / n
        p_val = math.erfc(math.sqrt(stat / 2.0))
        method = "chi2_continuity_corrected"
    return {
        "n_discordant": n,
        "n_rescued": n_rescued,
        "n_regressed": n_regressed,
        "method": method,
        "p_value": float(p_val),
        "significant_p_lt_0_05": bool(p_val < 0.05),
    }


def paired_bootstrap_test(
    base_hits: Sequence[bool],
    rerank_hits: Sequence[bool],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Paired bootstrap two-sided p-value and 95% CI for `delta_top1`."""
    if len(base_hits) != len(rerank_hits):
        raise ValueError("base_hits and rerank_hits must have identical length")
    n = len(base_hits)
    if n == 0:
        raise ValueError("Hit arrays must be non-empty")
    diffs = [(1 if r else 0) - (1 if b else 0) for b, r in zip(base_hits, rerank_hits)]
    obs = sum(diffs) / n
    if obs == 0.0 and all(d == 0 for d in diffs):
        return {
            "observed_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "n_resamples": n_resamples,
            "p_value": 1.0,
            "significant_p_lt_0_05": False,
        }

    rng = random.Random(seed)
    means: list[float] = []
    # For paired two-sided p-value around null (delta=0), compute fraction of bootstrap draws
    # crossing zero plus centered null test.
    cross_ge0 = 0
    cross_le0 = 0
    for _ in range(n_resamples):
        total = 0
        for _j in range(n):
            total += diffs[rng.randrange(n)]
        m = total / n
        means.append(m)
        if m >= 0.0:
            cross_ge0 += 1
        if m <= 0.0:
            cross_le0 += 1

    means.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    p_two_sided = min(1.0, 2.0 * min(cross_ge0, cross_le0) / n_resamples)
    return {
        "observed_delta": float(obs),
        "ci95_low": float(means[lo_idx]),
        "ci95_high": float(means[hi_idx]),
        "n_resamples": n_resamples,
        "p_value": float(p_two_sided),
        "significant_p_lt_0_05": bool(p_two_sided < 0.05),
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_fast_space_primary_table(events: Sequence[PendingIntentEvent]) -> dict[str, object]:
    """Compute `PendingInputIntent` fast-space primary table WITHOUT dropping any sample.

    Primary metric scores **final actual commit** correctness over ALL `len(events)` samples,
    including timeout / unshown / cancelled / failed samples.
    """
    n_total = len(events)
    if n_total == 0:
        raise ValueError("events must be non-empty")

    final_correct = 0
    visible_at_press_correct = 0
    timeout_count = 0
    unshown_count = 0
    cancelled_count = 0
    failed_count = 0
    stale_rejected = 0
    wait_times: list[float] = []

    for ev in events:
        wait_times.append(float(ev.wait_ms))
        if ev.stale_batch_rejected:
            stale_rejected += 1

        if ev.final_outcome == "timeout":
            timeout_count += 1
        elif ev.final_outcome == "unshown":
            unshown_count += 1
        elif ev.final_outcome == "cancelled":
            cancelled_count += 1
        elif ev.final_outcome == "failed":
            failed_count += 1

        is_final_ok = (
            ev.final_outcome == "committed"
            and ev.final_committed_text == ev.target_text
        )
        if is_final_ok:
            final_correct += 1

        # Never credit stale previous revision to current input_rev!
        is_current_rev_visible = (
            ev.pressed_visible_rev is not None
            and ev.pressed_visible_rev == ev.input_rev
        )
        if is_current_rev_visible and ev.pressed_visible_text == ev.target_text and is_final_ok:
            visible_at_press_correct += 1

    wait_times.sort()
    uncommitted_count = timeout_count + unshown_count + cancelled_count + failed_count
    return {
        "n_total": n_total,
        "dropped_samples": 0,  # Hard invariant: never drop timeout/unshown/uncommitted samples
        "n_final_commit_correct": final_correct,
        "primary_final_commit_accuracy": final_correct / n_total,
        "n_visible_at_press_correct": visible_at_press_correct,
        "visible_at_press_correct_rate": visible_at_press_correct / n_total,
        "timeout_count": timeout_count,
        "unshown_count": unshown_count,
        "cancelled_count": cancelled_count,
        "failed_count": failed_count,
        "uncommitted_count": uncommitted_count,
        "stale_batch_rejected_count": stale_rejected,
        "wait_ms_mean": float(statistics.fmean(wait_times)),
        "wait_ms_p50": _percentile(wait_times, 0.50),
        "wait_ms_p95": _percentile(wait_times, 0.95),
        "wait_ms_p99": _percentile(wait_times, 0.99),
    }


def compute_l3_metrics(
    base_hits: Sequence[bool],
    rerank_hits: Sequence[bool],
    *,
    buckets: Sequence[str] | None = None,
    short_word_regression_tolerance: float = 0.005,
    fast_space_events: Sequence[PendingIntentEvent] | None = None,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute L3 unified-denominator `delta_top1`, conditional side metrics, McNemar/Bootstrap,
    and optional `PendingInputIntent` fast-space primary table."""
    if len(base_hits) != len(rerank_hits):
        raise ValueError("base_hits and rerank_hits must have identical length")
    n_total = len(base_hits)
    if n_total == 0:
        raise ValueError("Hit arrays must be non-empty")

    n_rescued = 0
    n_regressed = 0
    n_both_correct = 0
    n_both_wrong = 0
    for b, r in zip(base_hits, rerank_hits):
        if (not b) and r:
            n_rescued += 1
        elif b and (not r):
            n_regressed += 1
        elif b and r:
            n_both_correct += 1
        else:
            n_both_wrong += 1

    n_base_right = n_both_correct + n_regressed
    n_base_wrong = n_both_wrong + n_rescued
    delta_top1 = (n_rescued - n_regressed) / n_total

    mcnemar = mcnemar_exact_test(n_rescued, n_regressed)
    bootstrap = paired_bootstrap_test(
        base_hits, rerank_hits, n_resamples=bootstrap_resamples, seed=seed
    )

    short_guard: dict[str, object] | None = None
    if buckets is not None:
        if len(buckets) != n_total:
            raise ValueError("buckets length must match base_hits length")
        short_idxs = [i for i, b in enumerate(buckets) if b == BUCKET_SHORT]
        if short_idxs:
            s_reg = sum(1 for i in short_idxs if base_hits[i] and not rerank_hits[i])
            s_res = sum(1 for i in short_idxs if not base_hits[i] and rerank_hits[i])
            s_delta = (s_res - s_reg) / len(short_idxs)
            short_guard = {
                "n_short": len(short_idxs),
                "short_rescued": s_res,
                "short_regressed": s_reg,
                "short_delta_top1": s_delta,
                "tolerance": short_word_regression_tolerance,
                "within_tolerance": bool(-s_delta <= short_word_regression_tolerance),
            }

    out: dict[str, object] = {
        "n_total": n_total,
        "base_top1": n_base_right / n_total,
        "rerank_top1": (n_both_correct + n_rescued) / n_total,
        "n_rescued": n_rescued,
        "n_regressed": n_regressed,
        "n_both_correct": n_both_correct,
        "n_both_wrong": n_both_wrong,
        "delta_top1": delta_top1,
        "conditional_side_metrics": {
            "rescue_rate_given_base_wrong": (n_rescued / n_base_wrong) if n_base_wrong else 0.0,
            "regression_rate_given_base_right": (n_regressed / n_base_right) if n_base_right else 0.0,
            "n_base_wrong": n_base_wrong,
            "n_base_right": n_base_right,
        },
        "mcnemar": mcnemar,
        "bootstrap": bootstrap,
        "short_word_guard": short_guard,
    }
    if fast_space_events is not None:
        out["fast_space_primary_table"] = compute_fast_space_primary_table(fast_space_events)
    return out


# ==================== L4 Single-Variable Ablation + KSPC ====================


def _score_candidate_ablation(
    cand: CandidateRecord,
    sample: BenchmarkSample,
    *,
    use_touch: bool,
    use_user_unigram: bool,
    use_user_bigram: bool,
    use_rerank: bool,
    scoring_ref: Mapping[str, object],
    gamma_neural_on: float,
) -> float:
    touch_term = cand.touch_ln if use_touch else 0.0
    user_term = 0.0
    if sample.user_state and (use_user_unigram or use_user_bigram):
        filtered_state = {
            "unigrams": sample.user_state.get("unigrams", {}) if use_user_unigram else {},
            "bigrams": sample.user_state.get("bigrams", {}) if use_user_bigram else {},
            "penalties": sample.user_state.get("penalties", {}),
        }
        word_syl = {seg: max(1, len(seg)) for seg in cand.segments}
        user_term = score_user_bonus_ln(
            cand.segments,
            word_syl,
            filtered_state,
            sample.prev_word if use_user_bigram else None,
            scoring_ref,
        )
    elif use_user_unigram and use_user_bigram:
        user_term = cand.user_bonus_ln

    eff_ref = dict(scoring_ref)
    eff_ref["gamma_neural"] = gamma_neural_on if use_rerank else 0.0
    return compute_total_score_ln(
        touch_ln=touch_term,
        ngram_ln=cand.ngram_ln,
        user_bonus_ln=user_term,
        ext_bonus_ln=cand.ext_bonus_ln,
        neural_ln=cand.neural_ln,
        scoring_ref=eff_ref,
    )


def apply_top8_pool_rerank(
    candidates: Sequence[CandidateRecord],
    score_fn: Callable[[CandidateRecord], float],
    *,
    pool_top_k: int = 8,
) -> list[CandidateRecord]:
    """Rerank strictly inside Top-8 full-coverage pool; rank 9+ & non-full keep first-pass order."""
    ordered = sorted(candidates, key=lambda c: -c.first_pass_score)
    pool_indices: list[int] = []
    for idx, c in enumerate(ordered):
        if c.is_full_coverage:
            pool_indices.append(idx)
            if len(pool_indices) == pool_top_k:
                break
    pool_items = [ordered[i] for i in pool_indices]
    reranked_pool = sorted(pool_items, key=lambda c: -score_fn(c))
    result = list(ordered)
    for slot_pos, orig_idx in enumerate(pool_indices):
        result[orig_idx] = reranked_pool[slot_pos]
    return result


def compute_kspc(samples: Sequence[BenchmarkSample]) -> float:
    """Compute Keystrokes Per Character (KSPC) across benchmark samples."""
    total_keys = 0
    total_chars = 0
    for s in samples:
        k = (
            int(s.actual_keystrokes)
            if s.actual_keystrokes is not None
            else (len(s.keys) if s.keys else len("".join(s.target_syllables))) + max(0, int(s.correction_ops))
        )
        total_keys += k
        total_chars += max(1, len(s.target_text))
    return total_keys / total_chars if total_chars else 0.0


def compute_l4_ablation(
    samples: Sequence[BenchmarkSample],
    *,
    scoring_ref: Mapping[str, object] = DEFAULT_SCORING_REFERENCE,
    gamma_neural_on: float = 0.65,
) -> dict[str, object]:
    """Compute single-variable ablation for touch / user_unigram / user_bigram / rerank + KSPC."""
    if not samples:
        raise ValueError("samples must be non-empty")

    def eval_config(
        *,
        use_touch: bool,
        use_user_unigram: bool,
        use_user_bigram: bool,
        use_rerank: bool,
    ) -> dict[str, object]:
        t1 = t3 = t8 = 0
        for s in samples:
            fn = lambda c: _score_candidate_ablation(
                c,
                s,
                use_touch=use_touch,
                use_user_unigram=use_user_unigram,
                use_user_bigram=use_user_bigram,
                use_rerank=use_rerank,
                scoring_ref=scoring_ref,
                gamma_neural_on=gamma_neural_on,
            )
            if use_rerank:
                # Apply strict Top-8 full-only pool boundary for neural rerank
                base_scored = [
                    CandidateRecord(
                        **{
                            **c.__dict__,
                            "first_pass_score": _score_candidate_ablation(
                                c,
                                s,
                                use_touch=use_touch,
                                use_user_unigram=use_user_unigram,
                                use_user_bigram=use_user_bigram,
                                use_rerank=False,
                                scoring_ref=scoring_ref,
                                gamma_neural_on=gamma_neural_on,
                            ),
                        }
                    )
                    for c in s.candidates
                ]
                ranked = apply_top8_pool_rerank(base_scored, fn, pool_top_k=8)
            else:
                ranked = sorted(s.candidates, key=lambda c: -fn(c))
            full_texts = [c.text for c in ranked if c.is_full_coverage]
            if s.target_text in full_texts[:1]:
                t1 += 1
            if s.target_text in full_texts[:3]:
                t3 += 1
            if s.target_text in full_texts[:8]:
                t8 += 1
        n = len(samples)
        return {
            "flags": {
                "touch": use_touch,
                "user_unigram": use_user_unigram,
                "user_bigram": use_user_bigram,
                "rerank": use_rerank,
            },
            "top1_full": t1 / n,
            "top3_full": t3 / n,
            "top8_full": t8 / n,
        }

    baseline = eval_config(use_touch=False, use_user_unigram=False, use_user_bigram=False, use_rerank=False)
    full = eval_config(use_touch=True, use_user_unigram=True, use_user_bigram=True, use_rerank=True)

    single_var = {
        "only_touch": eval_config(use_touch=True, use_user_unigram=False, use_user_bigram=False, use_rerank=False),
        "only_user_unigram": eval_config(use_touch=False, use_user_unigram=True, use_user_bigram=False, use_rerank=False),
        "only_user_bigram": eval_config(use_touch=False, use_user_unigram=False, use_user_bigram=True, use_rerank=False),
        "only_rerank": eval_config(use_touch=False, use_user_unigram=False, use_user_bigram=False, use_rerank=True),
        "minus_touch": eval_config(use_touch=False, use_user_unigram=True, use_user_bigram=True, use_rerank=True),
        "minus_user_unigram": eval_config(use_touch=True, use_user_unigram=False, use_user_bigram=True, use_rerank=True),
        "minus_user_bigram": eval_config(use_touch=True, use_user_unigram=True, use_user_bigram=False, use_rerank=True),
        "minus_rerank": eval_config(use_touch=True, use_user_unigram=True, use_user_bigram=True, use_rerank=False),
    }
    for name, res in single_var.items():
        ref = baseline["top1_full"] if name.startswith("only_") else full["top1_full"]
        res["delta_top1_vs_ref"] = res["top1_full"] - ref

    return {
        "baseline_all_off": baseline,
        "full_all_on": full,
        "single_variable": single_var,
        "kspc": compute_kspc(samples),
        "kspc_by_bucket": {
            b: compute_kspc([s for s in samples if s.bucket == b])
            for b in ALL_BUCKETS
            if any(s.bucket == b for s in samples)
        },
    }


# ==================== Synthetic Benchmark Suite Builder ====================


def build_synthetic_benchmark_samples(
    *,
    layout_id: str = LAYOUT_STANDARD_14,
    noise_mode: str = NOISE_GAUSSIAN_2D,
    seed: int = 2026,
) -> tuple[list[BenchmarkSample], list[PendingIntentEvent]]:
    """Build deterministic multi-bucket synthetic benchmark samples spanning L1-L4."""
    rng = random.Random(seed)
    cfg = TouchNoiseConfig(mode=noise_mode)

    specs = [
        # (id, target, segs, syls, bucket, user_state, prev_word, decoys)
        (
            "sh_01", "你好", ("你好",), ("ni", "hc"), BUCKET_SHORT,
            None, None,
            [("泥好", ("泥", "好"), ("ni", "hc"), -3.4, -0.8), ("你", ("你",), ("ni",), -1.8, 0.0)],
        ),
        (
            "sh_02", "小河", ("小河",), ("xn", "he"), BUCKET_SHORT,
            {"unigrams": {"小河": 3}, "bigrams": {}, "penalties": {}}, None,
            [("小鹤", ("小鹤",), ("xn", "he"), -2.7, -0.6), ("小", ("小",), ("xn",), -1.9, 0.0)],
        ),
        (
            "c34_01", "人工智能", ("人工智能",), ("rf", "gs", "vi", "ng"), BUCKET_3_4CHAR,
            None, None,
            [("人工", ("人工",), ("rf", "gs"), -2.2, 0.0), ("人公智能", ("人公", "智能"), ("rf", "gs", "vi", "ng"), -4.2, -1.2)],
        ),
        (
            "c34_02", "非常喜欢", ("非常", "喜欢"), ("fw", "ih", "xi", "hr"), BUCKET_3_4CHAR,
            None, None,
            [("非长喜欢", ("非", "长", "喜欢"), ("fw", "ih", "xi", "hr"), -3.5, -1.5), ("非常", ("非常",), ("fw", "ih"), -2.0, 0.0)],
        ),
        (
            "lg_01", "你在打什么", ("你在", "打", "什么"), ("ni", "zd", "da", "uf", "me"), BUCKET_LONG,
            None, None,
            [("你在发什么", ("你在", "发", "什么"), ("ni", "zd", "fa", "uf", "me"), -3.0, -0.9), ("你在", ("你在",), ("ni", "zd"), -1.5, 0.0)],
        ),
        (
            "lg_02", "你在发什么", ("你在", "发", "什么"), ("ni", "zd", "fa", "uf", "me"), BUCKET_LONG,
            {"unigrams": {"发": 4}, "bigrams": {"你在→发": 3}, "penalties": {}}, None,
            [("你在打什么", ("你在", "打", "什么"), ("ni", "zd", "da", "uf", "me"), -2.8, -1.0), ("你在", ("你在",), ("ni", "zd"), -1.4, 0.0)],
        ),
        (
            "nm_01", "陈明轩", ("陈明轩",), ("if", "mk", "xr"), BUCKET_NAMES,
            {"unigrams": {"陈明轩": 5}, "bigrams": {"去见→陈明轩": 4}, "penalties": {}}, "去见",
            [("晨鸣宣", ("晨", "鸣", "宣"), ("if", "mk", "xr"), -3.2, -1.3), ("沉名选", ("沉", "名", "选"), ("if", "mk", "xr"), -3.4, -1.5)],
        ),
        (
            "lf_01", "虐待", ("虐待",), ("nt", "dd"), BUCKET_LOW_FREQ,
            {"unigrams": {"虐待": 2}, "bigrams": {}, "penalties": {}}, None,
            [("虐代", ("虐", "代"), ("nt", "dd"), -2.6, -1.1), ("虐", ("虐",), ("nt",), -2.1, 0.0)],
        ),
    ]

    samples: list[BenchmarkSample] = []
    intent_events: list[PendingIntentEvent] = []
    for idx, (sid, target, segs, syls, bucket, ustate, prev_w, decoys) in enumerate(specs):
        keys = simulate_touch_sequence(layout_id, "".join(syls), rng, cfg)
        target_touch = score_touch_ln(layout_id, keys, syls)
        target_ngram = -2.9 if bucket != BUCKET_LOW_FREQ else -3.3
        # Intentionally make several base cases slightly behind decoy in ngram so rerank/user can rescue
        if sid in ("nm_01", "lf_01", "lg_02"):
            target_ngram -= 0.45
        target_neural = -0.35

        cands: list[CandidateRecord] = [
            CandidateRecord(
                text=target,
                segments=segs,
                syllable_path=syls,
                is_full_coverage=True,
                first_pass_score=target_touch + target_ngram,
                ngram_ln=target_ngram,
                touch_ln=target_touch,
                neural_ln=target_neural,
                consumed_keys=len(keys),
            )
        ]
        slot_valid: list[set[str]] = [set([s]) for s in syls]
        for d_text, d_segs, d_syls, d_ngram, d_neural in decoys:
            is_full = len(d_syls) == len(syls)
            d_code = "".join(d_syls)
            d_keys = keys[: len(d_code)]
            # Only compute SoftKeyTouch likelihood when decoy shares the exact key sequence
            # under this layout (e.g. `da`/`fa` collide in Standard14 but separate in LowConflict14).
            key_compatible = all(
                ch in letters_for_key_id(layout_id, str(k["key_id"]))
                for k, ch in zip(d_keys, d_code)
            )
            if not key_compatible:
                continue
            d_touch = score_touch_ln(layout_id, d_keys, d_syls)
            cands.append(
                CandidateRecord(
                    text=d_text,
                    segments=d_segs,
                    syllable_path=d_syls,
                    is_full_coverage=is_full,
                    first_pass_score=d_touch + d_ngram,
                    ngram_ln=d_ngram,
                    touch_ln=d_touch,
                    neural_ln=d_neural,
                    consumed_keys=len(d_keys),
                )
            )
            for s_i, ds in enumerate(d_syls):
                if s_i < len(slot_valid):
                    slot_valid[s_i].add(ds)

        samples.append(
            BenchmarkSample(
                sample_id=sid,
                target_text=target,
                target_segments=segs,
                target_syllables=syls,
                bucket=bucket,
                candidates=tuple(cands),
                slot_valid_syllables=tuple(tuple(sorted(vs)) for vs in slot_valid),
                keys=tuple(keys),
                correction_ops=1 if sid in ("lg_02", "nm_01") else 0,
                user_state=ustate,
                prev_word=prev_w,
            )
        )

        # Build corresponding PendingInputIntent fast-space event (including timeout/unshown cases)
        rev = idx + 1
        if sid == "lf_01":
            intent_events.append(
                PendingIntentEvent(
                    intent_id=f"pi_{sid}",
                    target_text=target,
                    input_rev=rev,
                    pressed_visible_rev=None,
                    pressed_visible_text=None,
                    final_outcome="timeout",
                    final_committed_text=None,
                    wait_ms=120.0,
                )
            )
        elif sid == "sh_02":
            intent_events.append(
                PendingIntentEvent(
                    intent_id=f"pi_{sid}",
                    target_text=target,
                    input_rev=rev,
                    pressed_visible_rev=rev - 1,  # stale batch
                    pressed_visible_text="小",
                    final_outcome="committed",
                    final_committed_text=target,
                    wait_ms=4.2,
                    stale_batch_rejected=True,
                )
            )
        else:
            intent_events.append(
                PendingIntentEvent(
                    intent_id=f"pi_{sid}",
                    target_text=target,
                    input_rev=rev,
                    pressed_visible_rev=rev,
                    pressed_visible_text=target,
                    final_outcome="committed",
                    final_committed_text=target,
                    wait_ms=2.8 + (idx % 3) * 0.9,
                )
            )

    return samples, intent_events


def run_funnel_benchmark(
    samples: Sequence[BenchmarkSample] | None = None,
    *,
    fast_space_events: Sequence[PendingIntentEvent] | None = None,
    noise_mode: str = NOISE_GAUSSIAN_2D,
    layout_id: str = LAYOUT_STANDARD_14,
    gamma_neural_on: float = 0.65,
    seed: int = 2026,
    device_timeline: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    """Run the complete L1-L4 diagnostic funnel and return a structured JSON-ready report."""
    if samples is None:
        samples, default_events = build_synthetic_benchmark_samples(
            layout_id=layout_id, noise_mode=noise_mode, seed=seed
        )
        if fast_space_events is None:
            fast_space_events = default_events

    l1 = compute_l1_metrics(samples, device_timeline=device_timeline)
    l2 = compute_l2_metrics(samples)

    base_hits: list[bool] = []
    rerank_hits: list[bool] = []
    buckets: list[str] = []
    for s in samples:
        base_ranked = sorted(
            (c for c in s.candidates if c.is_full_coverage),
            key=lambda c: -c.first_pass_score,
        )
        reranked = apply_top8_pool_rerank(
            s.candidates,
            lambda c: c.first_pass_score + gamma_neural_on * c.neural_ln,
            pool_top_k=8,
        )
        reranked_full = [c for c in reranked if c.is_full_coverage]
        base_hits.append(bool(base_ranked and base_ranked[0].text == s.target_text))
        rerank_hits.append(bool(reranked_full and reranked_full[0].text == s.target_text))
        buckets.append(s.bucket)

    l3 = compute_l3_metrics(
        base_hits,
        rerank_hits,
        buckets=buckets,
        fast_space_events=fast_space_events,
        seed=seed,
    )
    l4 = compute_l4_ablation(samples, gamma_neural_on=gamma_neural_on)

    return {
        "layout_id": layout_id,
        "noise_mode": noise_mode,
        "n_samples": len(samples),
        "L1": l1,
        "L2": l2,
        "L3": l3,
        "L4": l4,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run TypeNeo L1-L4 diagnostic funnel benchmark")
    parser.add_argument("--layout", choices=(LAYOUT_STANDARD_14, LAYOUT_LOW_CONFLICT_14), default=LAYOUT_STANDARD_14)
    parser.add_argument("--noise", choices=ALL_NOISE_MODES, default=NOISE_GAUSSIAN_2D)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_funnel_benchmark(layout_id=args.layout, noise_mode=args.noise, seed=args.seed)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
