"""Build a self-contained TypeNeo golden binary asset bundle.

Usage:
    python colab-pipeline/build_golden_assets.py --out-dir <dir> [--quant-mode f32_ln]

Emits:
- core.tndat1
- lm.tngm1
- en_whitelist.tnenw1
- asset_manifest.json (validated against contracts/asset_manifest.schema.json Draft 2020-12)
- golden_expected_scores.json (exact unified `ln` reference scores for RK-01..RK-04, IX-03, IX-04)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from typing import Mapping, Sequence

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    BOS_WORD_ID,
    DEFAULT_MANIFEST_SCHEMA_PATH,
    DEFAULT_PRECISION_CONTRACT,
    DEFAULT_SCORING_REFERENCE,
    LN_10,
    UNK_WORD_ID,
    build_asset_manifest,
    compile_tndat1,
    compile_tngm1,
    compile_tnenw1,
    dat_lookup,
    lookup_tngm1,
    lookup_tnenw1,
    parse_tndat1,
    parse_tngm1,
    parse_tnenw1,
    sha256_hex,
    validate_manifest,
)
from xiaohe_encoder import (
    DEFAULT_XIAOHE_TABLE_PATH,
    LAYOUT_LOW_CONFLICT_14,
    LAYOUT_STANDARD_14,
    XiaoheTable,
    encode_14key_seq,
    letters_for_key_id,
)


def _load_numbered_module(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, PIPELINE_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


step1 = _load_numbered_module("01_corpus_and_dict.py", "typeneo_step1")
step2 = _load_numbered_module("02_kenlm_to_tngm1.py", "typeneo_step2")

RANKING_FIXTURES_PATH = REPO_ROOT / "test-fixtures" / "golden_sample" / "ranking_fixtures.json"

# Explicit 2D Gaussian soft-key touch model parameters for reproducible golden scores
TOUCH_SIGMA_X = 0.14
TOUCH_SIGMA_Y = 0.25


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def soft_key_letter_log_prob(layout_id: str, key_id: str, norm_x: float, norm_y: float, ch: str) -> float:
    """Compute normalized 2D Gaussian log-likelihood `ln P(ch | touch)` on a 14-key button."""
    letters = letters_for_key_id(layout_id, key_id)
    if ch not in letters:
        raise ValueError(f"Letter {ch!r} is not on key {key_id!r} under {layout_id!r}")
    if len(letters) == 1:
        return 0.0
    centers = {letters[0]: 0.25, letters[1]: 0.75}
    log_weights: dict[str, float] = {}
    for letter in letters:
        dx = norm_x - centers[letter]
        dy = norm_y - 0.50
        log_weights[letter] = -0.5 * ((dx / TOUCH_SIGMA_X) ** 2 + (dy / TOUCH_SIGMA_Y) ** 2)
    max_lw = max(log_weights.values())
    log_sum = max_lw + math.log(sum(math.exp(v - max_lw) for v in log_weights.values()))
    return log_weights[ch] - log_sum


def score_touch_ln(
    layout_id: str,
    keys: Sequence[Mapping[str, object]],
    syllable_path: Sequence[str],
) -> float:
    flat_code = "".join(syllable_path)
    if len(flat_code) != len(keys):
        raise ValueError(f"Key count {len(keys)} != code length {len(flat_code)} ({flat_code!r})")
    total = 0.0
    for key, ch in zip(keys, flat_code):
        if key["kind"] == "SoftKeyTouch":
            total += soft_key_letter_log_prob(
                layout_id,
                str(key["key_id"]),
                float(key["norm_x"]),
                float(key["norm_y"]),
                ch,
            )
    return total


def ngram_backoff_prob_ln(parsed_lm: Mapping[str, object], context: Sequence[int], word_id: int) -> float:
    """Recursive Katz backoff lookup returning probability in unified `ln`."""
    max_order = int(parsed_lm["order"])
    ctx = list(context)[-(max_order - 1) :]
    if not ctx:
        rec = lookup_tngm1(parsed_lm, (word_id,))
        return rec[0] if rec is not None else lookup_tngm1(parsed_lm, (UNK_WORD_ID,))[0]
    full = lookup_tngm1(parsed_lm, (*ctx, word_id))
    if full is not None:
        return full[0]
    ctx_rec = lookup_tngm1(parsed_lm, tuple(ctx))
    bow = ctx_rec[1] if ctx_rec is not None else 0.0
    return bow + ngram_backoff_prob_ln(parsed_lm, ctx[1:], word_id)


def score_ngram_ln(
    parsed_lm: Mapping[str, object],
    word_to_id: Mapping[str, int],
    segments: Sequence[str],
    prev_word: str | None = None,
) -> float:
    ctx: list[int] = [word_to_id.get(prev_word, UNK_WORD_ID)] if prev_word else [BOS_WORD_ID]
    total = 0.0
    for seg in segments:
        wid = word_to_id.get(seg, UNK_WORD_ID)
        total += ngram_backoff_prob_ln(parsed_lm, ctx, wid)
        ctx.append(wid)
    return total


def score_user_bonus_ln(
    segments: Sequence[str],
    word_to_syl_count: Mapping[str, int],
    user_state: Mapping[str, object] | None,
    prev_word: str | None,
    scoring_ref: Mapping[str, object],
) -> float:
    if not user_state:
        return 0.0
    a = float(scoring_ref["user_unigram_scale_a"])
    u_max = float(scoring_ref["user_unigram_per_syl_cap_u_max"])
    delta_ge3 = float(scoring_ref["user_long_word_bonus_ge3"])
    b = float(scoring_ref["user_bigram_scale_b"])
    b_max = float(scoring_ref["user_bigram_sentence_cap_b_max"])
    c = float(scoring_ref["penalty_scale_c"])
    p_max = float(scoring_ref["penalty_cap_p_max"])

    unigrams = user_state.get("unigrams", {})
    bigrams = user_state.get("bigrams", {})
    penalties = user_state.get("penalties", {})

    uni_total = 0.0
    pen_total = 0.0
    for w in segments:
        u_info = unigrams.get(w)
        f_uni = float(u_info["freq"]) if isinstance(u_info, Mapping) else float(u_info or 0.0)
        syl = int(word_to_syl_count.get(w, len(w)))
        if f_uni > 0.0:
            uni_total += syl * min(u_max, a * math.log(1.0 + f_uni))
            if syl >= 3:
                uni_total += delta_ge3
        pen_total += float(penalties.get(w, 0.0))

    bi_raw = 0.0
    if prev_word is not None:
        seq = [prev_word] + list(segments)
        start_k = 1
    else:
        seq = list(segments)
        start_k = 1  # matches 1-based k0=2 -> 0-based pair (seq[0], seq[1])
    for idx in range(start_k, len(seq)):
        key = f"{seq[idx - 1]}→{seq[idx]}"
        f_bi = float(bigrams.get(key, 0.0))
        if f_bi > 0.0:
            bi_raw += b * math.log(1.0 + f_bi)
    bi_total = min(b_max, bi_raw)
    pen_deduct = c * min(p_max, pen_total)
    return uni_total + bi_total - pen_deduct


def compute_total_score_ln(
    *,
    touch_ln: float,
    ngram_ln: float,
    user_bonus_ln: float,
    ext_bonus_ln: float = 0.0,
    neural_ln: float = 0.0,
    scoring_ref: Mapping[str, object] = DEFAULT_SCORING_REFERENCE,
) -> float:
    return (
        float(scoring_ref["alpha_touch"]) * touch_ln
        + float(scoring_ref["beta_ngram"]) * ngram_ln
        + float(scoring_ref["gamma_neural"]) * neural_ln
        + user_bonus_ln
        + ext_bonus_ln
    )


def build_golden_bundle(
    out_dir: Path,
    *,
    asset_release_id: str = "golden_sample_v1",
    quant_mode: str = "f32_ln",
    use_hash_table: bool = False,
    xiaohe_table_path: Path = DEFAULT_XIAOHE_TABLE_PATH,
    manifest_schema_path: Path = DEFAULT_MANIFEST_SCHEMA_PATH,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = XiaoheTable.load(xiaohe_table_path)

    # 1. Core dictionary (TNDAT1)
    tndat_entries, meta_records, word_to_id = step1.build_golden_zh_entries(table)
    core_bytes = compile_tndat1(table, tndat_entries, use_indirect=True)
    core_path = out_dir / "core.tndat1"
    core_path.write_bytes(core_bytes)

    # 2. N-gram LM (TNGM1)
    unigrams, higher_orders = step2.build_ngram_model_from_corpus(
        step1.GOLDEN_CORPUS_SENTENCES,
        word_to_id,
        order=3,
        smoothing_k=0.1,
    )
    lm_bytes, lm_report = compile_tngm1(
        table.sha256_bytes,
        len(tndat_entries),
        unigrams,
        higher_orders,
        order=3,
        quant_mode=quant_mode,
        use_hash_table=use_hash_table,
    )
    lm_path = out_dir / "lm.tngm1"
    lm_path.write_bytes(lm_bytes)

    # 3. English whitelist (TNENW1)
    en_entries = step1.build_curated_en_whitelist(target_min=2000)
    en_bytes = compile_tnenw1(table.sha256_bytes, en_entries)
    en_path = out_dir / "en_whitelist.tnenw1"
    en_path.write_bytes(en_bytes)

    # 4. Asset manifest (Draft 2020-12 validated)
    manifest = build_asset_manifest(
        asset_release_id=asset_release_id,
        xiaohe_table_sha256_hex=table.sha256_hex,
        core_dict_file=core_path.name,
        core_dict_bytes=core_bytes,
        vocab_size=len(tndat_entries),
        ngram_lm_file=lm_path.name,
        ngram_lm_bytes=lm_bytes,
        ngram_order=3,
        ngram_quantization=quant_mode,
        en_whitelist_file=en_path.name,
        en_whitelist_bytes=en_bytes,
        en_whitelist_entry_count=len(en_entries),
        scoring_reference=DEFAULT_SCORING_REFERENCE,
        precision_contract=DEFAULT_PRECISION_CONTRACT,
    )
    validate_manifest(manifest, manifest_schema_path)
    manifest_path = out_dir / "asset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Parse compiled binaries back and compute golden expected scores in unified ln
    parsed_core = parse_tndat1(core_bytes)
    parsed_lm = parse_tngm1(lm_bytes)
    parsed_en = parse_tnenw1(en_bytes)

    word_to_syl_count = {str(r["word"]): int(r["syllable_count"]) for r in meta_records}
    word_to_code = {str(r["word"]): str(r["code"]) for r in meta_records}

    def lookup_core_words(code: str) -> list[str]:
        pidx = dat_lookup(parsed_core["dat_base"], parsed_core["dat_check"], code.encode("ascii"))
        if pidx is None:
            return []
        off, cnt = parsed_core["posting_index"][pidx]
        wids = parsed_core["posting_word_ids"][off : off + cnt]
        return [str(parsed_core["word_entries"][wid]["text"]) for wid in wids]

    ranking_fixtures = json.loads(RANKING_FIXTURES_PATH.read_text(encoding="utf-8"))
    cases_by_id = {c["id"]: c for c in ranking_fixtures["cases"]}

    scoring_ref = DEFAULT_SCORING_REFERENCE
    expected_cases: dict[str, object] = {}

    # RK-01: 你在打什么 vs 你在发什么
    rk01 = cases_by_id["RK-01_nizddaufme_standard"]
    rk01_slot2_enum = table.enumerate_valid_syllables_for_key_pair(
        rk01["layout_id"], rk01["keys"][4]["key_id"], rk01["keys"][5]["key_id"]
    )
    for required in rk01["expect"]["slot2_enumerated_contains"]:
        assert required in rk01_slot2_enum, f"RK-01 slot2 enum missing {required}"

    def eval_case(
        text: str,
        segments: list[str],
        syl_path: list[str],
        layout_id: str,
        keys: Sequence[Mapping[str, object]],
        prev_word: str | None,
        user_state: Mapping[str, object] | None,
    ) -> dict[str, object]:
        t_ln = score_touch_ln(layout_id, keys, syl_path)
        n_ln = score_ngram_ln(parsed_lm, word_to_id, segments, prev_word=prev_word)
        u_ln = score_user_bonus_ln(segments, word_to_syl_count, user_state, prev_word, scoring_ref)
        e_ln = 0.0
        total = compute_total_score_ln(
            touch_ln=t_ln,
            ngram_ln=n_ln,
            user_bonus_ln=u_ln,
            ext_bonus_ln=e_ln,
            scoring_ref=scoring_ref,
        )
        return {
            "text": text,
            "segments": segments,
            "syllable_path": syl_path,
            "touch_ln": _f32(t_ln),
            "ngram_ln": _f32(n_ln),
            "user_bonus_ln": _f32(u_ln),
            "ext_bonus_ln": _f32(e_ln),
            "total_score": _f32(total),
        }

    rk01_da = eval_case(
        "你在打什么",
        ["你在打什么"],
        ["ni", "zd", "da", "uf", "me"],
        rk01["layout_id"],
        rk01["keys"],
        rk01["prev_word"],
        rk01.get("initial_user_state"),
    )
    rk01_fa = eval_case(
        "你在发什么",
        ["你在发什么"],
        ["ni", "zd", "fa", "uf", "me"],
        rk01["layout_id"],
        rk01["keys"],
        rk01["prev_word"],
        rk01.get("initial_user_state"),
    )
    assert rk01_da["total_score"] > rk01_fa["total_score"], "RK-01 top1 must be 你在打什么"
    expected_cases["RK-01_nizddaufme_standard"] = {
        **rk01_da,
        "asset_release_id": asset_release_id,
        "slot2_enumerated_sample": rk01_slot2_enum,
        "runner_up": rk01_fa,
    }

    # RK-02: 人工智能
    rk02 = cases_by_id["RK-02_errata_and_physical_exact"]
    assert "人工智能" in lookup_core_words("rfgsving")
    rk02_eval = eval_case(
        "人工智能",
        ["人工智能"],
        ["rf", "gs", "vi", "ng"],
        rk02["layout_id"],
        rk02["keys"],
        rk02["prev_word"],
        None,
    )
    expected_cases["RK-02_errata_and_physical_exact"] = {
        **rk02_eval,
        "asset_release_id": asset_release_id,
    }

    # RK-03: 我今天下午去见陈明轩讨论 (with learned 3-char word 陈明轩 & bigram 去见→陈明轩)
    rk03 = cases_by_id["RK-03_no_long_sentence_dilution"]
    rk03_full = eval_case(
        "我今天下午去见陈明轩讨论",
        ["我", "今天", "下午", "去见", "陈明轩", "讨论"],
        ["wo", "jb", "tm", "xx", "wu", "qu", "jm", "if", "mk", "xr", "tc", "ly"],
        rk03["layout_id"],
        rk03["keys"],
        rk03["prev_word"],
        rk03.get("initial_user_state"),
    )
    rk03_split = eval_case(
        "我今天下午去见陈明轩讨论",
        ["我", "今天", "下午", "去见", "陈", "明", "轩", "讨论"],
        ["wo", "jb", "tm", "xx", "wu", "qu", "jm", "if", "mk", "xr", "tc", "ly"],
        rk03["layout_id"],
        rk03["keys"],
        rk03["prev_word"],
        rk03.get("initial_user_state"),
    )
    assert rk03_full["total_score"] > rk03_split["total_score"], (
        "RK-03 learned 陈明轩 whole-word segmentation must beat split segmentation"
    )
    expected_cases["RK-03_no_long_sentence_dilution"] = {
        **rk03_full,
        "asset_release_id": asset_release_id,
        "split_comparison": rk03_split,
    }

    # RK-03b: 陈明轩 with prev_word="去见"
    rk03b = cases_by_id["RK-03b_cross_commit_prev_word"]
    rk03b_eval = eval_case(
        "陈明轩",
        ["陈明轩"],
        ["if", "mk", "xr"],
        rk03b["layout_id"],
        rk03b["keys"],
        rk03b["prev_word"],
        rk03b.get("initial_user_state"),
    )
    rk03b_no_prev = eval_case(
        "陈明轩",
        ["陈明轩"],
        ["if", "mk", "xr"],
        rk03b["layout_id"],
        rk03b["keys"],
        None,
        rk03b.get("initial_user_state"),
    )
    assert rk03b_eval["user_bonus_ln"] > rk03b_no_prev["user_bonus_ln"], (
        "RK-03b cross-commit prev_word bigram must increase user_bonus_ln"
    )
    expected_cases["RK-03b_cross_commit_prev_word"] = {
        **rk03b_eval,
        "asset_release_id": asset_release_id,
        "without_prev_word_user_bonus_ln": rk03b_no_prev["user_bonus_ln"],
    }

    # RK-04: pdf in TNENW1 (secondary candidate under Standard14 and LowConflict14)
    pdf_std_hits = lookup_tnenw1(parsed_en, LAYOUT_STANDARD_14, "pdf")
    pdf_low_hits = lookup_tnenw1(parsed_en, LAYOUT_LOW_CONFLICT_14, "pdf")
    assert any(h["lower"] == "pdf" for h in pdf_std_hits), "RK-04 pdf missing from Standard14 index"
    assert any(h["lower"] == "pdf" for h in pdf_low_hits), "RK-04 pdf missing from LowConflict14 index"
    pdf_entry = next(h for h in pdf_std_hits if h["lower"] == "pdf")
    expected_cases["RK-04_en_whitelist_secondary"] = {
        "asset_release_id": asset_release_id,
        "text": pdf_entry["lower"],
        "display": pdf_entry["display"],
        "std14_key_seq": list(encode_14key_seq(LAYOUT_STANDARD_14, "pdf")),
        "lowconflict14_key_seq": list(encode_14key_seq(LAYOUT_LOW_CONFLICT_14, "pdf")),
        "touch_ln": _f32(0.0),
        "ngram_ln": _f32(0.0),
        "user_bonus_ln": _f32(0.0),
        "ext_bonus_ln": _f32(pdf_entry["freq_prior_ln"]),
        "total_score": _f32(pdf_entry["freq_prior_ln"]),
        "is_en_whitelist": True,
        "must_not_pollute_full_zh_default": True,
    }

    # IX-03 ("小") and IX-04 ("小河", "天气")
    for case_id, words in [("IX-03_odd_tail_guard", ["小"]), ("IX-04_G3_rollback_words", ["小河", "天气"])]:
        entries_info = {}
        for w in words:
            code = word_to_code[w]
            assert w in lookup_core_words(code), f"{case_id}: {w!r} ({code}) missing from core.tndat1"
            syls = [code[i : i + 2] for i in range(0, len(code), 2)]
            u_ln = score_ngram_ln(parsed_lm, word_to_id, [w], prev_word=None)
            entries_info[w] = {
                "code": code,
                "syllable_path": syls,
                "std14_key_seq": list(encode_14key_seq(LAYOUT_STANDARD_14, code)),
                "word_id": word_to_id[w],
                "ngram_ln_from_bos": _f32(u_ln),
                "total_score": _f32(u_ln),
            }
        expected_cases[case_id] = {
            "asset_release_id": asset_release_id,
            "words": entries_info,
        }

    expected_doc = {
        "schema_version": 1,
        "asset_release_id": asset_release_id,
        "scoring_log_base": "ln",
        "log10_to_ln_factor": LN_10,
        "tolerance_abs": 1e-5,
        "touch_model": {
            "type": "normalized_2d_gaussian_per_key",
            "left_center_x": 0.25,
            "right_center_x": 0.75,
            "center_y": 0.50,
            "sigma_x": TOUCH_SIGMA_X,
            "sigma_y": TOUCH_SIGMA_Y,
        },
        "scoring_reference": scoring_ref,
        "lm_quant_report": lm_report,
        "cases": expected_cases,
    }
    expected_path = out_dir / "golden_expected_scores.json"
    expected_path.write_text(json.dumps(expected_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "files": {
            "core.tndat1": {"size": len(core_bytes), "sha256": sha256_hex(core_bytes)},
            "lm.tngm1": {"size": len(lm_bytes), "sha256": sha256_hex(lm_bytes)},
            "en_whitelist.tnenw1": {"size": len(en_bytes), "sha256": sha256_hex(en_bytes)},
            "asset_manifest.json": {"sha256": sha256_hex(manifest_path.read_bytes())},
            "golden_expected_scores.json": {"sha256": sha256_hex(expected_path.read_bytes())},
        },
        "vocab_size": len(tndat_entries),
        "en_whitelist_entry_count": len(en_entries),
        "lm_quant_report": lm_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TypeNeo golden binary asset bundle")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--asset-release-id", default="golden_sample_v1")
    parser.add_argument(
        "--quant-mode",
        choices=("f32_ln", "q16_ln", "q8_ln", "f32_log10", "q16_log10", "q8_log10"),
        default="f32_ln",
    )
    parser.add_argument("--hash-table", action="store_true")
    args = parser.parse_args()
    summary = build_golden_bundle(
        args.out_dir,
        asset_release_id=args.asset_release_id,
        quant_mode=args.quant_mode,
        use_hash_table=args.hash_table,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
