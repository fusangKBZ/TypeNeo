"""Comprehensive unit test suite for Wave 2A Colab pipeline (A1-03, A1-04, A1-05)."""

from __future__ import annotations

import importlib.util
import json
import random
import statistics
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    DEFAULT_MANIFEST_SCHEMA_PATH,
    FLOW_ALL,
    FLOW_CLOUD_ASR_HOTWORD,
    FLOW_LOCAL_DECODE,
    FORMAT_VERSION_V1,
    SOURCE_APPS,
    SOURCE_CONTACTS,
    SOURCE_EXT,
    SOURCE_USER,
    sha256_hex,
    validate_manifest,
)
from build_golden_assets import build_golden_bundle
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, LAYOUT_STANDARD_14, XiaoheTable


def _load_mod(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


rerank_mod = _load_mod("03_rerank_train.py", "test_typeneo_rerank_train")
funnel_mod = _load_mod("04_funnel_benchmark.py", "test_typeneo_funnel_bench")
hotword_mod = _load_mod("05_cell_hotwords.py", "test_typeneo_cell_hotwords")


class TestTouchNoiseAndL1L4Funnel(unittest.TestCase):
    def test_touch_noise_modes_bounds_and_properties(self) -> None:
        # 1. Gaussian 2D determinism & centering
        r1 = random.Random(123)
        r2 = random.Random(123)
        cfg_g = funnel_mod.TouchNoiseConfig(mode=funnel_mod.NOISE_GAUSSIAN_2D)
        pts1 = [funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", r1, cfg_g) for _ in range(200)]
        pts2 = [funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", r2, cfg_g) for _ in range(200)]
        self.assertEqual(pts1, pts2)
        for p in pts1:
            self.assertEqual(p["kind"], "SoftKeyTouch")
            self.assertEqual(p["key_id"], "DF")
            self.assertTrue(0.0 <= p["norm_x"] <= 1.0)
            self.assertTrue(0.0 <= p["norm_y"] <= 1.0)

        # 2. One-hand fan drift shifts mean x right for right hand, left for left hand
        cfg_r = funnel_mod.TouchNoiseConfig(mode=funnel_mod.NOISE_ONE_HAND_FAN_DRIFT, hand="right")
        cfg_l = funnel_mod.TouchNoiseConfig(mode=funnel_mod.NOISE_ONE_HAND_FAN_DRIFT, hand="left")
        mean_r = statistics.fmean(
            funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", random.Random(i), cfg_r)["norm_x"]
            for i in range(300)
        )
        mean_l = statistics.fmean(
            funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", random.Random(i), cfg_l)["norm_x"]
            for i in range(300)
        )
        self.assertGreater(mean_r, mean_l + 0.12)

        # 3. Hand-switch jump produces jump flags around jump_prob
        cfg_j = funnel_mod.TouchNoiseConfig(mode=funnel_mod.NOISE_HAND_SWITCH_JUMP, jump_prob=0.25)
        jumps = sum(
            1
            for i in range(400)
            if funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", random.Random(i + 1000), cfg_j)["jumped"]
        )
        self.assertGreater(jumps, 50)
        self.assertLess(jumps, 160)

        # 4. Neutral click collapses tightly toward norm_x = 0.50
        cfg_n = funnel_mod.TouchNoiseConfig(mode=funnel_mod.NOISE_NEUTRAL_CLICK)
        xs = [
            funnel_mod.simulate_touch_point(LAYOUT_STANDARD_14, "d", random.Random(i + 5000), cfg_n)["norm_x"]
            for i in range(300)
        ]
        self.assertAlmostEqual(statistics.fmean(xs), 0.50, delta=0.03)
        self.assertLess(statistics.pstdev(xs), 0.06)

    def test_l1_metrics_and_device_timeline_hook(self) -> None:
        samples, _events = funnel_mod.build_synthetic_benchmark_samples(seed=99)
        l1_sim = funnel_mod.compute_l1_metrics(samples, first_screen_size=5)
        self.assertEqual(l1_sim["n_samples"], len(samples))
        self.assertEqual(l1_sim["timeline_source"], "simulated_hook")
        self.assertEqual(l1_sim["slot_syllable_recall"], 1.0)
        self.assertEqual(l1_sim["correction_ops_total"], 2)

        # Override visibility using device timeline hook
        device_tl = {s.sample_id: {"target_visible_first_screen": (s.sample_id == "sh_01")} for s in samples}
        l1_dev = funnel_mod.compute_l1_metrics(samples, first_screen_size=5, device_timeline=device_tl)
        self.assertEqual(l1_dev["timeline_source"], "device_timeline")
        self.assertAlmostEqual(l1_dev["ui_first_screen_visibility"], 1.0 / len(samples), places=6)

    def test_l2_buckets_full_vs_prefix_and_rerank_ceiling(self) -> None:
        samples, _events = funnel_mod.build_synthetic_benchmark_samples(seed=2026)
        l2 = funnel_mod.compute_l2_metrics(samples)
        for bucket in funnel_mod.ALL_BUCKETS:
            self.assertIn(bucket, l2["by_bucket"])
            b = l2["by_bucket"][bucket]
            self.assertGreaterEqual(b["n_samples"], 1)
            self.assertAlmostEqual(
                b["rerank_ceiling_top8_minus_top1_full"],
                b["top8_full"] - b["top1_full"],
                places=9,
            )
            self.assertGreaterEqual(b["top8_full"], b["top3_full"])
            self.assertGreaterEqual(b["top3_full"], b["top1_full"])

        ov = l2["overall"]
        self.assertAlmostEqual(
            ov["rerank_ceiling_top8_minus_top1_full"],
            ov["top8_full"] - ov["top1_full"],
            places=9,
        )
        # At least some misses are inside Top-8 pool -> positive theoretical ceiling
        self.assertGreater(ov["rerank_ceiling_top8_minus_top1_full"], 0.0)
        # Prefix metrics are populated separately from full metrics
        self.assertGreater(ov["top1_prefix"], 0.0)

    def test_l3_unified_denominator_mcnemar_and_bootstrap(self) -> None:
        # 20 samples: 10 both right, 8 rescued, 0 regressed, 2 both wrong
        base = [True] * 10 + [False] * 8 + [False] * 2
        rerank = [True] * 10 + [True] * 8 + [False] * 2
        buckets = [funnel_mod.BUCKET_SHORT] * 10 + [funnel_mod.BUCKET_LONG] * 10
        l3 = funnel_mod.compute_l3_metrics(base, rerank, buckets=buckets, bootstrap_resamples=1000, seed=7)
        self.assertEqual(l3["n_total"], 20)
        self.assertEqual(l3["n_rescued"], 8)
        self.assertEqual(l3["n_regressed"], 0)
        self.assertAlmostEqual(l3["delta_top1"], (8 - 0) / 20, places=9)
        self.assertAlmostEqual(l3["rerank_top1"] - l3["base_top1"], l3["delta_top1"], places=9)
        # Conditional side metrics
        self.assertAlmostEqual(l3["conditional_side_metrics"]["rescue_rate_given_base_wrong"], 8 / 10, places=9)
        self.assertAlmostEqual(l3["conditional_side_metrics"]["regression_rate_given_base_right"], 0.0, places=9)
        # Exact McNemar for (8, 0): 2 * (0.5^8) = 1/128 = 0.0078125 < 0.05
        self.assertAlmostEqual(l3["mcnemar"]["p_value"], 2.0 * (0.5 ** 8), places=9)
        self.assertTrue(l3["mcnemar"]["significant_p_lt_0_05"])
        # Paired bootstrap also significant
        self.assertTrue(l3["bootstrap"]["significant_p_lt_0_05"])
        self.assertGreater(l3["bootstrap"]["ci95_low"], 0.0)
        self.assertTrue(l3["short_word_guard"]["within_tolerance"])

        # Balanced discordant pairs -> non-significant (p == 1.0)
        mc_tie = funnel_mod.mcnemar_exact_test(5, 5)
        self.assertAlmostEqual(mc_tie["p_value"], 1.0, places=9)
        self.assertFalse(mc_tie["significant_p_lt_0_05"])

        # Large discordant count uses chi2 continuity correction
        mc_large = funnel_mod.mcnemar_exact_test(600, 500)
        self.assertEqual(mc_large["method"], "chi2_continuity_corrected")
        self.assertTrue(mc_large["significant_p_lt_0_05"])

    def test_l3_fast_space_primary_table_keeps_timeout_and_unshown(self) -> None:
        events = [
            funnel_mod.PendingIntentEvent("e1", "你好", 1, 1, "你好", "committed", "你好", 2.0),
            funnel_mod.PendingIntentEvent("e2", "小河", 2, 1, "小", "committed", "小河", 4.5, stale_batch_rejected=True),
            funnel_mod.PendingIntentEvent("e3", "天气", 3, None, None, "timeout", None, 120.0),
            funnel_mod.PendingIntentEvent("e4", "陈明轩", 4, None, None, "unshown", None, 35.0),
            funnel_mod.PendingIntentEvent("e5", "人工智能", 5, 5, "人工", "committed", "人工", 3.0),
        ]
        tbl = funnel_mod.compute_fast_space_primary_table(events)
        # MUST NOT drop timeout/unshown samples
        self.assertEqual(tbl["n_total"], 5)
        self.assertEqual(tbl["dropped_samples"], 0)
        self.assertEqual(tbl["n_final_commit_correct"], 2)  # e1, e2
        self.assertAlmostEqual(tbl["primary_final_commit_accuracy"], 2 / 5, places=9)
        # e2 had stale pressed_visible_rev (1 != 2), so only e1 counts as visible_at_press_correct
        self.assertEqual(tbl["n_visible_at_press_correct"], 1)
        self.assertAlmostEqual(tbl["visible_at_press_correct_rate"], 1 / 5, places=9)
        self.assertEqual(tbl["timeout_count"], 1)
        self.assertEqual(tbl["unshown_count"], 1)
        self.assertEqual(tbl["uncommitted_count"], 2)
        self.assertEqual(tbl["stale_batch_rejected_count"], 1)
        self.assertGreater(tbl["wait_ms_p95"], tbl["wait_ms_p50"])

    def test_l4_single_variable_ablation_and_kspc(self) -> None:
        samples, events = funnel_mod.build_synthetic_benchmark_samples(seed=2026)
        l4 = funnel_mod.compute_l4_ablation(samples, gamma_neural_on=0.65)
        for key in (
            "only_touch",
            "only_user_unigram",
            "only_user_bigram",
            "only_rerank",
            "minus_touch",
            "minus_user_unigram",
            "minus_user_bigram",
            "minus_rerank",
        ):
            self.assertIn(key, l4["single_variable"])
        # Full model should outperform all-off baseline
        self.assertGreaterEqual(l4["full_all_on"]["top1_full"], l4["baseline_all_off"]["top1_full"])
        # KSPC for 2-code Shuangpin must be >= 2.0
        self.assertGreaterEqual(l4["kspc"], 2.0)

        # Full runner smoke test for all noise modes
        for mode in funnel_mod.ALL_NOISE_MODES:
            rep = funnel_mod.run_funnel_benchmark(noise_mode=mode, seed=12)
            self.assertEqual(rep["noise_mode"], mode)
            self.assertEqual(rep["L3"]["fast_space_primary_table"]["dropped_samples"], 0)


class TestRerankTrainPipeline(unittest.TestCase):
    def test_split_isolation_enforced(self) -> None:
        groups = rerank_mod.build_synthetic_rerank_groups()
        splits = rerank_mod.split_dataset_isolated(groups, seed=2026)
        rerank_mod.assert_split_isolation(splits)
        for s in rerank_mod.ALL_SPLITS:
            self.assertGreater(len(splits[s]), 0)

        # Inject duplicate across train & final_eval -> must raise ValueError
        leaked = {k: list(v) for k, v in splits.items()}
        leaked[rerank_mod.SPLIT_FINAL_EVAL].append(leaked[rerank_mod.SPLIT_TRAIN][0])
        with self.assertRaises(ValueError):
            rerank_mod.assert_split_isolation(leaked)

    def test_top8_full_only_pool_boundary(self) -> None:
        # 1 prefix item + 10 full-coverage items -> only first 8 full items may reorder
        cands = [
            {"text": "前缀", "is_full_coverage": False, "first_pass_score": 10.0, "ngram_ln": 10.0, "touch_ln": 0.0, "label": 0}
        ]
        for i in range(10):
            cands.append(
                {
                    "text": f"词{i}",
                    "is_full_coverage": True,
                    "first_pass_score": float(9 - i),
                    "ngram_ln": float(9 - i),
                    "touch_ln": 0.0,
                    "label": 1 if i == 7 else 0,
                }
            )
        grp = rerank_mod.RerankTrainingGroup("pool_t", "ci", "词7", "short", tuple(cands))
        lm = rerank_mod.CharCausalNGramLM(order=3).fit(["词7"])
        # Favor length & char_lm strongly
        reranker = rerank_mod.LinearDiscriminativeReranker(weights=[1.0, 0.0, 0.0, 0.0, 0.0])
        out = reranker.rerank_group(lm, grp, pool_top_k=8)
        # Prefix item stayed pinned at index 0 with in_rerank_pool=False
        self.assertEqual(out[0]["text"], "前缀")
        self.assertFalse(out[0]["in_rerank_pool"])
        self.assertIsNone(out[0]["neural_ln"])
        # Last 2 full-coverage items (rank 9 & 10 -> 词8, 词9) stayed strictly frozen
        self.assertEqual(out[-2]["text"], "词8")
        self.assertFalse(out[-2]["in_rerank_pool"])
        self.assertEqual(out[-1]["text"], "词9")
        self.assertFalse(out[-1]["in_rerank_pool"])
        # Exactly 8 items are in the pool
        self.assertEqual(sum(1 for c in out if c["in_rerank_pool"]), 8)

    def test_rerank_export_and_manifest_schema_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            golden_dir = tmp_path / "golden"
            build_golden_bundle(golden_dir, quant_mode="f32_ln")
            base_manifest = json.loads((golden_dir / "asset_manifest.json").read_text(encoding="utf-8"))

            out_dir = tmp_path / "rerank"
            summary = rerank_mod.run_training_pipeline(
                out_dir, runtime="onnxruntime", dtype="fp32", seed=2026, base_manifest=base_manifest
            )
            nr = summary["export"]["neural_rerank"]
            self.assertEqual(nr["pool_top_k_full_only"], 8)
            self.assertTrue(nr["pool_boundary_strict"])

            # Validate full merged manifest against Draft 2020-12 schema
            merged = json.loads((out_dir / "asset_manifest_with_rerank.json").read_text(encoding="utf-8"))
            validate_manifest(merged, DEFAULT_MANIFEST_SCHEMA_PATH)

            # Verify float reference export integrity
            float_ref = json.loads((out_dir / "float_reference.json").read_text(encoding="utf-8"))
            self.assertEqual(float_ref["log_base"], "ln")
            self.assertEqual(float_ref["pool_top_k_full_only"], 8)
            self.assertTrue(float_ref["pool_boundary_strict"])
            self.assertEqual(float_ref["model_sha256"], nr["sha256"])
            self.assertGreater(len(float_ref["cases"]), 0)

    def test_notebooks_are_valid_nbformat_v4(self) -> None:
        for nb_name in ("03_rerank_train.ipynb", "04_funnel_benchmark.ipynb"):
            nb = json.loads((PIPELINE_DIR / nb_name).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 2)


class TestCellHotwordsTNSHD1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    def test_tnshd1_roundtrip_alignment_and_lookup(self) -> None:
        base = hotword_mod.build_curated_cell_entries(self.table, "tech_ai")
        delta = hotword_mod.build_curated_cell_entries(self.table, "finance")
        blob, info = hotword_mod.compile_incremental_hotword_shard(
            self.table,
            shard_name="cell_tech_finance_v1",
            base_entries=base,
            delta_entries=delta,
        )
        self.assertEqual(len(blob) % 8, 0)
        self.assertEqual(info["sha256"], sha256_hex(blob))
        self.assertTrue(info["zero_real_user_data"])

        parsed = hotword_mod.parse_tnshd1(blob)
        self.assertEqual(parsed["common"]["magic"], "TNSHD1")
        self.assertEqual(parsed["common"]["format_version"], FORMAT_VERSION_V1)
        self.assertEqual(parsed["common"]["header_size"], hotword_mod.TNSHD1_HEADER_SIZE)
        self.assertEqual(hotword_mod.TNSHD1_HEADER_SIZE, 112)
        self.assertEqual(hotword_mod.TNSHD1_INDEX_RECORD_SIZE, 32)
        self.assertEqual(parsed["common"]["xiaohe_table_sha256"], self.table.sha256_bytes)
        for off in parsed["offsets"].values():
            self.assertEqual(off % 8, 0)
        self.assertEqual(parsed["entry_count"], len(base) + len(delta))

        # Lookup "深度学习" -> uf du xt xi
        code_dl = self.table.word_pinyin_to_xiaohe(("shen", "du", "xue", "xi"))
        hits = hotword_mod.lookup_tnshd1(parsed, code_dl)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["word"], "深度学习")

        # Lookup "输入法" -> uu ru fa
        code_ime = self.table.word_pinyin_to_xiaohe(("shu", "ru", "fa"))
        hits_ime = hotword_mod.lookup_tnshd1(parsed, code_ime)
        self.assertEqual(hits_ime[0]["word"], "输入法")

    def test_tnshd1_bitmask_merge_contacts_stays_local_only(self) -> None:
        code = self.table.word_pinyin_to_xiaohe(("chen", "ming", "xuan"))
        entries = [
            hotword_mod.TnshdEntry("陈明轩", code, 1.0, source_flags=SOURCE_EXT, allowed_flows=FLOW_ALL),
            hotword_mod.TnshdEntry("陈明轩", code, 1.5, source_flags=SOURCE_CONTACTS, allowed_flows=FLOW_ALL),
        ]
        merged = hotword_mod.merge_tnshd_entries(entries)
        self.assertEqual(len(merged), 1)
        m = merged[0]
        self.assertEqual(m.source_flags, SOURCE_EXT | SOURCE_CONTACTS)
        self.assertEqual(m.allowed_flows, FLOW_LOCAL_DECODE)
        self.assertAlmostEqual(m.freq_score_ln, 1.5, places=6)

        blob = hotword_mod.compile_tnshd1(
            self.table,
            entries,
            shard_id_hash=hotword_mod.compute_shard_id_hash("contacts_test"),
            default_source_flags=SOURCE_CONTACTS,
            default_allowed_flows=FLOW_ALL,
        )
        parsed = hotword_mod.parse_tnshd1(blob)
        self.assertEqual(parsed["default_allowed_flows"], FLOW_LOCAL_DECODE)
        # Local decode sees it; Cloud ASR hotword export MUST NOT see it
        self.assertEqual(len(hotword_mod.lookup_tnshd1(parsed, code, required_flow_mask=FLOW_LOCAL_DECODE)), 1)
        self.assertEqual(len(hotword_mod.lookup_tnshd1(parsed, code, required_flow_mask=FLOW_CLOUD_ASR_HOTWORD)), 0)

    def test_zero_pii_guard_and_errata_rejection(self) -> None:
        bad_phone = [hotword_mod.TnshdEntry("13800138000", "aa", 0.5)]
        with self.assertRaises(ValueError):
            hotword_mod.assert_zero_real_user_data(bad_phone)

        bad_email = [hotword_mod.TnshdEntry("user@example.com", "aa", 0.5)]
        with self.assertRaises(ValueError):
            hotword_mod.assert_zero_real_user_data(bad_email)

        bad_errata = [hotword_mod.TnshdEntry("爹", "dt", 0.5)]
        with self.assertRaises(ValueError):
            hotword_mod.compile_tnshd1(
                self.table,
                bad_errata,
                shard_id_hash=hotword_mod.compute_shard_id_hash("errata_test"),
            )

        # Canonical syllable code triggering forbidden_errata_assert -> AssertionError
        bad_canon_errata = [hotword_mod.TnshdEntry("上", "uh", 0.5)]
        self.assertEqual(
            hotword_mod.compile_tnshd1(
                self.table,
                bad_canon_errata,
                shard_id_hash=hotword_mod.compute_shard_id_hash("ok_errata_test"),
            )[:6],
            b"TNSHD1",
        )
        with self.assertRaises(AssertionError):
            self.table.validate_lexicon_errata({"啊": ["aa"], "非": ["fi"]})

    def test_synthetic_personalization_generator(self) -> None:
        suite = hotword_mod.generate_synthetic_personalization_suite(self.table)
        self.assertTrue(suite["synthetic_only"])
        self.assertFalse(suite["contains_real_user_data"])
        for e in suite["entries"]:
            if e["source_flags"] & (SOURCE_CONTACTS | SOURCE_USER):
                self.assertEqual(e["allowed_flows"], FLOW_LOCAL_DECODE)
            if e["source_flags"] & SOURCE_APPS:
                self.assertEqual(e["allowed_flows"], FLOW_ALL)


if __name__ == "__main__":
    unittest.main()
