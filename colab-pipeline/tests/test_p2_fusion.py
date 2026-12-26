"""Offline unit & integration tests for P2 calibrated fusion reranker & EN Slot-2 policy."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import jsonschema
import numpy as np
import onnxruntime as ort

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import p2_fusion_rerank as p2  # noqa: E402
import p3_contextual_pmi_fusion as p3  # noqa: E402
import p35_unified_pmi_fusion as p35  # noqa: E402
from binary_compiler import sha256_hex  # noqa: E402

FUSION_DIR = REPO_ROOT / "assets-prebuilt" / "rerank_v2_fusion"
MANIFEST_SCHEMA_PATH = REPO_ROOT / "contracts" / "asset_manifest.schema.json"
EVAL_V2_PATH = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v2_stratified.json"
EVAL_V3_PATH = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v3_sentence.json"


class TestP2FusionLogic(unittest.TestCase):
    def test_en_slot2_policy_never_pollutes_zh_top1(self) -> None:
        mock_split = {
            "pools": [
                {
                    "item": {"text": "PDF", "is_en_whitelist": True, "key_len": 3},
                    "zh_cands": [{"text": "派"}, {"text": "怕"}],
                    "en_cands": [{"text": "PDF"}],
                },
                {
                    "item": {"text": "ok", "is_en_whitelist": True, "key_len": 2},
                    "zh_cands": [{"text": "哦"}, {"text": "欧"}],
                    "en_cands": [{"text": "ok"}],
                },
            ]
        }
        res = p2.evaluate_en_whitelist_slot2_policy(mock_split)
        self.assertEqual(res["n_en_items"], 2)
        self.assertEqual(res["slot2_pin_zh_top1_polluted_count"], 0)
        # "PDF" (len=3) gets pinned to Slot-2; "ok" (len=2) stays unpinned per min_key_len guard
        self.assertAlmostEqual(res["slot2_pin_policy_hit_at_2"], 0.5, places=6)

    def test_feature_vector_dimensions_and_interactions(self) -> None:
        pool_entry = {
            "item": {"prev_word": "去见", "text": "陈明轩"},
            "zh_cands": [
                {"text": "晨鸣宣", "touch_ln": -0.5, "ngram_ln": -4.0, "user_bonus_ln": 0.0, "total_score": -4.5},
                {"text": "陈明轩", "touch_ln": -0.5, "ngram_ln": -4.8, "user_bonus_ln": 0.0, "total_score": -5.3},
            ],
            "pool_len": 2,
        }
        X = p2.extract_pool_features(pool_entry, [-10.0, -7.0])
        self.assertEqual(X.shape, (2, len(p2.FEATURE_NAMES)))
        # Candidate 0 reference deltas are strictly 0
        self.assertAlmostEqual(float(X[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(X[0, 4]), 0.0, places=6)
        # Candidate 1 neural_sum_delta = +3.0, has_prev=1, is_long=1, is_iso_short=0
        self.assertAlmostEqual(float(X[1, 4]), 3.0, places=6)
        self.assertAlmostEqual(float(X[1, 7]), 3.0, places=6)
        self.assertAlmostEqual(float(X[1, 8]), 3.0, places=6)
        self.assertAlmostEqual(float(X[1, 9]), 0.0, places=6)

    def test_short_word_gate_freezes_small_margin_reorder(self) -> None:
        class _DummyFunnel:
            @staticmethod
            def compute_l3_metrics(base_hits, rr_hits, buckets=None, seed=2026):
                return {"mcnemar": {"p_value": 1.0}, "bootstrap": {}}

        mock_split = {
            "pools": [
                {
                    "item": {"text": "你好", "bucket": "colloquial_short", "prev_word": "", "is_en_whitelist": False, "is_short_word": True},
                    "zh_cands": [
                        {"text": "你好", "total_score": -1.0},
                        {"text": "泥好", "total_score": -1.5},
                    ],
                    "pool_len": 2,
                }
            ],
            "input_offsets": [(0, 2)],
        }
        # Score function tries to flip Top-1 by only +0.2 margin
        fn = lambda _p, _pn: [0.0, 0.2]
        ungated = p2.evaluate_scoring_strategy(_DummyFunnel, mock_split, [0.0, 0.0], fn, short_gate_tau=None)
        gated = p2.evaluate_scoring_strategy(_DummyFunnel, mock_split, [0.0, 0.0], fn, short_gate_tau=0.5)
        self.assertEqual(ungated["rerank_top1"], 0.0)
        self.assertEqual(gated["rerank_top1"], 1.0)


@unittest.skipUnless(FUSION_DIR.is_dir(), "assets-prebuilt/rerank_v2_fusion not generated yet")
class TestP2Artifacts(unittest.TestCase):
    def test_artifacts_manifest_and_onnx_mlp_head(self) -> None:
        manifest = json.loads((FUSION_DIR / "rerank_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["max_pool_size"], 8)
        self.assertEqual(manifest["pool_top_k_full_only"], 8)
        self.assertTrue(manifest["pool_boundary_strict"])

        lin_p = FUSION_DIR / manifest["fusion_head_linear"]["file"]
        lin_bytes = lin_p.read_bytes()
        self.assertEqual(sha256_hex(lin_bytes), manifest["fusion_head_linear"]["sha256"])
        lin_doc = json.loads(lin_bytes.decode("utf-8"))
        self.assertEqual(lin_doc["feature_names"], list(p2.FEATURE_NAMES))
        self.assertEqual(len(lin_doc["weights_f32"]), len(p2.FEATURE_NAMES))

        mlp_p = FUSION_DIR / manifest["fusion_head_mlp"]["file"]
        self.assertEqual(sha256_hex(mlp_p.read_bytes()), manifest["fusion_head_mlp"]["sha256"])
        sess = ort.InferenceSession(str(mlp_p), providers=["CPUExecutionProvider"])
        out = sess.run(["fused_score"], {"features": np.zeros((3, len(p2.FEATURE_NAMES)), dtype=np.float32)})[0]
        self.assertEqual(out.shape, (3,))
        self.assertEqual(out.dtype, np.float32)

    def test_eval_v2_v3_strict_disjointness(self) -> None:
        if not (EVAL_V2_PATH.is_file() and EVAL_V3_PATH.is_file()):
            self.skipTest("eval JSON files missing")
        v2 = json.loads(EVAL_V2_PATH.read_text(encoding="utf-8"))
        v3 = json.loads(EVAL_V3_PATH.read_text(encoding="utf-8"))
        v2_zh = {x["text"].strip().lower() for sp in ("dev", "final_eval") for x in v2["splits"][sp] if not x["is_en_whitelist"]}
        v3_dev = {x["text"].strip().lower() for x in v3["splits"]["dev"]}
        v3_test = {x["text"].strip().lower() for x in v3["splits"]["final_eval"]}
        self.assertFalse(v2_zh & v3_dev)
        self.assertFalse(v2_zh & v3_test)
        self.assertFalse(v3_dev & v3_test)


class TestP3ContextualPMI(unittest.TestCase):
    def test_encode_candidate_masked_ctx_zeroes_prefix_only(self) -> None:
        class _DummyVocab:
            max_context_tokens = 64
            bos_id = 2
            eos_id = 3
            unk_id = 1
            token_to_id = {"你": 10, "好": 11, "世": 12, "界": 13}

        ids, mask = p3.encode_candidate_masked_ctx(_DummyVocab(), "世界", "你好")
        # [<bos>, 你, 好, 世,界, <eos>]
        self.assertEqual(ids, [2, 10, 11, 12, 13, 3])
        self.assertEqual(mask, [1, 0, 0, 1, 1, 1])

        ids_no_ctx, mask_no_ctx = p3.encode_candidate_masked_ctx(_DummyVocab(), "世界", "")
        self.assertEqual(ids_no_ctx, [2, 12, 13, 3])
        self.assertEqual(mask_no_ctx, [1, 1, 1, 1])

    def test_encode_candidate_masked_ctx_truncates_ctx_before_cand(self) -> None:
        class _SmallVocab:
            max_context_tokens = 6
            bos_id = 2
            eos_id = 3
            unk_id = 1
            token_to_id = {ch: idx + 10 for idx, ch in enumerate("甲乙丙丁戊己庚辛")}

        # max_body = 4; cand="戊己庚辛" fills all 4 slots so ctx is fully truncated
        ids, mask = p3.encode_candidate_masked_ctx(_SmallVocab(), "戊己庚辛", "甲乙丙丁")
        self.assertEqual(len(ids), 6)
        self.assertEqual(mask, [1, 1, 1, 1, 1, 1])

        # cand="庚辛" leaves 2 slots; max_ctx = min(8, 4//3=1, 2) = 1
        ids2, mask2 = p3.encode_candidate_masked_ctx(_SmallVocab(), "庚辛", "甲乙丙丁")
        self.assertEqual(ids2, [2, 13, 16, 17, 3])
        self.assertEqual(mask2, [1, 0, 1, 1, 1])


@unittest.skipUnless(
    (FUSION_DIR / "p3_contextual_pmi_report.json").is_file(),
    "P3 contextual PMI report not generated yet",
)
class TestP3Artifacts(unittest.TestCase):
    def test_p3_manifest_hashes_and_ctx_mlp_onnx(self) -> None:
        manifest = json.loads((FUSION_DIR / "rerank_manifest.json").read_text(encoding="utf-8"))
        self.assertIn("p3_dual_regime", manifest)
        p3_block = manifest["p3_dual_regime"]
        ctx_block = p3_block["contextual_regime"]

        lin_meta = ctx_block["fusion_head_ctx_pmi_linear"]
        lin_path = FUSION_DIR / lin_meta["file"]
        lin_bytes = lin_path.read_bytes()
        self.assertEqual(sha256_hex(lin_bytes), lin_meta["sha256"])
        lin_doc = json.loads(lin_bytes.decode("utf-8"))
        self.assertEqual(lin_doc["feature_names"], list(p3.CTX_FEATURE_NAMES))
        self.assertEqual(len(lin_doc["weights_f32"]), len(p3.CTX_FEATURE_NAMES))

        mlp_meta = ctx_block["fusion_head_ctx_pmi_mlp"]
        mlp_path = FUSION_DIR / mlp_meta["file"]
        self.assertEqual(sha256_hex(mlp_path.read_bytes()), mlp_meta["sha256"])
        sess = ort.InferenceSession(str(mlp_path), providers=["CPUExecutionProvider"])
        out = sess.run(
            ["fused_score"],
            {"features": np.zeros((5, len(p3.CTX_FEATURE_NAMES)), dtype=np.float32)},
        )[0]
        self.assertEqual(out.shape, (5,))
        self.assertEqual(out.dtype, np.float32)

        report = json.loads((FUSION_DIR / "p3_contextual_pmi_report.json").read_text(encoding="utf-8"))
        self.assertIn(report["selected_winner_dev_only"], report["strategies"])
        self.assertIn("latency_4t_cpu", report)
        for dt in ("fp32", "fp16", "int8"):
            self.assertIn(dt, report["latency_4t_cpu"])


class TestP35UnifiedPMI(unittest.TestCase):
    def test_extract_unified_pmi_features_empty_and_interactions(self) -> None:
        empty_pool = {"item": {"prev_word": "", "text": ""}, "zh_cands": [], "pool_len": 0}
        X_empty = p35.extract_unified_pmi_features(empty_pool, [], [])
        self.assertEqual(X_empty.shape, (0, 15))
        self.assertEqual(X_empty.dtype, np.float32)

        # Isolated pool (has_prev == 0): pmi_delta must be 0, iso_short active for len<=2, long active for len>=3
        iso_pool = {
            "item": {"prev_word": "", "text": "陈明轩"},
            "zh_cands": [
                {"text": "晨鸣", "touch_ln": -0.2, "ngram_ln": -3.0, "user_bonus_ln": 0.0, "total_score": -3.2},
                {"text": "陈明", "touch_ln": -0.4, "ngram_ln": -3.4, "user_bonus_ln": 0.0, "total_score": -3.8},
                {"text": "陈明轩", "touch_ln": -0.5, "ngram_ln": -4.0, "user_bonus_ln": 0.0, "total_score": -4.5},
            ],
            "pool_len": 3,
        }
        # For has_prev==0, cond == uncond
        X_iso = p35.extract_unified_pmi_features(iso_pool, [-6.0, -4.5, -3.0], [-6.0, -4.5, -3.0])
        self.assertEqual(X_iso.shape, (3, 15))
        self.assertEqual(X_iso.dtype, np.float32)
        idx = {name: i for i, name in enumerate(p35.UNIFIED_FEATURE_NAMES)}
        for row in range(3):
            self.assertAlmostEqual(float(X_iso[row, idx["pmi_delta"]]), 0.0, places=6)
            self.assertAlmostEqual(float(X_iso[row, idx["cond_ln_delta_x_has_prev"]]), 0.0, places=6)
            self.assertAlmostEqual(float(X_iso[row, idx["pmi_delta_x_ctx_short"]]), 0.0, places=6)
        # Candidate 1: len=2, cond_ln_delta=+1.5, iso_short=1, long=0
        self.assertAlmostEqual(float(X_iso[1, idx["cond_ln_delta"]]), 1.5, places=6)
        self.assertAlmostEqual(float(X_iso[1, idx["cond_ln_delta_x_iso_short"]]), 1.5, places=6)
        self.assertAlmostEqual(float(X_iso[1, idx["cond_ln_delta_x_long"]]), 0.0, places=6)
        # Candidate 2: len=3, cond_ln_delta=+3.0, iso_short=0, long=1
        self.assertAlmostEqual(float(X_iso[2, idx["cond_ln_delta"]]), 3.0, places=6)
        self.assertAlmostEqual(float(X_iso[2, idx["cond_ln_delta_x_iso_short"]]), 0.0, places=6)
        self.assertAlmostEqual(float(X_iso[2, idx["cond_ln_delta_x_long"]]), 3.0, places=6)

        # Contextual pool (has_prev == 1): pmi_delta_x_ctx_short active for len<=2, iso_short==0
        ctx_pool = {
            "item": {"prev_word": "今天", "text": "天气"},
            "zh_cands": [
                {"text": "添置", "touch_ln": -0.2, "ngram_ln": -3.0, "user_bonus_ln": 0.0, "total_score": -3.2},
                {"text": "天气", "touch_ln": -0.2, "ngram_ln": -3.5, "user_bonus_ln": 0.0, "total_score": -3.7},
                {"text": "天气好", "touch_ln": -0.2, "ngram_ln": -4.0, "user_bonus_ln": 0.0, "total_score": -4.2},
            ],
            "pool_len": 3,
        }
        # pmi = [-2.0, -0.5, -1.0] -> pmi_delta = [0.0, +1.5, +1.0]
        X_ctx = p35.extract_unified_pmi_features(ctx_pool, [-5.0, -3.0, -4.0], [-3.0, -2.5, -3.0])
        self.assertAlmostEqual(float(X_ctx[1, idx["pmi_delta"]]), 1.5, places=6)
        self.assertAlmostEqual(float(X_ctx[1, idx["cond_ln_delta_x_has_prev"]]), 2.0, places=6)
        self.assertAlmostEqual(float(X_ctx[1, idx["cond_ln_delta_x_iso_short"]]), 0.0, places=6)
        self.assertAlmostEqual(float(X_ctx[1, idx["pmi_delta_x_ctx_short"]]), 1.5, places=6)
        self.assertAlmostEqual(float(X_ctx[2, idx["cond_ln_delta_x_long"]]), 1.0, places=6)
        self.assertAlmostEqual(float(X_ctx[2, idx["pmi_delta_x_ctx_short"]]), 0.0, places=6)

    def test_runtime_gate_uses_top1_len_not_gt_is_short_word(self) -> None:
        class _DummyFunnel:
            @staticmethod
            def compute_l3_metrics(base_hits, rr_hits, buckets=None, seed=2026):
                return {"mcnemar": {"p_value": 1.0}, "bootstrap": {}}

        called_cnts: list[int] = []

        def _score_fn(_p, _off, cnt):
            called_cnts.append(cnt)
            return [0.0, 0.2]

        # len(zh[0]["text"]) == 2 while ground-truth is_short_word == False!
        # Gate MUST STILL trigger using runtime top1 len <= 2 (not ground-truth flag).
        mock_iso = {
            "pools": [
                {
                    "item": {
                        "text": "你好",
                        "bucket": "ambiguous_hard",
                        "prev_word": "",
                        "is_en_whitelist": False,
                        "is_short_word": False,
                    },
                    "zh_cands": [
                        {"text": "你好", "total_score": -1.0},
                        {"text": "泥好", "total_score": -1.5},
                    ],
                    "pool_len": 2,
                },
                {
                    # Single-candidate pool: score_fn must be skipped
                    "item": {
                        "text": "世界",
                        "bucket": "general",
                        "prev_word": "",
                        "is_en_whitelist": False,
                        "is_short_word": False,
                    },
                    "zh_cands": [{"text": "世界", "total_score": -1.0}],
                    "pool_len": 1,
                },
            ],
            "input_offsets": [(0, 2), (2, 1)],
        }
        ungated = p35.evaluate_unified_runtime_gated(
            _DummyFunnel, mock_iso, _score_fn, tau_iso_short=0.0, tau_ctx_short=0.0
        )
        gated = p35.evaluate_unified_runtime_gated(
            _DummyFunnel, mock_iso, _score_fn, tau_iso_short=0.5, tau_ctx_short=0.0
        )
        self.assertEqual(called_cnts, [2, 2])
        self.assertEqual(ungated["n_gated_iso_short"], 0)
        self.assertEqual(gated["n_gated_iso_short"], 1)
        self.assertAlmostEqual(ungated["rerank_top1"], 0.5, places=6)
        self.assertAlmostEqual(gated["rerank_top1"], 1.0, places=6)

        # Contextual item with len(zh[0]["text"]) == 2 and is_short_word == False triggers tau_ctx_short
        mock_ctx = {
            "pools": [
                {
                    "item": {
                        "text": "天气",
                        "bucket": "ctx_bigram_long",
                        "prev_word": "今天",
                        "is_en_whitelist": False,
                        "is_short_word": False,
                    },
                    "zh_cands": [
                        {"text": "天气", "total_score": -1.0},
                        {"text": "添置", "total_score": -1.5},
                    ],
                    "pool_len": 2,
                }
            ],
            "input_offsets": [(0, 2)],
        }
        ctx_gated = p35.evaluate_unified_runtime_gated(
            _DummyFunnel, mock_ctx, _score_fn, tau_iso_short=0.0, tau_ctx_short=0.5
        )
        self.assertEqual(ctx_gated["n_gated_ctx_short"], 1)
        self.assertAlmostEqual(ctx_gated["rerank_top1"], 1.0, places=6)

        # Converse: len(zh[0]["text"]) == 3 with gt is_short_word == True must NOT trigger gate
        mock_long_top1 = {
            "pools": [
                {
                    "item": {
                        "text": "陈明",
                        "bucket": "colloquial_short",
                        "prev_word": "",
                        "is_en_whitelist": False,
                        "is_short_word": True,
                    },
                    "zh_cands": [
                        {"text": "晨鸣轩", "total_score": -1.0},
                        {"text": "陈明", "total_score": -1.5},
                    ],
                    "pool_len": 2,
                }
            ],
            "input_offsets": [(0, 2)],
        }
        not_gated = p35.evaluate_unified_runtime_gated(
            _DummyFunnel, mock_long_top1, _score_fn, tau_iso_short=999.0, tau_ctx_short=999.0
        )
        self.assertEqual(not_gated["n_gated_iso_short"], 0)
        self.assertAlmostEqual(not_gated["rerank_top1"], 1.0, places=6)

    def test_merge_decoded_train_splits_dedup_and_offsets(self) -> None:
        sp1 = {
            "pools": [
                {"item": {"prev_word": "", "text": "你好"}, "zh_cands": [{"text": "你好"}, {"text": "泥好"}], "pool_len": 2},
            ],
            "flat_inputs": [("你好", ""), ("泥好", "")],
            "input_offsets": [(0, 2)],
        }
        sp2 = {
            "pools": [
                {"item": {"prev_word": "", "text": "你好"}, "zh_cands": [{"text": "你好"}], "pool_len": 1},
                {"item": {"prev_word": "今天", "text": "天气"}, "zh_cands": [{"text": "天气"}, {"text": "添置"}, {"text": "甜气"}], "pool_len": 3},
                # Malformed pool_len > len(zh_cands) must clamp both offset and pool entry
                {"item": {"prev_word": "", "text": "测试"}, "zh_cands": [{"text": "测试"}], "pool_len": 4},
            ],
            "flat_inputs": [("你好", ""), ("天气", "今天"), ("添置", "今天"), ("甜气", "今天"), ("测试", "")],
            "input_offsets": [(0, 1), (1, 3), (4, 1)],
        }
        merged, stats = p35.merge_decoded_train_splits([sp1, sp2])
        self.assertEqual(stats["n_dedup_dropped"], 1)
        self.assertEqual(stats["n_merged_pools"], 3)
        self.assertEqual(merged["input_offsets"], [(0, 2), (2, 3), (5, 1)])
        self.assertEqual(merged["pools"][2]["pool_len"], 1)
        self.assertEqual(len(merged["flat_inputs"]), 6)
        self.assertEqual(merged["flat_inputs"][2], ("天气", "今天"))
        self.assertEqual(sp2["pools"][2]["pool_len"], 4)

    def test_runtime_gate_empty_pool_and_exact_tau_boundary(self) -> None:
        class _DummyFunnel:
            @staticmethod
            def compute_l3_metrics(base_hits, rr_hits, buckets=None, seed=2026):
                return {"mcnemar": {"p_value": 1.0}, "bootstrap": {}}

        mock_split = {
            "pools": [
                {
                    "item": {"text": "空池", "bucket": "general", "prev_word": "", "is_en_whitelist": False, "is_short_word": True},
                    "zh_cands": [],
                    "pool_len": 0,
                },
                {
                    "item": {"text": "泥好", "bucket": "colloquial_short", "prev_word": "", "is_en_whitelist": False, "is_short_word": True},
                    "zh_cands": [
                        {"text": "你好", "total_score": -1.0},
                        {"text": "泥好", "total_score": -1.5},
                    ],
                    "pool_len": 2,
                },
            ],
            "input_offsets": [(0, 0), (0, 2)],
        }
        # Exact margin == tau (0.5 == 0.5) must REORDER because gate condition is strict `< tau`
        eq_res = p35.evaluate_unified_runtime_gated(
            _DummyFunnel, mock_split, lambda _p, _o, _c: [0.0, 0.5], tau_iso_short=0.5, tau_ctx_short=0.0
        )
        self.assertEqual(eq_res["n_gated_iso_short"], 0)
        self.assertEqual(eq_res["n_top1_reordered"], 1)
        self.assertAlmostEqual(eq_res["rerank_top1"], 0.5, places=6)


@unittest.skipUnless(
    (FUSION_DIR / "p35_unified_pmi_report.json").is_file(),
    "P3.5 unified PMI report not generated yet",
)
class TestP35Artifacts(unittest.TestCase):
    def test_p35_manifest_tokenizer_schema_and_onnx(self) -> None:
        manifest = json.loads((FUSION_DIR / "rerank_manifest.json").read_text(encoding="utf-8"))
        # Existing keys preserved
        for old_key in ("fusion_head_linear", "fusion_head_mlp", "p3_dual_regime"):
            self.assertIn(old_key, manifest)

        # Validate neural_rerank subschema from contracts/asset_manifest.schema.json
        full_schema = json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
        subschema = full_schema["properties"]["neural_rerank"]
        jsonschema.Draft202012Validator(subschema).validate(manifest)

        # Verify tokenizer block matches char_vocab.json on disk (Rust contract)
        self.assertIn("tokenizer", manifest)
        tok = manifest["tokenizer"]
        self.assertEqual(tok["type"], "char_level")
        self.assertEqual(tok["file"], "../rerank_v2_500k/char_vocab.json")
        vocab_path = (FUSION_DIR / tok["file"]).resolve()
        vocab_bytes = vocab_path.read_bytes()
        vocab_doc = json.loads(vocab_bytes.decode("utf-8"))
        self.assertEqual(tok["sha256"], sha256_hex(vocab_bytes))
        self.assertEqual(tok["vocab_size"], int(vocab_doc["vocab_size"]))
        self.assertEqual(tok["vocab_size"], len(vocab_doc["tokens"]))
        for k in ("pad_id", "unk_id", "bos_id", "eos_id"):
            self.assertEqual(tok[k], int(vocab_doc[k]))

        # Verify p35_unified_fusion block hashes and files
        self.assertIn("p35_unified_fusion", manifest)
        p35_block = manifest["p35_unified_fusion"]
        self.assertEqual(p35_block["feature_count"], 15)

        lin_meta = p35_block["fusion_head_unified_pmi_linear"]
        lin_path = FUSION_DIR / lin_meta["file"]
        lin_bytes = lin_path.read_bytes()
        self.assertEqual(sha256_hex(lin_bytes), lin_meta["sha256"])
        self.assertEqual(len(lin_bytes), lin_meta["size_bytes"])
        lin_doc = json.loads(lin_bytes.decode("utf-8"))
        self.assertEqual(lin_doc["feature_names"], list(p35.UNIFIED_FEATURE_NAMES))
        self.assertEqual(len(lin_doc["weights_f32"]), 15)

        mlp_meta = p35_block["fusion_head_unified_pmi_mlp"]
        mlp_path = FUSION_DIR / mlp_meta["file"]
        mlp_bytes = mlp_path.read_bytes()
        self.assertEqual(sha256_hex(mlp_bytes), mlp_meta["sha256"])
        self.assertEqual(len(mlp_bytes), mlp_meta["size_bytes"])
        sess = ort.InferenceSession(str(mlp_path), providers=["CPUExecutionProvider"])
        out1 = sess.run(["fused_score"], {"features": np.zeros((1, 15), dtype=np.float32)})[0]
        out5 = sess.run(["fused_score"], {"features": np.zeros((5, 15), dtype=np.float32)})[0]
        self.assertEqual(out1.shape, (1,))
        self.assertEqual(out1.dtype, np.float32)
        self.assertEqual(out5.shape, (5,))
        self.assertEqual(out5.dtype, np.float32)

        # Verify P3.5 report JSON internal consistency
        report = json.loads((FUSION_DIR / "p35_unified_pmi_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["overlap_check"]["overlap_eval_v2_stratified"], 0)
        self.assertEqual(report["overlap_check"]["overlap_eval_v3_sentence"], 0)
        winner = report["selected_winner_dev_only"]
        self.assertEqual(winner, p35_block["selected_winner_dev_only"])
        self.assertIn(winner, report["strategies"])
        for dt in ("fp16", "int8"):
            self.assertIn(dt, report["quant_parity_winner"])
        for dt in ("fp32", "fp16", "int8"):
            self.assertIn(dt, report["latency_4t_cpu"])
        p2_v2d = report["strategies"]["p2_mlp_runtime_gated"]["v2_Std14_dev"]["delta_top1"]
        lin_v2d = report["strategies"]["p35_unified_pmi_linear"]["v2_Std14_dev"]["delta_top1"]
        mlp_v2d = report["strategies"]["p35_unified_pmi_mlp"]["v2_Std14_dev"]["delta_top1"]
        expected_trigger = (lin_v2d - p2_v2d < -0.005) and (mlp_v2d - p2_v2d < -0.005)
        self.assertEqual(
            report["replan_checks"]["both_unified_heads_underperform_p2_gt_0_5pct_v2_dev"],
            expected_trigger,
        )


if __name__ == "__main__":
    unittest.main()
