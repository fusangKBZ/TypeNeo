"""Offline test suite for production 250k assets, Darts DAT, rime-ice parser,
neural ONNX reranker (FP32/FP16/INT8), and Colab notebooks (A1-01 ~ A1-04).

Strictly 100% OFFLINE: zero network requests during pytest.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
PROD_DIR = REPO_ROOT / "assets-prebuilt" / "prod_v1"
RERANK_DIR = REPO_ROOT / "assets-prebuilt" / "rerank_v1"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    DEFAULT_MANIFEST_SCHEMA_PATH,
    build_double_array_trie,
    dat_lookup,
    parse_tndat1,
    parse_tnenw1,
    parse_tngm1,
    sha256_hex,
    validate_manifest,
)
from xiaohe_encoder import (
    DEFAULT_XIAOHE_TABLE_PATH,
    LAYOUT_LOW_CONFLICT_14,
    LAYOUT_STANDARD_14,
    XiaoheTable,
)


def _load_mod(filename: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


prod_mod = _load_mod("build_prod_assets.py", "test_typeneo_build_prod")
rerank_mod = _load_mod("03_rerank_train.py", "test_typeneo_rerank_prod")
funnel_mod = _load_mod("04_funnel_benchmark.py", "test_typeneo_funnel_prod")


class TestDartsDATAndRimeParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    def test_darts_dat_root0_safety_and_negative_base_guard(self) -> None:
        keys = {b"aa": 0, b"ab": 1, b"abcd": 2, b"da": 3, b"fa": 4, b"xnhe": 5, b"rfgsving": 6}
        base, check = build_double_array_trie(keys)
        # Root node 0 must NEVER be overwritten as a child slot
        self.assertEqual(check[0], -1)
        self.assertGreaterEqual(base[0], 1)
        for k, v in keys.items():
            self.assertEqual(dat_lookup(base, check, k), v)
        self.assertIsNone(dat_lookup(base, check, b"abc"))
        self.assertIsNone(dat_lookup(base, check, b"zz"))
        # Negative base guard: stepping past a terminal node must return None, never crash
        term_slot = base[0] + ord("a")
        term_child = base[term_slot] + ord("a")
        leaf_slot = base[term_child] + 0
        self.assertLess(base[leaf_slot], 0)
        # Synthetic corrupted trie where root itself has negative base
        self.assertIsNone(dat_lookup([-5, 0], [-1, 0], b"a"))
        self.assertIsNone(dat_lookup([-5, 0], [-1, 0], b""))

    def test_darts_dat_medium_scale_speed_and_exactness(self) -> None:
        # 20,000 synthetic Xiaohe keys (2-4 syllables)
        syls = list(self.table.canonical_codes[:100])
        keys: dict[bytes, int] = {}
        idx = 0
        for s1 in syls:
            for s2 in syls[:200]:
                keys[(s1 + s2).encode("ascii")] = idx
                idx += 1
                if idx >= 20_000:
                    break
            if idx >= 20_000:
                break
        t0 = time.perf_counter()
        base, check = build_double_array_trie(keys)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 5.0, f"Darts DAT build too slow for 20k keys: {dt:.2f}s")
        self.assertEqual(check[0], -1)
        # Spot-check all keys for exact lookup
        for k, v in list(keys.items())[::17]:
            self.assertEqual(dat_lookup(base, check, k), v)
        self.assertIsNone(dat_lookup(base, check, b"zzzzzz"))

    def test_rime_dict_yaml_parser_edge_cases(self) -> None:
        sample_yaml = "\n".join(
            [
                "# Header comment",
                "name: synthetic_test",
                "version: \"1.0\"",
                "ignored\tline\tbefore_sep",
                "...",
                "",
                "# Data comment",
                "人工智能\tren gong zhi neng\t5000",
                "你好\tni hao\t",
                "百分权重\tbai fen quan zhong\t10%",
                "缺拼音",
                "纯ASCII\tchun ascii\t10",
                "超长词超过十二个字的长度限制啊\tchao chang ci chao guo shi er ge zi de chang du xian zhi a\t5",
                "数量不齐\tshu liang\t5",
                "方言\tcei m\t5",
                "方言二\tng hm den\t5",
                "女性\tnv xing\t120",
                "旅游\tlv you\t150",
                "虐待\tnue dai\t30",
                "略微\tlue wei\t40",
                "爹\tdie\t100",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.dict.yaml"
            p.write_text(sample_yaml, encoding="utf-8")
            recs, stats = prod_mod.parse_rime_dict_yaml(p, self.table)

        words = {(w, c): wt for w, _py, c, wt in recs}
        self.assertIn(("人工智能", "rfgsving"), words)
        self.assertIn(("你好", "nihc"), words)
        self.assertEqual(words[("你好", "nihc")], 1.0)
        self.assertIn(("百分权重", "bdffqrvs"), words)
        self.assertEqual(words[("百分权重", "bdffqrvs")], 10.0)
        self.assertIn(("女性", "nvxk"), words)
        self.assertIn(("旅游", "lvyz"), words)
        self.assertIn(("虐待", "ntdd"), words)
        self.assertIn(("略微", "ltww"), words)
        self.assertIn(("爹", "dp"), words)

        self.assertEqual(stats["skipped_missing_pinyin"], 1)
        self.assertEqual(stats["skipped_non_cjk"], 1)
        self.assertEqual(stats["skipped_length_bounds"], 1)
        self.assertEqual(stats["skipped_syllable_count_mismatch"], 1)
        self.assertEqual(stats["skipped_invalid_pinyin"], 2)
        self.assertEqual(stats["skipped_percent_weight_fallback"], 1)

        # Errata rejection check
        with self.assertRaises(AssertionError):
            self.table.validate_lexicon_errata({"爹": ["dt"]})


class TestProdAssetsV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
        cls.manifest = json.loads((PROD_DIR / "asset_manifest.json").read_text(encoding="utf-8"))
        cls.core_bytes = (PROD_DIR / "core.tndat1").read_bytes()
        cls.lm_bytes = (PROD_DIR / "lm.tngm1").read_bytes()
        cls.en_bytes = (PROD_DIR / "en_whitelist.tnenw1").read_bytes()
        cls.parsed_core = parse_tndat1(cls.core_bytes)
        cls.parsed_lm = parse_tngm1(cls.lm_bytes)
        cls.parsed_en = parse_tnenw1(cls.en_bytes)
        cls.gv = json.loads((PROD_DIR / "golden_verification.json").read_text(encoding="utf-8"))
        cls.funnel = json.loads((PROD_DIR / "funnel_baseline_report.json").read_text(encoding="utf-8"))

    def test_manifest_schema_and_sha256_integrity(self) -> None:
        validate_manifest(self.manifest, DEFAULT_MANIFEST_SCHEMA_PATH)
        self.assertEqual(self.manifest["core_dict"]["sha256"], sha256_hex(self.core_bytes))
        self.assertEqual(self.manifest["ngram_lm"]["sha256"], sha256_hex(self.lm_bytes))
        self.assertEqual(self.manifest["en_whitelist"]["sha256"], sha256_hex(self.en_bytes))

    def test_vocab_and_binary_contract_bounds(self) -> None:
        vocab_size = self.parsed_core["vocab_size"]
        self.assertGreaterEqual(vocab_size, 200_000)
        self.assertLessEqual(vocab_size, 300_050)
        self.assertEqual(self.parsed_core["unk_word_id"], 0)
        self.assertEqual(vocab_size, self.parsed_lm["vocab_size"])
        self.assertEqual(self.parsed_lm["order"], 3)
        self.assertEqual(self.parsed_lm["quant_mode"], "q16_ln")
        self.assertFalse(self.parsed_lm["use_hash_table"])
        en_cnt = len(self.parsed_en["entries"])
        self.assertGreaterEqual(en_cnt, 2000)
        self.assertLessEqual(en_cnt, 5000)

    def test_zero_illegal_xiaohe_codes_and_zero_errata(self) -> None:
        # All 410 table entries match canonical table
        syl_codes = [c for _sid, c in self.parsed_core["syllables"]]
        self.assertEqual(set(syl_codes), self.table.canonical_code_set)
        # Verify forbidden errata words via direct DAT lookup
        for err in self.table.forbidden_errata:
            pidx_bad = dat_lookup(
                self.parsed_core["dat_base"],
                self.parsed_core["dat_check"],
                err["bad_code"].encode("ascii"),
            )
            if pidx_bad is not None:
                off, cnt = self.parsed_core["posting_index"][pidx_bad]
                wids = self.parsed_core["posting_word_ids"][off : off + cnt]
                words = [self.parsed_core["word_entries"][w]["text"] for w in wids]
                self.assertNotIn(err["word"], words, f"Forbidden errata {err}")

    def test_golden_verification_and_readback_parity(self) -> None:
        self.assertTrue(self.gv["all_passed"])
        self.assertLess(self.gv["max_readback_parity_err"], 1e-5)
        self.assertLess(self.gv["f32_log10_ln10_parity_err"], 1e-5)
        for cid in (
            "RK-01_nizddaufme_standard",
            "RK-02_errata_and_physical_exact",
            "RK-03_no_long_sentence_dilution",
            "RK-03b_cross_commit_prev_word",
            "RK-04_en_whitelist_secondary",
            "IX-03_odd_tail_guard",
            "IX-04_G3_rollback_words",
        ):
            self.assertIn(cid, self.gv["cases"])
            self.assertTrue(self.gv["cases"][cid]["passed"])
        self.assertEqual(self.gv["cases"]["RK-01_nizddaufme_standard"]["top1"]["text"], "你在打什么")
        self.assertEqual(self.gv["cases"]["RK-02_errata_and_physical_exact"]["top1"]["text"], "人工智能")
        self.assertEqual(
            self.gv["cases"]["RK-03_no_long_sentence_dilution"]["top1"]["text"],
            "我今天下午去见陈明轩讨论",
        )
        self.assertEqual(self.gv["cases"]["RK-03b_cross_commit_prev_word"]["top1"]["text"], "陈明轩")
        self.assertGreater(
            self.gv["cases"]["RK-03b_cross_commit_prev_word"]["top1"]["user_bonus_ln"],
            self.gv["cases"]["RK-03b_cross_commit_prev_word"]["without_prev_word_user_bonus_ln"],
        )

    def test_funnel_baseline_report_completeness(self) -> None:
        self.assertGreaterEqual(self.funnel["split_sizes"]["dev"], 80)
        self.assertGreaterEqual(self.funnel["split_sizes"]["final_eval"], 80)
        self.assertTrue(self.funnel["zero_pii_verified"])
        for layout in (LAYOUT_STANDARD_14, LAYOUT_LOW_CONFLICT_14):
            self.assertIn(layout, self.funnel["results"])
            for nm in funnel_mod.ALL_NOISE_MODES:
                self.assertIn(nm, self.funnel["results"][layout])
                for sp in ("dev", "final_eval"):
                    d = self.funnel["results"][layout][nm][sp]
                    self.assertIn("L1", d)
                    self.assertIn("L2", d)
                    self.assertIn("L4", d)
                    self.assertGreaterEqual(d["L4"]["kspc"], 2.0)


class TestRerankAssetsV1AndNotebooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rerank_manifest = json.loads((RERANK_DIR / "rerank_manifest.json").read_text(encoding="utf-8"))
        cls.float_ref = json.loads((RERANK_DIR / "float_reference.json").read_text(encoding="utf-8"))
        cls.dev_report = json.loads((RERANK_DIR / "dev_eval_report.json").read_text(encoding="utf-8"))
        cls.vocab = rerank_mod.CharVocab.from_dict(
            json.loads((RERANK_DIR / "char_vocab.json").read_text(encoding="utf-8"))
        )

    def test_rerank_manifest_dual_contract_and_schema(self) -> None:
        # Rust RerankModelManifest required fields
        for k in (
            "schema_version",
            "model_id",
            "gamma_neural",
            "max_pool_size",
            "latency_guard_ms",
            "candidate_biases",
        ):
            self.assertIn(k, self.rerank_manifest)
        self.assertEqual(self.rerank_manifest["schema_version"], 1)
        self.assertEqual(self.rerank_manifest["max_pool_size"], 8)
        self.assertEqual(self.rerank_manifest["latency_guard_ms"], 50.0)

        # Merged into prod_v1/asset_manifest.json must pass Draft 2020-12 schema
        prod_manifest = json.loads((PROD_DIR / "asset_manifest.json").read_text(encoding="utf-8"))
        merged = dict(prod_manifest)
        merged["neural_rerank"] = {
            "model_id": self.rerank_manifest["model_id"],
            "runtime": self.rerank_manifest["runtime"],
            "file": self.rerank_manifest["file"],
            "sha256": self.rerank_manifest["sha256"],
            "dtype": self.rerank_manifest["dtype"],
            "layers": self.rerank_manifest["layers"],
            "hidden_dim": self.rerank_manifest["hidden_dim"],
            "max_context_tokens": self.rerank_manifest["max_context_tokens"],
            "pool_top_k_full_only": self.rerank_manifest["pool_top_k_full_only"],
            "pool_boundary_strict": self.rerank_manifest["pool_boundary_strict"],
            "size_bytes_trend_only": self.rerank_manifest["size_bytes_trend_only"],
        }
        validate_manifest(merged, DEFAULT_MANIFEST_SCHEMA_PATH)

        # SHA-256 of all 3 ONNX variants matches disk files
        for label in ("fp32", "fp16", "int8"):
            v = self.rerank_manifest["variants"][label]
            p = RERANK_DIR / v["file"]
            self.assertTrue(p.is_file(), f"missing {p}")
            self.assertEqual(v["sha256"], sha256_hex(p.read_bytes()))
            self.assertIn("float_to_quant_max_abs_err_ln", v)
            self.assertIn("float_to_quant_mean_abs_err_ln", v)
            self.assertIn("top1_agreement_vs_fp32", v)

    def test_onnxruntime_loads_all_variants_and_fp32_matches_reference(self) -> None:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sessions = {
            label: ort.InferenceSession(
                str(RERANK_DIR / self.rerank_manifest["variants"][label]["file"]),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            for label in ("fp32", "fp16", "int8")
        }

        # Verify dynamic batch/seq execution across all 3 variants
        sample_batch = [("你好", ""), ("人工智能", "学习"), ("陈明轩", "去见")]
        b_ids, b_mask = self.vocab.pad_batch(
            [self.vocab.encode_candidate(t, ctx) for t, ctx in sample_batch]
        )
        feed = {
            "input_ids": np.asarray(b_ids, dtype=np.int64),
            "attention_mask": np.asarray(b_mask, dtype=np.int64),
        }
        for label, sess in sessions.items():
            out = sess.run(["seq_logprob_ln"], feed)[0]
            self.assertEqual(out.shape, (3,), f"{label} wrong shape")
            self.assertEqual(out.dtype, np.float32, f"{label} wrong dtype")
            self.assertTrue(np.all(np.isfinite(out)), f"{label} produced non-finite values")

        # Verify ORT FP32 matches float_reference.json within < 1e-5
        max_err = 0.0
        checked = 0
        for case in self.float_ref["cases"][:25]:
            ctx = str(case.get("context_prev", ""))
            pool_cands = [c for c in case["candidates"] if c["in_rerank_pool"]]
            self.assertLessEqual(len(pool_cands), 8)
            for c in case["candidates"]:
                if not c["in_rerank_pool"]:
                    self.assertIsNone(c["neural_ln"])
                else:
                    self.assertTrue(c["is_full_coverage"])
            if not pool_cands:
                continue
            enc = [self.vocab.encode_candidate(str(c["text"]), ctx) for c in pool_cands]
            ids, mask = self.vocab.pad_batch(enc)
            out = sessions["fp32"].run(
                ["seq_logprob_ln"],
                {
                    "input_ids": np.asarray(ids, dtype=np.int64),
                    "attention_mask": np.asarray(mask, dtype=np.int64),
                },
            )[0]
            for pred, c in zip(out.tolist(), pool_cands):
                err = abs(float(pred) - float(c["neural_ln"]))
                max_err = max(max_err, err)
                checked += 1
        self.assertGreater(checked, 0)
        self.assertLess(max_err, 1e-5, f"ORT FP32 vs float_reference.json max_err={max_err}")
        self.assertTrue(self.dev_report["final_eval_untouched"])
        self.assertTrue(self.dev_report["pool_boundary_strict"])
        self.assertEqual(self.dev_report["pool_top_k_full_only"], 8)

    def test_all_notebooks_valid_nbformat_v4(self) -> None:
        nb_files = sorted(PIPELINE_DIR.glob("*.ipynb"))
        self.assertGreaterEqual(len(nb_files), 5)
        for nb_path in nb_files:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4, f"{nb_path.name} not nbformat v4")
            min_cells = 6 if nb_path.name == "colab_end_to_end_gpu.ipynb" else 2
            self.assertGreaterEqual(len(nb.get("cells", [])), min_cells, f"{nb_path.name} too few cells")


if __name__ == "__main__":
    unittest.main()
