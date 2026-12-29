"""Unit tests for M1 frozen-vocab lm.tngm1 v2 builder, privacy-safe personal corpus
extractor, eval_v4_domain_ctx24 generator, and Phase 4 ctx=24 encoding parity."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    BOS_WORD_ID,
    DEFAULT_MANIFEST_SCHEMA_PATH,
    EOS_WORD_ID,
    TndatWordEntry,
    UNK_WORD_ID,
    build_asset_manifest,
    compile_tndat1,
    compile_tngm1,
    pack_bigram_key,
    parse_tngm1,
    sha256_hex,
    unpack_bigram_key,
    validate_manifest,
)
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable


def _load_mod(filename: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


extract_mod = _load_mod("extract_personal_corpus.py", "test_extract_personal_corpus")
tngm1_v2_mod = _load_mod("build_tngm1_v2.py", "test_build_tngm1_v2")
eval_v4_mod = _load_mod("build_eval_v4_ctx24.py", "test_build_eval_v4_ctx24")
rerank_mod = _load_mod("03_rerank_train.py", "test_ctx24_rerank_train")
p3_mod = _load_mod("p3_contextual_pmi_fusion.py", "test_ctx24_p3")
cd_mod = _load_mod("corpus_dedup_v2.py", "test_ctx24_corpus_dedup")
bev2_mod = _load_mod("build_eval_v2.py", "test_ctx24_build_eval_v2")
bpa_mod = _load_mod("build_prod_assets.py", "test_ctx24_build_prod_assets")


class TestExtractPersonalCorpus(unittest.TestCase):
    def test_drops_contacts_local_only_and_pii_and_caps_freq(self) -> None:
        snapshot = {
            "schema_version": 1,
            "rust_gen": 42,
            "unigrams": [
                # Valid clean CJK with freq above cap (should cap at 15)
                {"key": "会议纪要", "code": "hvyijiyc", "freq": 50, "source_flags": 0x10, "allowed_flows": 0x0F},
                # SOURCE_CONTACTS (0x04) MUST be dropped
                {"key": "张三丰", "code": "vhujfg", "freq": 10, "source_flags": 0x14, "allowed_flows": 0x0F},
                # Local-only (allowed_flows & 0x02 == 0) MUST be dropped
                {"key": "内部机密", "code": "nwbujimi", "freq": 5, "source_flags": 0x10, "allowed_flows": 0x01},
                # Digits / phone / ASCII / email / single char / too long MUST be dropped
                {"key": "13800138000", "code": "aa", "freq": 3, "source_flags": 0x10, "allowed_flows": 0x0F},
                {"key": "test@example.com", "code": "aa", "freq": 3, "source_flags": 0x10, "allowed_flows": 0x0F},
                {"key": "工作2026", "code": "gszo", "freq": 3, "source_flags": 0x10, "allowed_flows": 0x0F},
                {"key": "你", "code": "ni", "freq": 9, "source_flags": 0x10, "allowed_flows": 0x0F},
                {"key": "一二三四五六七八九十甲乙丙", "code": "aa", "freq": 2, "source_flags": 0x10, "allowed_flows": 0x0F},
                # Valid 2-char CJK
                {"key": "复盘", "code": "fupj", "freq": 4, "source_flags": 0x10, "allowed_flows": 0x03},
            ],
            "bigrams": [
                # Valid tab-separated bigram (capped)
                {"key": "会议\t纪要", "code": "hvyi\tjiyc", "freq": 25, "source_flags": 0x10, "allowed_flows": 0x0F},
                # Valid pipe-separated bigram with single-char part (total >= 2)
                {"key": "去|北京", "code": "qu|bejk", "freq": 3, "source_flags": 0x10, "allowed_flows": 0x0F},
                # Valid space-separated bigram
                {"key": "优化 方案", "code": "yzhx fhan", "freq": 2, "source_flags": 0x10, "allowed_flows": 0x0F},
                # Valid arrow-separated bigram (real Rust UserDict format: "{prev}→{curr}")
                {"key": "版本→更新", "code": "bjbf→ggxb", "freq": 6, "source_flags": 0x10, "allowed_flows": 0x0F},
                # Contacts bigram MUST be dropped
                {"key": "联系\t李四", "code": "lmxi\tlisi", "freq": 5, "source_flags": 0x04, "allowed_flows": 0x03},
                # Local-only bigram MUST be dropped
                {"key": "密码\t一二", "code": "mima\tyier", "freq": 5, "source_flags": 0x10, "allowed_flows": 0x01},
                # Non-CJK / malformed bigram MUST be dropped
                {"key": "账号\t123456", "code": "vhhc", "freq": 5, "source_flags": 0x10, "allowed_flows": 0x0F},
                {"key": "只有一个词", "code": "aa", "freq": 5, "source_flags": 0x10, "allowed_flows": 0x0F},
            ],
        }

        payload, stats = extract_mod.extract_personal_corpus(snapshot, max_freq_cap=15)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["unigrams"], [
            {"word": "会议纪要", "count": 15},
            {"word": "复盘", "count": 4},
        ])
        self.assertEqual(payload["bigrams"], [
            {"w1": "优化", "w2": "方案", "count": 2},
            {"w1": "会议", "w2": "纪要", "count": 15},
            {"w1": "去", "w2": "北京", "count": 3},
            {"w1": "版本", "w2": "更新", "count": 6},
        ])
        self.assertIn("会议纪要", payload["sentences"])
        self.assertIn("去北京", payload["sentences"])
        self.assertIn("优化方案", payload["sentences"])
        self.assertIn("版本更新", payload["sentences"])
        self.assertEqual(stats["n_unigrams"], 2)
        self.assertEqual(stats["n_bigrams"], 4)
        self.assertEqual(stats["n_dropped_contacts"], 2)
        self.assertEqual(stats["n_dropped_local_only"], 2)
        self.assertEqual(stats["n_dropped_non_cjk"], 7)

        # CLI must NEVER print raw personal words to stdout
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "user_dict.json"
            out = Path(tmp) / "clean.json"
            inp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                import sys as _sys
                old_argv = _sys.argv
                try:
                    _sys.argv = ["extract_personal_corpus.py", "-i", str(inp), "-o", str(out), "--max-freq-cap", "15"]
                    rc = extract_mod.main()
                finally:
                    _sys.argv = old_argv
            self.assertEqual(rc, 0)
            stdout_text = buf.getvalue()
            for secret_or_word in ("会议纪要", "张三丰", "内部机密", "13800138000", "test@example.com"):
                self.assertNotIn(secret_or_word, stdout_text)


class TestBuildTngm1V2(unittest.TestCase):
    def test_frozen_vocab_roundtrip_sorted_q16_and_manifest_schema(self) -> None:
        table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            base_dir = tmp_p / "base"
            out_dir = tmp_p / "out"
            base_dir.mkdir()

            # Build a small frozen TNDAT1 (vocab: 3 specials + 10 words)
            raw_words = [
                ("今天", ("jin", "tian"), -2.0),
                ("天气", ("tian", "qi"), -2.1),
                ("真好", ("zhen", "hao"), -2.5),
                ("我们", ("wo", "men"), -1.8),
                ("去", ("qu",), -1.9),
                ("北京", ("bei", "jing"), -2.2),
                ("会议", ("hui", "yi"), -2.3),
                ("纪要", ("ji", "yao"), -2.6),
                ("工作", ("gong", "zuo"), -2.0),
                ("报告", ("bao", "gao"), -2.4),
            ]
            word_entries = [
                TndatWordEntry(word_id=UNK_WORD_ID, text="<unk>", code="", syllable_count=0, base_log_prob_ln=-12.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=BOS_WORD_ID, text="<bos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=EOS_WORD_ID, text="<eos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
            ]
            for idx, (text, pys, lp) in enumerate(raw_words, start=3):
                code = table.word_pinyin_to_xiaohe(pys)
                word_entries.append(
                    TndatWordEntry(
                        word_id=idx,
                        text=text,
                        code=code,
                        syllable_count=len(pys),
                        base_log_prob_ln=lp,
                        source_flags=1,
                        allowed_flows=15,
                    )
                )

            tndat_bytes = compile_tndat1(table, word_entries, use_indirect=True)
            (base_dir / "core.tndat1").write_bytes(tndat_bytes)
            orig_core_sha = sha256_hex(tndat_bytes)

            # Minimal initial TNGM1
            vocab_size = len(word_entries)
            init_lm, _ = compile_tngm1(
                table.sha256_bytes,
                vocab_size,
                [(-3.0, -0.2)] * vocab_size,
                {2: {(3, 4): (-1.0, -0.2)}, 3: {(3, 4, 5): (-0.8, 0.0)}},
                order=3,
                quant_mode="q16_ln",
                use_hash_table=False,
            )
            (base_dir / "lm.tngm1").write_bytes(init_lm)

            base_manifest = build_asset_manifest(
                asset_release_id="test_base",
                xiaohe_table_sha256_hex=table.sha256_hex,
                core_dict_file="core.tndat1",
                core_dict_bytes=tndat_bytes,
                vocab_size=vocab_size,
                ngram_lm_file="lm.tngm1",
                ngram_lm_bytes=init_lm,
                ngram_order=3,
                ngram_quantization="q16_ln",
            )
            (base_dir / "asset_manifest.json").write_text(
                json.dumps(base_manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            corpus_txt = tmp_p / "corpus.txt"
            corpus_txt.write_text(
                "\n".join([
                    "今天天气真好",
                    "我们去北京",
                    "今天天气真好",
                    "工作报告会议纪要",
                    "我们去北京工作",
                ]),
                encoding="utf-8",
            )
            personal_json = tmp_p / "personal.json"
            personal_json.write_text(
                json.dumps({
                    "schema_version": 1,
                    "unigrams": [{"word": "会议", "count": 5}],
                    "bigrams": [{"w1": "会议", "w2": "纪要", "count": 6}],
                    "sentences": ["会议纪要"],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            builtin_dir = tmp_p / "builtin_dicts"
            builtin_dir.mkdir()
            (builtin_dir / "builtin_gov_admin.txt").write_text("工作报告\tgszobcgc\t1200\n", encoding="utf-8")

            report = tngm1_v2_mod.build_tngm1_v2(
                base_dir=base_dir,
                out_dir=out_dir,
                corpus_txt=corpus_txt,
                personal_json=personal_json,
                builtin_dicts_dir=builtin_dir,
                max_bigrams=50,
                max_trigrams=50,
                asset_release_id="test_prod_v2",
                copy_frozen_assets=True,
            )

            lm_bytes = (out_dir / "lm.tngm1").read_bytes()
            parsed = parse_tngm1(lm_bytes)
            self.assertEqual(parsed["vocab_size"], vocab_size)
            self.assertEqual(parsed["order"], 3)
            self.assertEqual(parsed["quant_mode"], "q16_ln")
            self.assertFalse(bool(parsed["common"]["flags"] & 0x01))  # sorted array, NOT hash table

            # Verify higher-order keys are strictly sorted ascending
            for order_idx in (2, 3):
                keys = [int(r[0]) for r in parsed["higher_orders"][order_idx]]
                self.assertEqual(keys, sorted(keys))
                self.assertGreater(len(keys), 0)

            # Verify normalized unigrams over EOS + real words (wid >= 2)
            import math
            uni_sum = sum(math.exp(p) for wid, (p, _) in enumerate(parsed["unigrams"]) if wid >= 2)
            self.assertGreaterEqual(uni_sum, 0.95)
            self.assertLessEqual(uni_sum, 1.05)

            # Verify base_dir/lm.tngm1 bigram (3, 4) is preserved (superset property)
            from binary_compiler import pack_bigram_key
            bi_keys = {int(r[0]) for r in parsed["higher_orders"][2]}
            self.assertIn(pack_bigram_key(3, 4), bi_keys)

            # Verify updated manifest validates against Draft 2020-12 schema & preserves core.tndat1 SHA
            out_manifest = json.loads((out_dir / "asset_manifest.json").read_text(encoding="utf-8"))
            validate_manifest(out_manifest, DEFAULT_MANIFEST_SCHEMA_PATH)
            self.assertEqual(out_manifest["core_dict"]["sha256"], orig_core_sha)
            self.assertEqual(sha256_hex((out_dir / "core.tndat1").read_bytes()), orig_core_sha)
            self.assertEqual(out_manifest["ngram_lm"]["sha256"], sha256_hex(lm_bytes))
            self.assertEqual(out_manifest["ngram_lm"]["quantization"], "q16_ln")
            self.assertEqual(out_manifest["ngram_lm"]["size_bytes_trend_only"], len(lm_bytes))
            self.assertEqual(report["core_dict_sha256_preserved"], orig_core_sha)
            self.assertGreaterEqual(report["build_stats"]["n_personal_bigrams"], 1)
            self.assertGreaterEqual(report["build_stats"]["n_builtin_words_boosted"], 1)


class TestEvalV4AndCtx24Parity(unittest.TestCase):
    def test_eval_v4_domain_ctx24_schema_and_anti_leakage(self) -> None:
        doc = eval_v4_mod.build_eval_v4_dataset()
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["dataset_id"], "eval_v4_domain_ctx24")
        self.assertGreaterEqual(doc["stats"]["dev_count"], 45)
        self.assertGreaterEqual(doc["stats"]["final_eval_count"], 45)
        self.assertGreaterEqual(doc["stats"]["min_prev_word_chars"], 12)
        self.assertLessEqual(doc["stats"]["max_prev_word_chars"], 24)

        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "eval_v4.json"
            ep.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            idx = cd_mod.build_forbidden_index([ep])
            sample = doc["splits"]["final_eval"][0]
            self.assertTrue(cd_mod.is_leaked(sample["prev_word"] + sample["text"], *idx))

    def test_char_vocab_ctx24_masked_encoding_matches_rust_contract(self) -> None:
        chars = list("一二三四五六七八九十甲乙丙丁天气")
        v_legacy = rerank_mod.CharVocab(chars, max_context_tokens=64)
        self.assertEqual(v_legacy.max_prev_ctx_chars, 8)
        long_ctx = "一二三四五六七八九十甲乙丙丁一二三四五六七八九十甲乙丙丁"

        ids8, mask8 = p3_mod.encode_candidate_masked_ctx(v_legacy, "天气", long_ctx)
        self.assertEqual(len(ids8), 1 + 8 + 2 + 1)
        self.assertEqual(mask8, [1] + [0] * 8 + [1, 1, 1])

        v_ctx24 = rerank_mod.CharVocab(chars, max_context_tokens=96, max_prev_ctx_chars=24)
        self.assertEqual(v_ctx24.max_context_tokens, 96)
        self.assertEqual(v_ctx24.max_prev_ctx_chars, 24)
        # max_body = 94, min(24, 94 // 2 = 47) == 24
        ids24, mask24 = p3_mod.encode_candidate_masked_ctx(v_ctx24, "天气", long_ctx)
        self.assertEqual(len(ids24), 1 + 24 + 2 + 1)
        self.assertEqual(mask24, [1] + [0] * 24 + [1, 1, 1])

        ids24_plain, mask24_plain = v_ctx24.encode_candidate("天气", long_ctx)
        self.assertEqual(ids24_plain, ids24)
        self.assertEqual(mask24_plain, [1] * len(ids24))

        # Round-trip to_dict / from_dict preserves max_prev_ctx_chars=24
        reloaded = rerank_mod.CharVocab.from_dict(v_ctx24.to_dict())
        self.assertEqual(reloaded.max_prev_ctx_chars, 24)
        self.assertEqual(reloaded.max_context_tokens, 96)

        # Legacy dict without max_prev_ctx_chars defaults to 8
        legacy_dict = v_legacy.to_dict()
        legacy_dict.pop("max_prev_ctx_chars", None)
        reloaded_legacy = rerank_mod.CharVocab.from_dict(legacy_dict)
        self.assertEqual(reloaded_legacy.max_prev_ctx_chars, 8)

    def test_extract_personal_corpus_drops_malformed_flags(self) -> None:
        snapshot = {
            "schema_version": 1,
            "unigrams": [
                {"key": "会议纪要", "freq": 5, "source_flags": None, "allowed_flows": 0x0F},
                {"key": "工作报告", "freq": 5, "source_flags": 0x10, "allowed_flows": "bad"},
                {"key": "合法词条", "freq": 5, "source_flags": True, "allowed_flows": 0x0F},
                {"key": "正常词条", "freq": 4, "source_flags": 0x10, "allowed_flows": 0x0F},
            ],
            "bigrams": [
                {"key": "会议\t纪要", "freq": 3, "source_flags": 0x10, "allowed_flows": None},
            ],
        }
        payload, stats = extract_mod.extract_personal_corpus(snapshot, max_freq_cap=15)
        self.assertEqual(payload["unigrams"], [{"word": "正常词条", "count": 4}])
        self.assertEqual(payload["bigrams"], [])
        self.assertEqual(stats["n_dropped_non_cjk"], 4)

    def test_build_tngm1_v2_arpa_skips_oov_without_unk_collision(self) -> None:
        table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            base_dir = tmp_p / "base"
            out_dir = tmp_p / "out"
            base_dir.mkdir()
            word_entries = [
                TndatWordEntry(word_id=UNK_WORD_ID, text="<unk>", code="", syllable_count=0, base_log_prob_ln=-12.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=BOS_WORD_ID, text="<bos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=EOS_WORD_ID, text="<eos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=3, text="今天", code=table.word_pinyin_to_xiaohe(("jin", "tian")), syllable_count=2, base_log_prob_ln=-2.5, source_flags=1, allowed_flows=15),
                TndatWordEntry(word_id=4, text="天气", code=table.word_pinyin_to_xiaohe(("tian", "qi")), syllable_count=2, base_log_prob_ln=-3.7, source_flags=1, allowed_flows=15),
            ]
            tndat_bytes = compile_tndat1(table, word_entries, use_indirect=True)
            (base_dir / "core.tndat1").write_bytes(tndat_bytes)
            init_lm, _ = compile_tngm1(
                table.sha256_bytes, len(word_entries),
                [(-12.0, 0.0), (0.0, 0.0), (-2.0, 0.0), (-2.5, -0.2), (-3.7, -0.2)],
                {2: {(1, 3): (-1.0, -0.1)}},
                order=2, quant_mode="q16_ln", use_hash_table=False,
            )
            (base_dir / "lm.tngm1").write_bytes(init_lm)
            base_manifest = build_asset_manifest(
                asset_release_id="arpa_base",
                xiaohe_table_sha256_hex=table.sha256_hex,
                core_dict_file="core.tndat1", core_dict_bytes=tndat_bytes, vocab_size=len(word_entries),
                ngram_lm_file="lm.tngm1", ngram_lm_bytes=init_lm, ngram_order=2, ngram_quantization="q16_ln",
            )
            (base_dir / "asset_manifest.json").write_text(json.dumps(base_manifest, ensure_ascii=False), encoding="utf-8")

            arpa_file = tmp_p / "mini.arpa"
            arpa_file.write_text(
                "\n".join([
                    "\\data\\", "ngram 1=5", "ngram 2=3", "ngram 3=1", "",
                    "\\1-grams:",
                    "-5.0\t<unk>\t0.0",
                    "0.0\t<s>\t-0.1",
                    "-1.2\t</s>\t0.0",
                    "-0.8\t今天\t-0.2",
                    "-3.3\t未知词甲\t-0.1",
                    "-4.4\t未知词乙\t-0.1",
                    "", "\\2-grams:",
                    "-0.4\t<s> 今天\t-0.1",
                    "-0.7\t未知词甲 今天\t-0.1",
                    "-0.9\t未知词乙 今天\t-0.1",
                    "", "\\3-grams:",
                    "-0.2\t<s> 今天 </s>",
                    "", "\\end\\", "",
                ]),
                encoding="utf-8",
            )
            report = tngm1_v2_mod.build_tngm1_v2(
                base_dir=base_dir, out_dir=out_dir, arpa_path=arpa_file,
                max_bigrams=50, max_trigrams=50, asset_release_id="arpa_v2",
            )
            self.assertEqual(report["build_stats"]["n_arpa_oov_unigrams_skipped"], 2)
            self.assertEqual(report["build_stats"]["n_arpa_oov_higher_skipped"], 2)
            self.assertEqual(report["build_stats"]["kept_bigrams"], 1)
            self.assertEqual(report["build_stats"]["kept_trigrams"], 1)
            parsed = parse_tngm1((out_dir / "lm.tngm1").read_bytes())
            # <unk> stays near -5.0 * ln(10) = -11.51 (NOT overwritten by -3.3/-4.4 * ln(10))
            self.assertAlmostEqual(parsed["unigrams"][UNK_WORD_ID][0], -5.0 * 2.30258509, delta=0.02)
            # Unseen core word "天气" (id=4) preserves frozen base_log_prob_ln = -3.7
            self.assertAlmostEqual(parsed["unigrams"][4][0], -3.7, delta=0.02)

    def test_real_eval_v4_zero_overlap_with_eval_v2_and_v3(self) -> None:
        ev2 = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v2_stratified.json"
        ev3 = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v3_sentence.json"
        ev4 = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v4_domain_ctx24.json"
        self.assertTrue(ev2.is_file() and ev3.is_file() and ev4.is_file())
        idx = cd_mod.build_forbidden_index([ev2, ev3])
        used_texts = {
            str(it["text"])
            for p in (ev2, ev3)
            for sp in ("dev", "final_eval")
            for it in json.loads(p.read_text(encoding="utf-8"))["splits"][sp]
        }
        d4 = json.loads(ev4.read_text(encoding="utf-8"))
        for sp in ("dev", "final_eval"):
            for it in d4["splits"][sp]:
                self.assertNotIn(str(it["text"]), used_texts, f"exact overlap on {it['sample_id']}: {it['text']}")
                self.assertFalse(
                    cd_mod.is_leaked(str(it["prev_word"]) + str(it["text"]), *idx),
                    f"context+target leak on {it['sample_id']}: {it['text']}",
                )

    def test_notebook_json_and_api_contracts(self) -> None:
        nb_path = PIPELINE_DIR / "colab_m1_m3_lm20m_p35_ctx24_gpu.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 7)
        cell3_src = "".join(nb["cells"][3]["source"])
        self.assertNotIn("get_layout_geometry", cell3_src)
        self.assertNotIn("key_id_for_char", cell3_src)
        self.assertIn("PhysicalKey", cell3_src)
        cell5_src = "".join(nb["cells"][5]["source"])
        self.assertIn("--extra-eval-json", cell5_src)
        self.assertIn("EVAL_V4", cell5_src)


class TestBigramKeyOrderRegression(unittest.TestCase):
    def test_pack_unpack_bigram_key_roundtrip(self) -> None:
        cases = [(0, 1), (3, 99999), (250000, 7), (123456, 654321), (0x1234_5678, 0x9ABC_DEF0)]
        for w1, w2 in cases:
            packed = pack_bigram_key(w1, w2)
            # Confirm binary_format_spec layout: low 32 bits = w1 (prev), high 32 bits = w2 (cur)
            self.assertEqual(packed & 0xFFFF_FFFF, w1)
            self.assertEqual((packed >> 32) & 0xFFFF_FFFF, w2)
            self.assertEqual(unpack_bigram_key(packed), (w1, w2))

    def test_ctx_bigram_mining_preserves_forward_order(self) -> None:
        table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            word_entries = [
                TndatWordEntry(word_id=UNK_WORD_ID, text="<unk>", code="", syllable_count=0, base_log_prob_ln=-12.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=BOS_WORD_ID, text="<bos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=EOS_WORD_ID, text="<eos>", code="", syllable_count=0, base_log_prob_ln=0.0, source_flags=1, allowed_flows=1),
                TndatWordEntry(word_id=3, text="人工", code=table.word_pinyin_to_xiaohe(("ren", "gong")), syllable_count=2, base_log_prob_ln=-2.0, source_flags=1, allowed_flows=15),
                TndatWordEntry(word_id=4, text="智能", code=table.word_pinyin_to_xiaohe(("zhi", "neng")), syllable_count=2, base_log_prob_ln=-2.1, source_flags=1, allowed_flows=15),
                TndatWordEntry(word_id=5, text="小鹤", code=table.word_pinyin_to_xiaohe(("xiao", "he")), syllable_count=2, base_log_prob_ln=-2.2, source_flags=1, allowed_flows=15),
                TndatWordEntry(word_id=6, text="双拼", code=table.word_pinyin_to_xiaohe(("shuang", "pin")), syllable_count=2, base_log_prob_ln=-2.3, source_flags=1, allowed_flows=15),
            ]
            tndat_bytes = compile_tndat1(table, word_entries, use_indirect=True)
            (tmp_p / "core.tndat1").write_bytes(tndat_bytes)

            # Strictly directional forward bigrams only: ("人工", "智能") and ("小鹤", "双拼")
            lm_bytes, _ = compile_tngm1(
                table.sha256_bytes,
                len(word_entries),
                [(-12.0, 0.0), (0.0, 0.0), (-2.0, 0.0), (-2.0, -0.2), (-2.1, -0.2), (-2.2, -0.2), (-2.3, -0.2)],
                {2: {(3, 4): (-0.8, -0.1), (5, 6): (-0.9, -0.1)}},
                order=2,
                quant_mode="q16_ln",
                use_hash_table=False,
            )
            (tmp_p / "lm.tngm1").write_bytes(lm_bytes)

            empty_eval = {"schema_version": 1, "splits": {"dev": [], "final_eval": []}}
            ev2 = tmp_p / "ev2.json"
            ev3 = tmp_p / "ev3.json"
            ev2.write_text(json.dumps(empty_eval), encoding="utf-8")
            ev3.write_text(json.dumps(empty_eval), encoding="utf-8")

            decoder = bpa_mod.ProdBeamDecoder.from_dir(tmp_p, table=table)
            prev_map = bev2_mod.build_prev_word_map(decoder)
            self.assertEqual(prev_map.get("智能"), ["人工"])
            self.assertEqual(prev_map.get("双拼"), ["小鹤"])
            self.assertNotIn("人工", prev_map)
            self.assertNotIn("小鹤", prev_map)

            mined = p3_mod.build_extra_disjoint_ctx_train(decoder, ev2, ev3, target_count=10, seed=2026)
            pairs = {(str(item["prev_word"]), str(item["text"])) for item in mined}
            self.assertEqual(pairs, {("人工", "智能"), ("小鹤", "双拼")})
            self.assertNotIn(("智能", "人工"), pairs)
            self.assertNotIn(("双拼", "小鹤"), pairs)

    def test_no_inverted_bigram_unpack_patterns(self) -> None:
        targets = (
            "03_rerank_train.py",
            "p2_fusion_rerank.py",
            "p3_contextual_pmi_fusion.py",
            "build_eval_v2.py",
        )
        for name in targets:
            src = (PIPELINE_DIR / name).read_text(encoding="utf-8")
            self.assertNotIn("key >> 32", src, f"Found inverted `key >> 32` unpack in {name}")

    def test_real_eval_v2_and_v3_contextual_pairs_are_forward_order(self) -> None:
        prod_dir = REPO_ROOT / "assets-prebuilt" / "prod_v1"
        ev2 = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v2_stratified.json"
        ev3 = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v3_sentence.json"
        decoder = bpa_mod.ProdBeamDecoder.from_dir(prod_dir)
        lm2 = decoder.lm_maps[2]
        w2id = decoder.word_to_id
        for path in (ev2, ev3):
            doc = json.loads(path.read_text(encoding="utf-8"))
            ctx_pairs = [
                (str(it["prev_word"]), str(it["text"]))
                for sp in ("dev", "final_eval")
                for it in doc["splits"][sp]
                if it.get("prev_word")
            ]
            self.assertGreater(len(ctx_pairs), 0, f"No contextual pairs in {path.name}")
            fwd_hits = sum(
                1
                for w1, w2 in ctx_pairs
                if w1 in w2id and w2 in w2id and pack_bigram_key(w2id[w1], w2id[w2]) in lm2
            )
            self.assertEqual(
                fwd_hits,
                len(ctx_pairs),
                f"{path.name}: only {fwd_hits}/{len(ctx_pairs)} contextual pairs hit forward lm_maps[2]",
            )


if __name__ == "__main__":
    unittest.main()
