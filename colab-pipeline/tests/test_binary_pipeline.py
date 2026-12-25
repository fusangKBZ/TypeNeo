"""Comprehensive test suite for TypeNeo Colab pipeline & binary asset compiler."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    COMMON_HEADER_SIZE,
    DEFAULT_MANIFEST_SCHEMA_PATH,
    FORMAT_VERSION_V1,
    LN_10,
    TNDAT1_HEADER_SIZE,
    TNDAT1_POSTING_INDEX_SIZE,
    TNDAT1_WORD_ENTRY_SIZE,
    TNENW1_ENTRY_RECORD_SIZE,
    TNENW1_HEADER_SIZE,
    TNENW1_INDEX_RECORD_SIZE,
    TNGM1_EMPTY_SENTINEL,
    TNGM1_HEADER_SIZE,
    TNGM1_REMAPPED_KEY,
    TNGM1_XXH3_SEED,
    TndatWordEntry,
    TnenwEntry,
    compile_tndat1,
    compile_tngm1,
    compile_tnenw1,
    dat_lookup,
    hash_ngram_key,
    lookup_tngm1,
    lookup_tnenw1,
    parse_tndat1,
    parse_tngm1,
    parse_tnenw1,
    remap_sentinel_key,
    sha256_hex,
    validate_manifest,
)
from build_golden_assets import build_golden_bundle, compute_total_score_ln, score_touch_ln
from xiaohe_encoder import (
    DEFAULT_XIAOHE_TABLE_PATH,
    LAYOUT_LOW_CONFLICT_14,
    LAYOUT_STANDARD_14,
    XIAOHE_SYLLABLE_COUNT,
    XiaoheTable,
    build_collision_matrix,
    encode_14key_ids,
    encode_14key_seq,
)
from xxh3 import xxh3_64_with_seed


def _load_mod(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


step1 = _load_mod("01_corpus_and_dict.py", "test_typeneo_step1")
step2 = _load_mod("02_kenlm_to_tngm1.py", "test_typeneo_step2")


class TestXiaoheAndCollision(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    def test_410_canonical_table_and_sha256(self) -> None:
        self.assertEqual(len(self.table.canonical_codes), XIAOHE_SYLLABLE_COUNT)
        self.assertEqual(len(self.table.code_to_display), XIAOHE_SYLLABLE_COUNT)
        self.assertEqual(len(self.table.full_to_code), 411)
        expected_sha = hashlib.sha256(DEFAULT_XIAOHE_TABLE_PATH.read_bytes()).hexdigest()
        self.assertEqual(self.table.sha256_hex, expected_sha)
        # Forbidden errata verified
        self.assertEqual(self.table.full_pinyin_to_code("die"), "dp")
        self.assertEqual(self.table.full_pinyin_to_code("a"), "aa")
        self.assertEqual(self.table.full_pinyin_to_code("fen"), "ff")
        self.assertEqual(self.table.full_pinyin_to_code("fei"), "fw")
        self.assertEqual(self.table.full_pinyin_to_code("shang"), "uh")
        # Umlauts and ASCII aliases
        self.assertEqual(self.table.full_pinyin_to_code("nü"), "nv")
        self.assertEqual(self.table.full_pinyin_to_code("lü"), "lv")
        self.assertEqual(self.table.full_pinyin_to_code("nüe"), "nt")
        self.assertEqual(self.table.full_pinyin_to_code("lüe"), "lt")
        self.assertEqual(self.table.full_pinyin_to_code("nue"), "nt")
        self.assertEqual(self.table.full_pinyin_to_code("lue"), "lt")
        self.assertEqual(self.table.full_pinyin_to_code("lo"), "lo")
        # Tone stripping
        self.assertEqual(self.table.word_pinyin_to_xiaohe("rén gōng zhì néng"), "rfgsving")
        self.assertEqual(self.table.word_pinyin_to_xiaohe(["ni3", "zai4", "da3"]), "nizdda")

    def test_errata_assertion_rejects_bad_code(self) -> None:
        with self.assertRaises(AssertionError):
            self.table.validate_lexicon_errata({"爹": ["dt"]})
        with self.assertRaises(AssertionError):
            self.table.validate_lexicon_errata({"上": ["sh"]})

    def test_slot2_enumeration_rk01(self) -> None:
        cands = self.table.enumerate_valid_syllables_for_key_pair(LAYOUT_STANDARD_14, "DF", "AS")
        for expected in ("da", "fa", "ds"):
            self.assertIn(expected, cands)

    def test_collision_matrix_standard_vs_low_conflict(self) -> None:
        _entries, meta, _w2i = step1.build_golden_zh_entries(self.table)
        matrix = build_collision_matrix(self.table, meta)
        std = matrix["layouts"][LAYOUT_STANDARD_14]
        low = matrix["layouts"][LAYOUT_LOW_CONFLICT_14]
        self.assertEqual(std["da_key_pair"], "DF AS")
        self.assertEqual(std["fa_key_pair"], "DF AS")
        self.assertEqual(low["da_key_pair"], "DG AS")
        self.assertEqual(low["fa_key_pair"], "FH AS")
        # Same input corpus/lexicon count for fair A1-01 comparison
        self.assertEqual(std["corpus_syllable_tokens"], low["corpus_syllable_tokens"])
        self.assertEqual(std["lexicon_word_count"], low["lexicon_word_count"])


class TestXXH3AndBinaryFormats(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    def test_xxh3_64_official_vectors(self) -> None:
        self.assertEqual(xxh3_64_with_seed(b"", 0), 0x2D06_8005_38D3_94C2)
        self.assertEqual(xxh3_64_with_seed(b"", 0x9E37_79B1_85EB_CA8D), 0xA8A6_B918_B2F0_364A)
        self.assertEqual(xxh3_64_with_seed(b"hello world", 0), 0xD447_B1EA_40E6_988B)
        self.assertEqual(xxh3_64_with_seed(b"1234567890", 0), 0x8004_8550_FAD2_B420)
        self.assertEqual(
            xxh3_64_with_seed(b"The quick brown fox jumps over the lazy dog", 0),
            0xCE7D_19A5_418F_B365,
        )
        # Ensure seed changes digest for 3-gram (12B), 4-gram (16B), 5-gram (20B)
        for n in (3, 4, 5):
            raw = struct.pack(f"<{n}I", *range(1, n + 1))
            h0 = xxh3_64_with_seed(raw, 0)
            hs = xxh3_64_with_seed(raw, TNGM1_XXH3_SEED)
            self.assertNotEqual(h0, hs)

    def test_tndat1_indirect_and_direct(self) -> None:
        entries, _meta, _w2i = step1.build_golden_zh_entries(self.table)
        blob = compile_tndat1(self.table, entries, use_indirect=True)
        self.assertEqual(len(blob) % 8, 0)
        parsed = parse_tndat1(blob)
        self.assertEqual(parsed["common"]["magic"], "TNDAT1")
        self.assertEqual(parsed["common"]["format_version"], FORMAT_VERSION_V1)
        self.assertEqual(parsed["common"]["header_size"], TNDAT1_HEADER_SIZE)
        self.assertEqual(parsed["common"]["xiaohe_table_sha256"], self.table.sha256_bytes)
        self.assertEqual(parsed["unk_word_id"], 0)
        self.assertEqual(len(parsed["syllables"]), 410)
        for off in parsed["offsets"].values():
            self.assertEqual(off % 8, 0)
        # Verify DAT lookup for homophones (小河 / 小鹤 both xnhe)
        pidx = dat_lookup(parsed["dat_base"], parsed["dat_check"], b"xnhe")
        self.assertIsNotNone(pidx)
        off, cnt = parsed["posting_index"][pidx]
        wids = parsed["posting_word_ids"][off : off + cnt]
        words = [parsed["word_entries"][w]["text"] for w in wids]
        self.assertIn("小河", words)
        self.assertIn("小鹤", words)

        # Direct mode (flags=0) with contiguous word IDs
        direct_entries = [
            TndatWordEntry(0, "<unk>", "", 0, -10.0),
            TndatWordEntry(1, "<bos>", "", 0, 0.0),
            TndatWordEntry(2, "<eos>", "", 0, 0.0),
            TndatWordEntry(3, "打", "da", 1, -2.0),
            TndatWordEntry(4, "发", "fa", 1, -2.5),
        ]
        dblob = compile_tndat1(self.table, direct_entries, use_indirect=False)
        dparsed = parse_tndat1(dblob)
        self.assertEqual(dparsed["common"]["flags"], 0)
        self.assertEqual(dparsed["offsets"]["posting_word_ids_offset"], 0)
        self.assertEqual(TNDAT1_POSTING_INDEX_SIZE, 16)
        self.assertEqual(TNDAT1_WORD_ENTRY_SIZE, 24)
        pidx_da = dat_lookup(dparsed["dat_base"], dparsed["dat_check"], b"da")
        self.assertIsNotNone(pidx_da)
        self.assertEqual(dparsed["posting_index"][pidx_da], (3, 1))

    def test_tngm1_all_6_quant_modes_sorted_and_hash(self) -> None:
        unigrams = [(-10.0, 0.0), (-1.2, -0.3), (-1.5, -0.2), (-2.1, -0.4), (-3.0, -0.1)]
        higher = {
            2: {(1, 3): (-0.8, -0.25), (3, 4): (-1.4, -0.20), (4, 2): (-2.0, -0.10)},
            3: {(1, 3, 4): (-0.5, 0.0), (3, 4, 2): (-1.1, 0.0)},
        }
        # Sentinel remap check
        self.assertEqual(remap_sentinel_key(TNGM1_EMPTY_SENTINEL), TNGM1_REMAPPED_KEY)
        self.assertEqual(hash_ngram_key((0xFFFF_FFFF, 0xFFFF_FFFF)), TNGM1_REMAPPED_KEY)

        for mode in ("f32_ln", "q16_ln", "q8_ln", "f32_log10", "q16_log10", "q8_log10"):
            for use_hash in (False, True):
                blob, report = compile_tngm1(
                    self.table.sha256_bytes,
                    len(unigrams),
                    unigrams,
                    higher,
                    order=3,
                    quant_mode=mode,
                    use_hash_table=use_hash,
                )
                self.assertEqual(len(blob) % 8, 0)
                parsed = parse_tngm1(blob)
                self.assertEqual(parsed["common"]["magic"], "TNGM1")
                self.assertEqual(parsed["common"]["header_size"], TNGM1_HEADER_SIZE)
                self.assertEqual(parsed["quant_mode"], mode)
                self.assertEqual(parsed["use_hash_table"], use_hash)
                for off in parsed["order_offsets"]:
                    if off != 0:
                        self.assertEqual(off % 8, 0)
                if use_hash:
                    self.assertGreater(parsed["order_slot_counts"][1], parsed["order_counts"][1])
                else:
                    self.assertEqual(parsed["order_slot_counts"][1], parsed["order_counts"][1])

                rec2 = lookup_tngm1(parsed, (1, 3))
                rec3 = lookup_tngm1(parsed, (1, 3, 4))
                self.assertIsNotNone(rec2)
                self.assertIsNotNone(rec3)
                self.assertIsNone(lookup_tngm1(parsed, (4, 3)))

                tol = 1e-5 if mode.startswith("f32_") else (1e-3 if mode.startswith("q16_") else 0.08)
                self.assertAlmostEqual(rec2[0], -0.8, delta=tol)
                self.assertAlmostEqual(rec3[0], -0.5, delta=tol)
                if mode.startswith("q"):
                    self.assertLessEqual(report["float_to_quant_max_abs_err_ln"], tol)

    def test_tnenw1_dual_layout_and_2k_entries(self) -> None:
        en_entries = step1.build_curated_en_whitelist(target_min=2000)
        self.assertGreaterEqual(len(en_entries), 2000)
        self.assertLessEqual(len(en_entries), 10000)
        blob = compile_tnenw1(self.table.sha256_bytes, en_entries)
        self.assertEqual(len(blob) % 8, 0)
        parsed = parse_tnenw1(blob)
        self.assertEqual(parsed["common"]["magic"], "TNENW1")
        self.assertEqual(parsed["common"]["header_size"], TNENW1_HEADER_SIZE)
        self.assertEqual(TNENW1_INDEX_RECORD_SIZE, 16)
        self.assertEqual(TNENW1_ENTRY_RECORD_SIZE, 20)
        for off in parsed["offsets"].values():
            self.assertEqual(off % 8, 0)
        for word in ("pdf", "app", "api", "bug", "wifi", "ok"):
            std_hits = lookup_tnenw1(parsed, LAYOUT_STANDARD_14, word)
            low_hits = lookup_tnenw1(parsed, LAYOUT_LOW_CONFLICT_14, word)
            self.assertTrue(any(h["lower"] == word for h in std_hits), f"std missing {word}")
            self.assertTrue(any(h["lower"] == word for h in low_hits), f"low missing {word}")
        # Verify Standard14 and LowConflict14 actually produce distinct key sequences for 'g'/'h' words
        self.assertNotEqual(
            encode_14key_seq(LAYOUT_STANDARD_14, "github"),
            encode_14key_seq(LAYOUT_LOW_CONFLICT_14, "github"),
        )
        # Verify min_key_len guard
        self.assertEqual(len(encode_14key_ids(LAYOUT_STANDARD_14, "pdf")), 3)

    def test_arpa_roundtrip_to_tngm1(self) -> None:
        entries, meta, w2i = step1.build_golden_zh_entries(self.table)
        id_to_word = {e.word_id: e.text for e in entries}
        uni, higher = step2.build_ngram_model_from_corpus(step1.GOLDEN_CORPUS_SENTENCES, w2i, order=3)
        arpa_text = step2.export_arpa(uni, higher, id_to_word, order=3)
        order, p_uni, p_higher = step2.parse_arpa_text(arpa_text, w2i, input_log_base="log10")
        self.assertEqual(order, 3)
        self.assertEqual(len(p_uni), len(uni))
        self.assertAlmostEqual(p_uni[w2i["我"]][0], uni[w2i["我"]][0], delta=1e-4)
        sample_ng = next(iter(higher[3].keys()))
        self.assertAlmostEqual(p_higher[3][sample_ng][0], higher[3][sample_ng][0], delta=1e-4)
        # Compile with f32_log10 and confirm loader converts back via LN_10
        blob, _report = compile_tngm1(
            self.table.sha256_bytes, len(p_uni), p_uni, p_higher, order=3, quant_mode="f32_log10"
        )
        parsed = parse_tngm1(blob)
        rec = lookup_tngm1(parsed, sample_ng)
        self.assertIsNotNone(rec)
        self.assertAlmostEqual(rec[0], higher[3][sample_ng][0], delta=1e-4)
        self.assertAlmostEqual(LN_10, 2.302585092994046, places=15)


class TestGoldenBundleAndManifest(unittest.TestCase):
    def test_build_golden_assets_and_manifest_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "golden_v1"
            summary = build_golden_bundle(out_dir, quant_mode="f32_ln")

            expected_files = (
                "core.tndat1",
                "lm.tngm1",
                "en_whitelist.tnenw1",
                "asset_manifest.json",
                "golden_expected_scores.json",
            )
            for fname in expected_files:
                self.assertTrue((out_dir / fname).is_file(), f"missing {fname}")

            manifest = json.loads((out_dir / "asset_manifest.json").read_text(encoding="utf-8"))
            validate_manifest(manifest, DEFAULT_MANIFEST_SCHEMA_PATH)

            # Verify SHA-256 matches actual emitted files
            for key, fname in (
                ("core_dict", "core.tndat1"),
                ("ngram_lm", "lm.tngm1"),
                ("en_whitelist", "en_whitelist.tnenw1"),
            ):
                actual_sha = sha256_hex((out_dir / fname).read_bytes())
                self.assertEqual(manifest[key]["sha256"], actual_sha)

            # Verify golden expected scores self-consistency
            scores_doc = json.loads((out_dir / "golden_expected_scores.json").read_text(encoding="utf-8"))
            self.assertEqual(scores_doc["scoring_log_base"], "ln")
            cases = scores_doc["cases"]
            for cid in (
                "RK-01_nizddaufme_standard",
                "RK-02_errata_and_physical_exact",
                "RK-03_no_long_sentence_dilution",
                "RK-03b_cross_commit_prev_word",
                "RK-04_en_whitelist_secondary",
                "IX-03_odd_tail_guard",
                "IX-04_G3_rollback_words",
            ):
                self.assertIn(cid, cases)

            # Check linear score identity within 1e-5 for RK-01, RK-02, RK-03, RK-03b
            scoring_ref = manifest["scoring_reference"]
            for cid in (
                "RK-01_nizddaufme_standard",
                "RK-02_errata_and_physical_exact",
                "RK-03_no_long_sentence_dilution",
                "RK-03b_cross_commit_prev_word",
            ):
                c = cases[cid]
                recomp = compute_total_score_ln(
                    touch_ln=c["touch_ln"],
                    ngram_ln=c["ngram_ln"],
                    user_bonus_ln=c["user_bonus_ln"],
                    ext_bonus_ln=c["ext_bonus_ln"],
                    scoring_ref=scoring_ref,
                )
                self.assertAlmostEqual(recomp, c["total_score"], delta=1e-5)

            self.assertGreater(
                cases["RK-01_nizddaufme_standard"]["total_score"],
                cases["RK-01_nizddaufme_standard"]["runner_up"]["total_score"],
            )
            self.assertGreater(
                cases["RK-03_no_long_sentence_dilution"]["total_score"],
                cases["RK-03_no_long_sentence_dilution"]["split_comparison"]["total_score"],
            )
            self.assertGreater(
                cases["RK-03b_cross_commit_prev_word"]["user_bonus_ln"],
                cases["RK-03b_cross_commit_prev_word"]["without_prev_word_user_bonus_ln"],
            )
            # Touch score for PhysicalKey RK-02 must be exactly 0.0
            self.assertEqual(cases["RK-02_errata_and_physical_exact"]["touch_ln"], 0.0)
            self.assertEqual(
                score_touch_ln(
                    LAYOUT_STANDARD_14,
                    [{"kind": "PhysicalKey", "ch": "a"}],
                    ["a"],
                ),
                0.0,
            )
            self.assertEqual(summary["en_whitelist_entry_count"], manifest["en_whitelist"]["entry_count"])


if __name__ == "__main__":
    unittest.main()
