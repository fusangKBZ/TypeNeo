"""Offline CPU unit & integration tests for P4 Joint Listwise + Mean-Calibrated Reranker.

Strictly offline, fast (<10s), uses tiny model dims (layers=1, hidden_dim=64, num_heads=2)
compliant with `contracts/asset_manifest.schema.json`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PIPELINE_DIR.parent
PROD_DIR = REPO_ROOT / "assets-prebuilt" / "prod_v1"
EVAL_V2_PATH = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v2_stratified.json"
EVAL_V3_PATH = REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v3_sentence.json"

if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import DEFAULT_MANIFEST_SCHEMA_PATH, sha256_hex, validate_manifest


def _load_mod(filename: str, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cd_mod = _load_mod("corpus_dedup_v2.py", "test_p4_corpus_dedup_v2")
rerank_mod = _load_mod("03_rerank_train.py", "test_p4_rerank_train")
p4_eval = _load_mod("p4_eval_and_gate.py", "test_p4_eval_and_gate")
funnel_mod = _load_mod("04_funnel_benchmark.py", "test_p4_funnel")


class TestP4CorpusDedupMultiEval(unittest.TestCase):
    def test_build_forbidden_index_blocks_eval_v2_and_eval_v3_collocations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p2 = Path(tmp) / "eval_v2.json"
            p3 = Path(tmp) / "eval_v3.json"
            p2.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "人工智能技术", "is_en_whitelist": False}],
                            "final_eval": [{"text": "小河双拼", "is_en_whitelist": False}],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            p3.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "滞后", "prev_word": "存在严重", "is_en_whitelist": False}],
                            "final_eval": [{"text": "方案", "prev_word": "优化", "is_en_whitelist": False}],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Single path backward compat
            idx_single = cd_mod.build_forbidden_index(p2)
            self.assertTrue(cd_mod.is_leaked("人工智能技术", *idx_single))
            self.assertFalse(cd_mod.is_leaked("存在严重滞后", *idx_single))

            # Sequence of paths blocks both eval_v2 targets and eval_v3 prev_word + text collocations
            idx_multi = cd_mod.build_forbidden_index([p2, p3])
            self.assertTrue(cd_mod.is_leaked("人工智能技术", *idx_multi))
            self.assertTrue(cd_mod.is_leaked("我们学习小河双拼真棒", *idx_multi))
            self.assertTrue(cd_mod.is_leaked("这里存在严重滞后的问题", *idx_multi))
            self.assertTrue(cd_mod.is_leaked("大家都在讨论优化方案细节", *idx_multi))
            self.assertFalse(cd_mod.is_leaked("今天天气非常适合散步", *idx_multi))


class TestP4MeanCalibratedGradientsAndScores(unittest.TestCase):
    def test_forward_raw_scores_and_stage_a_stage_b_gradients(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)
        model = rerank_mod.build_char_causal_lm_reranker(
            vocab_size=32,
            layers=1,
            hidden_dim=64,
            num_heads=2,
            max_context_tokens=16,
            score_mode="mean_calibrated",
        )
        self.assertEqual(float(model.calib_scale.item()), 0.25)
        self.assertEqual(float(model.calib_len_beta.item()), 0.0)

        # Equal-length Top-8-like candidate pool (batch=4, seq=5, all masks=1)
        ids = torch.tensor(
            [
                [2, 5, 6, 7, 3],
                [2, 8, 9, 10, 3],
                [2, 11, 12, 13, 3],
                [2, 14, 15, 16, 3],
            ],
            dtype=torch.long,
        )
        mask = torch.ones_like(ids)

        # Raw scores vs mean_calibrated forward parity
        sum_lp, mean_lp = model.forward_raw_scores(ids, mask)
        self.assertEqual(sum_lp.dtype, torch.float32)
        self.assertEqual(mean_lp.dtype, torch.float32)
        expected_mean = sum_lp / 4.0
        self.assertTrue(torch.allclose(mean_lp, expected_mean, atol=1e-6))

        out = model(ids, mask)
        expected_out = model.calib_scale * mean_lp + model.calib_len_beta * sum_lp
        self.assertTrue(torch.allclose(out, expected_out, atol=1e-6))

        # Stage A NLL via forward_raw_scores MUST leave calib_* grads as None
        model.zero_grad(set_to_none=True)
        _, raw_mean = model.forward_raw_scores(ids, mask)
        nll = (-raw_mean).mean()
        nll.backward()
        self.assertIsNone(model.calib_scale.grad)
        self.assertIsNone(model.calib_len_beta.grad)
        self.assertIsNotNone(model.tok_emb.weight.grad)
        self.assertGreater(float(model.tok_emb.weight.grad.abs().sum().item()), 0.0)

        # Stage B joint_listwise on equal-length pool MUST produce non-zero grads on
        # transformer weights, calib_scale, AND calib_len_beta
        model.zero_grad(set_to_none=True)
        sum_lp2, mean_lp2 = model.forward_raw_scores(ids, mask)
        neural = model.calib_scale * mean_lp2 + model.calib_len_beta * sum_lp2
        fp = torch.tensor([-2.0, -2.1, -2.3, -2.5], dtype=torch.float32)
        target = torch.tensor([1], dtype=torch.long)
        ce = F.cross_entropy((fp + neural).unsqueeze(0), target)
        aux = 0.1 * (-mean_lp2[1]).mean()
        (ce + aux).backward()

        self.assertIsNotNone(model.calib_scale.grad)
        self.assertIsNotNone(model.calib_len_beta.grad)
        self.assertGreater(abs(float(model.calib_scale.grad.item())), 1e-6)
        self.assertGreater(abs(float(model.calib_len_beta.grad.item())), 1e-6)
        self.assertIsNotNone(model.head.weight.grad)
        self.assertGreater(float(model.head.weight.grad.abs().sum().item()), 0.0)

    def test_legacy_sum_mode_backward_compat(self) -> None:
        import torch

        model = rerank_mod.build_char_causal_lm_reranker(
            vocab_size=24, layers=1, hidden_dim=64, num_heads=2, max_context_tokens=16, score_mode="sum"
        )
        self.assertFalse(hasattr(model, "calib_scale"))
        self.assertFalse(hasattr(model, "calib_len_beta"))
        ids = torch.tensor([[2, 4, 5, 3], [2, 6, 3, 0]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long)
        sum_lp, _mean_lp = model.forward_raw_scores(ids, mask)
        out = model(ids, mask)
        self.assertTrue(torch.allclose(out, sum_lp, atol=1e-6))


class TestP4EndToEndExportAndCheckpoint(unittest.TestCase):
    def test_joint_listwise_export_fp32_fp16_int8_and_stage_a_ckpt(self) -> None:
        import numpy as np
        import onnx
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            corpus_file = tmp_p / "corpus_tiny.txt"
            corpus_file.write_text(
                "\n".join(["今天天气不错适合出门散步", "我们一起讨论技术方案细节", "人工智能发展非常迅速", "系统架构设计需要简洁高效"]),
                encoding="utf-8",
            )
            eval_v2_mini = tmp_p / "eval_v2_mini.json"
            eval_v2_mini.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "极罕见禁用词甲", "is_en_whitelist": False}],
                            "final_eval": [{"text": "极罕见禁用词乙", "is_en_whitelist": False}],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            eval_v3_mini = tmp_p / "eval_v3_mini.json"
            eval_v3_mini.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "禁用二", "prev_word": "罕见上下文", "is_en_whitelist": False}],
                            "final_eval": [],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            ckpt_path = tmp_p / "stage_a.pt"
            out_dir_1 = tmp_p / "run1"
            res1 = rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                out_dir_1,
                model_id="test_p4_run1",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                pretrain_corpus_file=corpus_file,
                pretrain_epochs=1,
                epochs=1,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                eval_exclude_json=eval_v2_mini,
                eval_exclude_json_extra=[eval_v3_mini],
                save_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertEqual(res1["calibrated_gamma_neural"], 1.0)
            self.assertEqual(res1["loss_mode"], "joint_listwise")
            self.assertEqual(res1["score_mode"], "mean_calibrated")
            self.assertIsNotNone(res1["calib_scale"])
            self.assertIsNotNone(res1["calib_len_beta"])
            self.assertEqual(len(res1["pretrain_epoch_losses"]), 1)

            # Check manifest contract & Draft 2020-12 schema
            manifest = json.loads((out_dir_1 / "rerank_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["gamma_neural"], 1.0)
            self.assertEqual(manifest["tokenizer"]["type"], "char_level")
            self.assertEqual(
                manifest["tokenizer"]["sha256"],
                sha256_hex((out_dir_1 / "char_vocab.json").read_bytes()),
            )
            prod_manifest = json.loads((PROD_DIR / "asset_manifest.json").read_text(encoding="utf-8"))
            merged = dict(prod_manifest)
            merged["neural_rerank"] = {
                "model_id": manifest["model_id"],
                "runtime": manifest["runtime"],
                "file": manifest["file"],
                "sha256": manifest["sha256"],
                "dtype": manifest["dtype"],
                "layers": manifest["layers"],
                "hidden_dim": manifest["hidden_dim"],
                "max_context_tokens": manifest["max_context_tokens"],
                "pool_top_k_full_only": manifest["pool_top_k_full_only"],
                "pool_boundary_strict": manifest["pool_boundary_strict"],
                "size_bytes_trend_only": manifest["size_bytes_trend_only"],
            }
            validate_manifest(merged, DEFAULT_MANIFEST_SCHEMA_PATH)

            # Verify FP32, FP16, INT8 onnx.checker + ORT float32 output dtype + FP16 tail constants float32
            vocab1 = rerank_mod.CharVocab.from_dict(
                json.loads((out_dir_1 / "char_vocab.json").read_text(encoding="utf-8"))
            )
            enc = [vocab1.encode_candidate("你好", ""), vocab1.encode_candidate("人工智能", "学习")]
            ids, mask = vocab1.pad_batch(enc)
            feed = {
                "input_ids": np.asarray(ids, dtype=np.int64),
                "attention_mask": np.asarray(mask, dtype=np.int64),
            }
            for dt in ("fp32", "fp16", "int8"):
                mp = out_dir_1 / f"rerank_{dt}.onnx"
                m = onnx.load(str(mp))
                onnx.checker.check_model(m)
                sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
                out = sess.run(["seq_logprob_ln"], feed)[0]
                self.assertEqual(out.dtype, np.float32, f"{dt} output must be float32")
                self.assertEqual(out.shape, (2,))
                self.assertTrue(np.all(np.isfinite(out)), f"{dt} output not finite: {out}")

            # Verify FP16 calib_scale / calib_len_beta initializers stayed TensorProto.FLOAT
            # and ZERO Cast(to=FLOAT16) round-trips remain anywhere after LogSoftmax
            fp16_m = onnx.load(str(out_dir_1 / "rerank_fp16.onnx"))
            init_types = {init.name: init.data_type for init in fp16_m.graph.initializer}
            self.assertEqual(init_types.get("calib_scale"), onnx.TensorProto.FLOAT)
            self.assertEqual(init_types.get("calib_len_beta"), onnx.TensorProto.FLOAT)
            post_nodes = list(fp16_m.graph.node)
            ls_idx = next(i for i, n in enumerate(post_nodes) if n.op_type == "LogSoftmax")
            fp16_tail_casts = [
                n.name
                for n in post_nodes[ls_idx:]
                if n.op_type == "Cast"
                and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT16 for a in n.attribute)
            ]
            self.assertEqual(fp16_tail_casts, [], f"Unexpected FP16 Cast in tail: {fp16_tail_casts}")
            bad_rt_casts = [
                n.name
                for n in post_nodes
                if n.name in ("/Cast_3_output_cast0", "/ReduceSum_output_cast0")
            ]
            self.assertEqual(bad_rt_casts, [], f"Unexpected round-trip Cast left: {bad_rt_casts}")

            # Reload Stage A checkpoint: must preserve exact CharVocab IDs & skip Stage A
            out_dir_2 = tmp_p / "run2"
            res2 = rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                out_dir_2,
                model_id="test_p4_run2",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                pretrain_corpus_file=corpus_file,
                pretrain_epochs=2,
                epochs=1,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2027,
            )
            vocab2_dict = json.loads((out_dir_2 / "char_vocab.json").read_text(encoding="utf-8"))
            vocab1_dict = json.loads((out_dir_1 / "char_vocab.json").read_text(encoding="utf-8"))
            self.assertEqual(vocab1_dict["tokens"], vocab2_dict["tokens"])
            dev_rep_2 = json.loads((out_dir_2 / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertTrue(str(dev_rep_2["pretrain_source"]).startswith("checkpoint:"))
            self.assertEqual(dev_rep_2["pretrain_epoch_losses"], res1["pretrain_epoch_losses"])
            self.assertEqual(res2["calibrated_gamma_neural"], 1.0)

            # Arch mismatch must raise ValueError
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "run_bad",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )

            # Corrupted checkpoint missing a non-calib weight must raise ValueError
            import torch

            bad_ckpt_path = tmp_p / "stage_a_bad_weights.pt"
            good_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            bad_sd = {k: v for k, v in good_ckpt["state_dict"].items() if k != "ln_f.weight"}
            good_ckpt["state_dict"] = bad_sd
            torch.save(good_ckpt, str(bad_ckpt_path))
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "run_bad_w",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    load_stage_a_ckpt=bad_ckpt_path,
                    device="cpu",
                )

            # Missing explicit eval_exclude_json_extra must raise FileNotFoundError (no silent leak!)
            with self.assertRaises(FileNotFoundError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "run_bad_eval",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    eval_exclude_json_extra=[tmp_p / "does_not_exist_eval.json"],
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )


class TestP4EvalAndGoNoGoGate(unittest.TestCase):
    def test_verify_frozen_test_sha256(self) -> None:
        d2 = p4_eval.verify_frozen_test_sha256(EVAL_V2_PATH)
        d3 = p4_eval.verify_frozen_test_sha256(EVAL_V3_PATH)
        self.assertIn("splits", d2)
        self.assertIn("splits", d3)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad_doc = dict(d3)
            bad_doc["frozen_test_sha256"] = "0" * 64
            bad.write_text(json.dumps(bad_doc, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(AssertionError):
                p4_eval.verify_frozen_test_sha256(bad)

    def _make_metrics(
        self,
        *,
        base_t1: float = 0.80,
        rerank_t1: float = 0.82,
        delta_t3: float = 0.0,
        delta_t5: float = 0.0,
        p_val: float = 0.001,
        b: int = 35,
        c: int = 10,
        short_d: float = -0.002,
        amb_d: float = 0.055,
    ) -> dict[str, object]:
        return {
            "base_top1": base_t1,
            "rerank_top1": rerank_t1,
            "delta_top1": rerank_t1 - base_t1,
            "delta_top3": delta_t3,
            "delta_top5": delta_t5,
            "mcnemar": {"p_value": p_val, "n_rescued": b, "n_regressed": c},
            "short_word_guard": {"delta_top1": short_d},
            "by_bucket": {"ambiguous_hard": {"delta_top1": amb_d}},
        }

    def test_go_nogo_gate_pass_and_individual_failures(self) -> None:
        good = self._make_metrics()
        good_q = self._make_metrics(rerank_t1=0.819)  # drop 0.001 <= 0.002
        res_pass = p4_eval.evaluate_go_nogo_gate(
            fp32_dev=good, fp32_test=good, fp16_dev=good_q, fp16_test=good_q, int8_dev=good_q, int8_test=good_q
        )
        self.assertTrue(res_pass["passed"], res_pass["failed_checks"])

        # Fail delta_top1 < 0.01
        r = p4_eval.evaluate_go_nogo_gate(fp32_dev=good, fp32_test=self._make_metrics(rerank_t1=0.805))
        self.assertFalse(r["passed"])
        self.assertIn("test_delta_top1_ge_0.01", r["failed_checks"])

        # Fail mcnemar p >= 0.01 and b <= c
        r = p4_eval.evaluate_go_nogo_gate(fp32_dev=self._make_metrics(p_val=0.05, b=10, c=10), fp32_test=good)
        self.assertFalse(r["passed"])
        self.assertIn("dev_mcnemar_p_lt_0.01_and_b_gt_c", r["failed_checks"])

        # Fail short_word_guard < -0.005
        r = p4_eval.evaluate_go_nogo_gate(fp32_dev=good, fp32_test=self._make_metrics(short_d=-0.008))
        self.assertFalse(r["passed"])
        self.assertIn("test_short_word_guard_ge_-0.005", r["failed_checks"])

        # Fail ambiguous_hard < 0.04
        r = p4_eval.evaluate_go_nogo_gate(fp32_dev=self._make_metrics(amb_d=0.03), fp32_test=good)
        self.assertFalse(r["passed"])
        self.assertIn("dev_ambiguous_hard_ge_0.04", r["failed_checks"])

        # Fail Top-3 / Top-5 non-regression
        r = p4_eval.evaluate_go_nogo_gate(
            fp32_dev=self._make_metrics(delta_t3=-0.001),
            fp32_test=self._make_metrics(delta_t5=-0.001),
        )
        self.assertFalse(r["passed"])
        self.assertIn("dev_top3_non_regression", r["failed_checks"])
        self.assertIn("test_top5_non_regression", r["failed_checks"])

        # Fail FP16 / INT8 drop > 0.002
        r = p4_eval.evaluate_go_nogo_gate(
            fp32_dev=good,
            fp32_test=good,
            fp16_dev=self._make_metrics(rerank_t1=0.815),
            int8_test=self._make_metrics(rerank_t1=0.817),
        )
        self.assertFalse(r["passed"])
        self.assertIn("fp16_dev_drop_le_0.002", r["failed_checks"])
        self.assertIn("int8_test_drop_le_0.002", r["failed_checks"])

    def test_evaluate_decoded_split_l1_gate_and_skip_iso_short(self) -> None:
        decoded_split = {
            "pools": [
                {
                    "item": {"text": "好啊", "bucket": "colloquial_short", "prev_word": "", "is_en_whitelist": False, "is_short_word": True},
                    "zh_cands": [{"text": "好啊", "total_score": -1.0}, {"text": "号啊", "total_score": -1.2}],
                    "en_cands": [],
                    "pool_len": 2,
                },
                {
                    "item": {"text": "hello", "bucket": "mixed_en_tech", "prev_word": "", "is_en_whitelist": True, "is_short_word": False},
                    "zh_cands": [{"text": "合了", "total_score": -1.0}],
                    "en_cands": [{"text": "hello", "total_score": -0.9}],
                    "pool_len": 1,
                },
            ],
            "input_offsets": [(0, 2), (2, 1)],
        }
        # Neural strongly flips ZH item by delta = 2.0 (would regress Top-1)
        flat_neural = [0.0, 2.0, 0.0]

        m_unblocked = p4_eval.evaluate_decoded_split(
            funnel_mod, decoded_split, flat_neural, gamma_neural=1.0, mode="pure_zh", tau_l1=999.0, bootstrap_resamples=50
        )
        self.assertEqual(m_unblocked["n_samples"], 1)
        self.assertEqual(m_unblocked["delta_top1"], -1.0)
        self.assertEqual(m_unblocked["n_swapped"], 1)

        m_blocked = p4_eval.evaluate_decoded_split(
            funnel_mod, decoded_split, flat_neural, gamma_neural=1.0, mode="pure_zh", tau_l1=1.0, bootstrap_resamples=50
        )
        self.assertEqual(m_blocked["delta_top1"], 0.0)
        self.assertEqual(m_blocked["n_blocked_l1"], 1)

        m_skip = p4_eval.evaluate_decoded_split(
            funnel_mod, decoded_split, flat_neural, gamma_neural=1.0, mode="pure_zh", tau_l1=999.0, skip_iso_short=True, bootstrap_resamples=50
        )
        self.assertEqual(m_skip["delta_top1"], 0.0)
        self.assertEqual(m_skip["n_skipped_iso_short"], 1)

        m_comb = p4_eval.evaluate_decoded_split(
            funnel_mod, decoded_split, flat_neural, gamma_neural=1.0, mode="combined", tau_l1=999.0, bootstrap_resamples=50
        )
        self.assertEqual(m_comb["n_samples"], 2)
        self.assertEqual(m_comb["base_top1"], 1.0)
        self.assertEqual(m_comb["rerank_top1"], 0.5)

        # Combined mode on an EN item MUST keep EN slot fixed and preserve reranked ZH order
        # (never re-sort by total_score, which would silently undo neural reranking of ZH slots).
        en_swap_split = {
            "pools": [
                {
                    "item": {"text": "hello", "bucket": "mixed_en_tech", "prev_word": "", "is_en_whitelist": True, "is_short_word": False},
                    "zh_cands": [{"text": "甲", "total_score": -1.0, "is_en_whitelist": False}, {"text": "乙", "total_score": -1.5, "is_en_whitelist": False}],
                    "en_cands": [{"text": "hello", "total_score": -1.2, "is_en_whitelist": True}],
                    "pool_len": 2,
                },
            ],
            "input_offsets": [(0, 2)],
        }
        m_en_comb = p4_eval.evaluate_decoded_split(
            funnel_mod, en_swap_split, [0.0, 2.0], gamma_neural=1.0, mode="combined", tau_l1=999.0, bootstrap_resamples=50
        )
        # Base order: [甲(-1.0), hello(-1.2), 乙(-1.5)]. After ZH swap [乙, 甲] with EN fixed at slot 1:
        # [乙, hello, 甲] -> Top-1 text MUST be 乙 (not 甲)!
        self.assertEqual(m_en_comb["_top1_texts"], ["乙"])
        self.assertEqual(m_en_comb["n_swapped"], 1)


class TestStageB2OptionsAndCache(unittest.TestCase):
    def _make_mini_stage_a_ckpt(self, tmp_p: Path, *, layers: int = 2, hidden_dim: int = 64, num_heads: int = 2):
        import torch

        corpus_file = tmp_p / "corpus_b2.txt"
        corpus_file.write_text(
            "\n".join(
                [
                    "今天天气不错适合出门散步",
                    "我们一起讨论技术方案细节",
                    "人工智能发展非常迅速",
                    "系统架构设计需要简洁高效",
                ]
            ),
            encoding="utf-8",
        )
        ckpt_path = tmp_p / "stage_a_b2.pt"
        rerank_mod.train_and_export_neural_reranker(
            PROD_DIR,
            tmp_p / "stage_a_init",
            model_id="test_b2_stage_a",
            layers=layers,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            max_context_tokens=32,
            pretrain_corpus_file=corpus_file,
            pretrain_epochs=1,
            epochs=1,
            loss_mode="joint_listwise",
            score_mode="mean_calibrated",
            save_stage_a_ckpt=ckpt_path,
            device="cpu",
            seed=2026,
        )
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        return ckpt_path, {k: v.clone() for k, v in ckpt["state_dict"].items()}

    def _run_capturing_model(self, *args, **kwargs):
        captured = {}
        orig_builder = rerank_mod.build_char_causal_lm_reranker

        def _wrapped_builder(*b_args, **b_kwargs):
            m = orig_builder(*b_args, **b_kwargs)
            captured["model"] = m
            return m

        rerank_mod.build_char_causal_lm_reranker = _wrapped_builder
        try:
            res = rerank_mod.train_and_export_neural_reranker(*args, **kwargs)
        finally:
            rerank_mod.build_char_causal_lm_reranker = orig_builder
        return res, captured["model"]

    def test_freeze_backbone_and_validation(self) -> None:
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, init_sd = self._make_mini_stage_a_ckpt(tmp_p)

            # Invalid loss_mode / score_mode combinations must raise ValueError
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_loss",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="legacy_pairwise",
                    score_mode="mean_calibrated",
                    freeze_backbone=True,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_score",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="sum",
                    freeze_backbone=True,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )

            # calib_init_scale rejected for score_mode="sum"
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_calib_init",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="sum",
                    calib_init_scale=0.10,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )

            out_dir = tmp_p / "b2a"
            res, model = self._run_capturing_model(
                PROD_DIR,
                out_dir,
                model_id="test_b2a_frozen",
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=2,
                lr=3e-4,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                freeze_backbone=True,
                calib_l2=0.0,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )

            # Every non-calib weight must be bit-for-bit identical to Stage A ckpt
            after_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            for name, before_t in init_sd.items():
                if name.startswith("calib_"):
                    continue
                self.assertTrue(
                    torch.equal(before_t, after_sd[name]),
                    f"Frozen weight changed during Stage B: {name}",
                )

            # calib_scale (defaulted to 0.10 under freeze_backbone) and calib_len_beta (0.0) must update
            self.assertNotEqual(float(after_sd["calib_scale"].item()), 0.10)
            self.assertNotEqual(float(after_sd["calib_len_beta"].item()), 0.0)

            # dev_eval_report.json must record all Stage B2 config fields
            dev_rep = json.loads((out_dir / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertFalse(dev_rep["natural_prior"])
            self.assertAlmostEqual(dev_rep["ft_lr"], 3e-4 * 0.3, places=12)
            self.assertEqual(dev_rep["aux_lm_weight"], 0.1)
            self.assertEqual(dev_rep["calib_l2"], 0.0)
            self.assertIsNone(dev_rep["calib_init_scale"])
            self.assertTrue(dev_rep["freeze_backbone"])
            self.assertEqual(dev_rep["unfreeze_last_n_layers"], -1)
            self.assertEqual(res["calib_scale"], dev_rep["calib_scale"])

            # Exported FP32/FP16/INT8 ONNX models must be valid and output finite float32
            vocab = rerank_mod.CharVocab.from_dict(
                json.loads((out_dir / "char_vocab.json").read_text(encoding="utf-8"))
            )
            enc = [vocab.encode_candidate("你好", ""), vocab.encode_candidate("技术方案", "讨论")]
            ids, mask = vocab.pad_batch(enc)
            feed = {
                "input_ids": np.asarray(ids, dtype=np.int64),
                "attention_mask": np.asarray(mask, dtype=np.int64),
            }
            for dt in ("fp32", "fp16", "int8"):
                mp = out_dir / f"rerank_{dt}.onnx"
                onnx.checker.check_model(onnx.load(str(mp)))
                sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
                out = sess.run(["seq_logprob_ln"], feed)[0]
                self.assertEqual(out.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(out)))

    def test_unfreeze_last_n_layers_one_and_zero(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, init_sd = self._make_mini_stage_a_ckpt(tmp_p, layers=2)

            # Case 1: unfreeze_last_n_layers=1 -> tok_emb, pos_emb, layer 0 frozen; layer 1, ln_f, head, calib_* updated
            out_1 = tmp_p / "unfreeze_1"
            _, model_1 = self._run_capturing_model(
                PROD_DIR,
                out_1,
                model_id="test_unfreeze_1",
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=2,
                ft_lr=5e-4,
                aux_lm_weight=0.5,
                calib_l2=0.05,
                calib_init_scale=0.10,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                unfreeze_last_n_layers=1,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            sd_1 = {k: v.detach().cpu() for k, v in model_1.state_dict().items()}
            for name, before_t in init_sd.items():
                if name.startswith(("tok_emb.", "pos_emb.", "encoder.layers.0.")):
                    self.assertTrue(torch.equal(before_t, sd_1[name]), f"Expected frozen weight: {name}")
            self.assertTrue(
                any(
                    not torch.equal(init_sd[k], sd_1[k])
                    for k in init_sd
                    if k.startswith("encoder.layers.1.")
                ),
                "encoder.layers.1 should update when unfreeze_last_n_layers=1",
            )
            self.assertFalse(torch.equal(init_sd["ln_f.weight"], sd_1["ln_f.weight"]))
            self.assertFalse(torch.equal(init_sd["head.weight"], sd_1["head.weight"]))
            self.assertNotEqual(float(sd_1["calib_scale"].item()), 0.10)

            rep_1 = json.loads((out_1 / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(rep_1["ft_lr"], 5e-4, places=12)
            self.assertEqual(rep_1["aux_lm_weight"], 0.5)
            self.assertEqual(rep_1["calib_l2"], 0.05)
            self.assertEqual(rep_1["calib_init_scale"], 0.10)
            self.assertEqual(rep_1["unfreeze_last_n_layers"], 1)

            # Case 2: unfreeze_last_n_layers=0 -> tok_emb, pos_emb, ALL encoder layers frozen (tests [:-0] bug fix!)
            out_0 = tmp_p / "unfreeze_0"
            _, model_0 = self._run_capturing_model(
                PROD_DIR,
                out_0,
                model_id="test_unfreeze_0",
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=2,
                ft_lr=5e-4,
                aux_lm_weight=0.5,
                calib_l2=0.05,
                calib_init_scale=0.10,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                unfreeze_last_n_layers=0,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            sd_0 = {k: v.detach().cpu() for k, v in model_0.state_dict().items()}
            for name, before_t in init_sd.items():
                if name.startswith(("tok_emb.", "pos_emb.", "encoder.layers.")):
                    self.assertTrue(torch.equal(before_t, sd_0[name]), f"Expected frozen weight: {name}")
            self.assertFalse(torch.equal(init_sd["ln_f.weight"], sd_0["ln_f.weight"]))
            self.assertFalse(torch.equal(init_sd["head.weight"], sd_0["head.weight"]))
            self.assertNotEqual(float(sd_0["calib_scale"].item()), 0.10)

    def test_natural_prior_and_stage_b_groups_cache_and_leak_guard(self) -> None:
        import pickle

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=2)
            cache_path = tmp_p / "stage_b_cache.pkl"

            eval_v2_mini = tmp_p / "eval_v2_mini.json"
            eval_v2_mini.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "极罕见子串甲", "is_en_whitelist": False}],
                            "final_eval": [],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            eval_v3_mini = tmp_p / "eval_v3_mini.json"
            eval_v3_mini.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "禁用搭配尾", "prev_word": "禁用搭配头", "is_en_whitelist": False}],
                            "final_eval": [],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # 1. Build cache with natural_prior=True and mine_extra_hard_pairs=12
            res1 = rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                tmp_p / "cache_run1",
                model_id="test_cache_run1",
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=1,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                natural_prior=True,
                mine_extra_hard_pairs=12,
                stage_b_groups_cache=cache_path,
                eval_exclude_json=eval_v2_mini,
                eval_exclude_json_extra=[eval_v3_mini],
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            self.assertTrue(cache_path.is_file())
            payload = pickle.loads(cache_path.read_bytes())
            self.assertIs(type(payload), dict)
            self.assertIs(type(payload["meta"]), dict)
            self.assertIs(type(payload["groups"]), list)
            self.assertGreater(len(payload["groups"]), 0)
            for grp_d in payload["groups"]:
                self.assertIs(type(grp_d), dict)
                self.assertIs(type(grp_d["candidates"]), list)
            self.assertTrue(payload["meta"]["natural_prior"])
            self.assertEqual(payload["meta"]["mine_extra_hard_pairs"], 12)
            self.assertEqual(payload["meta"]["mine_ctx_bigram_pairs"], 0)
            self.assertEqual(payload["meta"]["seed"], 2026)
            self.assertEqual(payload["meta"]["stage_b_extra_mined"], res1["stage_b_extra_mined"])
            self.assertEqual(payload["meta"]["stage_b_filtered_leaked"], res1["stage_b_filtered_leaked"])
            self.assertEqual(payload["meta"]["stage_b_ctx_bigram_mined"], res1["stage_b_ctx_bigram_mined"])

            # 2. Reload cache across invocation: must NOT re-mine and must restore counters
            orig_miner = rerank_mod._mine_extra_disjoint_hard_groups

            def _fail_if_called(*_a, **_kw):
                raise AssertionError("_mine_extra_disjoint_hard_groups must not run on cache hit")

            rerank_mod._mine_extra_disjoint_hard_groups = _fail_if_called
            try:
                res2 = rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "cache_run2",
                    model_id="test_cache_run2",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=True,
                    mine_extra_hard_pairs=12,
                    stage_b_groups_cache=cache_path,
                    eval_exclude_json=eval_v2_mini,
                    eval_exclude_json_extra=[eval_v3_mini],
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
            finally:
                rerank_mod._mine_extra_disjoint_hard_groups = orig_miner
            self.assertEqual(res2["stage_b_extra_mined"], res1["stage_b_extra_mined"])
            self.assertEqual(res2["stage_b_filtered_leaked"], res1["stage_b_filtered_leaked"])
            self.assertEqual(res2["stage_b_ctx_bigram_mined"], res1["stage_b_ctx_bigram_mined"])
            self.assertEqual(res2["train_listwise_group_count"], res1["train_listwise_group_count"])

            # 3. Config mismatch (natural_prior=False) must rebuild & overwrite cache
            rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                tmp_p / "cache_run3",
                model_id="test_cache_run3",
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=1,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                natural_prior=False,
                mine_extra_hard_pairs=12,
                stage_b_groups_cache=cache_path,
                eval_exclude_json=eval_v2_mini,
                eval_exclude_json_extra=[eval_v3_mini],
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            rebuilt_payload = pickle.loads(cache_path.read_bytes())
            self.assertFalse(rebuilt_payload["meta"]["natural_prior"])

            # 4. Injected leaked substring in cache must raise AssertionError via is_leaked_fn
            poisoned_sub = dict(rebuilt_payload)
            poisoned_sub["groups"] = list(rebuilt_payload["groups"]) + [
                {
                    "sample_id": "poison_sub",
                    "query_key": "aaaa",
                    "target_text": "包含极罕见子串甲的短语",
                    "bucket": "ambiguous_hard",
                    "candidates": [
                        {"text": "包含极罕见子串甲的短语", "is_full_coverage": True, "first_pass_score": -1.0, "label": 1},
                        {"text": "其他候选", "is_full_coverage": True, "first_pass_score": -1.5, "label": 0},
                    ],
                    "context_prev": "",
                    "is_hard_negative": True,
                }
            ]
            cache_path.write_bytes(pickle.dumps(poisoned_sub, protocol=pickle.HIGHEST_PROTOCOL))
            with self.assertRaises(AssertionError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "cache_poison_sub",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=False,
                    mine_extra_hard_pairs=12,
                    stage_b_groups_cache=cache_path,
                    eval_exclude_json=eval_v2_mini,
                    eval_exclude_json_extra=[eval_v3_mini],
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )

            # 5. Injected leaked collocation (prev_word + target_text substring) must also raise AssertionError
            poisoned_col = dict(rebuilt_payload)
            poisoned_col["groups"] = list(rebuilt_payload["groups"]) + [
                {
                    "sample_id": "poison_col",
                    "query_key": "bbbb",
                    "target_text": "搭配尾词",
                    "bucket": "ctx_bigram_long",
                    "candidates": [
                        {"text": "搭配尾词", "is_full_coverage": True, "first_pass_score": -1.0, "label": 1},
                        {"text": "普通候选", "is_full_coverage": True, "first_pass_score": -1.5, "label": 0},
                    ],
                    "context_prev": "前文禁用",
                    "is_hard_negative": True,
                }
            ]
            # Exact substring match of prev_word + text ("禁用搭配头禁用搭配尾") inside context+target
            poisoned_col["groups"][-1]["context_prev"] = "这里有禁用搭配头"
            poisoned_col["groups"][-1]["target_text"] = "禁用搭配尾呀"
            poisoned_col["groups"][-1]["candidates"][0]["text"] = "禁用搭配尾呀"
            cache_path.write_bytes(pickle.dumps(poisoned_col, protocol=pickle.HIGHEST_PROTOCOL))
            with self.assertRaises(AssertionError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "cache_poison_col",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=False,
                    mine_extra_hard_pairs=12,
                    stage_b_groups_cache=cache_path,
                    eval_exclude_json=eval_v2_mini,
                    eval_exclude_json_extra=[eval_v3_mini],
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )

            # 6. Malformed cache meta types (None, bool True matching int 1, str, non-dict group)
            # must NOT crash or produce a false cache hit — must rebuild & overwrite cleanly.
            bad_payloads = [
                {
                    "meta": {
                        "natural_prior": False,
                        "mine_extra_hard_pairs": None,
                        "mine_ctx_bigram_pairs": 0,
                        "seed": 2026,
                    },
                    "groups": [],
                },
                {
                    "meta": {
                        "natural_prior": False,
                        "mine_extra_hard_pairs": True,
                        "mine_ctx_bigram_pairs": 0,
                        "seed": 2026,
                        "stage_b_extra_mined": 999,
                    },
                    "groups": [],
                },
                {
                    "meta": {
                        "natural_prior": False,
                        "mine_extra_hard_pairs": 1,
                        "mine_ctx_bigram_pairs": 0,
                        "seed": "bad",
                    },
                    "groups": [],
                },
                {
                    "meta": {
                        "natural_prior": False,
                        "mine_extra_hard_pairs": 1,
                        "mine_ctx_bigram_pairs": 0,
                        "seed": 2026,
                    },
                    "groups": ["not_a_dict"],
                },
            ]
            for idx_b, bad_p in enumerate(bad_payloads):
                cache_path.write_bytes(pickle.dumps(bad_p, protocol=pickle.HIGHEST_PROTOCOL))
                res_b = rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / f"cache_bad_meta_{idx_b}",
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=False,
                    mine_extra_hard_pairs=1,
                    stage_b_groups_cache=cache_path,
                    eval_exclude_json=eval_v2_mini,
                    eval_exclude_json_extra=[eval_v3_mini],
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
                self.assertNotEqual(res_b["stage_b_extra_mined"], 999)
                fixed = pickle.loads(cache_path.read_bytes())
                self.assertIs(type(fixed["meta"]["mine_extra_hard_pairs"]), int)
                self.assertEqual(fixed["meta"]["mine_extra_hard_pairs"], 1)
                self.assertIs(type(fixed["meta"]["seed"]), int)
                self.assertEqual(fixed["meta"]["seed"], 2026)

    def test_natural_prior_retention_and_uniform_bucket_weights(self) -> None:
        import pickle

        import torch
        import torch.nn.functional as F

        # 1. Verify _mine_extra_disjoint_hard_groups keeps more easy pools under natural_prior=True
        m_nat = rerank_mod._mine_extra_disjoint_hard_groups(
            PROD_DIR,
            target_count=40,
            exclude_texts=set(),
            forb_index=None,
            is_leaked_fn=None,
            seed=2026,
            natural_prior=True,
        )
        m_amp = rerank_mod._mine_extra_disjoint_hard_groups(
            PROD_DIR,
            target_count=40,
            exclude_texts=set(),
            forb_index=None,
            is_leaked_fn=None,
            seed=2026,
            natural_prior=False,
        )
        easy_nat = sum(1 for g in m_nat if not g.is_hard_negative)
        easy_amp = sum(1 for g in m_amp if not g.is_hard_negative)
        self.assertEqual(len(m_nat), 40)
        self.assertEqual(len(m_amp), 40)
        self.assertGreater(easy_nat, easy_amp)

        # 2. Verify Stage B joint_listwise uses uniform weight 1.0 under natural_prior=True
        # and amplified weights (2.0 / 1.5) under natural_prior=False, by comparing exact epoch-1 loss.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=2)
            groups_2 = [
                {
                    "sample_id": "g_hard",
                    "query_key": "aa",
                    "target_text": "今天",
                    "bucket": "ambiguous_hard",
                    "candidates": [
                        {"text": "今天", "is_full_coverage": True, "first_pass_score": -1.0, "label": 1},
                        {"text": "明天", "is_full_coverage": True, "first_pass_score": -0.5, "label": 0},
                    ],
                    "context_prev": "",
                    "is_hard_negative": True,
                },
                {
                    "sample_id": "g_easy",
                    "query_key": "bb",
                    "target_text": "我们",
                    "bucket": "colloquial_short",
                    "candidates": [
                        {"text": "我们", "is_full_coverage": True, "first_pass_score": -0.2, "label": 1},
                        {"text": "他们", "is_full_coverage": True, "first_pass_score": -1.8, "label": 0},
                    ],
                    "context_prev": "",
                    "is_hard_negative": False,
                },
            ]

            losses = {}
            for nat in (True, False):
                cache_p = tmp_p / f"w_cache_{nat}.pkl"
                cache_p.write_bytes(
                    pickle.dumps(
                        {
                            "meta": {
                                "natural_prior": nat,
                                "mine_extra_hard_pairs": 0,
                                "mine_ctx_bigram_pairs": 0,
                                "seed": 2026,
                                "stage_b_filtered_leaked": 0,
                                "stage_b_extra_mined": 0,
                                "stage_b_ctx_bigram_mined": 0,
                            },
                            "groups": groups_2,
                        },
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                )
                out_d = tmp_p / f"w_out_{nat}"
                _, model = self._run_capturing_model(
                    PROD_DIR,
                    out_d,
                    layers=2,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    freeze_backbone=True,
                    calib_init_scale=0.0,
                    natural_prior=nat,
                    stage_b_groups_cache=cache_p,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
                rep = json.loads((out_d / "dev_eval_report.json").read_text(encoding="utf-8"))
                losses[nat] = float(rep["train_epoch_losses"][0])
                _ = model

            # At calib_scale=0.0, calib_len_beta=0.0, neural scores are identically 0.0 -> exact CE!
            ce_hard = float(F.cross_entropy(torch.tensor([[-1.0, -0.5]]), torch.tensor([0])).item())
            ce_easy = float(F.cross_entropy(torch.tensor([[-0.2, -1.8]]), torch.tensor([0])).item())
            expected_nat = (1.0 * ce_hard + 1.0 * ce_easy) / 2.0
            expected_amp = (2.0 * ce_hard + 1.5 * ce_easy) / 3.5
            self.assertAlmostEqual(losses[True], expected_nat, places=5)
            self.assertAlmostEqual(losses[False], expected_amp, places=5)
            self.assertNotAlmostEqual(expected_nat, expected_amp, places=3)

    def test_freeze_backbone_explicit_calib_init_scale_and_notebook_winner_selection(self) -> None:
        import ast

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=2)
            out_d = tmp_p / "b2a_init_015"
            res, _ = self._run_capturing_model(
                PROD_DIR,
                out_d,
                layers=2,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=1,
                lr=3e-4,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                freeze_backbone=True,
                calib_init_scale=0.15,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            rep = json.loads((out_d / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["calib_init_scale"], 0.15)
            self.assertAlmostEqual(res["calib_scale"], rep["calib_scale"], places=12)

        # Verify colab_p4_stage_b2_gpu.ipynb Cell 3 winner selection (eligible, tie-break, fallback)
        nb_path = PIPELINE_DIR / "colab_p4_stage_b2_gpu.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                cleaned = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("!"))
                ast.parse(cleaned, filename=f"cell_{i}")

        cell3_src = "".join(nb["cells"][3]["source"])
        sel_code = cell3_src[
            cell3_src.index("# Winner selection STRICTLY on dev split") : cell3_src.index("print(f'\\n[winner]")
        ]
        variant_names = ("b2a_frozen_calib", "b2b_top2_reg", "b2c_full_reg")

        def _mk_rep(v2_d: float, v2_low_d: float, v3_d: float, sw_d: float):
            return {
                "primary_rust_drop_in": {
                    "variants": {
                        "fp32": {
                            "pure_zh_eval_v2": {
                                "Standard14": {"dev": {"delta_top1": v2_d, "short_word_guard": {"delta_top1": sw_d}}},
                                "LowConflict14": {"dev": {"delta_top1": v2_low_d}},
                            },
                            "contextual_eval_v3": {"Standard14": {"dev": {"delta_top1": v3_d}}},
                        }
                    }
                }
            }

        def _run_sel(reports):
            ns = {"VARIANT_NAMES": variant_names, "reports": reports}
            exec(sel_code, ns)
            return ns["winner"], ns["short_word_guard_eligible"]

        self.assertEqual(
            _run_sel(
                {
                    "b2a_frozen_calib": _mk_rep(0.01, 0.01, 0.01, 0.0),
                    "b2b_top2_reg": _mk_rep(0.015, 0.005, 0.01, -0.005),
                    "b2c_full_reg": _mk_rep(0.05, 0.05, 0.05, -0.0051),
                }
            ),
            ("b2b_top2_reg", True),
        )
        self.assertEqual(
            _run_sel(
                {
                    "b2a_frozen_calib": _mk_rep(0.01, 0.01, 0.02, 0.0),
                    "b2b_top2_reg": _mk_rep(0.02, 0.03, 0.01, 0.0),
                    "b2c_full_reg": _mk_rep(0.015, 0.02, 0.015, 0.0),
                }
            ),
            ("b2b_top2_reg", True),
        )
        self.assertEqual(
            _run_sel(
                {
                    "b2a_frozen_calib": _mk_rep(0.05, 0.05, 0.05, -0.010),
                    "b2b_top2_reg": _mk_rep(0.01, 0.01, 0.01, -0.006),
                    "b2c_full_reg": _mk_rep(0.02, 0.01, 0.01, -0.006),
                }
            ),
            ("b2c_full_reg", False),
        )


class TestP5ContinueDualLayoutAndPosScale(unittest.TestCase):
    _shared_tmp: tempfile.TemporaryDirectory[str] | None = None
    _shared_ckpt_path: Path
    _shared_init_ckpt: dict[str, object]
    _shared_model_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls._shared_tmp = tempfile.TemporaryDirectory()
        tmp_p = Path(cls._shared_tmp.name)
        corpus_file = tmp_p / "corpus_p5_init.txt"
        corpus_file.write_text(
            "\n".join(
                [
                    "今天天气不错适合出门散步",
                    "我们一起讨论技术方案细节",
                    "人工智能发展非常迅速",
                    "系统架构设计需要简洁高效",
                ]
            ),
            encoding="utf-8",
        )
        cls._shared_ckpt_path = tmp_p / "stage_a_init.pt"
        cls._shared_model_dir = tmp_p / "stage_a_init_out"
        rerank_mod.train_and_export_neural_reranker(
            PROD_DIR,
            cls._shared_model_dir,
            model_id="test_p5_init",
            layers=1,
            hidden_dim=64,
            num_heads=2,
            max_context_tokens=32,
            pretrain_corpus_file=corpus_file,
            pretrain_epochs=1,
            epochs=1,
            loss_mode="joint_listwise",
            score_mode="mean_calibrated",
            save_stage_a_ckpt=cls._shared_ckpt_path,
            device="cpu",
            seed=2026,
        )
        cls._shared_init_ckpt = torch.load(str(cls._shared_ckpt_path), map_location="cpu", weights_only=False)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._shared_tmp is not None:
            cls._shared_tmp.cleanup()
            cls._shared_tmp = None

    def _make_mini_stage_a_ckpt(self, _tmp_p: Path, *, layers: int = 1, hidden_dim: int = 64, num_heads: int = 2):
        assert layers == 1 and hidden_dim == 64 and num_heads == 2
        return self._shared_ckpt_path, self._shared_init_ckpt, self._shared_model_dir

    def _run_capturing_model(self, *args, **kwargs):
        captured = {}
        orig_builder = rerank_mod.build_char_causal_lm_reranker

        def _wrapped_builder(*b_args, **b_kwargs):
            m = orig_builder(*b_args, **b_kwargs)
            captured["model"] = m
            return m

        rerank_mod.build_char_causal_lm_reranker = _wrapped_builder
        try:
            res = rerank_mod.train_and_export_neural_reranker(*args, **kwargs)
        finally:
            rerank_mod.build_char_causal_lm_reranker = orig_builder
        return res, captured["model"]

    def test_continue_stage_a_validation_and_execution(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, init_ckpt, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=1)
            cont_corpus = tmp_p / "corpus_p5_cont.txt"
            cont_corpus.write_text(
                "\n".join(
                    [
                        "这是一个全新的中文预训练句子用于继续训练",
                        "双拼输入法在手机端需要极低延迟",
                        "包含绝密禁词甲的泄漏句子必须被单遍过滤",
                        "模型校准参数应该保持非负并且稳定",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            eval_mini = tmp_p / "eval_v2_mini.json"
            eval_mini.write_text(
                json.dumps(
                    {
                        "splits": {
                            "dev": [{"text": "绝密禁词甲", "is_en_whitelist": False}],
                            "final_eval": [],
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Validation errors
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_no_ckpt",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    continue_stage_a=True,
                    pretrain_corpus_file=cont_corpus,
                    pretrain_epochs=1,
                    epochs=1,
                    device="cpu",
                )
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_no_corpus",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    load_stage_a_ckpt=ckpt_path,
                    continue_stage_a=True,
                    pretrain_epochs=1,
                    epochs=1,
                    device="cpu",
                )
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_zero_ep",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    load_stage_a_ckpt=ckpt_path,
                    continue_stage_a=True,
                    pretrain_corpus_file=cont_corpus,
                    pretrain_epochs=0,
                    epochs=1,
                    device="cpu",
                )
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_ctx_mismatch",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=64,
                    load_stage_a_ckpt=ckpt_path,
                    continue_stage_a=True,
                    pretrain_corpus_file=cont_corpus,
                    pretrain_epochs=1,
                    epochs=0,
                    device="cpu",
                )
            all_leaked_corpus = tmp_p / "corpus_all_leaked.txt"
            all_leaked_corpus.write_text("包含绝密禁词甲的唯一句子\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_all_leaked",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    load_stage_a_ckpt=ckpt_path,
                    continue_stage_a=True,
                    pretrain_corpus_file=all_leaked_corpus,
                    pretrain_epochs=1,
                    eval_exclude_json=eval_mini,
                    epochs=0,
                    device="cpu",
                )

            # Run 1 epoch continued Stage A + save updated ckpt
            updated_ckpt_path = tmp_p / "stage_a_2m.pt"
            out_cont = tmp_p / "cont_run"
            res = rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                out_cont,
                model_id="test_p5_cont",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                load_stage_a_ckpt=ckpt_path,
                continue_stage_a=True,
                pretrain_corpus_file=cont_corpus,
                pretrain_epochs=1,
                save_stage_a_ckpt=updated_ckpt_path,
                eval_exclude_json=eval_mini,
                epochs=1,
                lr=1e-3,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                device="cpu",
                seed=2026,
            )
            self.assertTrue(updated_ckpt_path.is_file())
            updated_ckpt = torch.load(str(updated_ckpt_path), map_location="cpu", weights_only=False)
            self.assertEqual(updated_ckpt["vocab"]["tokens"], init_ckpt["vocab"]["tokens"])
            self.assertEqual(len(updated_ckpt["pretrain_epoch_losses"]), len(init_ckpt["pretrain_epoch_losses"]) + 1)
            # Backbone weights must have changed during continued Stage A
            self.assertTrue(
                any(
                    not torch.equal(init_ckpt["state_dict"][k], updated_ckpt["state_dict"][k])
                    for k in init_ckpt["state_dict"]
                    if not k.startswith("calib_")
                )
            )
            dev_rep = json.loads((out_cont / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertTrue(dev_rep["continue_stage_a"])
            self.assertTrue(res["continue_stage_a"])
            self.assertEqual(dev_rep["pretrain_epochs"], 1)
            self.assertEqual(dev_rep["pretrain_sentence_count"], 3)
            self.assertTrue(str(dev_rep["pretrain_source"]).startswith("checkpoint:"))
            self.assertIn(f"+file:{cont_corpus}", str(dev_rep["pretrain_source"]))
            self.assertEqual(dev_rep["pretrain_epoch_losses"], updated_ckpt["pretrain_epoch_losses"])
            self.assertEqual(res["pretrain_epoch_losses"], updated_ckpt["pretrain_epoch_losses"])
            self.assertEqual(dev_rep["mine_layouts"], ["Standard14"])
            self.assertEqual(res["mine_layouts"], ["Standard14"])
            self.assertFalse(dev_rep["calib_positive_scale"])
            self.assertFalse(res["calib_positive_scale"])

    def test_mine_layouts_dual_mining_and_cache_compat(self) -> None:
        import pickle

        # Validation errors on _normalize_mine_layouts
        for bad_layouts in ("", "Standard14,", "Unknown14", "Standard14,Standard14", ("Standard14", "Standard14"), [], [123]):
            with self.assertRaises(ValueError):
                rerank_mod._normalize_mine_layouts(bad_layouts)

        # Spy on rerank_mod's loaded funnel module to verify BOTH layouts are mined evenly
        seen_hard_layouts: list[str] = []
        funnel_ref = rerank_mod._load_funnel_module()
        orig_sim = funnel_ref.simulate_touch_sequence

        def _spy_sim(layout_id, code, rng, cfg):
            seen_hard_layouts.append(layout_id)
            return orig_sim(layout_id, code, rng, cfg)

        funnel_ref.simulate_touch_sequence = _spy_sim
        try:
            hard_groups = rerank_mod._mine_extra_disjoint_hard_groups(
                PROD_DIR,
                target_count=10,
                exclude_texts=set(),
                forb_index=None,
                is_leaked_fn=None,
                seed=2026,
                natural_prior=True,
                layouts=("Standard14", "LowConflict14"),
                lex_max_rank=5000,
            )
            self.assertEqual(len(hard_groups), 10)
            self.assertIn("Standard14", seen_hard_layouts)
            self.assertIn("LowConflict14", seen_hard_layouts)
            self.assertEqual(seen_hard_layouts.count("Standard14"), 5)
            self.assertEqual(seen_hard_layouts.count("LowConflict14"), 5)

            seen_hard_layouts.clear()
            with self.assertRaises(ValueError):
                rerank_mod._mine_extra_disjoint_hard_groups(
                    PROD_DIR,
                    target_count=10,
                    exclude_texts=set(),
                    forb_index=None,
                    is_leaked_fn=None,
                    seed=2026,
                    lex_max_rank=-1,
                )
            empty_by_rank = rerank_mod._mine_extra_disjoint_hard_groups(
                PROD_DIR,
                target_count=10,
                exclude_texts=set(),
                forb_index=None,
                is_leaked_fn=None,
                seed=2026,
                lex_max_rank=200,
            )
            self.assertEqual(empty_by_rank, [])

            seen_hard_layouts.clear()
            ctx_groups = rerank_mod._mine_extra_disjoint_ctx_bigram_groups(
                PROD_DIR,
                target_count=8,
                exclude_texts=set(),
                exclude_collocs=set(),
                forb_index=None,
                is_leaked_fn=None,
                seed=2026,
                layouts=("Standard14", "LowConflict14"),
            )
            self.assertGreaterEqual(len(ctx_groups), 2)
            self.assertIn("Standard14", seen_hard_layouts)
            self.assertIn("LowConflict14", seen_hard_layouts)
        finally:
            funnel_ref.simulate_touch_sequence = orig_sim

        # Legacy cache without mine_layouts hits for ("Standard14",), rebuilds for dual-layout
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, _, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=1)
            cache_path = tmp_p / "legacy_cache.pkl"
            legacy_payload = {
                "meta": {
                    "natural_prior": True,
                    "mine_extra_hard_pairs": 4,
                    "mine_ctx_bigram_pairs": 0,
                    "seed": 2026,
                    "stage_b_filtered_leaked": 0,
                    "stage_b_extra_mined": 4,
                    "stage_b_ctx_bigram_mined": 0,
                },
                "groups": [
                    {
                        "sample_id": "legacy_1",
                        "query_key": "aa",
                        "target_text": "今天",
                        "bucket": "colloquial_short",
                        "candidates": [
                            {"text": "今天", "is_full_coverage": True, "first_pass_score": -1.0, "label": 1},
                            {"text": "明天", "is_full_coverage": True, "first_pass_score": -1.5, "label": 0},
                        ],
                        "context_prev": "",
                        "is_hard_negative": False,
                    }
                ],
            }
            cache_path.write_bytes(pickle.dumps(legacy_payload, protocol=pickle.HIGHEST_PROTOCOL))

            orig_miner = rerank_mod._mine_extra_disjoint_hard_groups

            def _fail_if_mined(*_a, **_kw):
                raise AssertionError("Legacy cache must hit for Standard14 without re-mining")

            rerank_mod._mine_extra_disjoint_hard_groups = _fail_if_mined
            try:
                res_hit = rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "hit_std14",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=0,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=True,
                    mine_extra_hard_pairs=4,
                    mine_layouts=("Standard14",),
                    stage_b_groups_cache=cache_path,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
            finally:
                rerank_mod._mine_extra_disjoint_hard_groups = orig_miner
            self.assertEqual(res_hit["stage_b_extra_mined"], 4)
            self.assertEqual(res_hit["mine_layouts"], ["Standard14"])

            # Requesting dual layout MUST rebuild cache and persist mine_layouts
            res_dual = rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                tmp_p / "rebuild_dual",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=0,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                natural_prior=True,
                mine_extra_hard_pairs=4,
                mine_layouts="Standard14,LowConflict14",
                stage_b_groups_cache=cache_path,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            rebuilt = pickle.loads(cache_path.read_bytes())
            self.assertEqual(rebuilt["meta"]["mine_layouts"], ["Standard14", "LowConflict14"])
            self.assertEqual(res_dual["mine_layouts"], ["Standard14", "LowConflict14"])
            dev_rep_dual = json.loads((tmp_p / "rebuild_dual" / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertEqual(dev_rep_dual["mine_layouts"], ["Standard14", "LowConflict14"])

            # Reversed order must rebuild cleanly
            rerank_mod.train_and_export_neural_reranker(
                PROD_DIR,
                tmp_p / "rebuild_rev",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=0,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                natural_prior=True,
                mine_extra_hard_pairs=4,
                mine_layouts=("LowConflict14", "Standard14"),
                stage_b_groups_cache=cache_path,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            rebuilt_rev = pickle.loads(cache_path.read_bytes())
            self.assertEqual(rebuilt_rev["meta"]["mine_layouts"], ["LowConflict14", "Standard14"])

            # Malformed meta["mine_layouts"] entries must rebuild cleanly
            for bad_ml in (None, "Standard14", [123]):
                bad_payload = {
                    "meta": {
                        "natural_prior": True,
                        "mine_extra_hard_pairs": 0,
                        "mine_ctx_bigram_pairs": 0,
                        "mine_layouts": bad_ml,
                        "seed": 2026,
                        "stage_b_filtered_leaked": 0,
                        "stage_b_extra_mined": 0,
                        "stage_b_ctx_bigram_mined": 0,
                    },
                    "groups": legacy_payload["groups"],
                }
                cache_path.write_bytes(pickle.dumps(bad_payload, protocol=pickle.HIGHEST_PROTOCOL))
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "rebuild_bad_ml",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=0,
                    loss_mode="joint_listwise",
                    score_mode="mean_calibrated",
                    natural_prior=True,
                    mine_extra_hard_pairs=0,
                    mine_layouts=("Standard14",),
                    stage_b_groups_cache=cache_path,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
                rebuilt_bad = pickle.loads(cache_path.read_bytes())
                self.assertEqual(rebuilt_bad["meta"]["mine_layouts"], ["Standard14"])
                self.assertNotEqual(rebuilt_bad["groups"][0]["sample_id"], "legacy_1")

    def test_calib_positive_scale_clamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ckpt_path, _, _ = self._make_mini_stage_a_ckpt(tmp_p, layers=1)

            # Invalid score_mode raises ValueError
            with self.assertRaises(ValueError):
                rerank_mod.train_and_export_neural_reranker(
                    PROD_DIR,
                    tmp_p / "bad_pos_scale",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    loss_mode="joint_listwise",
                    score_mode="sum",
                    calib_positive_scale=True,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                )

            # Negative calib_init_scale with epochs=0 must clamp to exactly 0.0
            res_ep0, model_ep0 = self._run_capturing_model(
                PROD_DIR,
                tmp_p / "pos_scale_ep0",
                layers=1,
                hidden_dim=64,
                num_heads=2,
                max_context_tokens=32,
                epochs=0,
                loss_mode="joint_listwise",
                score_mode="mean_calibrated",
                calib_init_scale=-0.25,
                calib_positive_scale=True,
                load_stage_a_ckpt=ckpt_path,
                device="cpu",
                seed=2026,
            )
            self.assertEqual(float(model_ep0.calib_scale.item()), 0.0)
            self.assertEqual(res_ep0["calib_scale"], 0.0)
            self.assertTrue(res_ep0["calib_positive_scale"])
            rep_ep0 = json.loads((tmp_p / "pos_scale_ep0" / "dev_eval_report.json").read_text(encoding="utf-8"))
            self.assertTrue(rep_ep0["calib_positive_scale"])

            # Post-step clamp keeps calib_scale >= 0.0 during optimization (freeze_backbone, unfrozen, legacy_pairwise)
            for label, loss_m, freeze_flag in (
                ("frozen", "joint_listwise", True),
                ("unfrozen", "joint_listwise", False),
                ("legacy_pairwise", "legacy_pairwise", False),
            ):
                res_opt, model_opt = self._run_capturing_model(
                    PROD_DIR,
                    tmp_p / f"pos_scale_{label}",
                    layers=1,
                    hidden_dim=64,
                    num_heads=2,
                    max_context_tokens=32,
                    epochs=1,
                    lr=0.5,
                    ft_lr=0.5,
                    loss_mode=loss_m,
                    score_mode="mean_calibrated",
                    freeze_backbone=freeze_flag,
                    calib_init_scale=-0.10,
                    calib_positive_scale=True,
                    load_stage_a_ckpt=ckpt_path,
                    device="cpu",
                    seed=2026,
                )
                self.assertGreaterEqual(float(model_opt.calib_scale.item()), 0.0)
                self.assertGreaterEqual(float(res_opt["calib_scale"]), 0.0)

    def test_p4_eval_skip_iso_short_only_eval_and_p5_notebook(self) -> None:
        import ast

        # 1. Verify p4_eval_and_gate.py emits skip_iso_short_only_eval with exact schema
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            _, _, model_dir = self._make_mini_stage_a_ckpt(tmp_p, layers=1)
            splits_v2 = {
                "dev": [
                    {"text": "今天", "code": "jptm", "bucket": "colloquial_short", "prev_word": "", "is_en_whitelist": False, "is_short_word": True}
                ],
                "final_eval": [
                    {"text": "我们", "code": "womn", "bucket": "colloquial_short", "prev_word": "", "is_en_whitelist": False, "is_short_word": True}
                ],
            }
            splits_v3 = {
                "dev": [
                    {"text": "方案", "code": "fhaj", "bucket": "ctx_bigram_short", "prev_word": "设计", "is_en_whitelist": False, "is_short_word": True}
                ],
                "final_eval": [
                    {"text": "问题", "code": "wnti", "bucket": "ctx_bigram_short", "prev_word": "解决", "is_en_whitelist": False, "is_short_word": True}
                ],
            }
            ev2_path = tmp_p / "ev2.json"
            ev3_path = tmp_p / "ev3.json"
            for p, sp in ((ev2_path, splits_v2), (ev3_path, splits_v3)):
                canonical = json.dumps(sp["final_eval"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
                p.write_text(
                    json.dumps(
                        {
                            "splits": sp,
                            "frozen_test_sha256": hashlib.sha256(canonical).hexdigest(),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            out_json = tmp_p / "p5_gate.json"
            orig_argv = sys.argv
            sys.argv = [
                "p4_eval_and_gate.py",
                "--model-dir",
                str(model_dir),
                "--prod-dir",
                str(PROD_DIR),
                "--eval-v2",
                str(ev2_path),
                "--eval-v3",
                str(ev3_path),
                "--out-json",
                str(out_json),
            ]
            try:
                rc = p4_eval.main()
            finally:
                sys.argv = orig_argv
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["primary_rust_drop_in"]["tau_l1"], 999.0)
            self.assertFalse(rep["primary_rust_drop_in"]["skip_iso_short"])
            skip_only = rep["secondary_ablation_l1_gate"]["skip_iso_short_only_eval"]
            self.assertEqual(skip_only["tau_l1"], 999.0)
            self.assertTrue(skip_only["skip_iso_short"])
            self.assertTrue(skip_only["requires_rust_gate_support"])
            for cal_name in ("pure_zh_eval_v2", "combined_eval_v2", "contextual_eval_v3"):
                self.assertIn(cal_name, skip_only["evaluated"])
                for lay in ("Standard14", "LowConflict14"):
                    for sp in ("dev", "final_eval"):
                        self.assertIn(sp, skip_only["evaluated"][cal_name][lay])
                        self.assertEqual(skip_only["evaluated"][cal_name][lay][sp]["tau_l1"], 999.0)
                        self.assertTrue(skip_only["evaluated"][cal_name][lay][sp]["skip_iso_short"])

        # 2. Verify colab_p5_2m_b2b_gpu.ipynb structure, syntax, and Cell 4 winner selection
        nb_path = PIPELINE_DIR / "colab_p5_2m_b2b_gpu.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 4)
        for i, cell in enumerate(code_cells, start=1):
            src = "".join(cell["source"])
            self.assertIn("run_live", src)
            self.assertIn("PYTHONUNBUFFERED", src)
            cleaned = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("!"))
            ast.parse(cleaned, filename=f"p5_cell_{i}")

        cell3_src = "".join(code_cells[2]["source"])
        for flag in (
            "--natural-prior",
            "--mine-layouts",
            "Standard14,LowConflict14",
            "--mine-extra-hard-pairs",
            "5000",
            "--mine-ctx-bigram-pairs",
            "4000",
            "--calib-positive-scale",
            "--continue-stage-a",
            "p5a_top2_reg",
            "p5b_top2_gentle",
            "p5c_full_gentle",
        ):
            self.assertIn(flag, cell3_src)

        cell4_src = "".join(code_cells[3]["source"])
        sel_code = cell4_src[
            cell4_src.index("# Winner selection STRICTLY on dev split") : cell4_src.index("print(f'\\n[winner]")
        ]
        variant_names = ("p5a_top2_reg", "p5b_top2_gentle", "p5c_full_gentle")

        def _mk_rep(v2_d: float, v2_low_d: float, v3_d: float, sw_d: float):
            return {
                "primary_rust_drop_in": {
                    "variants": {
                        "fp32": {
                            "pure_zh_eval_v2": {
                                "Standard14": {"dev": {"delta_top1": v2_d, "short_word_guard": {"delta_top1": sw_d}}},
                                "LowConflict14": {"dev": {"delta_top1": v2_low_d}},
                            },
                            "contextual_eval_v3": {"Standard14": {"dev": {"delta_top1": v3_d}}},
                        }
                    }
                }
            }

        def _run_sel(reports):
            ns = {"VARIANT_NAMES": variant_names, "reports": reports}
            exec(sel_code, ns)
            return ns["winner"], ns["short_word_guard_eligible"]

        self.assertEqual(
            _run_sel(
                {
                    "p5a_top2_reg": _mk_rep(0.01, 0.01, 0.01, 0.0),
                    "p5b_top2_gentle": _mk_rep(0.015, 0.005, 0.01, -0.005),
                    "p5c_full_gentle": _mk_rep(0.05, 0.05, 0.05, -0.0051),
                }
            ),
            ("p5b_top2_gentle", True),
        )
        self.assertEqual(
            _run_sel(
                {
                    "p5a_top2_reg": _mk_rep(0.05, 0.05, 0.05, -0.010),
                    "p5b_top2_gentle": _mk_rep(0.01, 0.01, 0.01, -0.006),
                    "p5c_full_gentle": _mk_rep(0.02, 0.01, 0.01, -0.006),
                }
            ),
            ("p5c_full_gentle", False),
        )


if __name__ == "__main__":
    unittest.main()
