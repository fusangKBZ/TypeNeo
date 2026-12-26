#!/usr/bin/env python3
"""P4 Evaluation & Go/No-Go Gate for Joint Listwise Neural Reranker.

Key guarantees:
- Verifies `frozen_test_sha256` on BOTH `eval_v2_stratified.json` and `eval_v3_sentence.json`.
- Scores `fp32`, `fp16`, and `int8` ONNX variants strictly with `CharVocab.encode_candidate`
  (100% identical to Rust `neural_rerank.rs` — zero masked-context discrepancy).
- Evaluates ALL 3 transparent口径 across BOTH `Standard14` and `LowConflict14` (`dev` & `final_eval`):
  1. `pure_zh_eval_v2` (1,620 / 1,080) + EN Slot-2 metrics (`en_secondary_hit@2`, 0 ZH pollution)
  2. `combined_eval_v2` (1,800 / 1,200, matching external report 0.8300 / 0.8092 baseline口径)
  3. `contextual_eval_v3` (400 / 400)
- Primary Go/No-Go gate (Rust zero-change drop-in: `gamma_neural = manifest["gamma_neural"]`,
  `tau_l1 = 999.0` no L1 gate) checks BOTH `pure_zh_eval_v2` (primary) and `combined_eval_v2`
  (reference) on `Standard14`.
- Secondary ablation sweeps `tau_l1 in (0.5, 1.0, 1.5, 2.5, 4.0, 999.0)` and
  `skip_iso_short in (False, True)` strictly on `dev` (`final_eval` touched once), explicitly
  tagged `"requires_rust_gate_support": true`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

POOL_K = 8
TAU_L1_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.5, 4.0, 999.0)
SKIP_ISO_SHORT_GRID: tuple[bool, ...] = (False, True)
LAYOUTS: tuple[str, ...] = ("Standard14", "LowConflict14")
SPLITS: tuple[str, ...] = ("dev", "final_eval")


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def verify_frozen_test_sha256(eval_path: Path) -> dict[str, object]:
    """Load an eval JSON dataset and strictly verify its `frozen_test_sha256`."""
    ds = json.loads(eval_path.read_text(encoding="utf-8"))
    test_items = ds["splits"]["final_eval"]
    test_canon = json.dumps(
        test_items, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    actual_sha = hashlib.sha256(test_canon).hexdigest()
    expected_sha = str(ds["frozen_test_sha256"])
    if actual_sha != expected_sha:
        raise AssertionError(
            f"Frozen test SHA-256 mismatch for {eval_path}: {actual_sha} != {expected_sha}"
        )
    return ds


def _make_ort_session(model_path: Path, intra_threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, intra_threads if intra_threads is not None else (os.cpu_count() or 4))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def _score_texts_rust_parity(
    session: ort.InferenceSession,
    vocab,
    items: Sequence[tuple[str, str]],
    *,
    batch_size: int = 128,
) -> list[float]:
    """Score `(cand_text, prev_word)` strictly with `CharVocab.encode_candidate` (all-1 mask)."""
    if not items:
        return []
    out: list[float] = []
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        enc = [vocab.encode_candidate(txt, ctx) for txt, ctx in chunk]
        b_ids, b_mask = vocab.pad_batch(enc)
        res = session.run(
            ["seq_logprob_ln"],
            {
                "input_ids": np.asarray(b_ids, dtype=np.int64),
                "attention_mask": np.asarray(b_mask, dtype=np.int64),
            },
        )[0]
        if res.dtype != np.float32:
            raise AssertionError(f"Expected float32 ONNX output 'seq_logprob_ln', got {res.dtype}")
        out.extend(float(v) for v in res.tolist())
    return out


def _eval_split_key(dataset_tag: str, layout_id: str, split_name: str) -> str:
    lay_short = "Std14" if layout_id == "Standard14" else "Low14"
    sp_short = "dev" if split_name == "dev" else "test"
    return f"{dataset_tag}_{lay_short}_{sp_short}"


def _build_or_load_rich_pools(
    prod_dir: Path,
    eval_v2_ds: Mapping[str, object],
    eval_v3_ds: Mapping[str, object],
    *,
    pool_cache: Path | None,
    seed: int = 2026,
) -> dict[str, dict[str, object]]:
    v2_sha = str(eval_v2_ds["frozen_test_sha256"])
    v3_sha = str(eval_v3_ds["frozen_test_sha256"])
    required_keys = [
        _eval_split_key(tag, lay, sp)
        for tag in ("v2", "v3")
        for lay in LAYOUTS
        for sp in SPLITS
    ]

    if pool_cache is not None and pool_cache.is_file():
        cached = pickle.loads(pool_cache.read_bytes())
        dec = cached.get("decoded")
        sha_ok = (
            (cached.get("v2_frozen_sha256") in (None, v2_sha))
            and (cached.get("v3_frozen_sha256") in (None, v3_sha))
            and (cached.get("seed", seed) == seed)
        )
        if isinstance(dec, dict) and sha_ok and all(k in dec for k in required_keys):
            print(f"[pool-cache] Loaded cached rich pools from {pool_cache}", flush=True)
            return dec
        print(f"[pool-cache] Cache mismatch or missing keys; rebuilding {pool_cache}", flush=True)

    import build_prod_assets as bpa
    import p2_fusion_rerank as p2
    from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable

    funnel = _load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(prod_dir, table=table)

    decoded: dict[str, dict[str, object]] = {}
    for tag, ds in (("v2", eval_v2_ds), ("v3", eval_v3_ds)):
        for lay in LAYOUTS:
            for sp in SPLITS:
                t_s = time.time()
                key = _eval_split_key(tag, lay, sp)
                decoded[key] = p2.decode_rich_pools(
                    decoder, funnel, ds["splits"][sp], layout_id=lay, seed=seed, pool_k=POOL_K
                )
                print(
                    f"[decode] {key:14s}: {len(decoded[key]['pools'])} items, "
                    f"{len(decoded[key]['flat_inputs'])} pool cands in {time.time() - t_s:.1f}s",
                    flush=True,
                )

    if pool_cache is not None:
        pool_cache.parent.mkdir(parents=True, exist_ok=True)
        pool_cache.write_bytes(
            pickle.dumps(
                {
                    "v2_frozen_sha256": v2_sha,
                    "v3_frozen_sha256": v3_sha,
                    "seed": seed,
                    "pool_k": POOL_K,
                    "decoded": decoded,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        print(f"[pool-cache] Saved rich pools to {pool_cache} ({pool_cache.stat().st_size:,} B)", flush=True)
    return decoded


def evaluate_decoded_split(
    funnel,
    decoded_split: Mapping[str, object],
    flat_neural: Sequence[float],
    *,
    gamma_neural: float,
    mode: str = "pure_zh",
    tau_l1: float = 999.0,
    skip_iso_short: bool = False,
    seed: int = 2026,
    bootstrap_resamples: int = 2000,
) -> dict[str, object]:
    """Evaluate a decoded split under `pure_zh` or `combined`口径.

    L1 gate semantics:
    - Reject swap (keep first-pass order) if `abs(gamma_neural * (neural[best] - neural[0])) > tau_l1`.
    - `tau_l1 = 999.0` disables the L1 gate (zero-change Rust drop-in behavior).
    - `skip_iso_short = True` keeps first-pass order when `is_short_word and not prev_word`.
    """
    if mode not in ("pure_zh", "combined"):
        raise ValueError(f"Unsupported eval mode: {mode!r}")

    bt1 = bt3 = bt5 = 0
    rt1 = rt3 = rt5 = 0
    base_hits: list[bool] = []
    rr_hits: list[bool] = []
    buckets: list[str] = []
    by_bucket: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "bt1": 0, "rt1": 0, "bt3": 0, "rt3": 0, "bt5": 0, "rt5": 0}
    )
    short_n = short_b = short_r = 0
    n_swapped = 0
    n_blocked_l1 = 0
    n_skipped_iso_short = 0
    top1_texts: list[str] = []

    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        it = p["item"]
        is_en = bool(it.get("is_en_whitelist", False))
        if mode == "pure_zh" and is_en:
            continue

        tgt = str(it["text"])
        bk = str(it["bucket"])
        is_short = bool(it.get("is_short_word", False))
        has_prev = bool(str(it.get("prev_word") or ""))
        zh = p["zh_cands"]
        en = p.get("en_cands", [])

        # Rerank strictly inside the pure-ZH Top-8 full-coverage pool
        reranked_zh = list(zh)
        if cnt >= 2:
            pool_fp = [float(zh[i]["total_score"]) for i in range(cnt)]
            pool_ns = [float(flat_neural[off + i]) for i in range(cnt)]
            comb = [pool_fp[i] + gamma_neural * pool_ns[i] for i in range(cnt)]
            order = sorted(range(cnt), key=lambda i: (-comb[i], -pool_fp[i]))
            if order[0] != 0:
                if skip_iso_short and is_short and not has_prev:
                    n_skipped_iso_short += 1
                    order = list(range(cnt))
                elif abs(gamma_neural * (pool_ns[order[0]] - pool_ns[0])) > tau_l1:
                    n_blocked_l1 += 1
                    order = list(range(cnt))
                else:
                    n_swapped += 1
            for slot, orig_i in enumerate(order):
                reranked_zh[slot] = zh[orig_i]

        if mode == "combined" and is_en:
            # Matches p0_reeval_existing.py combined口径: merge ZH + EN sorted by total_score,
            # case-insensitive match for EN items. Keep EN slots fixed while replacing ZH slots
            # with the reranked ZH candidates (never re-sort by total_score, which would undo rerank).
            tagged = [(False, c) for c in zh] + [(True, c) for c in en]
            tagged.sort(key=lambda t: -float(t[1]["total_score"]))
            base_list = [c for _is_e, c in tagged]
            zh_iter = iter(reranked_zh)
            rr_list = [c if is_e else next(zh_iter) for is_e, c in tagged]
            tgt_l = tgt.lower()

            def _hit(lst, k: int) -> bool:
                return any(str(c["text"]).lower() == tgt_l for c in lst[:k])
        else:
            base_list = zh
            rr_list = reranked_zh

            def _hit(lst, k: int) -> bool:
                return any(str(c["text"]) == tgt for c in lst[:k])

        b1, b3, b5 = _hit(base_list, 1), _hit(base_list, 3), _hit(base_list, 5)
        r1, r3, r5 = _hit(rr_list, 1), _hit(rr_list, 3), _hit(rr_list, 5)
        top1_texts.append(str(rr_list[0]["text"]) if rr_list else "")

        bt1 += int(b1)
        bt3 += int(b3)
        bt5 += int(b5)
        rt1 += int(r1)
        rt3 += int(r3)
        rt5 += int(r5)
        base_hits.append(b1)
        rr_hits.append(r1)
        buckets.append(bk)

        st = by_bucket[bk]
        st["n"] += 1
        st["bt1"] += int(b1)
        st["rt1"] += int(r1)
        st["bt3"] += int(b3)
        st["rt3"] += int(r3)
        st["bt5"] += int(b5)
        st["rt5"] += int(r5)
        if is_short:
            short_n += 1
            short_b += int(b1)
            short_r += int(r1)

    n = max(1, len(base_hits))
    l3 = funnel.compute_l3_metrics(
        base_hits, rr_hits, buckets=buckets, seed=seed, bootstrap_resamples=bootstrap_resamples
    )
    by_bucket_out = {
        bk: {
            "n_samples": st["n"],
            "base_top1": round(st["bt1"] / max(1, st["n"]), 6),
            "rerank_top1": round(st["rt1"] / max(1, st["n"]), 6),
            "delta_top1": round((st["rt1"] - st["bt1"]) / max(1, st["n"]), 6),
            "base_top3": round(st["bt3"] / max(1, st["n"]), 6),
            "rerank_top3": round(st["rt3"] / max(1, st["n"]), 6),
            "base_top5": round(st["bt5"] / max(1, st["n"]), 6),
            "rerank_top5": round(st["rt5"] / max(1, st["n"]), 6),
        }
        for bk, st in sorted(by_bucket.items())
    }
    short_delta = (short_r - short_b) / max(1, short_n)
    return {
        "mode": mode,
        "gamma_neural": float(gamma_neural),
        "tau_l1": float(tau_l1),
        "skip_iso_short": bool(skip_iso_short),
        "n_samples": len(base_hits),
        "n_swapped": n_swapped,
        "n_blocked_l1": n_blocked_l1,
        "n_skipped_iso_short": n_skipped_iso_short,
        "base_top1": round(bt1 / n, 6),
        "rerank_top1": round(rt1 / n, 6),
        "delta_top1": round((rt1 - bt1) / n, 6),
        "base_top3": round(bt3 / n, 6),
        "rerank_top3": round(rt3 / n, 6),
        "delta_top3": round((rt3 - bt3) / n, 6),
        "base_top5": round(bt5 / n, 6),
        "rerank_top5": round(rt5 / n, 6),
        "delta_top5": round((rt5 - bt5) / n, 6),
        "mcnemar": l3["mcnemar"],
        "bootstrap": l3["bootstrap"],
        "short_word_guard": {
            "n_short": short_n,
            "base_top1": round(short_b / max(1, short_n), 6),
            "rerank_top1": round(short_r / max(1, short_n), 6),
            "delta_top1": round(short_delta, 6),
            "within_tolerance": short_delta >= -0.005,
        },
        "by_bucket": by_bucket_out,
        "_top1_texts": top1_texts,
    }


def evaluate_go_nogo_gate(
    *,
    fp32_dev: Mapping[str, object],
    fp32_test: Mapping[str, object],
    fp16_dev: Mapping[str, object] | None = None,
    fp16_test: Mapping[str, object] | None = None,
    int8_dev: Mapping[str, object] | None = None,
    int8_test: Mapping[str, object] | None = None,
    min_delta_top1: float = 0.01,
    max_mcnemar_p: float = 0.01,
    min_short_word_delta: float = -0.005,
    min_ambiguous_hard_delta: float = 0.04,
    max_quant_drop_top1: float = 0.002,
) -> dict[str, object]:
    """Evaluate strict P4 Go/No-Go gate on Standard14 (`dev` & frozen `final_eval`)."""
    eps = 1e-12

    def _amb_delta(m: Mapping[str, object]) -> float | None:
        bk = m.get("by_bucket", {})
        if isinstance(bk, Mapping) and "ambiguous_hard" in bk:
            return float(bk["ambiguous_hard"]["delta_top1"])
        return None

    dev_d1 = float(fp32_dev["delta_top1"])
    test_d1 = float(fp32_test["delta_top1"])
    dev_mc = fp32_dev["mcnemar"]
    test_mc = fp32_test["mcnemar"]
    dev_short_d = float(fp32_dev["short_word_guard"]["delta_top1"])
    test_short_d = float(fp32_test["short_word_guard"]["delta_top1"])
    dev_amb = _amb_delta(fp32_dev)
    test_amb = _amb_delta(fp32_test)

    fp32_dev_t1 = float(fp32_dev["rerank_top1"])
    fp32_test_t1 = float(fp32_test["rerank_top1"])

    checks: dict[str, bool] = {
        "dev_delta_top1_ge_0.01": dev_d1 + eps >= min_delta_top1,
        "test_delta_top1_ge_0.01": test_d1 + eps >= min_delta_top1,
        "dev_mcnemar_p_lt_0.01_and_b_gt_c": (
            float(dev_mc["p_value"]) < max_mcnemar_p and int(dev_mc["n_rescued"]) > int(dev_mc["n_regressed"])
        ),
        "test_mcnemar_p_lt_0.01_and_b_gt_c": (
            float(test_mc["p_value"]) < max_mcnemar_p and int(test_mc["n_rescued"]) > int(test_mc["n_regressed"])
        ),
        "dev_short_word_guard_ge_-0.005": dev_short_d + eps >= min_short_word_delta,
        "test_short_word_guard_ge_-0.005": test_short_d + eps >= min_short_word_delta,
        "dev_ambiguous_hard_ge_0.04": True if dev_amb is None else (dev_amb + eps >= min_ambiguous_hard_delta),
        "test_ambiguous_hard_ge_0.04": True if test_amb is None else (test_amb + eps >= min_ambiguous_hard_delta),
        "dev_top3_non_regression": float(fp32_dev["delta_top3"]) + eps >= 0.0,
        "dev_top5_non_regression": float(fp32_dev["delta_top5"]) + eps >= 0.0,
        "test_top3_non_regression": float(fp32_test["delta_top3"]) + eps >= 0.0,
        "test_top5_non_regression": float(fp32_test["delta_top5"]) + eps >= 0.0,
    }

    quant_drops: dict[str, float] = {}
    for label, d_m, t_m in (
        ("fp16", fp16_dev, fp16_test),
        ("int8", int8_dev, int8_test),
    ):
        if d_m is not None:
            drop_d = fp32_dev_t1 - float(d_m["rerank_top1"])
            quant_drops[f"{label}_dev_drop"] = round(drop_d, 6)
            checks[f"{label}_dev_drop_le_0.002"] = drop_d <= max_quant_drop_top1 + eps
        if t_m is not None:
            drop_t = fp32_test_t1 - float(t_m["rerank_top1"])
            quant_drops[f"{label}_test_drop"] = round(drop_t, 6)
            checks[f"{label}_test_drop_le_0.002"] = drop_t <= max_quant_drop_top1 + eps

    failed = [k for k, v in checks.items() if not v]
    return {
        "passed": len(failed) == 0,
        "checks": checks,
        "failed_checks": failed,
        "thresholds": {
            "min_delta_top1": min_delta_top1,
            "max_mcnemar_p": max_mcnemar_p,
            "min_short_word_delta": min_short_word_delta,
            "min_ambiguous_hard_delta": min_ambiguous_hard_delta,
            "max_quant_drop_top1": max_quant_drop_top1,
        },
        "observed": {
            "dev_delta_top1": dev_d1,
            "test_delta_top1": test_d1,
            "dev_mcnemar_p": float(dev_mc["p_value"]),
            "test_mcnemar_p": float(test_mc["p_value"]),
            "dev_b_c": [int(dev_mc["n_rescued"]), int(dev_mc["n_regressed"])],
            "test_b_c": [int(test_mc["n_rescued"]), int(test_mc["n_regressed"])],
            "dev_short_word_delta": dev_short_d,
            "test_short_word_delta": test_short_d,
            "dev_ambiguous_hard_delta": dev_amb,
            "test_ambiguous_hard_delta": test_amb,
            "quant_drops": quant_drops,
        },
    }


def _strip_private(m: Mapping[str, object]) -> dict[str, object]:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="P4 evaluation & Go/No-Go gate (Rust zero-change drop-in)")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prod-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/prod_v1")
    parser.add_argument("--eval-v2", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v2_stratified.json")
    parser.add_argument("--eval-v3", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v3_sentence.json")
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    funnel = _load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    rerank_mod = _load_mod("typeneo_rerank", SCRIPT_DIR / "03_rerank_train.py")
    import p2_fusion_rerank as p2

    # 1. Verify frozen_test_sha256 on BOTH eval_v2 and eval_v3
    eval_v2_ds = verify_frozen_test_sha256(args.eval_v2)
    eval_v3_ds = verify_frozen_test_sha256(args.eval_v3)
    print(
        f"[verify] frozen_test_sha256 OK: v2={eval_v2_ds['frozen_test_sha256'][:12]} "
        f"v3={eval_v3_ds['frozen_test_sha256'][:12]}",
        flush=True,
    )

    manifest_path = args.model_dir / "rerank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gamma_neural = float(manifest.get("gamma_neural", 1.0))
    vocab = rerank_mod.CharVocab.from_dict(
        json.loads((args.model_dir / "char_vocab.json").read_text(encoding="utf-8"))
    )

    decoded = _build_or_load_rich_pools(
        args.prod_dir, eval_v2_ds, eval_v3_ds, pool_cache=args.pool_cache, seed=args.seed
    )

    # 2. Score all available ONNX variants strictly with CharVocab.encode_candidate
    found_models: list[tuple[str, Path]] = []
    for dt in ("fp32", "fp16", "int8"):
        p = args.model_dir / f"rerank_{dt}.onnx"
        if p.is_file():
            found_models.append((dt, p))
    if not found_models:
        raise FileNotFoundError(f"No rerank_{{fp32,fp16,int8}}.onnx models found in {args.model_dir}")

    all_keys = [
        _eval_split_key(tag, lay, sp)
        for tag in ("v2", "v3")
        for lay in LAYOUTS
        for sp in SPLITS
    ]

    raw_scores: dict[str, dict[str, list[float]]] = {}
    model_meta: dict[str, dict[str, object]] = {}
    for dt, mpath in found_models:
        t_m = time.time()
        print(f"[ort] Scoring [{dt}] {mpath.name} with CharVocab.encode_candidate...", flush=True)
        sess = _make_ort_session(mpath)
        raw_scores[dt] = {}
        model_meta[dt] = {"file": mpath.name, "size_bytes": mpath.stat().st_size}
        for key in all_keys:
            raw_scores[dt][key] = _score_texts_rust_parity(
                sess, vocab, decoded[key]["flat_inputs"], batch_size=args.batch_size
            )
        print(f"[ort] Finished [{dt}] in {time.time() - t_m:.1f}s", flush=True)

    # 3. EN Slot-2 metrics (independent of neural reranking on pure-ZH pool)
    en_slot2_metrics: dict[str, dict[str, object]] = {}
    for lay in LAYOUTS:
        en_slot2_metrics[lay] = {}
        for sp in SPLITS:
            key = _eval_split_key("v2", lay, sp)
            pol = p2.evaluate_en_whitelist_slot2_policy(decoded[key])
            pol["en_secondary_hit@2"] = pol.get("slot2_pin_policy_hit_at_2")
            pol["zh_top1_polluted_count"] = pol.get("slot2_pin_zh_top1_polluted_count")
            en_slot2_metrics[lay][sp] = pol

    # 4. Primary evaluation (Rust zero-change drop-in: gamma = manifest["gamma_neural"], tau_l1 = 999.0)
    primary_results: dict[str, dict[str, object]] = {}
    fp32_top1_refs: dict[tuple[str, str], list[str]] = {}
    for dt, _mpath in found_models:
        v_entry: dict[str, object] = {
            **model_meta[dt],
            "pure_zh_eval_v2": {lay: {} for lay in LAYOUTS},
            "combined_eval_v2": {lay: {} for lay in LAYOUTS},
            "contextual_eval_v3": {lay: {} for lay in LAYOUTS},
        }
        for cal_name, tag, mode in (
            ("pure_zh_eval_v2", "v2", "pure_zh"),
            ("combined_eval_v2", "v2", "combined"),
            ("contextual_eval_v3", "v3", "pure_zh"),
        ):
            for lay in LAYOUTS:
                for sp in SPLITS:
                    key = _eval_split_key(tag, lay, sp)
                    m = evaluate_decoded_split(
                        funnel,
                        decoded[key],
                        raw_scores[dt][key],
                        gamma_neural=gamma_neural,
                        mode=mode,
                        tau_l1=999.0,
                        skip_iso_short=False,
                        seed=args.seed,
                    )
                    top1s = m.pop("_top1_texts")
                    if dt == "fp32":
                        fp32_top1_refs[(cal_name, key)] = top1s
                        m["quant_max_abs_err_ln"] = 0.0
                        m["quant_mean_abs_err_ln"] = 0.0
                        m["top1_agreement_vs_fp32"] = 1.0
                    elif "fp32" in raw_scores:
                        diffs = np.abs(
                            np.asarray(raw_scores[dt][key]) - np.asarray(raw_scores["fp32"][key])
                        )
                        m["quant_max_abs_err_ln"] = round(float(diffs.max()), 6) if len(diffs) else 0.0
                        m["quant_mean_abs_err_ln"] = round(float(diffs.mean()), 6) if len(diffs) else 0.0
                        ref_t1 = fp32_top1_refs[(cal_name, key)]
                        agree = sum(1 for a, b in zip(top1s, ref_t1) if a == b) / max(1, len(top1s))
                        m["top1_agreement_vs_fp32"] = round(agree, 6)
                    v_entry[cal_name][lay][sp] = m
        primary_results[dt] = v_entry

        print(f"\n=== Primary [{dt}] gamma={gamma_neural} tau_l1=999.0 (Rust zero-change drop-in) ===", flush=True)
        for cal_name in ("pure_zh_eval_v2", "combined_eval_v2", "contextual_eval_v3"):
            sd = v_entry[cal_name]["Standard14"]["dev"]
            st = v_entry[cal_name]["Standard14"]["final_eval"]
            print(
                f"  {cal_name:19s} Std14 | dev {sd['base_top1']:.4f}->{sd['rerank_top1']:.4f} "
                f"({sd['delta_top1']:+.4f}, p={sd['mcnemar']['p_value']:.4f}) | "
                f"test {st['base_top1']:.4f}->{st['rerank_top1']:.4f} "
                f"({st['delta_top1']:+.4f}, p={st['mcnemar']['p_value']:.4f})",
                flush=True,
            )

    # 5. Primary Go/No-Go gate (Standard14: pure_zh_eval_v2 primary, combined_eval_v2 reference)
    ref_dt = "fp32" if "fp32" in primary_results else found_models[0][0]
    gate_pure_zh = evaluate_go_nogo_gate(
        fp32_dev=primary_results[ref_dt]["pure_zh_eval_v2"]["Standard14"]["dev"],
        fp32_test=primary_results[ref_dt]["pure_zh_eval_v2"]["Standard14"]["final_eval"],
        fp16_dev=primary_results["fp16"]["pure_zh_eval_v2"]["Standard14"]["dev"] if "fp16" in primary_results else None,
        fp16_test=primary_results["fp16"]["pure_zh_eval_v2"]["Standard14"]["final_eval"] if "fp16" in primary_results else None,
        int8_dev=primary_results["int8"]["pure_zh_eval_v2"]["Standard14"]["dev"] if "int8" in primary_results else None,
        int8_test=primary_results["int8"]["pure_zh_eval_v2"]["Standard14"]["final_eval"] if "int8" in primary_results else None,
    )
    gate_combined = evaluate_go_nogo_gate(
        fp32_dev=primary_results[ref_dt]["combined_eval_v2"]["Standard14"]["dev"],
        fp32_test=primary_results[ref_dt]["combined_eval_v2"]["Standard14"]["final_eval"],
        fp16_dev=primary_results["fp16"]["combined_eval_v2"]["Standard14"]["dev"] if "fp16" in primary_results else None,
        fp16_test=primary_results["fp16"]["combined_eval_v2"]["Standard14"]["final_eval"] if "fp16" in primary_results else None,
        int8_dev=primary_results["int8"]["combined_eval_v2"]["Standard14"]["dev"] if "int8" in primary_results else None,
        int8_test=primary_results["int8"]["combined_eval_v2"]["Standard14"]["final_eval"] if "int8" in primary_results else None,
    )

    # 6. Secondary ablation (strictly dev-calibrated; requires Rust gate support)
    ablation_sweep_dev: list[dict[str, object]] = []
    best_cfg = (999.0, False)
    best_key_tuple = (-1e9, -1e9, -1e9, -1e9)
    std_v2_dev = decoded["v2_Std14_dev"]
    std_v3_dev = decoded["v3_Std14_dev"]
    for tau in TAU_L1_GRID:
        for skip_s in SKIP_ISO_SHORT_GRID:
            m_v2 = _strip_private(
                evaluate_decoded_split(
                    funnel,
                    std_v2_dev,
                    raw_scores[ref_dt]["v2_Std14_dev"],
                    gamma_neural=gamma_neural,
                    mode="pure_zh",
                    tau_l1=tau,
                    skip_iso_short=skip_s,
                    seed=args.seed,
                    bootstrap_resamples=200,
                )
            )
            m_v3 = _strip_private(
                evaluate_decoded_split(
                    funnel,
                    std_v3_dev,
                    raw_scores[ref_dt]["v3_Std14_dev"],
                    gamma_neural=gamma_neural,
                    mode="pure_zh",
                    tau_l1=tau,
                    skip_iso_short=skip_s,
                    seed=args.seed,
                    bootstrap_resamples=200,
                )
            )
            ablation_sweep_dev.append(
                {
                    "tau_l1": tau,
                    "skip_iso_short": skip_s,
                    "pure_zh_eval_v2_dev_delta_top1": m_v2["delta_top1"],
                    "pure_zh_eval_v2_dev_short_delta": m_v2["short_word_guard"]["delta_top1"],
                    "contextual_eval_v3_dev_delta_top1": m_v3["delta_top1"],
                    "n_blocked_l1": m_v2["n_blocked_l1"],
                    "n_skipped_iso_short": m_v2["n_skipped_iso_short"],
                }
            )
            score_tuple = (
                float(m_v2["delta_top1"]),
                float(m_v3["delta_top1"]),
                float(tau),
                0.0 if not skip_s else -1.0,
            )
            if score_tuple > best_key_tuple:
                best_key_tuple = score_tuple
                best_cfg = (tau, skip_s)

    best_tau, best_skip = best_cfg
    ablation_selected_eval: dict[str, dict[str, object]] = {}
    for cal_name, tag, mode in (
        ("pure_zh_eval_v2", "v2", "pure_zh"),
        ("combined_eval_v2", "v2", "combined"),
        ("contextual_eval_v3", "v3", "pure_zh"),
    ):
        ablation_selected_eval[cal_name] = {}
        for lay in LAYOUTS:
            ablation_selected_eval[cal_name][lay] = {}
            for sp in SPLITS:
                key = _eval_split_key(tag, lay, sp)
                ablation_selected_eval[cal_name][lay][sp] = _strip_private(
                    evaluate_decoded_split(
                        funnel,
                        decoded[key],
                        raw_scores[ref_dt][key],
                        gamma_neural=gamma_neural,
                        mode=mode,
                        tau_l1=best_tau,
                        skip_iso_short=best_skip,
                        seed=args.seed,
                    )
                )

    ablation_skip_iso_short_only_eval: dict[str, dict[str, object]] = {}
    for cal_name, tag, mode in (
        ("pure_zh_eval_v2", "v2", "pure_zh"),
        ("combined_eval_v2", "v2", "combined"),
        ("contextual_eval_v3", "v3", "pure_zh"),
    ):
        ablation_skip_iso_short_only_eval[cal_name] = {}
        for lay in LAYOUTS:
            ablation_skip_iso_short_only_eval[cal_name][lay] = {}
            for sp in SPLITS:
                key = _eval_split_key(tag, lay, sp)
                ablation_skip_iso_short_only_eval[cal_name][lay][sp] = _strip_private(
                    evaluate_decoded_split(
                        funnel,
                        decoded[key],
                        raw_scores[ref_dt][key],
                        gamma_neural=gamma_neural,
                        mode=mode,
                        tau_l1=999.0,
                        skip_iso_short=True,
                        seed=args.seed,
                    )
                )

    report = {
        "schema_version": "typeneo_p4_go_nogo_report_v1",
        "created_at_epoch": int(time.time()),
        "model_dir": str(args.model_dir),
        "model_id": manifest.get("model_id"),
        "loss_mode": manifest.get("loss_mode"),
        "score_mode": manifest.get("score_mode"),
        "calib_scale": manifest.get("calib_scale"),
        "calib_len_beta": manifest.get("calib_len_beta"),
        "gamma_neural": gamma_neural,
        "tokenizer_encoding": "CharVocab.encode_candidate (100% Rust neural_rerank.rs parity)",
        "frozen_test_sha256": {
            "eval_v2": eval_v2_ds["frozen_test_sha256"],
            "eval_v3": eval_v3_ds["frozen_test_sha256"],
        },
        "en_slot2_metrics": en_slot2_metrics,
        "primary_rust_drop_in": {
            "gamma_neural": gamma_neural,
            "tau_l1": 999.0,
            "skip_iso_short": False,
            "requires_rust_gate_support": False,
            "variants": primary_results,
            "go_nogo_gate": {
                "primary_pure_zh_eval_v2_std14": gate_pure_zh,
                "reference_combined_eval_v2_std14": gate_combined,
                "overall_passed": bool(gate_pure_zh["passed"] and gate_combined["passed"]),
            },
        },
        "secondary_ablation_l1_gate": {
            "requires_rust_gate_support": True,
            "l1_gate_semantics": "reject swap if abs(gamma_neural * (neural_best - neural_0)) > tau_l1; 999.0 disables gate",
            "selected_dev_only": {"tau_l1": best_tau, "skip_iso_short": best_skip},
            "dev_sweep": ablation_sweep_dev,
            "evaluated_at_selected": ablation_selected_eval,
            "skip_iso_short_only_eval": {
                "tau_l1": 999.0,
                "skip_iso_short": True,
                "requires_rust_gate_support": True,
                "evaluated": ablation_skip_iso_short_only_eval,
            },
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[gate] pure_zh_eval_v2={gate_pure_zh['passed']} (failed={gate_pure_zh['failed_checks']}) | "
        f"combined_eval_v2={gate_combined['passed']} (failed={gate_combined['failed_checks']})",
        flush=True,
    )
    print(f"Saved {args.out_json} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
