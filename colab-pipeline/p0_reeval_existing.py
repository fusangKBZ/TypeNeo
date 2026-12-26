#!/usr/bin/env python3
"""P0/P1 Evaluation of a TypeNeo ONNX reranker on stratified eval_v2_stratified.json
(dev=1,800, frozen final_eval=1,200).

Key optimizations & anti-leakage guarantees:
- `--pool-cache <path>`: decodes ProdBeamDecoder candidate pools ONCE (~3 min) and
  reloads them in ~0.5s across both P0 and P1 evaluations.
- `--gamma-grid 0.3,0.45,0.6,0.75,0.9`: scores each ONNX variant ONCE per (layout, split),
  sweeps all gammas strictly in memory on `dev` ONLY (<0.1s), picks `best_gamma` from
  Standard14 dev FP32 (tie-break: LowConflict14 dev, then closest to 0.6), and evaluates
  frozen `final_eval` ONCE at `best_gamma`.
- Uses `CPUExecutionProvider` with all CPU threads (avoids CUDA 12/13 ORT mismatch);
  cleans extraction dir before reading `--artifacts-zip`; prefers `rerank_{dtype}.onnx`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import random
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_prod_assets as bpa  # noqa: E402
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _score_texts_ort(
    session: ort.InferenceSession,
    vocab,
    items: Sequence[tuple[str, str]],
    batch_size: int = 128,
) -> list[float]:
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
            raise AssertionError(f"Expected float32 ONNX output, got {res.dtype}")
        out.extend(float(v) for v in res.tolist())
    return out


def _build_or_load_pools(
    decoder: bpa.ProdBeamDecoder,
    funnel,
    ds: Mapping[str, object],
    *,
    pool_cache: Path | None,
    noise_mode: str = "gaussian_2d",
    seed: int = 2026,
    pool_k: int = 8,
) -> dict[str, dict[str, object]]:
    frozen_sha = str(ds["frozen_test_sha256"])
    if pool_cache is not None and pool_cache.is_file():
        cached = pickle.loads(pool_cache.read_bytes())
        if (
            cached.get("frozen_test_sha256") == frozen_sha
            and cached.get("seed") == seed
            and cached.get("noise_mode") == noise_mode
            and cached.get("pool_k") == pool_k
        ):
            print(f"[pool-cache] Loaded cached decoded pools from {pool_cache}", flush=True)
            return cached["data"]
        print(f"[pool-cache] Cache metadata mismatch; rebuilding {pool_cache}", flush=True)

    data: dict[str, dict[str, object]] = {}
    for layout_id in ("Standard14", "LowConflict14"):
        data[layout_id] = {}
        for split_name in ("dev", "final_eval"):
            t_sp = time.time()
            items = ds["splits"][split_name]
            rng = random.Random(seed + (11 if layout_id == "Standard14" else 29))
            cfg = funnel.TouchNoiseConfig(
                mode=noise_mode,
                sigma_x=float(bpa.RUST_SIGMA_X),
                sigma_y=float(bpa.RUST_SIGMA_Y),
            )
            pools = []
            flat_inputs: list[tuple[str, str]] = []
            input_offsets: list[tuple[int, int]] = []
            for it in items:
                code = str(it["code"])
                allow_en = bool(it.get("is_en_whitelist", False))
                prev_w = str(it["prev_word"]) if it.get("prev_word") else ""
                keys = funnel.simulate_touch_sequence(layout_id, code, rng, cfg)
                dec_out = decoder.decode(
                    layout_id,
                    keys,
                    prev_word=prev_w or None,
                    allow_en_whitelist=allow_en,
                )
                full_cands = [
                    {
                        "text": str(c["text"]),
                        "total_score": float(c["total_score"]),
                        "is_en_whitelist": bool(c.get("is_en_whitelist", False)),
                    }
                    for c in dec_out["candidates"]
                    if bool(c.get("is_full_coverage", False))
                ]
                full_cands.sort(key=lambda c: -float(c["total_score"]))
                pool_idxs = [
                    i
                    for i in range(min(pool_k, len(full_cands)))
                    if not bool(full_cands[i]["is_en_whitelist"])
                ]
                start_off = len(flat_inputs)
                for idx in pool_idxs:
                    flat_inputs.append((str(full_cands[idx]["text"]), prev_w))
                input_offsets.append((start_off, len(pool_idxs)))
                pools.append(
                    (
                        {
                            "text": str(it["text"]),
                            "bucket": str(it["bucket"]),
                            "is_en_whitelist": allow_en,
                            "is_short_word": bool(it.get("is_short_word", False)),
                        },
                        full_cands,
                        pool_idxs,
                    )
                )
            data[layout_id][split_name] = {
                "pools": pools,
                "flat_inputs": flat_inputs,
                "input_offsets": input_offsets,
            }
            print(
                f"[decode] {layout_id:13s} {split_name:10s}: {len(items)} items, "
                f"{len(flat_inputs)} pool cands in {time.time() - t_sp:.1f}s",
                flush=True,
            )

    if pool_cache is not None:
        pool_cache.parent.mkdir(parents=True, exist_ok=True)
        pool_cache.write_bytes(
            pickle.dumps(
                {
                    "frozen_test_sha256": frozen_sha,
                    "seed": seed,
                    "noise_mode": noise_mode,
                    "pool_k": pool_k,
                    "data": data,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        print(f"[pool-cache] Saved decoded pools to {pool_cache} ({pool_cache.stat().st_size:,} B)", flush=True)
    return data


def _compute_metrics_from_scores(
    funnel,
    cached_split: Mapping[str, object],
    flat_scores: Sequence[float],
    *,
    layout_id: str,
    gamma_neural: float,
    seed: int = 2026,
    full_stats: bool = True,
) -> dict[str, object]:
    pools = cached_split["pools"]
    input_offsets = cached_split["input_offsets"]

    base_t1 = base_t3 = base_t5 = 0
    rr_t1 = rr_t3 = rr_t5 = 0
    base_hits_t1: list[bool] = []
    rr_hits_t1: list[bool] = []
    buckets: list[str] = []
    short_base = short_rr = short_n = 0
    by_bucket: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "bt1": 0, "rt1": 0, "bt3": 0, "rt3": 0, "bt5": 0, "rt5": 0}
    )
    top1_texts: list[str] = []

    for (it, full_cands, pool_idxs), (off, _cnt) in zip(pools, input_offsets):
        target = str(it["text"])
        allow_en = bool(it["is_en_whitelist"])
        bk = str(it["bucket"])
        is_short = bool(it["is_short_word"])

        def _hit(cands_list: Sequence[Mapping[str, object]], k: int) -> bool:
            if allow_en:
                return any(str(c["text"]).lower() == target.lower() for c in cands_list[:k])
            return any(str(c["text"]) == target for c in cands_list[:k])

        b1, b3, b5 = _hit(full_cands, 1), _hit(full_cands, 3), _hit(full_cands, 5)
        reranked = list(full_cands)
        if pool_idxs:
            scored = []
            for j, orig_idx in enumerate(pool_idxs):
                c = full_cands[orig_idx]
                ns = float(flat_scores[off + j])
                scored.append((float(c["total_score"]) + gamma_neural * ns, float(c["total_score"]), c))
            scored.sort(key=lambda t: (-t[0], -t[1]))
            for j, orig_idx in enumerate(pool_idxs):
                reranked[orig_idx] = scored[j][2]

        r1, r3, r5 = _hit(reranked, 1), _hit(reranked, 3), _hit(reranked, 5)
        top1_texts.append(str(reranked[0]["text"]) if reranked else "")

        base_t1 += int(b1)
        base_t3 += int(b3)
        base_t5 += int(b5)
        rr_t1 += int(r1)
        rr_t3 += int(r3)
        rr_t5 += int(r5)
        base_hits_t1.append(b1)
        rr_hits_t1.append(r1)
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
            short_base += int(b1)
            short_rr += int(r1)

    n = max(1, len(pools))
    if not full_stats:
        return {
            "layout_id": layout_id,
            "gamma_neural": gamma_neural,
            "n_samples": len(pools),
            "base_top1": round(base_t1 / n, 6),
            "rerank_top1": round(rr_t1 / n, 6),
            "delta_top1": round((rr_t1 - base_t1) / n, 6),
            "base_top3": round(base_t3 / n, 6),
            "rerank_top3": round(rr_t3 / n, 6),
            "base_top5": round(base_t5 / n, 6),
            "rerank_top5": round(rr_t5 / n, 6),
            "n_rescued": sum(1 for b, r in zip(base_hits_t1, rr_hits_t1) if (not b) and r),
            "n_regressed": sum(1 for b, r in zip(base_hits_t1, rr_hits_t1) if b and (not r)),
            "short_delta_top1": round((short_rr - short_base) / max(1, short_n), 6),
        }

    l3 = funnel.compute_l3_metrics(base_hits_t1, rr_hits_t1, buckets=buckets, seed=seed)
    bucket_metrics = {}
    for bk, st in sorted(by_bucket.items()):
        bn = max(1, st["n"])
        bucket_metrics[bk] = {
            "n_samples": st["n"],
            "base_top1": round(st["bt1"] / bn, 6),
            "rerank_top1": round(st["rt1"] / bn, 6),
            "delta_top1": round((st["rt1"] - st["bt1"]) / bn, 6),
            "base_top3": round(st["bt3"] / bn, 6),
            "rerank_top3": round(st["rt3"] / bn, 6),
            "base_top5": round(st["bt5"] / bn, 6),
            "rerank_top5": round(st["rt5"] / bn, 6),
        }

    return {
        "layout_id": layout_id,
        "gamma_neural": gamma_neural,
        "n_samples": len(pools),
        "base_top1": round(base_t1 / n, 6),
        "rerank_top1": round(rr_t1 / n, 6),
        "delta_top1": round((rr_t1 - base_t1) / n, 6),
        "base_top3": round(base_t3 / n, 6),
        "rerank_top3": round(rr_t3 / n, 6),
        "delta_top3": round((rr_t3 - base_t3) / n, 6),
        "base_top5": round(base_t5 / n, 6),
        "rerank_top5": round(rr_t5 / n, 6),
        "delta_top5": round((rr_t5 - base_t5) / n, 6),
        "mcnemar": l3["mcnemar"],
        "bootstrap": l3["bootstrap"],
        "short_word_guard": {
            "n_short": short_n,
            "base_top1": round(short_base / max(1, short_n), 6),
            "rerank_top1": round(short_rr / max(1, short_n), 6),
            "delta_top1": round((short_rr - short_base) / max(1, short_n), 6),
            "within_tolerance": ((short_rr - short_base) / max(1, short_n)) >= -0.005,
        },
        "by_bucket": bucket_metrics,
        "_top1_texts": top1_texts,
    }


def _make_ort_session(model_path: Path, dtype: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, os.cpu_count() or 4)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Use CPUExecutionProvider cleanly for reproducible parity and zero CUDA 12/13 ABI mismatch
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate TypeNeo ONNX reranker on eval_v2_stratified.json")
    parser.add_argument("--prod-dir", type=Path, required=True)
    parser.add_argument("--rerank-dir", type=Path, default=None)
    parser.add_argument("--artifacts-zip", type=Path, default=None, help="Extract assets-prebuilt/rerank_v1/* from zip")
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--pool-cache", type=Path, default=None, help="Cache/reuse decoded ProdBeamDecoder pools")
    parser.add_argument("--gamma-neural", type=float, default=0.6)
    parser.add_argument("--gamma-grid", type=str, default=None, help="Comma-separated dev-only gamma sweep, e.g. 0.3,0.45,0.6,0.75,0.9")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    rerank_dir = args.rerank_dir
    if args.artifacts_zip is not None and rerank_dir is None:
        tmp_dir = Path("/tmp/typeneo_rerank_extract")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.artifacts_zip, "r") as zf:
            for member in zf.namelist():
                if member.startswith("assets-prebuilt/rerank_v1/"):
                    zf.extract(member, tmp_dir)
        rerank_dir = tmp_dir / "assets-prebuilt" / "rerank_v1"

    assert rerank_dir is not None and rerank_dir.is_dir(), f"rerank_dir not found: {rerank_dir}"

    funnel = _load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    rerank_mod = _load_mod("typeneo_rerank", SCRIPT_DIR / "03_rerank_train.py")

    vocab_raw = json.loads((rerank_dir / "char_vocab.json").read_text(encoding="utf-8"))
    vocab = rerank_mod.CharVocab.from_dict(vocab_raw)

    ds = json.loads(args.eval_dataset.read_text(encoding="utf-8"))
    test_items = ds["splits"]["final_eval"]
    test_canon = json.dumps(test_items, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(test_canon).hexdigest()
    assert actual_sha == ds["frozen_test_sha256"], (
        f"Frozen test SHA-256 mismatch! {actual_sha} != {ds['frozen_test_sha256']}"
    )

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(args.prod_dir, table=table)
    pools_cache_data = _build_or_load_pools(
        decoder, funnel, ds, pool_cache=args.pool_cache, seed=args.seed
    )

    # Primary names match 03_rerank_train.py (`rerank_{dtype}.onnx`)
    found_models: list[tuple[str, Path]] = []
    for dtype in ("fp32", "fp16", "int8"):
        p1 = rerank_dir / f"rerank_{dtype}.onnx"
        p2 = rerank_dir / f"reranker_{dtype}.onnx"
        if p1.is_file():
            found_models.append((dtype, p1))
        elif p2.is_file():
            found_models.append((dtype, p2))
        else:
            matches = sorted(rerank_dir.glob(f"*{dtype}*.onnx"))
            if matches:
                found_models.append((dtype, matches[0]))
    assert found_models, f"No ONNX models found in {rerank_dir}"

    # Score every variant ONCE per (layout, split)
    raw_scores: dict[str, dict[str, list[float]]] = {}
    model_meta: dict[str, dict[str, object]] = {}
    for dtype, model_path in found_models:
        t_m = time.time()
        print(f"[ort] Scoring [{dtype}] {model_path.name} ({model_path.stat().st_size:,} B)...", flush=True)
        sess = _make_ort_session(model_path, dtype)
        raw_scores[dtype] = {}
        model_meta[dtype] = {"size_bytes": model_path.stat().st_size, "path": model_path.name}
        for lay in ("Standard14", "LowConflict14"):
            for sp in ("dev", "final_eval"):
                key = f"{lay}_{sp}"
                raw_scores[dtype][key] = _score_texts_ort(
                    sess, vocab, pools_cache_data[lay][sp]["flat_inputs"], batch_size=args.batch_size
                )
        print(f"[ort] Finished [{dtype}] in {time.time() - t_m:.1f}s", flush=True)

    # Select gamma strictly on DEV (never touch final_eval during selection!)
    gamma_sweep_dev: list[dict[str, object]] = []
    if args.gamma_grid:
        gamma_candidates = [float(x.strip()) for x in args.gamma_grid.split(",") if x.strip()]
        ref_dtype = "fp32" if "fp32" in raw_scores else found_models[0][0]
        best_key_tuple = (-1e9, -1e9, -1e9)
        best_gamma = gamma_candidates[0]
        for g in gamma_candidates:
            std_dev = _compute_metrics_from_scores(
                funnel, pools_cache_data["Standard14"]["dev"], raw_scores[ref_dtype]["Standard14_dev"],
                layout_id="Standard14", gamma_neural=g, seed=args.seed, full_stats=False,
            )
            low_dev = _compute_metrics_from_scores(
                funnel, pools_cache_data["LowConflict14"]["dev"], raw_scores[ref_dtype]["LowConflict14_dev"],
                layout_id="LowConflict14", gamma_neural=g, seed=args.seed, full_stats=False,
            )
            gamma_sweep_dev.append(
                {
                    "gamma_neural": g,
                    "ref_dtype": ref_dtype,
                    "Standard14_dev": std_dev,
                    "LowConflict14_dev": low_dev,
                }
            )
            print(
                f"[gamma-sweep DEV] g={g:.2f} | Std14 T1 {std_dev['base_top1']:.4f}->{std_dev['rerank_top1']:.4f} "
                f"({std_dev['delta_top1']:+.4f}, b={std_dev['n_rescued']}, c={std_dev['n_regressed']}) | "
                f"Low14 ({low_dev['delta_top1']:+.4f})",
                flush=True,
            )
            score_tuple = (
                float(std_dev["delta_top1"]),
                float(low_dev["delta_top1"]),
                -abs(g - 0.6),
            )
            if score_tuple > best_key_tuple:
                best_key_tuple = score_tuple
                best_gamma = g
    else:
        best_gamma = float(args.gamma_neural)

    print(f"[selected] gamma_neural = {best_gamma} (final_eval evaluated ONCE at this gamma)", flush=True)

    # Full evaluation across all variants & both layouts on dev + frozen final_eval
    fp32_top1_ref: dict[str, list[str]] = {}
    variants_out: dict[str, dict[str, object]] = {}
    for dtype, _model_path in found_models:
        v_res: dict[str, object] = {**model_meta[dtype], "splits": {}}
        for lay in ("Standard14", "LowConflict14"):
            v_res["splits"][lay] = {}
            for sp in ("dev", "final_eval"):
                key = f"{lay}_{sp}"
                res = _compute_metrics_from_scores(
                    funnel, pools_cache_data[lay][sp], raw_scores[dtype][key],
                    layout_id=lay, gamma_neural=best_gamma, seed=args.seed, full_stats=True,
                )
                top1s = res.pop("_top1_texts")
                if dtype == "fp32":
                    fp32_top1_ref[key] = top1s
                    res["quant_max_abs_err_ln"] = 0.0
                    res["quant_mean_abs_err_ln"] = 0.0
                    res["top1_agreement_vs_fp32"] = 1.0
                elif "fp32" in raw_scores:
                    diffs = np.abs(np.asarray(raw_scores[dtype][key]) - np.asarray(raw_scores["fp32"][key]))
                    res["quant_max_abs_err_ln"] = round(float(diffs.max()), 6)
                    res["quant_mean_abs_err_ln"] = round(float(diffs.mean()), 6)
                    agree = sum(1 for a, b in zip(top1s, fp32_top1_ref[key]) if a == b) / max(1, len(top1s))
                    res["top1_agreement_vs_fp32"] = round(agree, 6)
                v_res["splits"][lay][sp] = res
                print(
                    f"  [{dtype:4s} {lay:13s} {sp:10s}] T1 {res['base_top1']:.4f}->{res['rerank_top1']:.4f} "
                    f"({res['delta_top1']:+.4f}) T3 {res['rerank_top3']:.4f} T5 {res['rerank_top5']:.4f} "
                    f"b={res['mcnemar']['n_rescued']} c={res['mcnemar']['n_regressed']} p={res['mcnemar']['p_value']:.4f} "
                    f"short={res['short_word_guard']['delta_top1']:+.4f} agree={res.get('top1_agreement_vs_fp32', 1.0):.4f}",
                    flush=True,
                )
        variants_out[dtype] = v_res

    report: dict[str, object] = {
        "schema_version": "typeneo_p0_reeval_existing_v2",
        "created_at_epoch": int(time.time()),
        "rerank_dir": str(rerank_dir),
        "gamma_neural": best_gamma,
        "best_gamma_neural": best_gamma,
        "gamma_sweep_dev": gamma_sweep_dev,
        "split_sizes": ds["split_sizes"],
        "frozen_test_sha256": actual_sha,
        "variants": variants_out,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out_report} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
