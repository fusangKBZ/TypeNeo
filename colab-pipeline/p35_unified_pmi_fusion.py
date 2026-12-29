#!/usr/bin/env python3
"""P3.5 Unified Contextual PMI Fusion Reranker & Runtime-Observable Gating Evaluation.

Merges the disjoint P2 fusion training pool (`train_Std14`) with the newly mined disjoint
contextual 2-gram training pool (`p3_ctx_train_Std14`) to train a single unified 15-feature
PMI fusion head (linear & residual MLP) evaluated under a strictly runtime-observable gating
contract:
  - Uses ONLY `has_prev = bool(str(item["prev_word"]))` and
    `top1_is_short = bool(zh) and len(str(zh[0]["text"])) <= 2`.
  - NEVER touches ground-truth `item["is_short_word"]` or `item["bucket"]` at inference time.
  - Keeps neural inference strictly <= 2 passes (1 pass / 8 cands when `has_prev == 0`,
    2 passes / 16 cands when `has_prev == 1`; never 3 passes).

Also adds the Rust-required `"tokenizer"` block to `rerank_manifest.json` while preserving
all existing P2/P3 manifest keys (`fusion_head_linear`, `fusion_head_mlp`, `p3_dual_regime`).
"""

from __future__ import annotations

import argparse
import json
import pickle
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_eval_v2 as bev2  # noqa: E402
import build_prod_assets as bpa  # noqa: E402
import p2_fusion_rerank as p2  # noqa: E402
import p3_contextual_pmi_fusion as p3  # noqa: E402
from binary_compiler import sha256_hex  # noqa: E402
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402

UNIFIED_FEATURE_NAMES: tuple[str, ...] = (
    "touch_delta",
    "ngram_delta",
    "user_bonus_delta",
    "first_pass_delta",
    "cond_ln_delta",
    "cond_mean_delta",
    "uncond_ln_delta",
    "pmi_delta",
    "pmi_mean_delta",
    "rank_norm",
    "cond_ln_delta_x_has_prev",
    "cond_ln_delta_x_long",
    "cond_ln_delta_x_iso_short",
    "pmi_delta_x_ctx_short",
    "first_pass_delta_x_short",
)

TAU_ISO_SHORT_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 999.0)
TAU_CTX_SHORT_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.8, 1.2, 2.0, 999.0)

RUNTIME_GATE_RULE: str = (
    "if cnt >= 2 and order[0] != 0: "
    "if (not has_prev) and len(zh[0].text) <= 2 and (best - top1) < tau_iso_short: keep L1; "
    "elif has_prev and len(zh[0].text) <= 2 and (best - top1) < tau_ctx_short: keep L1"
)

EVAL_KEYS: tuple[str, ...] = p3.EVAL_KEYS


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


# ==================== Train Split Merge & Disjointness Guard ====================


def merge_decoded_train_splits(
    splits: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], dict[str, int]]:
    """Merge decoded training splits, deduplicating by `(prev_word, text)`, and cleanly
    rebuild `flat_inputs` and `input_offsets` so every pool slice aligns with its scores."""
    merged_pools: list[dict[str, object]] = []
    merged_flat: list[tuple[str, str]] = []
    merged_offsets: list[tuple[int, int]] = []
    seen_keys: set[tuple[str, str]] = set()
    n_input = 0
    n_dedup_dropped = 0

    for sp in splits:
        for p in sp["pools"]:
            n_input += 1
            it = p["item"]
            prev_w = str(it.get("prev_word") or "")
            txt = str(it["text"])
            dkey = (prev_w, txt)
            if dkey in seen_keys:
                n_dedup_dropped += 1
                continue
            seen_keys.add(dkey)

            zh = p["zh_cands"]
            pool_len = min(int(p["pool_len"]), len(zh))
            if int(p["pool_len"]) != pool_len:
                p = {**p, "pool_len": pool_len}
            start_off = len(merged_flat)
            for idx in range(pool_len):
                merged_flat.append((str(zh[idx]["text"]), prev_w))
            merged_offsets.append((start_off, pool_len))
            merged_pools.append(p)

    # Sanity verify offset integrity
    expected_len = sum(cnt for _off, cnt in merged_offsets)
    if len(merged_flat) != expected_len:
        raise AssertionError(f"Offset rebuild mismatch: {len(merged_flat)} != {expected_len}")

    n_iso = sum(1 for p in merged_pools if not str(p["item"].get("prev_word") or ""))
    n_ctx = len(merged_pools) - n_iso
    stats = {
        "n_input_pools": n_input,
        "n_dedup_dropped": n_dedup_dropped,
        "n_merged_pools": len(merged_pools),
        "n_iso_pools": n_iso,
        "n_ctx_pools": n_ctx,
        "n_flat_inputs": len(merged_flat),
    }
    return (
        {"pools": merged_pools, "flat_inputs": merged_flat, "input_offsets": merged_offsets},
        stats,
    )


def assert_zero_eval_overlap(
    train_split: Mapping[str, object],
    eval_paths: Sequence[Path],
) -> dict[str, int]:
    """Hard-assert ZERO normalized text overlap between `train_split` and all eval splits."""
    train_norm = {
        bev2._normalize_text(str(p["item"]["text"]))
        for p in train_split["pools"]
        if not p["item"].get("is_en_whitelist", False)
    }
    train_norm.discard("")

    report: dict[str, int] = {"train_unique_norm_texts": len(train_norm)}
    for ep in eval_paths:
        doc = json.loads(ep.read_text(encoding="utf-8"))
        eval_norm: set[str] = set()
        for sp in ("dev", "final_eval"):
            for it in doc["splits"][sp]:
                if not it.get("is_en_whitelist", False):
                    n_txt = bev2._normalize_text(str(it["text"]))
                    if n_txt:
                        eval_norm.add(n_txt)
        overlap = sorted(train_norm & eval_norm)
        report[f"overlap_{ep.stem}"] = len(overlap)
        if overlap:
            sample = overlap[:10]
            raise AssertionError(
                f"DATA LEAKAGE: {len(overlap)} overlapping normalized texts between "
                f"train_unified and {ep.name}: {sample}"
            )
    return report


# ==================== Unified 15-Feature Extractor & Heads ====================


def extract_unified_pmi_features(
    pool_entry: Mapping[str, object],
    pool_cond_ln: Sequence[float],
    pool_uncond_ln: Sequence[float],
) -> np.ndarray:
    """Return `[pool_len, 15]` float32 non-collinear unified PMI feature matrix."""
    zh = pool_entry["zh_cands"]
    m = int(pool_entry["pool_len"])
    if m == 0:
        return np.zeros((0, len(UNIFIED_FEATURE_NAMES)), dtype=np.float32)

    has_prev = 1.0 if str(pool_entry["item"]["prev_word"]) else 0.0
    t0 = float(zh[0]["touch_ln"])
    g0 = float(zh[0]["ngram_ln"])
    u0 = float(zh[0]["user_bonus_ln"])
    fp0 = float(zh[0]["total_score"])
    l0 = float(max(1, len(str(zh[0]["text"]))))
    c0 = float(pool_cond_ln[0])
    uc0 = float(pool_uncond_ln[0])
    pmi0 = c0 - uc0
    cm0 = c0 / l0
    pmim0 = pmi0 / l0

    rows = []
    for i in range(m):
        c = zh[i]
        clen = float(max(1, len(str(c["text"]))))
        ci = float(pool_cond_ln[i])
        uci = float(pool_uncond_ln[i])
        pmii = ci - uci
        fp_d = float(c["total_score"]) - fp0
        cond_d = ci - c0
        pmi_d = pmii - pmi0
        is_long = 1.0 if clen >= 3.0 else 0.0
        is_short = 1.0 if clen <= 2.0 else 0.0
        is_iso_short = 1.0 if (clen <= 2.0 and has_prev == 0.0) else 0.0
        is_ctx_short = 1.0 if (clen <= 2.0 and has_prev == 1.0) else 0.0
        rows.append(
            [
                float(c["touch_ln"]) - t0,
                float(c["ngram_ln"]) - g0,
                float(c["user_bonus_ln"]) - u0,
                fp_d,
                cond_d,
                (ci / clen) - cm0,
                uci - uc0,
                pmi_d,
                (pmii / clen) - pmim0,
                i / 7.0,
                cond_d * has_prev,
                cond_d * is_long,
                cond_d * is_iso_short,
                pmi_d * is_ctx_short,
                fp_d * is_short,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _build_unified_pairwise_lists(
    decoded_split: Mapping[str, object],
    cond_ln: Sequence[float],
    uncond_ln: Sequence[float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build pairwise `(x_pos, x_neg)` feature vectors across ALL non-EN pools (iso + ctx)."""
    pos_list: list[np.ndarray] = []
    neg_list: list[np.ndarray] = []
    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        if p["item"]["is_en_whitelist"] or cnt < 2:
            continue
        tgt = str(p["item"]["text"])
        zh = p["zh_cands"][:cnt]
        pos_idxs = [i for i, c in enumerate(zh) if str(c["text"]) == tgt]
        if not pos_idxs:
            continue
        pi = pos_idxs[0]
        feats = extract_unified_pmi_features(p, cond_ln[off : off + cnt], uncond_ln[off : off + cnt])
        for ni in range(cnt):
            if ni == pi:
                continue
            pos_list.append(feats[pi])
            neg_list.append(feats[ni])
    return pos_list, neg_list


def fit_unified_pmi_linear_head(
    decoded_train: Mapping[str, object],
    cond_ln_train: Sequence[float],
    uncond_ln_train: Sequence[float],
    *,
    c_reg: float = 0.25,
) -> tuple[np.ndarray, int]:
    """Fit antisymmetric L2-regularized pairwise LogisticRegression (15 features, no intercept)."""
    pos_list, neg_list = _build_unified_pairwise_lists(decoded_train, cond_ln_train, uncond_ln_train)
    xs = []
    ys = []
    for xp, xn in zip(pos_list, neg_list):
        d = xp - xn
        xs.append(d)
        ys.append(1)
        xs.append(-d)
        ys.append(0)
    X = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    clf = LogisticRegression(C=c_reg, fit_intercept=False, max_iter=500, solver="lbfgs")
    clf.fit(X, y)
    return clf.coef_[0].astype(np.float32), len(pos_list)


def fit_unified_pmi_mlp_head(
    decoded_train: Mapping[str, object],
    cond_ln_train: Sequence[float],
    uncond_ln_train: Sequence[float],
    onnx_out_path: Path,
    *,
    hidden: int = 32,
    epochs: int = 20,
    lr: float = 3e-3,
    weight_decay: float = 0.05,
    bsz: int = 256,
    seed: int = 2026,
) -> tuple[ort.InferenceSession, dict[str, object]]:
    """Train residual MLP `15 -> 32 -> 1` (GELU, residual skip from `x[:, 3]` `first_pass_delta`,
    zero-init `fc2`, `alpha=0.2`, pairwise softplus loss) and export ONNX opset 17."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    pos_list, neg_list = _build_unified_pairwise_lists(decoded_train, cond_ln_train, uncond_ln_train)
    Xp = torch.tensor(np.asarray(pos_list, dtype=np.float32))
    Xn = torch.tensor(np.asarray(neg_list, dtype=np.float32))

    class ResidualUnifiedPMIMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(len(UNIFIED_FEATURE_NAMES), hidden)
            self.fc2 = nn.Linear(hidden, 1)
            self.alpha = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.fc1(x))
            return x[:, 3] + self.alpha * self.fc2(h).squeeze(-1)

    mlp = ResidualUnifiedPMIMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
    n_pairs = len(Xp)
    losses: list[float] = []
    for _ in range(epochs):
        perm = torch.randperm(n_pairs)
        ep_l = 0.0
        steps = 0
        for i in range(0, n_pairs, bsz):
            idx = perm[i : i + bsz]
            sp = mlp(Xp[idx])
            sn = mlp(Xn[idx])
            loss = F.softplus(-(sp - sn)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_l += float(loss.item())
            steps += 1
        losses.append(round(ep_l / max(1, steps), 6))

    mlp.eval()
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((4, len(UNIFIED_FEATURE_NAMES)), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            mlp,
            (dummy,),
            str(onnx_out_path),
            dynamo=False,
            opset_version=17,
            input_names=["features"],
            output_names=["fused_score"],
            dynamic_axes={"features": {0: "n"}, "fused_score": {0: "n"}},
        )
    onnx.checker.check_model(onnx.load(str(onnx_out_path)))
    sess = p3._make_ort_session(onnx_out_path)
    return sess, {
        "input_dim": len(UNIFIED_FEATURE_NAMES),
        "hidden_dim": hidden,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": bsz,
        "n_train_pairs": n_pairs,
        "train_losses": losses,
        "final_alpha": round(float(mlp.alpha.item()), 6),
        "size_bytes": onnx_out_path.stat().st_size,
        "sha256": sha256_hex(onnx_out_path.read_bytes()),
    }


# ==================== Runtime-Observable Gating Evaluator ====================


def evaluate_unified_runtime_gated(
    funnel,
    decoded_split: Mapping[str, object],
    score_fn: Callable[[Mapping[str, object], int, int], Sequence[float]],
    *,
    tau_iso_short: float,
    tau_ctx_short: float,
    pure_zh_only: bool = True,
    seed: int = 2026,
) -> dict[str, object]:
    """Evaluate a reranker under the strictly runtime-observable gating contract.

    Runtime gating uses ONLY:
      - `has_prev = bool(str(it["prev_word"]))`
      - `top1_is_short = bool(zh) and len(str(zh[0]["text"])) <= 2`
    NEVER uses ground-truth `it["is_short_word"]` or `it["bucket"]`!

    `score_fn(pool_entry, offset, count)` is called ONLY when `count >= 2`.
    `short_word_guard` continues reporting on `bool(it["is_short_word"])` for continuity
    with P0-P3.
    """
    bt1 = bt3 = bt5 = 0
    rt1 = rt3 = rt5 = 0
    base_hits: list[bool] = []
    rr_hits: list[bool] = []
    buckets: list[str] = []
    by_bucket: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "bt1": 0, "rt1": 0, "bt3": 0, "rt3": 0, "bt5": 0, "rt5": 0}
    )
    short_n = short_b = short_r = 0
    n_iso = n_ctx = 0
    n_gated_iso = n_gated_ctx = 0
    n_reordered = 0

    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        it = p["item"]
        if pure_zh_only and it["is_en_whitelist"]:
            continue
        tgt = str(it["text"])
        bk = str(it["bucket"])
        zh = p["zh_cands"]
        gt_is_short = bool(it["is_short_word"])
        has_prev = bool(str(it["prev_word"]))
        top1_is_short = bool(zh) and len(str(zh[0]["text"])) <= 2

        if has_prev:
            n_ctx += 1
        else:
            n_iso += 1

        zh_texts = [str(c["text"]) for c in zh]
        b1 = tgt in zh_texts[:1]
        b3 = tgt in zh_texts[:3]
        b5 = tgt in zh_texts[:5]

        reranked = list(zh)
        if cnt >= 2:
            pool_scores = score_fn(p, off, cnt)
            order = sorted(range(cnt), key=lambda i: (-float(pool_scores[i]), -float(zh[i]["total_score"])))
            if order[0] != 0:
                margin = float(pool_scores[order[0]]) - float(pool_scores[0])
                if not has_prev and top1_is_short and margin < tau_iso_short:
                    order = list(range(cnt))
                    n_gated_iso += 1
                elif has_prev and top1_is_short and margin < tau_ctx_short:
                    order = list(range(cnt))
                    n_gated_ctx += 1
                else:
                    n_reordered += 1
            for slot, orig_i in enumerate(order):
                reranked[slot] = zh[orig_i]

        rr_texts = [str(c["text"]) for c in reranked]
        r1 = tgt in rr_texts[:1]
        r3 = tgt in rr_texts[:3]
        r5 = tgt in rr_texts[:5]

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
        if gt_is_short:
            short_n += 1
            short_b += int(b1)
            short_r += int(r1)

    n = max(1, len(base_hits))
    l3 = funnel.compute_l3_metrics(base_hits, rr_hits, buckets=buckets, seed=seed)
    bk_out = {
        bk: {
            "n_samples": st["n"],
            "base_top1": round(st["bt1"] / max(1, st["n"]), 6),
            "rerank_top1": round(st["rt1"] / max(1, st["n"]), 6),
            "delta_top1": round((st["rt1"] - st["bt1"]) / max(1, st["n"]), 6),
        }
        for bk, st in sorted(by_bucket.items())
    }
    return {
        "n_zh_samples": len(base_hits),
        "n_iso_regime": n_iso,
        "n_ctx_regime": n_ctx,
        "n_top1_reordered": n_reordered,
        "n_gated_iso_short": n_gated_iso,
        "n_gated_ctx_short": n_gated_ctx,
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
            "delta_top1": round((short_r - short_b) / max(1, short_n), 6),
            "within_tolerance": ((short_r - short_b) / max(1, short_n)) >= -0.005,
        },
        "by_bucket": bk_out,
    }


def _precompute_pool_scores(
    decoded_split: Mapping[str, object],
    score_fn: Callable[[Mapping[str, object], int, int], Sequence[float]],
) -> dict[int, list[float]]:
    cache: dict[int, list[float]] = {}
    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        if p["item"]["is_en_whitelist"] or cnt < 2:
            continue
        cache[id(p)] = [float(v) for v in score_fn(p, off, cnt)]
    return cache


def calibrate_runtime_gates_dev_only(
    funnel,
    v2_dev_split: Mapping[str, object],
    v3_dev_split: Mapping[str, object],
    v2_score_fn: Callable[[Mapping[str, object], int, int], Sequence[float]],
    v3_score_fn: Callable[[Mapping[str, object], int, int], Sequence[float]],
) -> tuple[float, float, bool, float]:
    """Grid-search `(tau_iso_short, tau_ctx_short)` strictly on `v2_Std14_dev` + `v3_Std14_dev`.

    Requires `v2_Std14_dev["short_word_guard"]["delta_top1"] >= -0.005` and maximizes
    `v2_Std14_dev["delta_top1"] + v3_Std14_dev["delta_top1"]`.
    """
    v2_cache = _precompute_pool_scores(v2_dev_split, v2_score_fn)
    v3_cache = _precompute_pool_scores(v3_dev_split, v3_score_fn)
    v2_lookup = lambda p, _o, _c: v2_cache[id(p)]
    v3_lookup = lambda p, _o, _c: v3_cache[id(p)]

    best_valid: tuple[float, float, float] | None = None  # (obj, tau_iso, tau_ctx)
    best_fallback: tuple[float, float, float, float] | None = None  # (guard_d, obj, tau_iso, tau_ctx)

    for tau_iso in TAU_ISO_SHORT_GRID:
        for tau_ctx in TAU_CTX_SHORT_GRID:
            m_v2 = evaluate_unified_runtime_gated(
                funnel, v2_dev_split, v2_lookup, tau_iso_short=tau_iso, tau_ctx_short=tau_ctx
            )
            m_v3 = evaluate_unified_runtime_gated(
                funnel, v3_dev_split, v3_lookup, tau_iso_short=tau_iso, tau_ctx_short=tau_ctx
            )
            obj = float(m_v2["delta_top1"]) + float(m_v3["delta_top1"])
            guard_d = float(m_v2["short_word_guard"]["delta_top1"])
            if guard_d >= -0.005:
                if best_valid is None or obj > best_valid[0]:
                    best_valid = (obj, tau_iso, tau_ctx)
            if best_fallback is None or (guard_d, obj) > (best_fallback[0], best_fallback[1]):
                best_fallback = (guard_d, obj, tau_iso, tau_ctx)

    if best_valid is not None:
        return best_valid[1], best_valid[2], True, round(best_valid[0], 6)
    assert best_fallback is not None
    return best_fallback[2], best_fallback[3], False, round(best_fallback[1], 6)


# ==================== 4-Thread CPU Latency Benchmark ====================


def benchmark_unified_latency_4t(
    v2_dir: Path,
    vocab,
    unified_mlp_sess: ort.InferenceSession,
    *,
    intra_threads: int = 4,
    warmup: int = 5,
    iters: int = 25,
) -> dict[str, object]:
    """Measure 4-thread CPU E2E latency for fp32/fp16/int8 with unified 15-dim MLP head."""
    sample_cands = ["今天", "明天", "天气", "不错", "我们", "会议", "系统", "方案"]
    sample_ctx = "讨论"
    enc8 = [p3.encode_candidate_masked_ctx(vocab, c, sample_ctx) for c in sample_cands]
    ids8, msk8 = vocab.pad_batch(enc8)
    in8 = {
        "input_ids": np.asarray(ids8, dtype=np.int64),
        "attention_mask": np.asarray(msk8, dtype=np.int64),
    }
    enc16 = enc8 + [p3.encode_candidate_masked_ctx(vocab, c, "") for c in sample_cands]
    ids16, msk16 = vocab.pad_batch(enc16)
    in16 = {
        "input_ids": np.asarray(ids16, dtype=np.int64),
        "attention_mask": np.asarray(msk16, dtype=np.int64),
    }
    dummy_feat = np.zeros((8, len(UNIFIED_FEATURE_NAMES)), dtype=np.float32)

    out: dict[str, object] = {}
    for dt in ("fp32", "fp16", "int8"):
        mpath = v2_dir / f"rerank_{dt}.onnx"
        sess = p3._make_ort_session(mpath, intra_threads=intra_threads)
        for _ in range(warmup):
            _ = sess.run(["seq_logprob_ln"], in8)
            _ = unified_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            _ = sess.run(["seq_logprob_ln"], in16)
            _ = unified_mlp_sess.run(["fused_score"], {"features": dummy_feat})

        t8 = []
        t16 = []
        t_head = []
        for _ in range(iters):
            s = time.perf_counter()
            _ = sess.run(["seq_logprob_ln"], in8)
            _ = unified_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t8.append((time.perf_counter() - s) * 1000.0)

            s = time.perf_counter()
            _ = sess.run(["seq_logprob_ln"], in16)
            _ = unified_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t16.append((time.perf_counter() - s) * 1000.0)

            s = time.perf_counter()
            _ = unified_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t_head.append((time.perf_counter() - s) * 1000.0)

        out[dt] = {
            "intra_threads": intra_threads,
            "iters": iters,
            "single_8cand_plus_unified_mlp_ms": {
                "p50": round(float(np.percentile(t8, 50)), 3),
                "p95": round(float(np.percentile(t8, 95)), 3),
                "mean": round(float(np.mean(t8)), 3),
            },
            "pmi_dual_16cand_plus_unified_mlp_ms": {
                "p50": round(float(np.percentile(t16, 50)), 3),
                "p95": round(float(np.percentile(t16, 95)), 3),
                "mean": round(float(np.mean(t16)), 3),
            },
            "unified_mlp_head_only_ms": {
                "p50": round(float(np.percentile(t_head, 50)), 3),
                "p95": round(float(np.percentile(t_head, 95)), 3),
                "mean": round(float(np.mean(t_head)), 3),
            },
            "within_50ms_guard_pmi_16cand": bool(np.percentile(t16, 95) < 50.0),
        }
        print(
            f"  [latency {dt} 4t] 8-cand+head p50={out[dt]['single_8cand_plus_unified_mlp_ms']['p50']:.2f}ms "
            f"p95={out[dt]['single_8cand_plus_unified_mlp_ms']['p95']:.2f}ms | "
            f"16-cand PMI+head p50={out[dt]['pmi_dual_16cand_plus_unified_mlp_ms']['p50']:.2f}ms "
            f"p95={out[dt]['pmi_dual_16cand_plus_unified_mlp_ms']['p95']:.2f}ms | "
            f"head-only p50={out[dt]['unified_mlp_head_only_ms']['p50']:.3f}ms",
            flush=True,
        )
    return out


# ==================== Main Pipeline ====================


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="TypeNeo P3.5 Unified Contextual PMI Fusion")
    parser.add_argument("--prod-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/prod_v1")
    parser.add_argument("--v2-backbone-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/rerank_v2_500k")
    parser.add_argument("--eval-v2", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v2_stratified.json")
    parser.add_argument("--eval-v3", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v3_sentence.json")
    parser.add_argument("--extra-eval-json", type=Path, action="append", default=[], help="Additional eval JSONs excluded from training & overlap check")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/rerank_v2_fusion")
    parser.add_argument("--pool-cache", type=Path, required=True)
    parser.add_argument("--extra-ctx-target", type=int, default=1600)
    parser.add_argument("--max-prev-ctx-chars", type=int, default=8)
    parser.add_argument("--manifest-tokenizer-file", default="../rerank_v2_500k/char_vocab.json")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    funnel = p3._load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    rerank_mod = p3._load_mod("typeneo_rerank", SCRIPT_DIR / "03_rerank_train.py")

    print(f"[1/7] Loading P2 pool cache: {args.pool_cache}", flush=True)
    cached = pickle.loads(args.pool_cache.read_bytes())
    decoded: dict[str, dict[str, object]] = cached["decoded"]

    print(f"[2/7] Mining {args.extra_ctx_target} disjoint contextual 2-grams & merging train_unified...", flush=True)
    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(args.prod_dir, table=table)
    ctx_train_items = p3.build_extra_disjoint_ctx_train(
        decoder,
        args.eval_v2,
        args.eval_v3,
        extra_eval_paths=args.extra_eval_json,
        target_count=args.extra_ctx_target,
        seed=args.seed,
    )
    decoded_ctx_train = p2.decode_rich_pools(
        decoder, funnel, ctx_train_items, layout_id="Standard14", seed=args.seed + 505
    )
    train_unified, merge_stats = merge_decoded_train_splits([decoded["train_Std14"], decoded_ctx_train])
    overlap_report = assert_zero_eval_overlap(train_unified, [args.eval_v2, args.eval_v3, *args.extra_eval_json])
    print(f"  Merged train_unified stats: {merge_stats}", flush=True)
    print(f"  Disjointness assertion PASS: {overlap_report}", flush=True)

    # Load existing P2 MLP head + manifest (if present; fresh ctx24 bundles may skip P2 baseline)
    manifest_path = args.out_dir / "rerank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    has_p2_mlp = isinstance(manifest.get("fusion_head_mlp"), dict) and bool(manifest["fusion_head_mlp"].get("file"))
    p2_tau_iso_short = float(manifest["fusion_head_mlp"]["short_word_gate_tau"]) if has_p2_mlp else 0.0
    p2_mlp_sess = (
        p3._make_ort_session(args.out_dir / manifest["fusion_head_mlp"]["file"])
        if has_p2_mlp
        else None
    )

    # Score (cond_ln, uncond_ln) for train_unified + 8 eval splits, and raw for P2 baseline
    print("[3/7] Scoring exact masked (cond, uncond) + raw baseline with backbone FP32...", flush=True)
    char_vocab_path = args.v2_backbone_dir / "char_vocab.json"
    char_vocab_bytes = char_vocab_path.read_bytes()
    char_vocab_doc = json.loads(char_vocab_bytes.decode("utf-8"))
    vocab = rerank_mod.CharVocab.from_dict(char_vocab_doc)
    vocab.max_prev_ctx_chars = max(1, min(32, int(args.max_prev_ctx_chars)))
    fp32_sess = p3._make_ort_session(args.v2_backbone_dir / "rerank_fp32.onnx")

    t_s = time.time()
    tr_cond, tr_uncond = p3.score_cond_and_uncond_ort(
        fp32_sess, vocab, train_unified["flat_inputs"], batch_size=128
    )
    raw_scores: dict[str, list[float]] = {}
    cond_scores: dict[str, list[float]] = {}
    uncond_scores: dict[str, list[float]] = {}
    for skey in EVAL_KEYS:
        flat_in = decoded[skey]["flat_inputs"]
        if p2_mlp_sess is not None:
            raw_scores[skey] = p2._score_texts_ort(fp32_sess, vocab, flat_in, batch_size=128)
        cond_scores[skey], uncond_scores[skey] = p3.score_cond_and_uncond_ort(
            fp32_sess, vocab, flat_in, batch_size=128
        )
    print(f"  Scored train_unified + {len(EVAL_KEYS)} eval splits in {time.time() - t_s:.1f}s", flush=True)

    # Train 2 unified 15-feature heads strictly on train_unified
    print("[4/7] Training unified 15-feature linear & residual MLP heads on train_unified...", flush=True)
    w_uni_lin, n_lin_pairs = fit_unified_pmi_linear_head(train_unified, tr_cond, tr_uncond, c_reg=0.25)
    uni_lin_weights_dict = {fn: round(float(wv), 6) for fn, wv in zip(UNIFIED_FEATURE_NAMES, w_uni_lin)}
    print(f"  Unified linear pairs={n_lin_pairs} weights={uni_lin_weights_dict}", flush=True)

    uni_mlp_path = args.out_dir / "fusion_head_unified_pmi_mlp.onnx"
    uni_mlp_sess, uni_mlp_meta = fit_unified_pmi_mlp_head(
        train_unified, tr_cond, tr_uncond, uni_mlp_path, seed=args.seed
    )
    print(
        f"  Unified MLP pairs={uni_mlp_meta['n_train_pairs']} alpha={uni_mlp_meta['final_alpha']} "
        f"loss {uni_mlp_meta['train_losses'][0]:.4f}->{uni_mlp_meta['train_losses'][-1]:.4f}",
        flush=True,
    )

    def make_p2_fn(raw_vec: Sequence[float]):
        def _fn(pool_entry: Mapping[str, object], off: int, cnt: int):
            X = p2.extract_pool_features(pool_entry, raw_vec[off : off + cnt])
            return p2_mlp_sess.run(["fused_score"], {"features": X})[0]

        return _fn

    def make_uni_lin_fn(cond_vec: Sequence[float], uncond_vec: Sequence[float]):
        def _fn(pool_entry: Mapping[str, object], off: int, cnt: int):
            X = extract_unified_pmi_features(pool_entry, cond_vec[off : off + cnt], uncond_vec[off : off + cnt])
            return X @ w_uni_lin

        return _fn

    def make_uni_mlp_fn(cond_vec: Sequence[float], uncond_vec: Sequence[float]):
        def _fn(pool_entry: Mapping[str, object], off: int, cnt: int):
            X = extract_unified_pmi_features(pool_entry, cond_vec[off : off + cnt], uncond_vec[off : off + cnt])
            return uni_mlp_sess.run(["fused_score"], {"features": X})[0]

        return _fn

    # Dev-only calibration of (tau_iso_short, tau_ctx_short)
    print("[5/7] Calibrating (tau_iso_short, tau_ctx_short) strictly on v2_Std14_dev + v3_Std14_dev...", flush=True)
    lin_tau_iso, lin_tau_ctx, lin_guard_ok, lin_obj = calibrate_runtime_gates_dev_only(
        funnel,
        decoded["v2_Std14_dev"],
        decoded["v3_Std14_dev"],
        make_uni_lin_fn(cond_scores["v2_Std14_dev"], uncond_scores["v2_Std14_dev"]),
        make_uni_lin_fn(cond_scores["v3_Std14_dev"], uncond_scores["v3_Std14_dev"]),
    )
    mlp_tau_iso, mlp_tau_ctx, mlp_guard_ok, mlp_obj = calibrate_runtime_gates_dev_only(
        funnel,
        decoded["v2_Std14_dev"],
        decoded["v3_Std14_dev"],
        make_uni_mlp_fn(cond_scores["v2_Std14_dev"], uncond_scores["v2_Std14_dev"]),
        make_uni_mlp_fn(cond_scores["v3_Std14_dev"], uncond_scores["v3_Std14_dev"]),
    )
    print(
        f"  p35_unified_pmi_linear: tau_iso={lin_tau_iso}, tau_ctx={lin_tau_ctx}, "
        f"guard_ok={lin_guard_ok}, dev_obj={lin_obj:+.6f}",
        flush=True,
    )
    print(
        f"  p35_unified_pmi_mlp:    tau_iso={mlp_tau_iso}, tau_ctx={mlp_tau_ctx}, "
        f"guard_ok={mlp_guard_ok}, dev_obj={mlp_obj:+.6f}",
        flush=True,
    )

    # Evaluate strategies under identical runtime-observable gating contract
    strategy_specs: dict[str, tuple] = {}
    if p2_mlp_sess is not None:
        strategy_specs["p2_mlp_runtime_gated"] = (
            lambda ek: make_p2_fn(raw_scores[ek]),
            p2_tau_iso_short,
            0.0,
        )
    strategy_specs["p35_unified_pmi_linear"] = (
        lambda ek: make_uni_lin_fn(cond_scores[ek], uncond_scores[ek]),
        lin_tau_iso,
        lin_tau_ctx,
    )
    strategy_specs["p35_unified_pmi_mlp"] = (
        lambda ek: make_uni_mlp_fn(cond_scores[ek], uncond_scores[ek]),
        mlp_tau_iso,
        mlp_tau_ctx,
    )

    strategy_results: dict[str, dict[str, object]] = {}
    print("\n=== P3.5 Runtime-Observable Gated Results (uses ONLY has_prev & len(zh[0])<=2) ===", flush=True)
    for sname, (fn_factory, t_iso, t_ctx) in strategy_specs.items():
        strategy_results[sname] = {
            ek: evaluate_unified_runtime_gated(
                funnel,
                decoded[ek],
                fn_factory(ek),
                tau_iso_short=t_iso,
                tau_ctx_short=t_ctx,
            )
            for ek in EVAL_KEYS
        }
        v2d = strategy_results[sname]["v2_Std14_dev"]
        v2t = strategy_results[sname]["v2_Std14_test"]
        v3d = strategy_results[sname]["v3_Std14_dev"]
        v3t = strategy_results[sname]["v3_Std14_test"]
        print(
            f"  {sname:24s} | v2_dev {v2d['delta_top1']:+.4f} (p={v2d['mcnemar']['p_value']:.4f}, sh={v2d['short_word_guard']['delta_top1']:+.4f}) "
            f"| v2_test {v2t['delta_top1']:+.4f} (p={v2t['mcnemar']['p_value']:.4f}) "
            f"| v3_dev {v3d['delta_top1']:+.4f} (p={v3d['mcnemar']['p_value']:.4f}) "
            f"| v3_test {v3t['delta_top1']:+.4f} (p={v3t['mcnemar']['p_value']:.4f})",
            flush=True,
        )

    # Select winner strictly on dev (v2_Std14_dev + v3_Std14_dev, tie-break v2_Low14_dev + v3_Low14_dev)
    def _dev_rank(sname: str) -> tuple[float, float]:
        r = strategy_results[sname]
        return (
            float(r["v2_Std14_dev"]["delta_top1"]) + float(r["v3_Std14_dev"]["delta_top1"]),
            float(r["v2_Low14_dev"]["delta_top1"]) + float(r["v3_Low14_dev"]["delta_top1"]),
        )

    winner_name = max(strategy_specs.keys(), key=_dev_rank)
    print(f"  Winner (dev-only selection): {winner_name}", flush=True)

    # Check re-plan conditions explicitly
    p2_v2_dev = (
        float(strategy_results["p2_mlp_runtime_gated"]["v2_Std14_dev"]["delta_top1"])
        if "p2_mlp_runtime_gated" in strategy_results
        else 0.0
    )
    lin_v2_dev = float(strategy_results["p35_unified_pmi_linear"]["v2_Std14_dev"]["delta_top1"])
    mlp_v2_dev = float(strategy_results["p35_unified_pmi_mlp"]["v2_Std14_dev"]["delta_top1"])
    both_guard_failed = (not lin_guard_ok) and (not mlp_guard_ok)
    both_underperform_p2 = (lin_v2_dev - p2_v2_dev < -0.005) and (mlp_v2_dev - p2_v2_dev < -0.005)
    replan_flags = {
        "zero_eval_overlap_ok": True,
        "both_unified_heads_failed_short_guard": both_guard_failed,
        "both_unified_heads_underperform_p2_gt_0_5pct_v2_dev": both_underperform_p2,
        "p35_lin_vs_p2_v2_Std14_dev": round(lin_v2_dev - p2_v2_dev, 6),
        "p35_mlp_vs_p2_v2_Std14_dev": round(mlp_v2_dev - p2_v2_dev, 6),
    }
    print(f"  Re-plan checks: {replan_flags}", flush=True)

    # Save fusion_head_unified_pmi_linear.json
    uni_lin_payload = {
        "schema_version": 1,
        "head_type": "unified_pmi_pairwise_logistic_runtime_gated",
        "backbone_model_id": str(manifest.get("model_id", "typeneo_char_causal_lm_6x384_v2_500k")),
        "feature_names": list(UNIFIED_FEATURE_NAMES),
        "weights_f32": [_f32(float(w)) for w in w_uni_lin],
        "intercept_f32": 0.0,
        "tau_iso_short": float(lin_tau_iso),
        "tau_ctx_short": float(lin_tau_ctx),
        "n_train_pairs": int(n_lin_pairs),
        "n_train_items": int(merge_stats["n_merged_pools"]),
        "runtime_gate_rule": RUNTIME_GATE_RULE,
        "attention_mask_rule": "[1] + [0]*len(ctx) + [1]*(len(cand) + 1)",
    }
    uni_lin_path = args.out_dir / "fusion_head_unified_pmi_linear.json"
    uni_lin_bytes = json.dumps(uni_lin_payload, ensure_ascii=False, indent=2).encode("utf-8")
    uni_lin_path.write_bytes(uni_lin_bytes)

    # Full-stream FP16 & INT8 quantization parity for dev-selected winner
    print(f"[6/7] Running full-stream FP16/INT8 quantization parity for winner={winner_name}...", flush=True)
    _, win_t_iso, win_t_ctx = strategy_specs[winner_name]
    quant_parity: dict[str, object] = {}
    for dt in ("fp16", "int8"):
        qsess = p3._make_ort_session(args.v2_backbone_dir / f"rerank_{dt}.onnx")
        q_out = {}
        for ek in ("v2_Std14_test", "v3_Std14_test"):
            flat_in = decoded[ek]["flat_inputs"]
            if winner_name == "p2_mlp_runtime_gated":
                q_raw = p2._score_texts_ort(qsess, vocab, flat_in, batch_size=128)
                q_fn = make_p2_fn(q_raw)
            else:
                q_cond, q_uncond = p3.score_cond_and_uncond_ort(qsess, vocab, flat_in, batch_size=128)
                q_fn = (
                    make_uni_lin_fn(q_cond, q_uncond)
                    if winner_name == "p35_unified_pmi_linear"
                    else make_uni_mlp_fn(q_cond, q_uncond)
                )
            q_out[ek] = evaluate_unified_runtime_gated(
                funnel,
                decoded[ek],
                q_fn,
                tau_iso_short=win_t_iso,
                tau_ctx_short=win_t_ctx,
            )
        quant_parity[dt] = q_out
        print(
            f"  [quant {dt} | {winner_name}] v2_test T1={q_out['v2_Std14_test']['rerank_top1']:.4f} "
            f"({q_out['v2_Std14_test']['delta_top1']:+.4f}) | "
            f"v3_test T1={q_out['v3_Std14_test']['rerank_top1']:.4f} "
            f"({q_out['v3_Std14_test']['delta_top1']:+.4f})",
            flush=True,
        )

    print("[7/7] Running 4-thread CPU latency benchmark & updating manifest/report...", flush=True)
    latency_4t = benchmark_unified_latency_4t(
        args.v2_backbone_dir,
        vocab,
        uni_mlp_sess,
        intra_threads=4,
    )

    # Update rerank_manifest.json (preserving fusion_head_linear, fusion_head_mlp, p3_dual_regime)
    manifest["max_prev_ctx_chars"] = max(1, min(32, int(args.max_prev_ctx_chars)))
    manifest["tokenizer"] = {
        "type": "char_level",
        "file": args.manifest_tokenizer_file,
        "sha256": sha256_hex(char_vocab_bytes),
        "vocab_size": int(char_vocab_doc.get("vocab_size", len(char_vocab_doc["tokens"]))),
        "pad_id": int(char_vocab_doc["pad_id"]),
        "unk_id": int(char_vocab_doc["unk_id"]),
        "bos_id": int(char_vocab_doc["bos_id"]),
        "eos_id": int(char_vocab_doc["eos_id"]),
    }
    manifest["p35_unified_fusion"] = {
        "selected_winner_dev_only": winner_name,
        "feature_count": len(UNIFIED_FEATURE_NAMES),
        "runtime_gate_rule": RUNTIME_GATE_RULE,
        "fusion_head_unified_pmi_linear": {
            "file": uni_lin_path.name,
            "sha256": sha256_hex(uni_lin_bytes),
            "size_bytes": len(uni_lin_bytes),
            "tau_iso_short": float(lin_tau_iso),
            "tau_ctx_short": float(lin_tau_ctx),
        },
        "fusion_head_unified_pmi_mlp": {
            "file": uni_mlp_path.name,
            "sha256": uni_mlp_meta["sha256"],
            "size_bytes": uni_mlp_meta["size_bytes"],
            "tau_iso_short": float(mlp_tau_iso),
            "tau_ctx_short": float(mlp_tau_ctx),
        },
        "latency_4t_cpu": latency_4t,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save P3.5 report JSON
    report = {
        "schema_version": "typeneo_p35_unified_pmi_v1",
        "created_at_epoch": int(time.time()),
        "seed": args.seed,
        "feature_names": list(UNIFIED_FEATURE_NAMES),
        "feature_count": len(UNIFIED_FEATURE_NAMES),
        "train_merge_stats": merge_stats,
        "overlap_check": overlap_report,
        "runtime_gate_rule": RUNTIME_GATE_RULE,
        "calibrated_hyperparams_dev_only": {
            "p2_mlp_runtime_gated": {
                "tau_iso_short": float(p2_tau_iso_short),
                "tau_ctx_short": 0.0,
            },
            "p35_unified_pmi_linear": {
                "tau_iso_short": float(lin_tau_iso),
                "tau_ctx_short": float(lin_tau_ctx),
                "v2_dev_short_guard_satisfied": lin_guard_ok,
                "dev_objective_v2_plus_v3": lin_obj,
                "n_train_pairs": int(n_lin_pairs),
            },
            "p35_unified_pmi_mlp": {
                "tau_iso_short": float(mlp_tau_iso),
                "tau_ctx_short": float(mlp_tau_ctx),
                "v2_dev_short_guard_satisfied": mlp_guard_ok,
                "dev_objective_v2_plus_v3": mlp_obj,
                "n_train_pairs": int(uni_mlp_meta["n_train_pairs"]),
            },
        },
        "unified_pmi_linear_weights": uni_lin_weights_dict,
        "unified_pmi_mlp_meta": uni_mlp_meta,
        "selected_winner_dev_only": winner_name,
        "replan_checks": replan_flags,
        "strategies": strategy_results,
        "quant_parity_winner": quant_parity,
        "latency_4t_cpu": latency_4t,
        "tokenizer_manifest_block": manifest["tokenizer"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = args.out_dir / "p35_unified_pmi_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved P3.5 bundle to {args.out_dir} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
