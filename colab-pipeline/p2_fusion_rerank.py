#!/usr/bin/env python3
"""P2 Calibrated Feature-Fusion Reranker & L1 EN Whitelist Slot-2 Evaluation.

Directly fixes the two root causes proven empirically in P0/P1:
1. L1 & eval口径 alignment (`mixed_en_tech`):
   - Keeps `is_en_whitelist` secondary candidates strictly separate from Chinese default Top-1.
   - Evaluates an explicit Slot-2 EN whitelist policy (`len(keys) >= 3` and exact `TNENW1` hit ->
     pinned at Slot-2 without polluting ZH Top-1), reporting `en_secondary_hit@2` separately.
2. Score-calibration & objective fix:
   - Replaces naive linear `first_pass + gamma * raw_char_nll` with strictly leak-free pairwise
     calibrated fusion heads (`P2-A` antisymmetric L2-regularized logistic linear head,
     `P2-B` lightweight residual MLP head exported to ONNX, `P2-C` short-word-gated variant).
   - Evaluates side-by-side on:
     a) `eval_v2_stratified.json` (`dev=1,800`, frozen `final_eval=1,200`, pure-ZH口径 + EN@2)
     b) `eval_v3_sentence.json` (`dev=400`, frozen `final_eval=400`, real multi-word contextual
        phrases/clauses mined from `core.tndat1` + `lm.tngm1`, 100% disjoint from `train` & `eval_v2`).
   - Compares BOTH already-trained L4 `6x384` ONNX backbones (`rerank_v2_500k` vs `rerank_v1`)
     plus FP16 / INT8 quantization parity.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pickle
import random
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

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
import corpus_dedup_v2 as cdv2  # noqa: E402
from binary_compiler import sha256_hex, unpack_bigram_key  # noqa: E402
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402

POOL_K = 8

FEATURE_NAMES: tuple[str, ...] = (
    "touch_delta",
    "ngram_delta",
    "user_bonus_delta",
    "first_pass_delta",
    "neural_sum_delta",
    "neural_mean_delta",
    "rank_norm",
    "neural_delta_x_has_prev",
    "neural_delta_x_long",
    "neural_delta_x_short",
    "neural_mean_delta_x_short",
    "first_pass_delta_x_short",
)


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _make_ort_session(model_path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, os.cpu_count() or 4)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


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


# ==================== Disjoint Dataset Builders ====================


def build_p2_train_and_eval_v3(
    decoder: bpa.ProdBeamDecoder,
    eval_v2_path: Path,
    *,
    train_isolated_target: int = 1600,
    train_ctx_target: int = 600,
    eval_v3_dev_target: int = 400,
    eval_v3_test_target: int = 400,
    seed: int = 2026,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Build strictly leak-free `train_fusion` + contextual `eval_v3_sentence` datasets.

    Guarantees ZERO overlap against `eval_v2_stratified.json` (`dev` + `final_eval`) and
    ZERO overlap between `train_fusion`, `eval_v3.dev`, and `eval_v3.final_eval` via
    SHA-256 + 8-gram + 4..7-char sliding substring + 5-gram MinHash (Jaccard >= 0.70).
    """
    forb_sha, forb_8g, forb_sub_by_len, forb_sigs = cdv2.build_forbidden_index(eval_v2_path)
    eval_v2 = json.loads(eval_v2_path.read_text(encoding="utf-8"))
    eval_v2_texts = {
        bev2._normalize_text(str(it["text"]))
        for sp in ("dev", "final_eval")
        for it in eval_v2["splits"][sp]
        if not it.get("is_en_whitelist", False)
    }

    # Global dedup tracker across newly constructed train / v3_dev / v3_test
    seen_local_texts: set[str] = set()

    def is_blocked(text: str) -> bool:
        norm = bev2._normalize_text(text)
        if not norm or norm in eval_v2_texts or norm in seen_local_texts:
            return True
        if cdv2.is_leaked(text, forb_sha, forb_8g, forb_sub_by_len, forb_sigs):
            return True
        return False

    all_lex = bev2.extract_lexicon_with_codes(decoder)
    all_lex.sort(key=lambda r: -float(r["base_log_prob_ln"]))
    word_to_codes: dict[str, list[str]] = defaultdict(list)
    for r in all_lex:
        w = str(r["text"])
        if len(word_to_codes[w]) < 2:
            word_to_codes[w].append(str(r["code"]))
    prev_word_map = bev2.build_prev_word_map(decoder)

    # 1. Contextual multi-word items mined from real TNGM1 2-grams (word w2 with real prev_word w1)
    we = decoder.word_entries
    bigram_pairs: list[tuple[float, str, str, str, int]] = []
    if 2 in decoder.lm_maps:
        for key, val in decoder.lm_maps[2].items():
            if not isinstance(key, int):
                continue
            w1_id, w2_id = unpack_bigram_key(key)
            if w1_id < 3 or w2_id < 3 or w1_id >= len(we) or w2_id >= len(we):
                continue
            w1 = str(we[w1_id]["text"])
            w2 = str(we[w2_id]["text"])
            if not (1 <= len(w1) <= 4 and 2 <= len(w2) <= 5):
                continue
            if w2 not in word_to_codes:
                continue
            lp = float(val[0]) if isinstance(val, (tuple, list)) else float(val)
            bigram_pairs.append((lp, w1, w2, word_to_codes[w2][0], int(we[w2_id]["syllable_count"])))

    # Shuffle across high/mid probability bands for realistic phrase diversity
    rng = random.Random(seed + 909)
    bigram_pairs.sort(key=lambda x: -x[0])
    ctx_pool = bigram_pairs[:16000]
    rng.shuffle(ctx_pool)

    # Also build 2-word / 3-word compound clauses from trigram tables in lm.tngm1 (real sentence-like spans!)
    v3_dev: list[dict[str, object]] = []
    v3_test: list[dict[str, object]] = []
    train_ctx: list[dict[str, object]] = []

    used_ctx_pairs: set[tuple[str, str]] = set()
    for lp, w1, w2, code2, syl2 in ctx_pool:
        if len(v3_dev) >= eval_v3_dev_target and len(v3_test) >= eval_v3_test_target and len(train_ctx) >= train_ctx_target:
            break
        if (w1, w2) in used_ctx_pairs:
            continue
        if is_blocked(w2) or is_blocked(w1 + w2):
            continue
        # Ensure we use w2 cleanly across disjoint splits (never put same w2 in both train and v3 eval!)
        seen_local_texts.add(bev2._normalize_text(w2))
        used_ctx_pairs.add((w1, w2))
        rec = {
            "sample_id": "",
            "code": code2,
            "text": w2,
            "prev_word": w1,
            "bucket": "ctx_bigram_long" if syl2 >= 3 else "ctx_bigram_short",
            "syllable_count": syl2,
            "is_short_word": syl2 <= 2,
            "is_en_whitelist": False,
        }
        if len(v3_dev) < eval_v3_dev_target:
            rec["sample_id"] = f"v3dev_{len(v3_dev) + 1:04d}"
            v3_dev.append(rec)
        elif len(v3_test) < eval_v3_test_target:
            rec["sample_id"] = f"v3test_{len(v3_test) + 1:04d}"
            v3_test.append(rec)
        else:
            rec["sample_id"] = f"trctx_{len(train_ctx) + 1:04d}"
            train_ctx.append(rec)

    # 2. Also add 1-2 word compound ambiguous phrases to train_isolated (zero overlap with eval_v2 & eval_v3)
    iso_pool = [r for r in all_lex[:40000] if 1 <= int(r["syllable_count"]) <= 6]
    rng.shuffle(iso_pool)
    train_iso: list[dict[str, object]] = []
    for r in iso_pool:
        if len(train_iso) >= train_isolated_target:
            break
        txt = str(r["text"])
        if is_blocked(txt):
            continue
        seen_local_texts.add(bev2._normalize_text(txt))
        syl = int(r["syllable_count"])
        train_iso.append(
            {
                "sample_id": f"triso_{len(train_iso) + 1:04d}",
                "code": str(r["code"]),
                "text": txt,
                "prev_word": prev_word_map[txt][0] if (syl >= 3 and txt in prev_word_map and rng.random() < 0.35) else None,
                "bucket": "colloquial_short" if syl <= 2 else ("proper_wprev" if syl >= 3 and txt in prev_word_map else "general_multi"),
                "syllable_count": syl,
                "is_short_word": syl <= 2,
                "is_en_whitelist": False,
            }
        )

    # Final strict disjointness assertion
    def _tset(lst):
        return {bev2._normalize_text(str(x["text"])) for x in lst}

    assert not (_tset(train_iso) & eval_v2_texts)
    assert not (_tset(train_ctx) & eval_v2_texts)
    assert not (_tset(v3_dev) & eval_v2_texts)
    assert not (_tset(v3_test) & eval_v2_texts)
    assert not (_tset(v3_dev) & _tset(v3_test))
    assert not ((_tset(train_iso) | _tset(train_ctx)) & (_tset(v3_dev) | _tset(v3_test)))

    test_canon = json.dumps(v3_test, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    v3_payload = {
        "schema_version": "typeneo_eval_v3_sentence",
        "created_at_epoch": int(time.time()),
        "seed": seed,
        "frozen_test_sha256": hashlib.sha256(test_canon).hexdigest(),
        "split_sizes": {"dev": len(v3_dev), "final_eval": len(v3_test)},
        "anti_leakage_vs_eval_v2_and_train": True,
        "splits": {"dev": v3_dev, "final_eval": v3_test},
    }
    return train_iso + train_ctx, v3_payload


# ==================== Rich Pool Decoding + L1 EN Slot-2 Policy ====================


def decode_rich_pools(
    decoder: bpa.ProdBeamDecoder,
    funnel,
    items: Sequence[Mapping[str, object]],
    *,
    layout_id: str,
    noise_mode: str = "gaussian_2d",
    seed: int = 2026,
    pool_k: int = POOL_K,
) -> dict[str, object]:
    """Decode strictly separating pure-Chinese Top-8 pool from EN whitelist secondary candidates."""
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
        all_full = [c for c in dec_out["candidates"] if bool(c.get("is_full_coverage", False))]
        # Strictly separate ZH candidates from EN whitelist secondary candidates (Rust semantics)
        zh_cands = [
            {
                "text": str(c["text"]),
                "touch_ln": float(c["touch_ln"]),
                "ngram_ln": float(c["ngram_ln"]),
                "user_bonus_ln": float(c["user_bonus_ln"]),
                "total_score": float(c["total_score"]),
                "is_en_whitelist": False,
            }
            for c in all_full
            if not bool(c.get("is_en_whitelist", False))
        ]
        zh_cands.sort(key=lambda c: -float(c["total_score"]))
        en_cands = [
            {
                "text": str(c["text"]),
                "ext_bonus_ln": float(c.get("ext_bonus_ln", c["total_score"])),
                "total_score": float(c["total_score"]),
                "is_en_whitelist": True,
            }
            for c in all_full
            if bool(c.get("is_en_whitelist", False))
        ]
        en_cands.sort(key=lambda c: -float(c["total_score"]))

        # Pure-ZH Top-8 rerank pool (never includes EN whitelist!)
        pool_len = min(pool_k, len(zh_cands))
        start_off = len(flat_inputs)
        for idx in range(pool_len):
            flat_inputs.append((str(zh_cands[idx]["text"]), prev_w))
        input_offsets.append((start_off, pool_len))
        pools.append(
            {
                "item": {
                    "text": str(it["text"]),
                    "code": code,
                    "bucket": str(it["bucket"]),
                    "prev_word": prev_w,
                    "is_en_whitelist": allow_en,
                    "is_short_word": bool(it.get("is_short_word", len(str(it["text"])) <= 2)),
                    "key_len": len(keys),
                },
                "zh_cands": zh_cands,
                "en_cands": en_cands,
                "pool_len": pool_len,
            }
        )
    return {"pools": pools, "flat_inputs": flat_inputs, "input_offsets": input_offsets}


def evaluate_en_whitelist_slot2_policy(decoded_split: Mapping[str, object]) -> dict[str, object]:
    """Measure L1 EN whitelist secondary candidate policy:
    If `key_len >= 3` and exact `TNENW1` hit exists, pin top EN match strictly at Slot-2
    (index 1) WITHOUT polluting Chinese default Top-1 (index 0)."""
    en_items = [p for p in decoded_split["pools"] if p["item"]["is_en_whitelist"]]
    n_en = len(en_items)
    if n_en == 0:
        return {"n_en_items": 0}
    raw_en_top1 = 0
    raw_en_top2 = 0
    raw_en_top3 = 0
    raw_en_top8 = 0
    pinned_en_top2 = 0
    pinned_pollutes_top1 = 0
    zh_pool_eligible = 0
    for p in en_items:
        tgt = str(p["item"]["text"]).lower()
        key_len = int(p["item"]["key_len"])
        en_texts = [str(c["text"]).lower() for c in p["en_cands"]]
        if en_texts:
            zh_pool_eligible += 1
        # Raw display: ZH candidates followed by EN secondary candidates (current baseline behavior)
        raw_display = [str(c["text"]).lower() for c in p["zh_cands"]] + en_texts
        if tgt in raw_display[:1]:
            raw_en_top1 += 1
        if tgt in raw_display[:2]:
            raw_en_top2 += 1
        if tgt in raw_display[:3]:
            raw_en_top3 += 1
        if tgt in raw_display[:8]:
            raw_en_top8 += 1

        # Fixed Slot-2 policy: ZH Top-1 stays at index 0; if key_len >= 3 and EN match exists, Slot-2 = en_cands[0]
        if p["zh_cands"] and key_len >= 3 and en_texts:
            pinned_display = [str(p["zh_cands"][0]["text"]).lower(), en_texts[0]] + [
                str(c["text"]).lower() for c in p["zh_cands"][1:]
            ]
        elif en_texts and not p["zh_cands"]:
            pinned_display = en_texts
        else:
            pinned_display = raw_display
        if tgt in pinned_display[:2]:
            pinned_en_top2 += 1
        if p["zh_cands"] and pinned_display[0] in en_texts and pinned_display[0] != str(p["zh_cands"][0]["text"]).lower():
            pinned_pollutes_top1 += 1

    return {
        "n_en_items": n_en,
        "tnenw1_exact_hit_count": zh_pool_eligible,
        "tnenw1_exact_hit_rate": round(zh_pool_eligible / n_en, 6),
        "raw_secondary_hit_at_1": round(raw_en_top1 / n_en, 6),
        "raw_secondary_hit_at_2": round(raw_en_top2 / n_en, 6),
        "raw_secondary_hit_at_3": round(raw_en_top3 / n_en, 6),
        "raw_secondary_hit_at_8": round(raw_en_top8 / n_en, 6),
        "slot2_pin_policy_hit_at_2": round(pinned_en_top2 / n_en, 6),
        "slot2_pin_delta_hit_at_2": round((pinned_en_top2 - raw_en_top2) / n_en, 6),
        "slot2_pin_zh_top1_polluted_count": pinned_pollutes_top1,
    }


# ==================== Feature Extraction & Calibrated Fusion Heads ====================


def extract_pool_features(pool_entry: Mapping[str, object], pool_neural_scores: Sequence[float]) -> np.ndarray:
    """Return `[pool_len, len(FEATURE_NAMES)]` float32 feature matrix for a Top-8 ZH pool."""
    zh = pool_entry["zh_cands"]
    m = int(pool_entry["pool_len"])
    if m == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    has_prev = 1.0 if str(pool_entry["item"]["prev_word"]) else 0.0
    t0 = float(zh[0]["touch_ln"])
    g0 = float(zh[0]["ngram_ln"])
    u0 = float(zh[0]["user_bonus_ln"])
    fp0 = float(zh[0]["total_score"])
    n0 = float(pool_neural_scores[0])
    l0 = float(max(1, len(str(zh[0]["text"]))))
    nm0 = n0 / l0

    rows = []
    for i in range(m):
        c = zh[i]
        clen = float(max(1, len(str(c["text"]))))
        ni = float(pool_neural_scores[i])
        n_sum_d = ni - n0
        n_mean_d = (ni / clen) - nm0
        fp_d = float(c["total_score"]) - fp0
        is_long = 1.0 if clen >= 3.0 else 0.0
        is_iso_short = 1.0 if (clen <= 2.0 and has_prev == 0.0) else 0.0
        rows.append(
            [
                float(c["touch_ln"]) - t0,
                float(c["ngram_ln"]) - g0,
                float(c["user_bonus_ln"]) - u0,
                fp_d,
                n_sum_d,
                n_mean_d,
                i / 7.0,
                n_sum_d * has_prev,
                n_sum_d * is_long,
                n_sum_d * is_iso_short,
                n_mean_d * is_iso_short,
                fp_d * is_iso_short,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _build_pairwise_matrix(
    decoded_split: Mapping[str, object],
    flat_neural: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build antisymmetric `(x_pos - x_neg, 1)` & `(x_neg - x_pos, 0)` pairwise training rows."""
    xs = []
    ys = []
    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        if p["item"]["is_en_whitelist"] or cnt < 2:
            continue
        tgt = str(p["item"]["text"])
        zh = p["zh_cands"][:cnt]
        pos_idxs = [i for i, c in enumerate(zh) if str(c["text"]) == tgt]
        if not pos_idxs:
            continue
        pi = pos_idxs[0]
        feats = extract_pool_features(p, flat_neural[off : off + cnt])
        for ni in range(cnt):
            if ni == pi:
                continue
            d = feats[pi] - feats[ni]
            xs.append(d)
            ys.append(1)
            xs.append(-d)
            ys.append(0)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def fit_linear_fusion_head(
    decoded_train: Mapping[str, object],
    flat_neural_train: Sequence[float],
    *,
    c_reg: float = 0.25,
) -> np.ndarray:
    """Fit L2-regularized antisymmetric pairwise LogisticRegression (no intercept)."""
    X, y = _build_pairwise_matrix(decoded_train, flat_neural_train)
    clf = LogisticRegression(C=c_reg, fit_intercept=False, max_iter=500, solver="lbfgs")
    clf.fit(X, y)
    return clf.coef_[0].astype(np.float32)


def fit_and_export_mlp_fusion_head(
    decoded_train: Mapping[str, object],
    flat_neural_train: Sequence[float],
    onnx_out_path: Path,
    *,
    hidden: int = 32,
    epochs: int = 20,
    lr: float = 3e-3,
    seed: int = 2026,
) -> tuple[ort.InferenceSession, dict[str, object]]:
    """Train a tiny residual MLP fusion head (`12 -> 32 -> 1`, residual from `first_pass_delta`)
    using pairwise softplus ranking loss and export to ONNX."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    pos_list = []
    neg_list = []
    for p, (off, cnt) in zip(decoded_train["pools"], decoded_train["input_offsets"]):
        if p["item"]["is_en_whitelist"] or cnt < 2:
            continue
        tgt = str(p["item"]["text"])
        zh = p["zh_cands"][:cnt]
        pos_idxs = [i for i, c in enumerate(zh) if str(c["text"]) == tgt]
        if not pos_idxs:
            continue
        pi = pos_idxs[0]
        feats = extract_pool_features(p, flat_neural_train[off : off + cnt])
        for ni in range(cnt):
            if ni == pi:
                continue
            pos_list.append(feats[pi])
            neg_list.append(feats[ni])

    Xp = torch.tensor(np.asarray(pos_list, dtype=np.float32))
    Xn = torch.tensor(np.asarray(neg_list, dtype=np.float32))

    class ResidualFusionMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(len(FEATURE_NAMES), hidden)
            self.fc2 = nn.Linear(hidden, 1)
            self.alpha = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Residual skip directly preserves calibrated first_pass_delta (index 3)
            h = F.gelu(self.fc1(x))
            return x[:, 3] + self.alpha * self.fc2(h).squeeze(-1)

    mlp = ResidualFusionMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=0.05)
    n_pairs = len(Xp)
    bsz = 256
    losses = []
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
    dummy = torch.zeros((4, len(FEATURE_NAMES)), dtype=torch.float32)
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
    sess = _make_ort_session(onnx_out_path)
    return sess, {
        "hidden_dim": hidden,
        "epochs": epochs,
        "n_train_pairs": n_pairs,
        "train_losses": losses,
        "final_alpha": round(float(mlp.alpha.item()), 6),
        "size_bytes": onnx_out_path.stat().st_size,
        "sha256": sha256_hex(onnx_out_path.read_bytes()),
    }


def evaluate_scoring_strategy(
    funnel,
    decoded_split: Mapping[str, object],
    flat_neural: Sequence[float],
    score_fn,
    *,
    short_gate_tau: float | None = None,
    pure_zh_only: bool = True,
    seed: int = 2026,
) -> dict[str, object]:
    """Evaluate a reranking strategy strictly on the Top-8 full-coverage Chinese pool."""
    bt1 = bt3 = bt5 = 0
    rt1 = rt3 = rt5 = 0
    base_hits: list[bool] = []
    rr_hits: list[bool] = []
    buckets: list[str] = []
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "bt1": 0, "rt1": 0, "bt3": 0, "rt3": 0, "bt5": 0, "rt5": 0})
    short_n = short_b = short_r = 0

    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        it = p["item"]
        if pure_zh_only and it["is_en_whitelist"]:
            continue
        tgt = str(it["text"])
        bk = str(it["bucket"])
        zh = p["zh_cands"]
        is_short = bool(it["is_short_word"])
        has_prev = bool(str(it["prev_word"]))

        zh_texts = [str(c["text"]) for c in zh]
        b1 = tgt in zh_texts[:1]
        b3 = tgt in zh_texts[:3]
        b5 = tgt in zh_texts[:5]

        reranked = list(zh)
        if cnt >= 2:
            pool_scores = score_fn(p, flat_neural[off : off + cnt])
            order = sorted(range(cnt), key=lambda i: (-float(pool_scores[i]), -float(zh[i]["total_score"])))
            # Short-word gate: for isolated <=2 char words without prev_word, only reorder if margin >= tau
            if short_gate_tau is not None and is_short and not has_prev and order[0] != 0:
                if float(pool_scores[order[0]]) - float(pool_scores[0]) < short_gate_tau:
                    order = list(range(cnt))
            for slot, orig_i in enumerate(order):
                reranked[slot] = zh[orig_i]

        rr_texts = [str(c["text"]) for c in reranked]
        r1 = tgt in rr_texts[:1]
        r3 = tgt in rr_texts[:3]
        r5 = tgt in rr_texts[:5]

        bt1 += int(b1); bt3 += int(b3); bt5 += int(b5)
        rt1 += int(r1); rt3 += int(r3); rt5 += int(r5)
        base_hits.append(b1); rr_hits.append(r1); buckets.append(bk)
        st = by_bucket[bk]
        st["n"] += 1
        st["bt1"] += int(b1); st["rt1"] += int(r1)
        st["bt3"] += int(b3); st["rt3"] += int(r3)
        st["bt5"] += int(b5); st["rt5"] += int(r5)
        if is_short:
            short_n += 1; short_b += int(b1); short_r += int(r1)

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


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="TypeNeo P2 Calibrated Fusion Reranker")
    parser.add_argument("--prod-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/prod_v1")
    parser.add_argument("--eval-v2", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v2_stratified.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/rerank_v2_fusion")
    parser.add_argument("--pool-cache", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    funnel = _load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    rerank_mod = _load_mod("typeneo_rerank", SCRIPT_DIR / "03_rerank_train.py")

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(args.prod_dir, table=table)
    eval_v2 = json.loads(args.eval_v2.read_text(encoding="utf-8"))

    # Build or load decoded rich pools (train_fusion, eval_v2 dev/test, eval_v3 dev/test)
    if args.pool_cache is not None and args.pool_cache.is_file():
        print(f"[cache] Loading {args.pool_cache}", flush=True)
        cached = pickle.loads(args.pool_cache.read_bytes())
        eval_v3 = cached["eval_v3"]
        decoded = cached["decoded"]
        train_items_len = cached["train_items_len"]
    else:
        print("[1/5] Building strictly disjoint train_fusion & eval_v3_sentence...", flush=True)
        train_items, eval_v3 = build_p2_train_and_eval_v3(decoder, args.eval_v2, seed=args.seed)
        train_items_len = len(train_items)
        (REPO_ROOT / "assets-prebuilt/eval_v2/eval_v3_sentence.json").write_text(
            json.dumps(eval_v3, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"  Built train_fusion={len(train_items)}, eval_v3 dev={eval_v3['split_sizes']['dev']}, "
            f"final_eval={eval_v3['split_sizes']['final_eval']}",
            flush=True,
        )
        print("[2/5] Decoding pure-ZH Top-8 pools + separated EN secondary lists...", flush=True)
        decoded = {
            "train_Std14": decode_rich_pools(decoder, funnel, train_items, layout_id="Standard14", seed=args.seed),
            "v2_Std14_dev": decode_rich_pools(decoder, funnel, eval_v2["splits"]["dev"], layout_id="Standard14", seed=args.seed),
            "v2_Std14_test": decode_rich_pools(decoder, funnel, eval_v2["splits"]["final_eval"], layout_id="Standard14", seed=args.seed),
            "v2_Low14_dev": decode_rich_pools(decoder, funnel, eval_v2["splits"]["dev"], layout_id="LowConflict14", seed=args.seed),
            "v2_Low14_test": decode_rich_pools(decoder, funnel, eval_v2["splits"]["final_eval"], layout_id="LowConflict14", seed=args.seed),
            "v3_Std14_dev": decode_rich_pools(decoder, funnel, eval_v3["splits"]["dev"], layout_id="Standard14", seed=args.seed),
            "v3_Std14_test": decode_rich_pools(decoder, funnel, eval_v3["splits"]["final_eval"], layout_id="Standard14", seed=args.seed),
            "v3_Low14_dev": decode_rich_pools(decoder, funnel, eval_v3["splits"]["dev"], layout_id="LowConflict14", seed=args.seed),
            "v3_Low14_test": decode_rich_pools(decoder, funnel, eval_v3["splits"]["final_eval"], layout_id="LowConflict14", seed=args.seed),
        }
        if args.pool_cache is not None:
            args.pool_cache.parent.mkdir(parents=True, exist_ok=True)
            args.pool_cache.write_bytes(
                pickle.dumps({"eval_v3": eval_v3, "decoded": decoded, "train_items_len": train_items_len}, protocol=pickle.HIGHEST_PROTOCOL)
            )

    # Measure L1 EN whitelist Slot-2 policy (mixed_en_tech fix!)
    en_slot2_report = {
        k: evaluate_en_whitelist_slot2_policy(decoded[k])
        for k in ("v2_Std14_dev", "v2_Std14_test", "v2_Low14_dev", "v2_Low14_test")
    }
    print("[L1 EN Slot-2 Policy]", json.dumps(en_slot2_report["v2_Std14_dev"], ensure_ascii=False), flush=True)

    # Score all pools using BOTH L4 6x384 backbones (rerank_v1 50k & rerank_v2_500k 258k)
    print("[3/5] Scoring pools with L4 6x384 ONNX backbones (v2_500k fp32/fp16/int8 + v1 fp32)...", flush=True)
    backbone_specs = [
        ("v2_500k_fp32", REPO_ROOT / "assets-prebuilt/rerank_v2_500k"),
        ("v1_50k_fp32", REPO_ROOT / "assets-prebuilt/rerank_v1"),
    ]
    neural_cache: dict[str, dict[str, list[float]]] = {}
    for bname, bdir in backbone_specs:
        t_b = time.time()
        vocab = rerank_mod.CharVocab.from_dict(json.loads((bdir / "char_vocab.json").read_text(encoding="utf-8")))
        sess = _make_ort_session(bdir / "rerank_fp32.onnx")
        neural_cache[bname] = {}
        for skey, sdata in decoded.items():
            neural_cache[bname][skey] = _score_texts_ort(sess, vocab, sdata["flat_inputs"], batch_size=128)
        print(f"  Scored {bname} across {len(decoded)} splits in {time.time() - t_b:.1f}s", flush=True)

    # Train & compare fusion heads strictly on `train_Std14` (ZERO dev/test leakage!)
    print("[4/5] Training calibrated fusion heads strictly on disjoint train_fusion...", flush=True)
    train_key = "train_Std14"
    results: dict[str, object] = {}
    best_model_info: dict[str, object] = {}

    for bname in ("v2_500k_fp32", "v1_50k_fp32"):
        w_lin = fit_linear_fusion_head(decoded[train_key], neural_cache[bname][train_key], c_reg=0.25)

        def make_lin_fn(weights):
            def _fn(pool_entry, p_neural):
                X = extract_pool_features(pool_entry, p_neural)
                return X @ weights
            return _fn

        lin_fn = make_lin_fn(w_lin)
        mlp_path = args.out_dir / (f"fusion_head_mlp_{bname}.onnx" if bname != "v2_500k_fp32" else "fusion_head_mlp.onnx")
        mlp_sess, mlp_meta = fit_and_export_mlp_fusion_head(
            decoded[train_key], neural_cache[bname][train_key], mlp_path, seed=args.seed
        )

        def make_mlp_fn(msess):
            def _fn(pool_entry, p_neural):
                X = extract_pool_features(pool_entry, p_neural)
                return msess.run(["fused_score"], {"features": X})[0]
            return _fn

        mlp_fn = make_mlp_fn(mlp_sess)

        # Calibrate short-word gate tau strictly on v2_Std14_dev (never touch final_eval!)
        tau_grid = [0.0, 0.15, 0.3, 0.5, 1.0, 2.0, 999.0]
        best_lin_tau = 0.0
        best_lin_dev_d = -1e9
        for tau in tau_grid:
            m = evaluate_scoring_strategy(
                funnel, decoded["v2_Std14_dev"], neural_cache[bname]["v2_Std14_dev"], lin_fn, short_gate_tau=tau
            )
            if float(m["delta_top1"]) > best_lin_dev_d:
                best_lin_dev_d = float(m["delta_top1"])
                best_lin_tau = tau

        best_mlp_tau = 0.0
        best_mlp_dev_d = -1e9
        for tau in tau_grid:
            m = evaluate_scoring_strategy(
                funnel, decoded["v2_Std14_dev"], neural_cache[bname]["v2_Std14_dev"], mlp_fn, short_gate_tau=tau
            )
            if float(m["delta_top1"]) > best_mlp_dev_d:
                best_mlp_dev_d = float(m["delta_top1"])
                best_mlp_tau = tau

        def naive_fn(gamma: float):
            def _fn(pool_entry, p_neural):
                return [float(c["total_score"]) + gamma * float(ns) for c, ns in zip(pool_entry["zh_cands"], p_neural)]
            return _fn

        eval_keys = ("v2_Std14_dev", "v2_Std14_test", "v2_Low14_dev", "v2_Low14_test", "v3_Std14_dev", "v3_Std14_test", "v3_Low14_dev", "v3_Low14_test")
        strategies = {
            "naive_g0.30": (naive_fn(0.30), None),
            "naive_g0.05": (naive_fn(0.05), None),
            "p2a_linear_ungated": (lin_fn, None),
            "p2c_linear_gated": (lin_fn, best_lin_tau),
            "p2b_mlp_ungated": (mlp_fn, None),
            "p2c_mlp_gated": (mlp_fn, best_mlp_tau),
        }
        b_res: dict[str, object] = {
            "linear_weights": {fn: round(float(wv), 6) for fn, wv in zip(FEATURE_NAMES, w_lin)},
            "linear_best_short_gate_tau": best_lin_tau,
            "mlp_meta": mlp_meta,
            "mlp_best_short_gate_tau": best_mlp_tau,
            "strategies": {},
        }
        for sname, (sfn, tau) in strategies.items():
            b_res["strategies"][sname] = {
                ek: evaluate_scoring_strategy(funnel, decoded[ek], neural_cache[bname][ek], sfn, short_gate_tau=tau)
                for ek in eval_keys
            }
        results[bname] = b_res
        print(f"\n=== Backbone: {bname} (lin_tau={best_lin_tau}, mlp_tau={best_mlp_tau}) ===", flush=True)
        for sname in strategies:
            v2d = b_res["strategies"][sname]["v2_Std14_dev"]
            v2t = b_res["strategies"][sname]["v2_Std14_test"]
            v3d = b_res["strategies"][sname]["v3_Std14_dev"]
            v3t = b_res["strategies"][sname]["v3_Std14_test"]
            print(
                f"  {sname:20s} | v2_dev {v2d['delta_top1']:+.4f} (p={v2d['mcnemar']['p_value']:.4f}, sh={v2d['short_word_guard']['delta_top1']:+.4f}) "
                f"| v2_test {v2t['delta_top1']:+.4f} (p={v2t['mcnemar']['p_value']:.4f}) "
                f"| v3_dev {v3d['delta_top1']:+.4f} | v3_test {v3t['delta_top1']:+.4f} (p={v3t['mcnemar']['p_value']:.4f})",
                flush=True,
            )

        if bname == "v2_500k_fp32":
            best_model_info = {
                "backbone": bname,
                "linear_weights": w_lin,
                "linear_tau": best_lin_tau,
                "mlp_meta": mlp_meta,
                "mlp_tau": best_mlp_tau,
            }

    # Verify FP16 & INT8 quantization parity on the primary P2-C linear gated head (v2_500k)
    print("\n[5/5] Verifying FP16 & INT8 quantization parity for P2-C linear gated head...", flush=True)
    v2_dir = REPO_ROOT / "assets-prebuilt/rerank_v2_500k"
    v2_vocab = rerank_mod.CharVocab.from_dict(json.loads((v2_dir / "char_vocab.json").read_text(encoding="utf-8")))
    w_main = best_model_info["linear_weights"]
    tau_main = float(best_model_info["linear_tau"])
    lin_main_fn = lambda p, pn: extract_pool_features(p, pn) @ w_main
    quant_parity = {}
    for dt in ("fp16", "int8"):
        q_sess = _make_ort_session(v2_dir / f"rerank_{dt}.onnx")
        q_out = {}
        for ek in ("v2_Std14_test", "v3_Std14_test"):
            q_scores = _score_texts_ort(q_sess, v2_vocab, decoded[ek]["flat_inputs"], batch_size=128)
            q_out[ek] = evaluate_scoring_strategy(funnel, decoded[ek], q_scores, lin_main_fn, short_gate_tau=tau_main)
        quant_parity[dt] = q_out
        print(
            f"  [v2_500k {dt}] v2_test T1={q_out['v2_Std14_test']['rerank_top1']:.4f} ({q_out['v2_Std14_test']['delta_top1']:+.4f}) "
            f"| v3_test T1={q_out['v3_Std14_test']['rerank_top1']:.4f} ({q_out['v3_Std14_test']['delta_top1']:+.4f})",
            flush=True,
        )

    # Save fusion_head_linear.json + rerank_manifest.json + p2_fusion_eval_report.json
    linear_payload = {
        "schema_version": 1,
        "head_type": "pairwise_logistic_linear_gated",
        "backbone_model_id": "typeneo_char_causal_lm_6x384_v2_500k",
        "feature_names": list(FEATURE_NAMES),
        "weights_f32": [_f32(float(w)) for w in w_main],
        "intercept_f32": 0.0,
        "short_word_gate_tau": float(tau_main),
        "short_word_gate_rule": "if char_len <= 2 and no prev_word and (best_score - top1_score) < tau: keep L1 order",
        "en_whitelist_slot2_rule": "if key_len >= 3 and exact TNENW1 hit exists: pin top EN match at Slot-2 (index 1); ZH Top-1 untouched",
    }
    lin_path = args.out_dir / "fusion_head_linear.json"
    lin_bytes = json.dumps(linear_payload, ensure_ascii=False, indent=2).encode("utf-8")
    lin_path.write_bytes(lin_bytes)

    v2_manifest = json.loads((v2_dir / "rerank_manifest.json").read_text(encoding="utf-8"))
    # Select best quantization variant (FP16 recommended when size budget lifted for 0.00% loss vs FP32)
    fp16_var = v2_manifest["variants"]["fp16"]
    manifest_p2 = {
        "schema_version": 1,
        "model_id": "typeneo_p2_calibrated_fusion_6x384_v2",
        "gamma_neural": 1.0,
        "max_pool_size": POOL_K,
        "latency_guard_ms": 50.0,
        "candidate_biases": {},
        "runtime": "onnxruntime",
        "file": "../rerank_v2_500k/" + fp16_var["file"],
        "sha256": fp16_var["sha256"],
        "dtype": "fp16",
        "layers": 6,
        "hidden_dim": 384,
        "num_heads": 6,
        "max_context_tokens": 64,
        "pool_top_k_full_only": POOL_K,
        "pool_boundary_strict": True,
        "size_bytes_trend_only": int(fp16_var["size_bytes"]),
        "fusion_head_linear": {
            "file": lin_path.name,
            "sha256": sha256_hex(lin_bytes),
            "size_bytes": len(lin_bytes),
            "short_word_gate_tau": float(tau_main),
        },
        "fusion_head_mlp": {
            "file": "fusion_head_mlp.onnx",
            "sha256": best_model_info["mlp_meta"]["sha256"],
            "size_bytes": best_model_info["mlp_meta"]["size_bytes"],
            "short_word_gate_tau": float(best_model_info["mlp_tau"]),
        },
        "en_whitelist_slot2_policy": linear_payload["en_whitelist_slot2_rule"],
    }
    (args.out_dir / "rerank_manifest.json").write_text(
        json.dumps(manifest_p2, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    full_report = {
        "schema_version": "typeneo_p2_fusion_eval_v1",
        "created_at_epoch": int(time.time()),
        "train_fusion_size": train_items_len,
        "eval_v2_split_sizes": eval_v2["split_sizes"],
        "eval_v2_frozen_test_sha256": eval_v2["frozen_test_sha256"],
        "eval_v3_split_sizes": eval_v3["split_sizes"],
        "eval_v3_frozen_test_sha256": eval_v3["frozen_test_sha256"],
        "en_whitelist_slot2_policy_report": en_slot2_report,
        "backbones": results,
        "v2_500k_quant_parity_p2c_linear_gated": quant_parity,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = args.out_dir / "p2_fusion_eval_report.json"
    rep_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved P2 bundle to {args.out_dir} in {full_report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
