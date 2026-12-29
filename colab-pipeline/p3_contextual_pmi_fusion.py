#!/usr/bin/env python3
"""P3 Contextual PMI + Dual-Regime Calibrated Fusion Reranker & CPU Latency Benchmark.

Fixes the remaining `eval_v3_sentence` contextual (`prev_word`) gap identified in P2 while
preserving P2's statistically significant `eval_v2_stratified` gains (`+1.36%..+2.31%`,
p <= 0.0248) and L1 EN Slot-2 behavior (`96.7%–98.3%`, 0 ZH Top-1 pollution).

Key insight (verified against `03_rerank_train.py:834-846`):
- `CharCausalLMReranker.forward` applies only a strictly lower-triangular causal mask in
  self-attention, and uses `attention_mask[:, 1:]` solely to mask which target token
  log-probabilities are summed.
- Therefore, setting `attention_mask = [1] + [0]*len(ctx) + [1]*(len(cand) + 1)` over
  `[<bos>, ctx..., cand..., <eos>]` computes the **exact** conditional log-probability
  `ln P(cand, <eos> | <bos>, ctx)` with zero ONNX model retraining.
- Subtracting the unconditional pass `ln P(cand, <eos> | <bos>)` yields exact contextual
  `PMI(prev_word, cand) = ln P(cand, <eos> | prev_word) - ln P(cand, <eos>)`, completely
  decoupled from unigram character frequency bias.

Dual-regime architecture:
- `has_prev == 0` (isolated word / no preceding context): reuse P2 `fusion_head_mlp.onnx`
  with its calibrated `tau_iso_short` from `assets-prebuilt/rerank_v2_fusion/rerank_manifest.json`.
- `has_prev == 1` (contextual / `prev_word` present): evaluate
  1. `pure_pmi`: `first_pass_delta + beta_pmi * (cond_ln - uncond_ln)` (delta relative to cand 0)
  2. `p3_ctx_pmi_linear`: antisymmetric L2 `LogisticRegression(C=0.25, fit_intercept=False)`
     trained strictly on disjoint `p3_ctx_train_Std14` (1,600 newly mined 2-gram pairs)
  3. `p3_ctx_pmi_mlp`: residual MLP `12 -> 32 -> 1` (GELU, residual from `first_pass_delta`,
     pairwise softplus loss, ONNX opset 17) trained strictly on `p3_ctx_train_Std14`
  with `tau_ctx` and `beta_pmi` calibrated strictly on `v3_Std14_dev` (NEVER `final_eval`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
import p2_fusion_rerank as p2  # noqa: E402
from binary_compiler import sha256_hex, unpack_bigram_key  # noqa: E402
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402

CTX_FEATURE_NAMES: tuple[str, ...] = (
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
    "pmi_delta_x_short",
    "first_pass_delta_x_short",
)

TAU_CTX_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.8, 1.2, 2.0, 999.0)
BETA_PMI_GRID: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
EVAL_KEYS: tuple[str, ...] = (
    "v2_Std14_dev",
    "v2_Std14_test",
    "v2_Low14_dev",
    "v2_Low14_test",
    "v3_Std14_dev",
    "v3_Std14_test",
    "v3_Low14_dev",
    "v3_Low14_test",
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


def _make_ort_session(model_path: Path, intra_threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, intra_threads if intra_threads is not None else (os.cpu_count() or 4))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


# ==================== Masked-Context Exact Conditional Scoring ====================


def encode_candidate_masked_ctx(
    vocab,
    text: str,
    context_prev: str = "",
) -> tuple[list[int], list[int]]:
    """Encode `[<bos>, ctx..., cand..., <eos>]` with `attention_mask = 0` on `ctx` tokens.

    Self-attention in `CharCausalLMReranker` uses only the lower-triangular causal mask, so
    `cand` tokens still fully attend to `ctx`; masking `ctx` in `attention_mask` restricts the
    output sum to `ln P(cand, <eos> | <bos>, ctx)` exactly.
    """
    max_body = max(1, vocab.max_context_tokens - 2)
    max_prev_ctx_chars = max(1, min(32, int(getattr(vocab, "max_prev_ctx_chars", 8))))
    cand_chars = list(text)
    if len(cand_chars) >= max_body:
        cand_chars = cand_chars[-max_body:]
        ctx_chars: list[str] = []
    elif context_prev:
        ctx_cap = min(
            max_prev_ctx_chars,
            max_body // 2 if max_prev_ctx_chars > 8 else max_body // 3,
        )
        max_ctx = min(ctx_cap, max_body - len(cand_chars))
        ctx_chars = list(context_prev)[-max_ctx:] if max_ctx > 0 else []
    else:
        ctx_chars = []

    body = ctx_chars + cand_chars
    ids = [vocab.bos_id] + [vocab.token_to_id.get(ch, vocab.unk_id) for ch in body] + [vocab.eos_id]
    mask = [1] + [0] * len(ctx_chars) + [1] * (len(cand_chars) + 1)
    return ids, mask


def _run_masked_ort(
    session: ort.InferenceSession,
    vocab,
    unique_items: Sequence[tuple[str, str]],
    batch_size: int = 128,
) -> list[float]:
    if not unique_items:
        return []
    out: list[float] = []
    for i in range(0, len(unique_items), batch_size):
        chunk = unique_items[i : i + batch_size]
        enc = [encode_candidate_masked_ctx(vocab, txt, ctx) for txt, ctx in chunk]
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


def score_cond_and_uncond_ort(
    session: ort.InferenceSession,
    vocab,
    items: Sequence[tuple[str, str]],
    batch_size: int = 128,
) -> tuple[list[float], list[float]]:
    """Deduplicate exact `(text, ctx)` and `(text, "")` queries and return `(cond_ln, uncond_ln)`."""
    if not items:
        return [], []
    uniq: list[tuple[str, str]] = []
    idx_map: dict[tuple[str, str], int] = {}

    def _register(key: tuple[str, str]) -> int:
        pos = idx_map.get(key)
        if pos is None:
            pos = len(uniq)
            idx_map[key] = pos
            uniq.append(key)
        return pos

    cond_indices = [_register((txt, ctx)) for txt, ctx in items]
    uncond_indices = [_register((txt, "")) for txt, _ctx in items]
    scores = _run_masked_ort(session, vocab, uniq, batch_size=batch_size)
    return [scores[i] for i in cond_indices], [scores[i] for i in uncond_indices]


# ==================== Extra Disjoint Contextual Training Pairs ====================


def build_extra_disjoint_ctx_train(
    decoder: bpa.ProdBeamDecoder,
    eval_v2_path: Path,
    eval_v3_path: Path,
    *,
    extra_eval_paths: Sequence[Path] = (),
    target_count: int = 1600,
    seed: int = 2026,
) -> list[dict[str, object]]:
    """Mine strictly disjoint `(prev_word, word)` contextual pairs from `lm.tngm1` 2-grams.

    Blocks ALL `eval_v2`, `eval_v3`, and any `extra_eval_paths` texts (both `dev` and
    `final_eval`) using `corpus_dedup_v2.build_forbidden_index` / `is_leaked` plus exact
    normalized text sets.
    """
    all_eval_paths = [Path(eval_v2_path), Path(eval_v3_path), *[Path(p) for p in extra_eval_paths]]
    forb_indices = [cdv2.build_forbidden_index(p) for p in all_eval_paths]

    blocked_exact: set[str] = set()
    for p in all_eval_paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        for sp in ("dev", "final_eval"):
            for it in doc["splits"][sp]:
                if not it.get("is_en_whitelist", False):
                    txt_n = bev2._normalize_text(str(it["text"]))
                    if txt_n:
                        blocked_exact.add(txt_n)
                    pw = str(it.get("prev_word") or "")
                    if pw:
                        blocked_exact.add(bev2._normalize_text(pw + str(it["text"])))

    def is_blocked(text: str) -> bool:
        norm = bev2._normalize_text(text)
        if not norm or norm in blocked_exact:
            return True
        for fi in forb_indices:
            if cdv2.is_leaked(text, *fi):
                return True
        return False

    all_lex = bev2.extract_lexicon_with_codes(decoder)
    all_lex.sort(key=lambda r: -float(r["base_log_prob_ln"]))
    word_to_codes: dict[str, list[str]] = defaultdict(list)
    for r in all_lex:
        w = str(r["text"])
        if len(word_to_codes[w]) < 2:
            word_to_codes[w].append(str(r["code"]))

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

    rng = random.Random(seed + 3030)
    bigram_pairs.sort(key=lambda x: -x[0])
    # Draw from a wider band (top 40k) so we easily get 1,600 completely disjoint w2 targets
    pool = bigram_pairs[:40000]
    rng.shuffle(pool)

    seen_w2: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    out: list[dict[str, object]] = []
    for _lp, w1, w2, code2, syl2 in pool:
        if len(out) >= target_count:
            break
        if (w1, w2) in seen_pairs:
            continue
        nw2 = bev2._normalize_text(w2)
        if nw2 in seen_w2:
            continue
        if is_blocked(w2) or is_blocked(w1 + w2):
            continue
        seen_w2.add(nw2)
        seen_pairs.add((w1, w2))
        out.append(
            {
                "sample_id": f"p3ctx_{len(out) + 1:04d}",
                "code": code2,
                "text": w2,
                "prev_word": w1,
                "bucket": "ctx_bigram_long" if syl2 >= 3 else "ctx_bigram_short",
                "syllable_count": syl2,
                "is_short_word": syl2 <= 2,
                "is_en_whitelist": False,
            }
        )

    # Hard assertion: zero exact normalized overlap against eval_v2 or eval_v3
    train_norm = {bev2._normalize_text(str(x["text"])) for x in out}
    overlap = train_norm & blocked_exact
    if overlap:
        raise AssertionError(f"Detected {len(overlap)} overlapping contextual train texts!")
    return out


# ==================== Contextual PMI Features & Heads ====================


def extract_ctx_pmi_features(
    pool_entry: Mapping[str, object],
    pool_cond_ln: Sequence[float],
    pool_uncond_ln: Sequence[float],
) -> np.ndarray:
    """Return `[pool_len, len(CTX_FEATURE_NAMES)]` float32 feature matrix for a contextual pool."""
    zh = pool_entry["zh_cands"]
    m = int(pool_entry["pool_len"])
    if m == 0:
        return np.zeros((0, len(CTX_FEATURE_NAMES)), dtype=np.float32)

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
        pmi_d = pmii - pmi0
        is_short = 1.0 if clen <= 2.0 else 0.0
        rows.append(
            [
                float(c["touch_ln"]) - t0,
                float(c["ngram_ln"]) - g0,
                float(c["user_bonus_ln"]) - u0,
                fp_d,
                ci - c0,
                (ci / clen) - cm0,
                uci - uc0,
                pmi_d,
                (pmii / clen) - pmim0,
                i / 7.0,
                pmi_d * is_short,
                fp_d * is_short,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _build_ctx_pairwise_lists(
    decoded_split: Mapping[str, object],
    cond_ln: Sequence[float],
    uncond_ln: Sequence[float],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    pos_list: list[np.ndarray] = []
    neg_list: list[np.ndarray] = []
    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        if p["item"]["is_en_whitelist"] or cnt < 2:
            continue
        if not str(p["item"]["prev_word"]):
            continue
        tgt = str(p["item"]["text"])
        zh = p["zh_cands"][:cnt]
        pos_idxs = [i for i, c in enumerate(zh) if str(c["text"]) == tgt]
        if not pos_idxs:
            continue
        pi = pos_idxs[0]
        feats = extract_ctx_pmi_features(p, cond_ln[off : off + cnt], uncond_ln[off : off + cnt])
        for ni in range(cnt):
            if ni == pi:
                continue
            pos_list.append(feats[pi])
            neg_list.append(feats[ni])
    return pos_list, neg_list


def fit_ctx_pmi_linear_head(
    decoded_train: Mapping[str, object],
    cond_ln_train: Sequence[float],
    uncond_ln_train: Sequence[float],
    *,
    c_reg: float = 0.25,
) -> tuple[np.ndarray, int]:
    """Fit antisymmetric L2-regularized pairwise LogisticRegression (no intercept)."""
    pos_list, neg_list = _build_ctx_pairwise_lists(decoded_train, cond_ln_train, uncond_ln_train)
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


def fit_ctx_pmi_mlp_head(
    decoded_train: Mapping[str, object],
    cond_ln_train: Sequence[float],
    uncond_ln_train: Sequence[float],
    onnx_out_path: Path,
    *,
    hidden: int = 32,
    epochs: int = 20,
    lr: float = 3e-3,
    seed: int = 2026,
) -> tuple[ort.InferenceSession, dict[str, object]]:
    """Train residual MLP `12 -> 32 -> 1` (GELU, residual from `first_pass_delta`, pairwise softplus)
    and export ONNX opset 17."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    pos_list, neg_list = _build_ctx_pairwise_lists(decoded_train, cond_ln_train, uncond_ln_train)
    Xp = torch.tensor(np.asarray(pos_list, dtype=np.float32))
    Xn = torch.tensor(np.asarray(neg_list, dtype=np.float32))

    class ResidualCtxPMIMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(len(CTX_FEATURE_NAMES), hidden)
            self.fc2 = nn.Linear(hidden, 1)
            self.alpha = nn.Parameter(torch.tensor(0.2))
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.fc1(x))
            return x[:, 3] + self.alpha * self.fc2(h).squeeze(-1)

    mlp = ResidualCtxPMIMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=0.05)
    n_pairs = len(Xp)
    bsz = 256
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
    dummy = torch.zeros((4, len(CTX_FEATURE_NAMES)), dtype=torch.float32)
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


# ==================== Dual-Regime Evaluation ====================


def evaluate_dual_regime(
    funnel,
    decoded_split: Mapping[str, object],
    raw_neural: Sequence[float],
    cond_ln: Sequence[float],
    uncond_ln: Sequence[float],
    iso_score_fn,
    ctx_score_fn,
    *,
    tau_iso_short: float,
    tau_ctx: float,
    pure_zh_only: bool = True,
    seed: int = 2026,
) -> dict[str, object]:
    """Evaluate dual-regime reranking strictly on the pure-ZH Top-8 full-coverage pool.

    - `has_prev == 0`: uses `iso_score_fn(pool, raw_neural)` with short-word margin gate `tau_iso_short`.
    - `has_prev == 1`: uses `ctx_score_fn(pool, cond_ln, uncond_ln)` with margin gate `tau_ctx`.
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

    for p, (off, cnt) in zip(decoded_split["pools"], decoded_split["input_offsets"]):
        it = p["item"]
        if pure_zh_only and it["is_en_whitelist"]:
            continue
        tgt = str(it["text"])
        bk = str(it["bucket"])
        zh = p["zh_cands"]
        is_short = bool(it["is_short_word"])
        has_prev = bool(str(it["prev_word"]))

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
            if has_prev:
                pool_scores = ctx_score_fn(p, cond_ln[off : off + cnt], uncond_ln[off : off + cnt])
                order = sorted(range(cnt), key=lambda i: (-float(pool_scores[i]), -float(zh[i]["total_score"])))
                if order[0] != 0 and float(pool_scores[order[0]]) - float(pool_scores[0]) < tau_ctx:
                    order = list(range(cnt))
            else:
                pool_scores = iso_score_fn(p, raw_neural[off : off + cnt])
                order = sorted(range(cnt), key=lambda i: (-float(pool_scores[i]), -float(zh[i]["total_score"])))
                if is_short and order[0] != 0 and float(pool_scores[order[0]]) - float(pool_scores[0]) < tau_iso_short:
                    order = list(range(cnt))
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
        if is_short:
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


# ==================== 4-Thread CPU E2E Latency Benchmark ====================


def benchmark_latency_4t(
    v2_dir: Path,
    vocab,
    fusion_mlp_sess: ort.InferenceSession,
    ctx_mlp_sess: ort.InferenceSession,
    *,
    intra_threads: int = 4,
    warmup: int = 5,
    iters: int = 25,
) -> dict[str, object]:
    """Measure 4-thread CPU E2E latency: 8-cand single pass vs 16-cand PMI dual pass + head."""
    sample_cands = ["今天", "明天", "天气", "不错", "我们", "会议", "系统", "方案"]
    sample_ctx = "讨论"
    enc8 = [encode_candidate_masked_ctx(vocab, c, sample_ctx) for c in sample_cands]
    ids8, msk8 = vocab.pad_batch(enc8)
    in8 = {
        "input_ids": np.asarray(ids8, dtype=np.int64),
        "attention_mask": np.asarray(msk8, dtype=np.int64),
    }
    enc16 = enc8 + [encode_candidate_masked_ctx(vocab, c, "") for c in sample_cands]
    ids16, msk16 = vocab.pad_batch(enc16)
    in16 = {
        "input_ids": np.asarray(ids16, dtype=np.int64),
        "attention_mask": np.asarray(msk16, dtype=np.int64),
    }
    dummy_feat = np.zeros((8, len(CTX_FEATURE_NAMES)), dtype=np.float32)

    out: dict[str, object] = {}
    for dt in ("fp32", "fp16", "int8"):
        mpath = v2_dir / f"rerank_{dt}.onnx"
        sess = _make_ort_session(mpath, intra_threads=intra_threads)
        # Warmup
        for _ in range(warmup):
            _ = sess.run(["seq_logprob_ln"], in8)
            _ = fusion_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            _ = sess.run(["seq_logprob_ln"], in16)
            _ = ctx_mlp_sess.run(["fused_score"], {"features": dummy_feat})

        t8 = []
        t16 = []
        t_head = []
        for _ in range(iters):
            s = time.perf_counter()
            _ = sess.run(["seq_logprob_ln"], in8)
            _ = fusion_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t8.append((time.perf_counter() - s) * 1000.0)

            s = time.perf_counter()
            _ = sess.run(["seq_logprob_ln"], in16)
            _ = ctx_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t16.append((time.perf_counter() - s) * 1000.0)

            s = time.perf_counter()
            _ = ctx_mlp_sess.run(["fused_score"], {"features": dummy_feat})
            t_head.append((time.perf_counter() - s) * 1000.0)

        out[dt] = {
            "intra_threads": intra_threads,
            "iters": iters,
            "single_8cand_plus_head_ms": {
                "p50": round(float(np.percentile(t8, 50)), 3),
                "p95": round(float(np.percentile(t8, 95)), 3),
                "mean": round(float(np.mean(t8)), 3),
            },
            "pmi_dual_16cand_plus_head_ms": {
                "p50": round(float(np.percentile(t16, 50)), 3),
                "p95": round(float(np.percentile(t16, 95)), 3),
                "mean": round(float(np.mean(t16)), 3),
            },
            "ctx_mlp_head_only_ms": {
                "p50": round(float(np.percentile(t_head, 50)), 3),
                "p95": round(float(np.percentile(t_head, 95)), 3),
                "mean": round(float(np.mean(t_head)), 3),
            },
            "within_50ms_guard_pmi_16cand": bool(np.percentile(t16, 95) < 50.0),
        }
        print(
            f"  [latency {dt} 4t] 8-cand p50={out[dt]['single_8cand_plus_head_ms']['p50']:.2f}ms "
            f"p95={out[dt]['single_8cand_plus_head_ms']['p95']:.2f}ms | "
            f"16-cand PMI p50={out[dt]['pmi_dual_16cand_plus_head_ms']['p50']:.2f}ms "
            f"p95={out[dt]['pmi_dual_16cand_plus_head_ms']['p95']:.2f}ms",
            flush=True,
        )
    return out


# ==================== Main Pipeline ====================


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="TypeNeo P3 Contextual PMI + Dual-Regime Fusion")
    parser.add_argument("--prod-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/prod_v1")
    parser.add_argument("--v2-backbone-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/rerank_v2_500k")
    parser.add_argument("--eval-v2", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v2_stratified.json")
    parser.add_argument("--eval-v3", type=Path, default=REPO_ROOT / "assets-prebuilt/eval_v2/eval_v3_sentence.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "assets-prebuilt/rerank_v2_fusion")
    parser.add_argument("--pool-cache", type=Path, required=True)
    parser.add_argument("--extra-ctx-target", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    funnel = _load_mod("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    rerank_mod = _load_mod("typeneo_rerank", SCRIPT_DIR / "03_rerank_train.py")

    print(f"[1/6] Loading P2 pool cache: {args.pool_cache}", flush=True)
    cached = pickle.loads(args.pool_cache.read_bytes())
    decoded: dict[str, dict[str, object]] = cached["decoded"]

    print(f"[2/6] Mining {args.extra_ctx_target} strictly disjoint contextual 2-gram training pairs...", flush=True)
    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(args.prod_dir, table=table)
    ctx_train_items = build_extra_disjoint_ctx_train(
        decoder, args.eval_v2, args.eval_v3, target_count=args.extra_ctx_target, seed=args.seed
    )
    decoded_ctx_train = p2.decode_rich_pools(
        decoder, funnel, ctx_train_items, layout_id="Standard14", seed=args.seed + 505
    )
    print(f"  Built p3_ctx_train_Std14: {len(ctx_train_items)} disjoint items", flush=True)

    # Load P2 isolated fusion MLP head + manifest
    manifest_path = args.out_dir / "rerank_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tau_iso_short = float(manifest["fusion_head_mlp"]["short_word_gate_tau"])
    p2_mlp_path = args.out_dir / manifest["fusion_head_mlp"]["file"]
    p2_mlp_sess = _make_ort_session(p2_mlp_path)

    def iso_mlp_fn(pool_entry, p_neural):
        X = p2.extract_pool_features(pool_entry, p_neural)
        return p2_mlp_sess.run(["fused_score"], {"features": X})[0]

    # Score raw + exact masked cond + uncond across all splits + p3_ctx_train_Std14
    print("[3/6] Scoring raw, exact masked cond, and uncond with rerank_v2_500k FP32...", flush=True)
    vocab = rerank_mod.CharVocab.from_dict(
        json.loads((args.v2_backbone_dir / "char_vocab.json").read_text(encoding="utf-8"))
    )
    fp32_sess = _make_ort_session(args.v2_backbone_dir / "rerank_fp32.onnx")

    raw_scores: dict[str, list[float]] = {}
    cond_scores: dict[str, list[float]] = {}
    uncond_scores: dict[str, list[float]] = {}
    t_s = time.time()
    for skey in EVAL_KEYS:
        flat_in = decoded[skey]["flat_inputs"]
        raw_scores[skey] = p2._score_texts_ort(fp32_sess, vocab, flat_in, batch_size=128)
        cond_scores[skey], uncond_scores[skey] = score_cond_and_uncond_ort(
            fp32_sess, vocab, flat_in, batch_size=128
        )
    tr_cond, tr_uncond = score_cond_and_uncond_ort(
        fp32_sess, vocab, decoded_ctx_train["flat_inputs"], batch_size=128
    )
    print(f"  Scored {len(EVAL_KEYS)} eval splits + ctx_train in {time.time() - t_s:.1f}s", flush=True)

    # Sanity metric: mean PMI delta on correct vs wrong candidates in v3_Std14_dev
    pmi_pos: list[float] = []
    pmi_neg: list[float] = []
    for p, (off, cnt) in zip(decoded["v3_Std14_dev"]["pools"], decoded["v3_Std14_dev"]["input_offsets"]):
        if not str(p["item"]["prev_word"]) or cnt < 2:
            continue
        tgt = str(p["item"]["text"])
        for i in range(cnt):
            val = cond_scores["v3_Std14_dev"][off + i] - uncond_scores["v3_Std14_dev"][off + i]
            if str(p["zh_cands"][i]["text"]) == tgt:
                pmi_pos.append(val)
            else:
                pmi_neg.append(val)
    pmi_diag = {
        "v3_Std14_dev_pos_mean_pmi_ln": round(float(np.mean(pmi_pos)), 4) if pmi_pos else 0.0,
        "v3_Std14_dev_neg_mean_pmi_ln": round(float(np.mean(pmi_neg)), 4) if pmi_neg else 0.0,
        "v3_Std14_dev_pmi_sep_ln": round(float(np.mean(pmi_pos) - np.mean(pmi_neg)), 4)
        if (pmi_pos and pmi_neg)
        else 0.0,
    }
    print(f"  [PMI Diagnostic] {pmi_diag}", flush=True)

    # Train 2 contextual PMI heads strictly on disjoint p3_ctx_train_Std14
    print("[4/6] Training contextual PMI linear & residual MLP heads strictly on p3_ctx_train_Std14...", flush=True)
    w_ctx_lin, n_lin_pairs = fit_ctx_pmi_linear_head(decoded_ctx_train, tr_cond, tr_uncond, c_reg=0.25)
    ctx_lin_weights_dict = {fn: round(float(wv), 6) for fn, wv in zip(CTX_FEATURE_NAMES, w_ctx_lin)}
    print(f"  Ctx PMI linear pairs={n_lin_pairs} weights={ctx_lin_weights_dict}", flush=True)

    ctx_mlp_path = args.out_dir / "fusion_head_ctx_pmi_mlp.onnx"
    ctx_mlp_sess, ctx_mlp_meta = fit_ctx_pmi_mlp_head(
        decoded_ctx_train, tr_cond, tr_uncond, ctx_mlp_path, seed=args.seed
    )
    print(
        f"  Ctx PMI MLP pairs={ctx_mlp_meta['n_train_pairs']} alpha={ctx_mlp_meta['final_alpha']} "
        f"loss {ctx_mlp_meta['train_losses'][0]:.4f}->{ctx_mlp_meta['train_losses'][-1]:.4f}",
        flush=True,
    )

    def make_pure_pmi_fn(beta: float):
        def _fn(pool_entry, p_cond, p_uncond):
            zh = pool_entry["zh_cands"]
            fp0 = float(zh[0]["total_score"])
            pmi0 = float(p_cond[0]) - float(p_uncond[0])
            return [
                (float(zh[i]["total_score"]) - fp0) + beta * ((float(p_cond[i]) - float(p_uncond[i])) - pmi0)
                for i in range(int(pool_entry["pool_len"]))
            ]

        return _fn

    def ctx_lin_fn(pool_entry, p_cond, p_uncond):
        X = extract_ctx_pmi_features(pool_entry, p_cond, p_uncond)
        return X @ w_ctx_lin

    def ctx_mlp_fn(pool_entry, p_cond, p_uncond):
        X = extract_ctx_pmi_features(pool_entry, p_cond, p_uncond)
        return ctx_mlp_sess.run(["fused_score"], {"features": X})[0]

    # Calibrate beta_pmi and tau_ctx STRICTLY on v3_Std14_dev (never touch final_eval!)
    print("[5/6] Calibrating beta_pmi & tau_ctx strictly on v3_Std14_dev...", flush=True)
    best_beta = 0.0
    best_pure_tau = 0.0
    best_pure_dev_d = -1e9
    for beta in BETA_PMI_GRID:
        fn_b = make_pure_pmi_fn(beta)
        for tau in TAU_CTX_GRID:
            m = evaluate_dual_regime(
                funnel,
                decoded["v3_Std14_dev"],
                raw_scores["v3_Std14_dev"],
                cond_scores["v3_Std14_dev"],
                uncond_scores["v3_Std14_dev"],
                iso_mlp_fn,
                fn_b,
                tau_iso_short=tau_iso_short,
                tau_ctx=tau,
            )
            if float(m["delta_top1"]) > best_pure_dev_d:
                best_pure_dev_d = float(m["delta_top1"])
                best_beta = beta
                best_pure_tau = tau

    def _calibrate_tau_ctx(ctx_fn) -> float:
        best_t = 0.0
        best_d = -1e9
        for tau in TAU_CTX_GRID:
            m = evaluate_dual_regime(
                funnel,
                decoded["v3_Std14_dev"],
                raw_scores["v3_Std14_dev"],
                cond_scores["v3_Std14_dev"],
                uncond_scores["v3_Std14_dev"],
                iso_mlp_fn,
                ctx_fn,
                tau_iso_short=tau_iso_short,
                tau_ctx=tau,
            )
            if float(m["delta_top1"]) > best_d:
                best_d = float(m["delta_top1"])
                best_t = tau
        return best_t

    best_lin_tau = _calibrate_tau_ctx(ctx_lin_fn)
    best_mlp_tau = _calibrate_tau_ctx(ctx_mlp_fn)
    print(
        f"  Dev-calibrated: pure_pmi(beta={best_beta}, tau={best_pure_tau}) | "
        f"ctx_lin(tau={best_lin_tau}) | ctx_mlp(tau={best_mlp_tau})",
        flush=True,
    )

    # Evaluate all strategies across all 8 splits (include P2 baseline with ctx disabled = tau_ctx=999.0)
    variants = {
        "p2_iso_only_ctx_bypass": (lambda p, c, u: [0.0] * int(p["pool_len"]), 999.0),
        "p3_pure_pmi": (make_pure_pmi_fn(best_beta), best_pure_tau),
        "p3_ctx_pmi_linear": (ctx_lin_fn, best_lin_tau),
        "p3_ctx_pmi_mlp": (ctx_mlp_fn, best_mlp_tau),
    }

    strategy_results: dict[str, dict[str, object]] = {}
    print("\n=== P3 Dual-Regime Results (has_prev==0: P2 MLP tau=2.0 | has_prev==1: P3 PMI head) ===", flush=True)
    for sname, (cfn, tctx) in variants.items():
        strategy_results[sname] = {
            ek: evaluate_dual_regime(
                funnel,
                decoded[ek],
                raw_scores[ek],
                cond_scores[ek],
                uncond_scores[ek],
                iso_mlp_fn,
                cfn,
                tau_iso_short=tau_iso_short,
                tau_ctx=tctx,
            )
            for ek in EVAL_KEYS
        }
        v2d = strategy_results[sname]["v2_Std14_dev"]
        v2t = strategy_results[sname]["v2_Std14_test"]
        v3d = strategy_results[sname]["v3_Std14_dev"]
        v3t = strategy_results[sname]["v3_Std14_test"]
        print(
            f"  {sname:24s} | v2_dev {v2d['delta_top1']:+.4f} (p={v2d['mcnemar']['p_value']:.4f}) "
            f"| v2_test {v2t['delta_top1']:+.4f} (p={v2t['mcnemar']['p_value']:.4f}) "
            f"| v3_dev {v3d['delta_top1']:+.4f} (p={v3d['mcnemar']['p_value']:.4f}) "
            f"| v3_test {v3t['delta_top1']:+.4f} (p={v3t['mcnemar']['p_value']:.4f})",
            flush=True,
        )

    # Select winner strictly on dev splits (v3_Std14_dev + v2_Std14_dev, tie-break v3_Low14_dev)
    def _dev_score(sname: str) -> tuple[float, float]:
        r = strategy_results[sname]
        return (
            float(r["v3_Std14_dev"]["delta_top1"]) + float(r["v2_Std14_dev"]["delta_top1"]),
            float(r["v3_Low14_dev"]["delta_top1"]),
        )

    winner_name = max(variants.keys(), key=_dev_score)
    print(f"  Winner (dev-only selection): {winner_name}", flush=True)

    # Save fusion_head_ctx_pmi_linear.json
    ctx_lin_payload = {
        "schema_version": 1,
        "head_type": "contextual_pmi_pairwise_logistic_gated",
        "backbone_model_id": "typeneo_char_causal_lm_6x384_v2_500k",
        "feature_names": list(CTX_FEATURE_NAMES),
        "weights_f32": [_f32(float(w)) for w in w_ctx_lin],
        "intercept_f32": 0.0,
        "tau_ctx": float(best_lin_tau),
        "n_train_pairs": int(n_lin_pairs),
        "n_train_items": len(ctx_train_items),
        "attention_mask_rule": "[1] + [0]*len(ctx) + [1]*(len(cand) + 1)",
    }
    ctx_lin_path = args.out_dir / "fusion_head_ctx_pmi_linear.json"
    ctx_lin_bytes = json.dumps(ctx_lin_payload, ensure_ascii=False, indent=2).encode("utf-8")
    ctx_lin_path.write_bytes(ctx_lin_bytes)

    # Benchmark FP16 & INT8 parity for the winning contextual strategy on test splits
    print("[6/6] Running FP16/INT8 parity check & 4-thread CPU latency benchmark...", flush=True)
    win_cfn, win_tau = variants[winner_name]
    quant_parity: dict[str, object] = {}
    for dt in ("fp16", "int8"):
        qsess = _make_ort_session(args.v2_backbone_dir / f"rerank_{dt}.onnx")
        q_out = {}
        for ek in ("v2_Std14_test", "v3_Std14_test"):
            q_raw = p2._score_texts_ort(qsess, vocab, decoded[ek]["flat_inputs"], batch_size=128)
            q_cond, q_uncond = score_cond_and_uncond_ort(qsess, vocab, decoded[ek]["flat_inputs"], batch_size=128)
            q_out[ek] = evaluate_dual_regime(
                funnel,
                decoded[ek],
                q_raw,
                q_cond,
                q_uncond,
                iso_mlp_fn,
                win_cfn,
                tau_iso_short=tau_iso_short,
                tau_ctx=win_tau,
            )
        quant_parity[dt] = q_out
        print(
            f"  [quant {dt} | {winner_name}] v2_test T1={q_out['v2_Std14_test']['rerank_top1']:.4f} "
            f"({q_out['v2_Std14_test']['delta_top1']:+.4f}) | "
            f"v3_test T1={q_out['v3_Std14_test']['rerank_top1']:.4f} "
            f"({q_out['v3_Std14_test']['delta_top1']:+.4f})",
            flush=True,
        )

    latency_4t = benchmark_latency_4t(
        args.v2_backbone_dir,
        vocab,
        p2_mlp_sess,
        ctx_mlp_sess,
        intra_threads=4,
    )

    # Update rerank_manifest.json with p3_dual_regime block
    manifest["p3_dual_regime"] = {
        "selected_winner_dev_only": winner_name,
        "isolated_regime": {
            "condition": "prev_word is empty",
            "head_file": manifest["fusion_head_mlp"]["file"],
            "head_sha256": manifest["fusion_head_mlp"]["sha256"],
            "tau_iso_short": tau_iso_short,
        },
        "contextual_regime": {
            "condition": "prev_word is non-empty",
            "attention_mask_rule": "[1] + [0]*len(ctx) + [1]*(len(cand) + 1)",
            "pmi_formula": "ln P(cand, <eos> | <bos>, ctx) - ln P(cand, <eos> | <bos>)",
            "pure_pmi": {"beta_pmi": float(best_beta), "tau_ctx": float(best_pure_tau)},
            "fusion_head_ctx_pmi_linear": {
                "file": ctx_lin_path.name,
                "sha256": sha256_hex(ctx_lin_bytes),
                "size_bytes": len(ctx_lin_bytes),
                "tau_ctx": float(best_lin_tau),
            },
            "fusion_head_ctx_pmi_mlp": {
                "file": ctx_mlp_path.name,
                "sha256": ctx_mlp_meta["sha256"],
                "size_bytes": ctx_mlp_meta["size_bytes"],
                "tau_ctx": float(best_mlp_tau),
            },
        },
        "latency_4t_cpu": latency_4t,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save full report JSON
    report = {
        "schema_version": "typeneo_p3_contextual_pmi_v1",
        "created_at_epoch": int(time.time()),
        "extra_ctx_train_items": len(ctx_train_items),
        "tau_iso_short_reused": tau_iso_short,
        "pmi_diagnostic": pmi_diag,
        "calibrated_hyperparams_dev_only": {
            "pure_pmi": {"beta_pmi": float(best_beta), "tau_ctx": float(best_pure_tau)},
            "ctx_pmi_linear": {"tau_ctx": float(best_lin_tau), "n_train_pairs": int(n_lin_pairs)},
            "ctx_pmi_mlp": {"tau_ctx": float(best_mlp_tau), "n_train_pairs": int(ctx_mlp_meta["n_train_pairs"])},
        },
        "ctx_pmi_linear_weights": ctx_lin_weights_dict,
        "ctx_pmi_mlp_meta": ctx_mlp_meta,
        "selected_winner_dev_only": winner_name,
        "strategies": strategy_results,
        "quant_parity_winner": quant_parity,
        "latency_4t_cpu": latency_4t,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = args.out_dir / "p3_contextual_pmi_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved P3 bundle to {args.out_dir} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
