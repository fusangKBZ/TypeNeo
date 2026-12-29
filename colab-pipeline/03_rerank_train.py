"""Step 3 (A1-04): Neural / Lightweight Discriminative Reranker Training & Export Pipeline.

Features:
- Strict mutually exclusive split isolation across `train`, `hard_neg`, `dev`, and `final_eval`
  (zero text/sample-id overlap enforced by `assert_split_isolation`)
- Character-level causal LM (pure-Python interpolated n-gram LM) + lightweight discriminative
  pairwise reranker (L2-regularized logistic ranking loss over candidate features)
- Optional PyTorch `CharCausalLMReranker` blueprint class (used on Colab GPU when torch exists)
- Strict Top-8 full-coverage-only rerank pool boundary (`pool_top_k_full_only = 8`,
  `pool_boundary_strict = True`) — items at rank 9+ & prefix candidates never move
- Self-describing `neural_rerank` manifest block strictly conforming to
  `contracts/asset_manifest.schema.json` (Draft 2020-12)
- Deterministic float reference export (`float_reference.json`) for cross-end `< 1e-5` parity
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import pickle
import random
import struct
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import DEFAULT_MANIFEST_SCHEMA_PATH, sha256_hex, unpack_bigram_key, validate_manifest

POOL_TOP_K_FULL_ONLY = 8
POOL_BOUNDARY_STRICT = True

SPLIT_TRAIN = "train"
SPLIT_HARD_NEG = "hard_neg"
SPLIT_DEV = "dev"
SPLIT_FINAL_EVAL = "final_eval"
ALL_SPLITS = (SPLIT_TRAIN, SPLIT_HARD_NEG, SPLIT_DEV, SPLIT_FINAL_EVAL)
SUPPORTED_MINE_LAYOUTS = ("Standard14", "LowConflict14")


def _normalize_mine_layouts(mine_layouts: Sequence[str] | str) -> tuple[str, ...]:
    """Normalize and validate mining keyboard layout IDs."""
    if isinstance(mine_layouts, str):
        items = [part.strip() for part in mine_layouts.split(",")]
    else:
        if not isinstance(mine_layouts, Sequence):
            raise ValueError(f"mine_layouts must be a string or sequence, got {type(mine_layouts).__name__}")
        items = [item.strip() if isinstance(item, str) else item for item in mine_layouts]
    if not items:
        raise ValueError("mine_layouts must be non-empty")
    seen: set[str] = set()
    normalized: list[str] = []
    for item in items:
        if type(item) is not str or not item:
            raise ValueError(f"Invalid mine_layouts entry: {item!r}")
        if item not in SUPPORTED_MINE_LAYOUTS:
            raise ValueError(
                f"Unsupported layout in mine_layouts: {item!r}; expected one of {SUPPORTED_MINE_LAYOUTS}"
            )
        if item in seen:
            raise ValueError(f"Duplicate layout in mine_layouts: {item!r}")
        seen.add(item)
        normalized.append(item)
    return tuple(normalized)


def _load_funnel_module():
    name = "typeneo_step4_funnel"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / "04_funnel_benchmark.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load 04_funnel_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# ==================== Strict Split Isolation ====================


@dataclass(frozen=True)
class RerankTrainingGroup:
    sample_id: str
    query_key: str  # normalized Xiaohe code or grouping key
    target_text: str
    bucket: str
    # Each candidate dict: {"text": str, "is_full_coverage": bool, "first_pass_score": float,
    #                       "ngram_ln": float, "touch_ln": float, "label": 0|1}
    candidates: tuple[dict[str, object], ...]
    context_prev: str = ""
    is_hard_negative: bool = False


def assert_split_isolation(splits: Mapping[str, Sequence[RerankTrainingGroup]]) -> None:
    """Verify strict zero overlap across `train`, `hard_neg`, `dev`, and `final_eval`."""
    for name in ALL_SPLITS:
        if name not in splits:
            raise ValueError(f"Missing required split: {name!r}")

    # Track sample IDs across all splits, and normalized target_text + query_key against eval splits
    seen_ids: dict[str, str] = {}
    seen_text_keys: dict[tuple[str, str], str] = {}
    for split_name in ALL_SPLITS:
        for grp in splits[split_name]:
            if grp.sample_id in seen_ids and seen_ids[grp.sample_id] != split_name:
                raise ValueError(
                    f"Split leakage: sample_id {grp.sample_id!r} in both {seen_ids[grp.sample_id]!r} and {split_name!r}"
                )
            seen_ids[grp.sample_id] = split_name
            tk = (grp.query_key.strip().lower(), grp.target_text.strip())
            prev_split = seen_text_keys.get(tk)
            if prev_split is not None and prev_split != split_name:
                raise ValueError(
                    f"Split leakage: (query_key, target_text)={tk!r} in both {prev_split!r} and {split_name!r}"
                )
            seen_text_keys[tk] = split_name


def split_dataset_isolated(
    groups: Sequence[RerankTrainingGroup],
    *,
    train_ratio: float = 0.55,
    hard_neg_ratio: float = 0.15,
    dev_ratio: float = 0.15,
    seed: int = 2026,
) -> dict[str, list[RerankTrainingGroup]]:
    """Deterministically partition groups into strictly isolated train/hard_neg/dev/final_eval."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= hard_neg_ratio < 1.0 and 0.0 < dev_ratio < 1.0):
        raise ValueError("Invalid split ratios")
    if train_ratio + hard_neg_ratio + dev_ratio >= 1.0:
        raise ValueError("Split ratios must leave positive room for final_eval")

    out: dict[str, list[RerankTrainingGroup]] = {s: [] for s in ALL_SPLITS}
    # Group by (query_key, target_text) so duplicates never split across boundaries
    buckets_map: dict[tuple[str, str], list[RerankTrainingGroup]] = {}
    for g in groups:
        key = (g.query_key.strip().lower(), g.target_text.strip())
        buckets_map.setdefault(key, []).append(g)

    ordered_keys = sorted(buckets_map.keys())
    rng = random.Random(seed)
    rng.shuffle(ordered_keys)

    hard_keys = [k for k in ordered_keys if any(g.is_hard_negative for g in buckets_map[k])]
    norm_keys = [k for k in ordered_keys if k not in set(hard_keys)]

    # Explicitly route hard-negative tagged items into hard_neg first (up to quota)
    hard_quota = max(1, int(round(len(ordered_keys) * hard_neg_ratio))) if hard_keys else 0
    for k in hard_keys[:hard_quota]:
        out[SPLIT_HARD_NEG].extend(buckets_map[k])

    remaining = hard_keys[hard_quota:] + norm_keys
    n_rem = len(remaining)
    n_dev = max(1, int(round(len(ordered_keys) * dev_ratio))) if n_rem >= 3 else 0
    n_final = max(1, int(round(len(ordered_keys) * (1.0 - train_ratio - hard_neg_ratio - dev_ratio)))) if n_rem >= 3 else 0
    n_train = max(0, n_rem - n_dev - n_final)

    for k in remaining[:n_train]:
        out[SPLIT_TRAIN].extend(buckets_map[k])
    for k in remaining[n_train : n_train + n_dev]:
        out[SPLIT_DEV].extend(buckets_map[k])
    for k in remaining[n_train + n_dev :]:
        out[SPLIT_FINAL_EVAL].extend(buckets_map[k])

    assert_split_isolation(out)
    return out


# ==================== Character-Level Causal LM ====================


class CharCausalNGramLM:
    """Lightweight character-level causal LM (order 3) in unified natural log `ln`."""

    def __init__(self, order: int = 3, smoothing_k: float = 0.25) -> None:
        self.order = max(2, min(4, int(order)))
        self.smoothing_k = float(smoothing_k)
        self.counts: dict[tuple[str, ...], Counter[str]] = {}
        self.totals: Counter[tuple[str, ...]] = Counter()
        self.vocab: set[str] = {"<bos>", "<eos>"}

    def fit(self, texts: Sequence[str]) -> "CharCausalNGramLM":
        for text in texts:
            seq = ["<bos>"] * (self.order - 1) + list(text) + ["<eos>"]
            for ch in seq:
                self.vocab.add(ch)
            for i in range(self.order - 1, len(seq)):
                ch = seq[i]
                for ctx_len in range(0, self.order):
                    ctx = tuple(seq[i - ctx_len : i])
                    c = self.counts.setdefault(ctx, Counter())
                    c[ch] += 1
                    self.totals[ctx] += 1
        return self

    def score_ln(self, text: str, context_prev: str = "") -> float:
        """Compute total causal log-probability `ln P(text | context_prev)`."""
        prefix_chars = list(context_prev)[-(self.order - 1) :]
        pad = ["<bos>"] * max(0, (self.order - 1) - len(prefix_chars))
        ctx_buf = pad + prefix_chars
        v_size = max(1, len(self.vocab))
        total_ln = 0.0
        for ch in list(text) + ["<eos>"]:
            p = 0.0
            # Interpolate across orders 0..(order-1)
            weight_sum = 0.0
            for ctx_len in range(0, self.order):
                ctx = tuple(ctx_buf[-ctx_len:]) if ctx_len > 0 else ()
                w = float(ctx_len + 1)
                denom = self.totals.get(ctx, 0) + self.smoothing_k * v_size
                num = self.counts.get(ctx, {}).get(ch, 0) + self.smoothing_k
                p += w * (num / denom)
                weight_sum += w
            total_ln += math.log(max(1e-12, p / weight_sum))
            ctx_buf.append(ch)
        return _f32(total_ln)

    def to_dict(self) -> dict[str, object]:
        return {
            "order": self.order,
            "smoothing_k": self.smoothing_k,
            "vocab": sorted(self.vocab),
            "counts": {
                "|".join(ctx): dict(cnt) for ctx, cnt in sorted(self.counts.items())
            },
        }


def build_torch_char_lm_blueprint(
    *,
    vocab_size: int = 8192,
    layers: int = 6,
    hidden_dim: int = 384,
    num_heads: int = 6,
    max_context_tokens: int = 64,
):
    """Return a PyTorch Causal LM reranker blueprint when `torch` is installed (Colab GPU)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required to instantiate CharCausalLMReranker blueprint") from exc

    class CharCausalLMReranker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, hidden_dim)
            self.pos_emb = nn.Embedding(max_context_tokens, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.ln_f = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

        def forward(self, input_ids: "torch.Tensor") -> "torch.Tensor":
            bsz, seqlen = input_ids.shape
            pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
            h = self.tok_emb(input_ids) + self.pos_emb(pos)
            causal_mask = torch.triu(
                torch.full((seqlen, seqlen), float("-inf"), device=input_ids.device), diagonal=1
            )
            h = self.encoder(h, mask=causal_mask)
            return self.head(self.ln_f(h))

    return CharCausalLMReranker()


# ==================== Discriminative Reranker + Pool Isolation ====================


FEATURE_NAMES = ("char_lm_ln_norm", "first_pass_score", "ngram_ln", "touch_ln", "length_norm")


def extract_features(
    char_lm: CharCausalNGramLM,
    cand: Mapping[str, object],
    context_prev: str = "",
) -> tuple[float, ...]:
    text = str(cand["text"])
    char_len = max(1, len(text))
    lm_ln = char_lm.score_ln(text, context_prev=context_prev)
    return (
        _f32(lm_ln / char_len),
        _f32(float(cand.get("first_pass_score", 0.0))),
        _f32(float(cand.get("ngram_ln", 0.0))),
        _f32(float(cand.get("touch_ln", 0.0))),
        _f32(char_len / 10.0),
    )


@dataclass
class LinearDiscriminativeReranker:
    weights: list[float]
    bias: float = 0.0
    model_id: str = "typeneo_char_disc_rerank_v1"
    layers: int = 6
    hidden_dim: int = 384
    max_context_tokens: int = 64

    def score_features(self, feats: Sequence[float]) -> float:
        s = self.bias
        for w, f in zip(self.weights, feats):
            s += w * f
        return _f32(s)

    def rerank_group(
        self,
        char_lm: CharCausalNGramLM,
        group: RerankTrainingGroup,
        *,
        pool_top_k: int = POOL_TOP_K_FULL_ONLY,
    ) -> list[dict[str, object]]:
        """Rerank strictly inside the Top-8 full-coverage pool; rank 9+ & non-full stay frozen."""
        ordered = sorted(
            [dict(c) for c in group.candidates],
            key=lambda c: -float(c.get("first_pass_score", 0.0)),
        )
        pool_indices: list[int] = []
        for idx, c in enumerate(ordered):
            if bool(c.get("is_full_coverage", False)):
                pool_indices.append(idx)
                if len(pool_indices) == pool_top_k:
                    break

        pool_scored: list[tuple[int, dict[str, object], float]] = []
        for idx in pool_indices:
            c = ordered[idx]
            feats = extract_features(char_lm, c, context_prev=group.context_prev)
            neural_ln = self.score_features(feats)
            c["neural_ln"] = neural_ln
            c["in_rerank_pool"] = True
            pool_scored.append((idx, c, neural_ln))

        pool_set = set(pool_indices)
        for idx, c in enumerate(ordered):
            if idx not in pool_set:
                c["neural_ln"] = None
                c["in_rerank_pool"] = False

        # Reorder strictly inside pool_indices; non-pool slots never move
        pool_scored.sort(key=lambda t: (-t[2], -float(t[1].get("first_pass_score", 0.0))))
        result = list(ordered)
        for slot_pos, orig_idx in enumerate(pool_indices):
            result[orig_idx] = pool_scored[slot_pos][1]
        return result


def train_discriminative_reranker(
    char_lm: CharCausalNGramLM,
    train_groups: Sequence[RerankTrainingGroup],
    hard_neg_groups: Sequence[RerankTrainingGroup],
    *,
    epochs: int = 40,
    lr: float = 0.08,
    l2_reg: float = 0.02,
    model_id: str = "typeneo_char_disc_rerank_v1",
) -> LinearDiscriminativeReranker:
    """Train pairwise logistic ranking weights on `train + hard_neg` splits ONLY."""
    weights = [0.6, 0.3, 0.1, 0.05, 0.0]
    bias = 0.0
    combined = list(train_groups) + list(hard_neg_groups)

    pairs: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    for grp in combined:
        pos_feats: list[tuple[float, ...]] = []
        neg_feats: list[tuple[float, ...]] = []
        for c in grp.candidates:
            if not bool(c.get("is_full_coverage", False)):
                continue
            f = extract_features(char_lm, c, context_prev=grp.context_prev)
            if int(c.get("label", 0)) == 1:
                pos_feats.append(f)
            else:
                neg_feats.append(f)
        for pf in pos_feats:
            for nf in neg_feats:
                pairs.append((pf, nf))

    if not pairs:
        return LinearDiscriminativeReranker(weights=[_f32(w) for w in weights], bias=0.0, model_id=model_id)

    for _ in range(epochs):
        grads = [0.0 for _ in weights]
        for pf, nf in pairs:
            diff = [p - n for p, n in zip(pf, nf)]
            margin = sum(w * d for w, d in zip(weights, diff))
            err = 1.0 - _sigmoid(margin)  # gradient of -log(sigmoid(margin))
            for i, d in enumerate(diff):
                grads[i] += err * d
        scale = 1.0 / len(pairs)
        for i in range(len(weights)):
            weights[i] += lr * (grads[i] * scale - l2_reg * weights[i])

    return LinearDiscriminativeReranker(
        weights=[_f32(w) for w in weights],
        bias=_f32(bias),
        model_id=model_id,
    )


def evaluate_split_delta_top1(
    char_lm: CharCausalNGramLM,
    reranker: LinearDiscriminativeReranker,
    groups: Sequence[RerankTrainingGroup],
) -> dict[str, object]:
    """Evaluate a split using `04_funnel_benchmark.compute_l3_metrics` unified denominator."""
    funnel = _load_funnel_module()
    base_hits: list[bool] = []
    rerank_hits: list[bool] = []
    buckets: list[str] = []
    for grp in groups:
        base_full = sorted(
            (c for c in grp.candidates if bool(c.get("is_full_coverage", False))),
            key=lambda c: -float(c.get("first_pass_score", 0.0)),
        )
        reranked = reranker.rerank_group(char_lm, grp, pool_top_k=POOL_TOP_K_FULL_ONLY)
        reranked_full = [c for c in reranked if bool(c.get("is_full_coverage", False))]
        base_hits.append(bool(base_full and str(base_full[0]["text"]) == grp.target_text))
        rerank_hits.append(bool(reranked_full and str(reranked_full[0]["text"]) == grp.target_text))
        buckets.append(grp.bucket)
    return funnel.compute_l3_metrics(base_hits, rerank_hits, buckets=buckets)


# ==================== Manifest Block & Float Reference Export ====================


def build_neural_rerank_manifest_block(
    *,
    model_id: str,
    runtime: str,
    file_name: str,
    model_bytes: bytes,
    dtype: str = "fp32",
    layers: int = 6,
    hidden_dim: int = 384,
    max_context_tokens: int = 64,
    max_prev_ctx_chars: int = 8,
) -> dict[str, object]:
    """Build a self-describing `neural_rerank` block matching `asset_manifest.schema.json`."""
    if runtime not in ("onnxruntime", "mnn", "llama_cpp"):
        raise ValueError(f"Unsupported runtime: {runtime!r}")
    if dtype not in ("int4", "int8", "fp16", "fp32"):
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return {
        "model_id": model_id,
        "runtime": runtime,
        "file": file_name,
        "sha256": sha256_hex(model_bytes),
        "dtype": dtype,
        "layers": int(layers),
        "hidden_dim": int(hidden_dim),
        "max_context_tokens": int(max_context_tokens),
        "max_prev_ctx_chars": int(max(1, min(32, max_prev_ctx_chars))),
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "size_bytes_trend_only": len(model_bytes),
    }


def export_rerank_bundle(
    out_dir: Path,
    *,
    char_lm: CharCausalNGramLM,
    reranker: LinearDiscriminativeReranker,
    dev_groups: Sequence[RerankTrainingGroup],
    runtime: str = "onnxruntime",
    dtype: str = "fp32",
    base_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Export reranker weights, self-describing `neural_rerank` manifest block, and float reference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file = f"{reranker.model_id}.json"
    model_payload = {
        "model_id": reranker.model_id,
        "feature_names": list(FEATURE_NAMES),
        "weights_f32": [_f32(w) for w in reranker.weights],
        "bias_f32": _f32(reranker.bias),
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "char_lm": char_lm.to_dict(),
    }
    model_bytes = json.dumps(model_payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    (out_dir / model_file).write_bytes(model_bytes)

    manifest_block = build_neural_rerank_manifest_block(
        model_id=reranker.model_id,
        runtime=runtime,
        file_name=model_file,
        model_bytes=model_bytes,
        dtype=dtype,
        layers=reranker.layers,
        hidden_dim=reranker.hidden_dim,
        max_context_tokens=reranker.max_context_tokens,
    )

    if base_manifest is not None:
        merged_manifest = dict(base_manifest)
        merged_manifest["neural_rerank"] = manifest_block
        validate_manifest(merged_manifest, DEFAULT_MANIFEST_SCHEMA_PATH)
        (out_dir / "asset_manifest_with_rerank.json").write_text(
            json.dumps(merged_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Export deterministic float reference scores for Rust cross-end `< 1e-5` parity
    ref_cases: list[dict[str, object]] = []
    for grp in dev_groups:
        reranked = reranker.rerank_group(char_lm, grp, pool_top_k=POOL_TOP_K_FULL_ONLY)
        ref_cases.append(
            {
                "sample_id": grp.sample_id,
                "target_text": grp.target_text,
                "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
                "pool_boundary_strict": POOL_BOUNDARY_STRICT,
                "candidates": [
                    {
                        "text": str(c["text"]),
                        "is_full_coverage": bool(c.get("is_full_coverage", False)),
                        "in_rerank_pool": bool(c.get("in_rerank_pool", False)),
                        "first_pass_score": _f32(float(c.get("first_pass_score", 0.0))),
                        "neural_ln": None if c.get("neural_ln") is None else _f32(float(c["neural_ln"])),
                    }
                    for c in reranked
                ],
            }
        )

    float_ref = {
        "model_id": reranker.model_id,
        "model_sha256": manifest_block["sha256"],
        "log_base": "ln",
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "same_quantized_cross_end_max_abs_err": 1e-5,
        "report_float_to_quant_loss_separately": True,
        "cases": ref_cases,
    }
    ref_path = out_dir / "float_reference.json"
    ref_path.write_text(json.dumps(float_ref, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "neural_rerank": manifest_block,
        "model_path": str(out_dir / model_file),
        "float_reference_path": str(ref_path),
        "dev_case_count": len(ref_cases),
    }


def build_synthetic_rerank_groups() -> list[RerankTrainingGroup]:
    """Deterministic synthetic dataset with distinct groups for split-isolation validation."""
    raw = [
        ("g01", "nihc", "你好", "short", False, [("你好", True, -2.5, -2.5, 0.0, 1), ("泥好", True, -2.6, -2.6, 0.0, 0), ("你", False, -1.2, -1.2, 0.0, 0)]),
        ("g02", "xnhe", "小河", "short", False, [("小河", True, -2.7, -2.7, 0.0, 1), ("小鹤", True, -2.5, -2.5, 0.0, 0)]),
        ("g03", "tmqi", "天气", "short", False, [("天气", True, -2.4, -2.4, 0.0, 1), ("填器", True, -2.9, -2.9, 0.0, 0)]),
        ("g04", "rfgs", "人工", "short", False, [("人工", True, -2.3, -2.3, 0.0, 1), ("人公", True, -2.8, -2.8, 0.0, 0)]),
        ("g05", "ving", "智能", "short", False, [("智能", True, -2.2, -2.2, 0.0, 1), ("知能", True, -2.6, -2.6, 0.0, 0)]),
        ("g06", "rfgsving", "人工智能", "3-4char", True, [("人工智能", True, -3.1, -3.1, 0.0, 1), ("人公智能", True, -2.9, -2.9, 0.0, 0), ("人工", False, -1.5, -1.5, 0.0, 0)]),
        ("g07", "fwih", "非常", "short", False, [("非常", True, -2.1, -2.1, 0.0, 1), ("飞长", True, -2.7, -2.7, 0.0, 0)]),
        ("g08", "ffxi", "分析", "short", False, [("分析", True, -2.4, -2.4, 0.0, 1), ("分西", True, -2.8, -2.8, 0.0, 0)]),
        ("g09", "uhwu", "上午", "short", False, [("上午", True, -2.5, -2.5, 0.0, 1), ("商物", True, -2.9, -2.9, 0.0, 0)]),
        ("g10", "ifmkxr", "陈明轩", "names", True, [("陈明轩", True, -3.5, -3.5, 0.0, 1), ("晨鸣宣", True, -3.2, -3.2, 0.0, 0)]),
        ("g11", "nizddaufme", "你在打什么", "long", False, [("你在打什么", True, -3.2, -3.2, 0.0, 1), ("你在发什么", True, -3.3, -3.3, 0.0, 0), ("你在", False, -1.1, -1.1, 0.0, 0)]),
        ("g12", "nizdfaufme", "你在发什么", "long", True, [("你在发什么", True, -3.4, -3.4, 0.0, 1), ("你在打什么", True, -3.2, -3.2, 0.0, 0)]),
        ("g13", "wojb", "我今", "short", False, [("我今", True, -2.8, -2.8, 0.0, 1), ("握紧", True, -2.9, -2.9, 0.0, 0)]),
        ("g14", "jbtm", "今天", "short", False, [("今天", True, -2.0, -2.0, 0.0, 1), ("金田", True, -2.7, -2.7, 0.0, 0)]),
        ("g15", "xxwu", "下午", "short", False, [("下午", True, -2.2, -2.2, 0.0, 1), ("夏屋", True, -2.8, -2.8, 0.0, 0)]),
        ("g16", "tcly", "讨论", "short", False, [("讨论", True, -2.3, -2.3, 0.0, 1), ("逃轮", True, -2.9, -2.9, 0.0, 0)]),
        ("g17", "ntdd", "虐待", "low-freq", True, [("虐待", True, -3.6, -3.6, 0.0, 1), ("略带", True, -3.4, -3.4, 0.0, 0)]),
        ("g18", "ltww", "略微", "low-freq", False, [("略微", True, -3.0, -3.0, 0.0, 1), ("掠尾", True, -3.3, -3.3, 0.0, 0)]),
        ("g19", "lvyz", "旅游", "short", False, [("旅游", True, -2.4, -2.4, 0.0, 1), ("屡有", True, -2.7, -2.7, 0.0, 0)]),
        ("g20", "nvxk", "女性", "short", False, [("女性", True, -2.5, -2.5, 0.0, 1), ("女行", True, -2.9, -2.9, 0.0, 0)]),
    ]
    groups: list[RerankTrainingGroup] = []
    for sid, qk, target, bucket, is_hard, cands in raw:
        groups.append(
            RerankTrainingGroup(
                sample_id=sid,
                query_key=qk,
                target_text=target,
                bucket=bucket,
                is_hard_negative=is_hard,
                candidates=tuple(
                    {
                        "text": txt,
                        "is_full_coverage": is_full,
                        "first_pass_score": fp,
                        "ngram_ln": ng,
                        "touch_ln": tch,
                        "label": lbl,
                    }
                    for txt, is_full, fp, ng, tch, lbl in cands
                ),
            )
        )
    return groups


def run_training_pipeline(
    out_dir: Path,
    *,
    runtime: str = "onnxruntime",
    dtype: str = "fp32",
    seed: int = 2026,
    base_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run end-to-end isolated train / hard-neg / dev / final-eval pipeline skeleton."""
    groups = build_synthetic_rerank_groups()
    splits = split_dataset_isolated(groups, seed=seed)
    assert_split_isolation(splits)

    # Fit char causal LM STRICTLY on train + hard_neg target texts (never dev or final_eval!)
    train_texts = [g.target_text for g in splits[SPLIT_TRAIN]] + [
        g.target_text for g in splits[SPLIT_HARD_NEG]
    ]
    char_lm = CharCausalNGramLM(order=3).fit(train_texts)
    reranker = train_discriminative_reranker(
        char_lm, splits[SPLIT_TRAIN], splits[SPLIT_HARD_NEG]
    )

    dev_metrics = evaluate_split_delta_top1(char_lm, reranker, splits[SPLIT_DEV])
    final_eval_metrics = evaluate_split_delta_top1(char_lm, reranker, splits[SPLIT_FINAL_EVAL])
    export_info = export_rerank_bundle(
        out_dir,
        char_lm=char_lm,
        reranker=reranker,
        dev_groups=splits[SPLIT_DEV],
        runtime=runtime,
        dtype=dtype,
        base_manifest=base_manifest,
    )
    return {
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "dev_metrics": dev_metrics,
        "final_eval_metrics": final_eval_metrics,
        "export": export_info,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Train & export TypeNeo reranker")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prod-dir", type=Path, default=None, help="If set, train neural Transformer reranker & export ONNX FP32/FP16/INT8")
    parser.add_argument("--runtime", choices=("onnxruntime", "mnn", "llama_cpp"), default="onnxruntime")
    parser.add_argument("--dtype", choices=("int4", "int8", "fp16", "fp32"), default="fp32")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--max-context-tokens", type=int, default=64)
    parser.add_argument("--max-prev-ctx-chars", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--pretrain-corpus-samples", type=int, default=0, help="Open-source ZH Wikipedia sentences for causal LM pre-training (0=skip)")
    parser.add_argument("--pretrain-corpus-file", type=Path, default=None, help="Plain UTF-8 lines corpus file produced by corpus_dedup_v2.py")
    parser.add_argument("--pretrain-epochs", type=int, default=2)
    parser.add_argument("--continue-stage-a", action="store_true", help="Continue Stage A pretraining from --load-stage-a-ckpt using provided corpus")
    parser.add_argument("--loss-mode", choices=("legacy_pairwise", "joint_listwise"), default="legacy_pairwise")
    parser.add_argument("--score-mode", choices=("sum", "mean_calibrated"), default="sum")
    parser.add_argument("--eval-exclude-json", type=Path, default=None, help="Exclude all dev/final_eval items in this JSON from Stage A and Stage B")
    parser.add_argument("--eval-exclude-json-extra", type=Path, action="append", default=[], help="Additional eval JSONs to exclude (repeatable, e.g. eval_v3_sentence.json)")
    parser.add_argument("--mine-extra-hard-pairs", type=int, default=0, help="Mine extra disjoint hard-negative groups from prod_v1 for Stage B")
    parser.add_argument("--mine-ctx-bigram-pairs", type=int, default=0, help="Mine extra disjoint contextual 2-gram groups from lm.tngm1 for Stage B")
    parser.add_argument("--mine-layouts", default="Standard14", help="Comma-separated layouts to mine (Standard14 or Standard14,LowConflict14)")
    parser.add_argument("--natural-prior", action="store_true", help="Keep 100%% of valid mined pools and use uniform bucket weight 1.0 in Stage B")
    parser.add_argument("--ft-lr", type=float, default=None, help="Explicit Stage B transformer learning rate override")
    parser.add_argument("--aux-lm-weight", type=float, default=0.1, help="Weight on Stage B auxiliary mean NLL loss")
    parser.add_argument("--calib-l2", type=float, default=0.0, help="Weight decay on calib_scale/calib_len_beta param group")
    parser.add_argument("--calib-init-scale", type=float, default=None, help="Optional initial override for calib_scale")
    parser.add_argument("--calib-positive-scale", action="store_true", help="Clamp calib_scale >= 0.0 after init and every Stage B optimizer step")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze all non-calib parameters during Stage B (calibration-only)")
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=-1, help="If >=0 (and not --freeze-backbone), keep only last N encoder layers + ln_f + head + calib_* trainable")
    parser.add_argument("--stage-b-groups-cache", type=Path, default=None, help="Cache Stage B training groups as plain dict/list pickle")
    parser.add_argument("--save-stage-a-ckpt", type=Path, default=None, help="Save Stage A pretrained checkpoint (.pt) with CharVocab & arch")
    parser.add_argument("--load-stage-a-ckpt", type=Path, default=None, help="Load Stage A pretrained checkpoint (.pt), restore CharVocab, and skip Stage A")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default="typeneo_char_causal_lm_v1")
    args = parser.parse_args()

    if args.prod_dir is not None:
        summary = train_and_export_neural_reranker(
            args.prod_dir,
            args.out_dir,
            model_id=args.model_id,
            layers=args.layers,
            hidden_dim=args.hidden_dim,
            num_heads=args.num_heads,
            max_context_tokens=args.max_context_tokens,
            max_prev_ctx_chars=args.max_prev_ctx_chars,
            epochs=args.epochs,
            pretrain_corpus_samples=args.pretrain_corpus_samples,
            pretrain_corpus_file=args.pretrain_corpus_file,
            pretrain_epochs=args.pretrain_epochs,
            continue_stage_a=args.continue_stage_a,
            loss_mode=args.loss_mode,
            score_mode=args.score_mode,
            eval_exclude_json=args.eval_exclude_json,
            eval_exclude_json_extra=args.eval_exclude_json_extra,
            mine_extra_hard_pairs=args.mine_extra_hard_pairs,
            mine_ctx_bigram_pairs=args.mine_ctx_bigram_pairs,
            mine_layouts=args.mine_layouts,
            natural_prior=args.natural_prior,
            ft_lr=args.ft_lr,
            aux_lm_weight=args.aux_lm_weight,
            calib_l2=args.calib_l2,
            calib_init_scale=args.calib_init_scale,
            calib_positive_scale=args.calib_positive_scale,
            freeze_backbone=args.freeze_backbone,
            unfreeze_last_n_layers=args.unfreeze_last_n_layers,
            stage_b_groups_cache=args.stage_b_groups_cache,
            save_stage_a_ckpt=args.save_stage_a_ckpt,
            load_stage_a_ckpt=args.load_stage_a_ckpt,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    summary = run_training_pipeline(args.out_dir, runtime=args.runtime, dtype=args.dtype, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# ==================== Neural Causal LM Reranker & ONNX Export (A1-04) ====================


def _load_prod_assets_module():
    name = "typeneo_build_prod_assets"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PIPELINE_DIR / "build_prod_assets.py")
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load build_prod_assets.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class CharVocab:
    """Character-level vocabulary (`<pad>=0, <unk>=1, <bos>=2, <eos>=3`)."""

    PAD = "<pad>"
    UNK = "<unk>"
    BOS = "<bos>"
    EOS = "<eos>"

    def __init__(
        self,
        tokens: Sequence[str],
        max_context_tokens: int = 64,
        max_prev_ctx_chars: int = 8,
    ) -> None:
        specials = [self.PAD, self.UNK, self.BOS, self.EOS]
        dedup: list[str] = list(specials)
        seen = set(specials)
        for tok in tokens:
            if tok not in seen:
                dedup.append(tok)
                seen.add(tok)
        self.id_to_token: list[str] = dedup
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(dedup)}
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.max_context_tokens = int(max_context_tokens)
        self.max_prev_ctx_chars = max(1, min(32, int(max_prev_ctx_chars)))

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode_candidate(self, text: str, context_prev: str = "") -> tuple[list[int], list[int]]:
        """Encode `[<bos>, ctx..., cand..., <eos>]` padded/truncated to >= 2 tokens."""
        max_body = max(1, self.max_context_tokens - 2)
        ctx_cap = min(
            self.max_prev_ctx_chars,
            max_body // 2 if self.max_prev_ctx_chars > 8 else max_body // 3,
        )
        ctx_chars = list(context_prev)[-ctx_cap:] if (context_prev and ctx_cap > 0) else []
        cand_chars = list(text)
        body = (ctx_chars + cand_chars)[-max_body:]
        ids = [self.bos_id] + [self.token_to_id.get(ch, self.unk_id) for ch in body] + [self.eos_id]
        mask = [1] * len(ids)
        return ids, mask

    def pad_batch(self, encoded: Sequence[tuple[list[int], list[int]]]) -> tuple[list[list[int]], list[list[int]]]:
        max_len = max(2, max(len(ids) for ids, _ in encoded))
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        for ids, m in encoded:
            pad_n = max_len - len(ids)
            batch_ids.append(ids + [self.pad_id] * pad_n)
            batch_mask.append(m + [0] * pad_n)
        return batch_ids, batch_mask

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "pad_id": self.pad_id,
            "unk_id": self.unk_id,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "max_context_tokens": self.max_context_tokens,
            "max_prev_ctx_chars": self.max_prev_ctx_chars,
            "vocab_size": len(self.id_to_token),
            "tokens": self.id_to_token,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "CharVocab":
        tokens = [str(t) for t in data["tokens"]]
        return cls(
            tokens[4:],
            max_context_tokens=int(data.get("max_context_tokens", 64)),
            max_prev_ctx_chars=int(data.get("max_prev_ctx_chars", 8)),
        )


def build_char_causal_lm_reranker(
    *,
    vocab_size: int,
    layers: int = 6,
    hidden_dim: int = 384,
    num_heads: int = 6,
    max_context_tokens: int = 64,
    dropout: float = 0.0,
    score_mode: str = "sum",
):
    """Build real PyTorch `CharCausalLMReranker` outputting `seq_logprob_ln: float32[B]`.

    - `score_mode == "sum"` (legacy default): returns `sum_lp`.
    - `score_mode == "mean_calibrated"` (P4): returns `calib_scale * mean_lp + calib_len_beta * sum_lp`.
    """
    if score_mode not in ("sum", "mean_calibrated"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")

    import torch
    import torch.nn as nn

    class CharCausalLMReranker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_size = vocab_size
            self.layers = layers
            self.hidden_dim = hidden_dim
            self.num_heads = num_heads
            self.max_context_tokens = max_context_tokens
            self.score_mode = score_mode

            self.tok_emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
            self.pos_emb = nn.Embedding(max_context_tokens, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=layers, enable_nested_tensor=False
            )
            self.ln_f = nn.LayerNorm(hidden_dim)
            self.head = nn.Linear(hidden_dim, vocab_size, bias=False)
            if score_mode == "mean_calibrated":
                self.calib_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
                self.calib_len_beta = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        def forward_raw_scores(
            self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor"
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            """Return `(sum_lp, mean_lp)` strictly in float32, bypassing calibration parameters."""
            import math
            import torch.nn.functional as F

            bsz = input_ids.shape[0]
            seqlen = input_ids.shape[1]
            pos = torch.arange(seqlen, device=input_ids.device, dtype=torch.long).unsqueeze(0)
            h = self.tok_emb(input_ids) + self.pos_emb(pos)
            # FP16-safe causal mask (-1e4 avoids FP16 overflow while exp(-1e4) == 0.0)
            tri = torch.triu(
                torch.ones((seqlen, seqlen), device=input_ids.device, dtype=torch.bool),
                diagonal=1,
            )
            causal_mask = torch.zeros((1, 1, seqlen, seqlen), device=input_ids.device, dtype=h.dtype)
            causal_mask = causal_mask.masked_fill(tri.unsqueeze(0).unsqueeze(0), -1e4)
            head_dim = self.hidden_dim // self.num_heads
            inv_sqrt_d = 1.0 / math.sqrt(head_dim)

            # Explicit pre-norm Transformer block loop over `self.encoder.layers` parameters
            # so ONNX opset 17 preserves fully dynamic (batch, seq) axes in FP32/FP16/INT8.
            for layer in self.encoder.layers:
                x = layer.norm1(h)
                qkv = F.linear(x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.reshape(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
                k = k.reshape(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
                v = v.reshape(bsz, seqlen, self.num_heads, head_dim).transpose(1, 2)
                attn_scores = torch.matmul(q, k.transpose(-2, -1)) * inv_sqrt_d + causal_mask
                attn_probs = torch.softmax(attn_scores, dim=-1)
                ctx = torch.matmul(attn_probs, v).transpose(1, 2).reshape(bsz, seqlen, self.hidden_dim)
                h = h + layer.self_attn.out_proj(ctx)
                y = layer.norm2(h)
                h = h + layer.linear2(F.relu(layer.linear1(y)))

            logits = self.head(self.ln_f(h[:, :-1, :]))
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            target_ids = input_ids[:, 1:].unsqueeze(-1)
            token_lp = log_probs.gather(dim=-1, index=target_ids).squeeze(-1)
            valid = attention_mask[:, 1:].to(dtype=token_lp.dtype)
            sum_lp = (token_lp * valid).sum(dim=-1)
            mean_lp = sum_lp / valid.sum(dim=-1).clamp(min=1.0)
            return sum_lp, mean_lp

        def forward(
            self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor"
        ) -> "torch.Tensor":
            sum_lp, mean_lp = self.forward_raw_scores(input_ids, attention_mask)
            if self.score_mode == "mean_calibrated":
                return self.calib_scale * mean_lp + self.calib_len_beta * sum_lp
            return sum_lp

    return CharCausalLMReranker()


def mine_rerank_groups_from_prod(
    prod_dir: Path,
    *,
    seed: int = 2026,
    layout_id: str = "Standard14",
    noise_mode: str = "gaussian_2d",
) -> tuple[dict[str, list[RerankTrainingGroup]], list[str]]:
    """Mine real Top-K candidate pools from `ProdBeamDecoder` over strictly isolated splits.

    Returns `(splits_dict, vocab_seed_chars)` where `vocab_seed_chars` are single CJK chars
    from `core.tndat1` (public dictionary only, zero eval label leakage).
    """
    funnel = _load_funnel_module()
    prod_mod = _load_prod_assets_module()
    from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = prod_mod.ProdBeamDecoder.from_dir(prod_dir, table=table)
    raw_splits = funnel.build_isolated_prod_eval_dataset(table, seed=seed)

    # Seed character vocab from public dictionary single-char entries (top frequent CJK chars)
    single_chars = sorted(
        (
            (float(we["base_log_prob_ln"]), str(we["text"]))
            for we in decoder.word_entries[3:]
            if len(str(we["text"])) == 1
        ),
        key=lambda x: (-x[0], x[1]),
    )
    vocab_seed_chars = [ch for _lp, ch in single_chars[:4500]]

    rust_sx = float(prod_mod.RUST_SIGMA_X)
    rust_sy = float(prod_mod.RUST_SIGMA_Y)
    rng = random.Random(seed + 77)
    cfg = funnel.TouchNoiseConfig(mode=noise_mode, sigma_x=rust_sx, sigma_y=rust_sy)

    groups_by_split: dict[str, list[RerankTrainingGroup]] = {s: [] for s in ALL_SPLITS}
    for sname in ALL_SPLITS:
        for item in raw_splits[sname]:
            target = str(item["text"])
            code = str(item["code"])
            keys = funnel.simulate_touch_sequence(layout_id, code, rng, cfg)
            dec_out = decoder.decode(
                layout_id,
                keys,
                prev_word=item.get("prev_word"),
                user_state=item.get("user_state"),
                allow_en_whitelist=False,
            )
            cands: list[dict[str, object]] = []
            for c in dec_out["candidates"]:
                if c.get("is_en_whitelist"):
                    continue
                txt = str(c["text"])
                cands.append(
                    {
                        "text": txt,
                        "is_full_coverage": bool(c["is_full_coverage"]),
                        "first_pass_score": _f32(float(c["total_score"])),
                        "ngram_ln": _f32(float(c["ngram_ln"])),
                        "touch_ln": _f32(float(c["touch_ln"])),
                        "user_bonus_ln": _f32(float(c["user_bonus_ln"])),
                        "label": 1 if (txt == target and bool(c["is_full_coverage"])) else 0,
                    }
                )
            groups_by_split[sname].append(
                RerankTrainingGroup(
                    sample_id=str(item["sample_id"]),
                    query_key=code,
                    target_text=target,
                    bucket=str(item["bucket"]),
                    candidates=tuple(cands),
                    context_prev=str(item.get("prev_word") or ""),
                    is_hard_negative=bool(item.get("is_hard_neg", False)),
                )
            )

    assert_split_isolation(groups_by_split)
    return groups_by_split, vocab_seed_chars


def _score_texts_ort(
    session,
    vocab: CharVocab,
    items: Sequence[tuple[str, str]],
    *,
    batch_size: int = 32,
) -> list[float]:
    import numpy as np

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


def _eval_groups_with_neural_scores(
    groups: Sequence[RerankTrainingGroup],
    scores_by_idx: Sequence[dict[int, float]],
    gamma_neural: float,
) -> dict[str, object]:
    """Strict Top-8 full-coverage pool rerank + unified-denominator L3 evaluation."""
    funnel = _load_funnel_module()
    base_hits: list[bool] = []
    rerank_hits: list[bool] = []
    buckets: list[str] = []

    for grp, sc_map in zip(groups, scores_by_idx):
        ordered = sorted(
            [dict(c) for c in grp.candidates],
            key=lambda c: -float(c.get("first_pass_score", 0.0)),
        )
        pool_indices: list[int] = []
        for idx, c in enumerate(ordered):
            if bool(c.get("is_full_coverage", False)):
                pool_indices.append(idx)
                if len(pool_indices) == POOL_TOP_K_FULL_ONLY:
                    break
        base_full = [c for c in ordered if bool(c.get("is_full_coverage", False))]
        pool_items = [
            (idx, ordered[idx], float(ordered[idx]["first_pass_score"]) + gamma_neural * sc_map[idx])
            for idx in pool_indices
        ]
        pool_items.sort(key=lambda t: (-t[2], -float(t[1]["first_pass_score"])))
        reranked = list(ordered)
        for slot_pos, orig_idx in enumerate(pool_indices):
            reranked[orig_idx] = pool_items[slot_pos][1]
        rerank_full = [c for c in reranked if bool(c.get("is_full_coverage", False))]

        base_hits.append(bool(base_full and str(base_full[0]["text"]) == grp.target_text))
        rerank_hits.append(bool(rerank_full and str(rerank_full[0]["text"]) == grp.target_text))
        buckets.append(grp.bucket)

    return funnel.compute_l3_metrics(base_hits, rerank_hits, buckets=buckets, seed=2026)


def _collect_open_zh_pretrain_sentences(
    max_samples: int,
    *,
    forbidden_texts: set[str],
    min_len: int = 4,
    max_len: int = 48,
) -> tuple[list[str], str]:
    """Stream clean pure-CJK Chinese sentences from open Wikipedia datasets (zero PII),
    strictly excluding any sentence matching or containing dev/final_eval targets."""
    import re
    from datasets import load_dataset

    cjk_clause_re = re.compile(r"[\u4e00-\u9fff]{4,48}")
    sources = (
        ("wikimedia/wikipedia", "20231101.zh", "text"),
        ("pleisto/wikipedia-cn-20230720-filtered", None, "completion"),
    )
    last_err: Exception | None = None
    for repo_id, cfg, field_name in sources:
        try:
            ds = (
                load_dataset(repo_id, cfg, split="train", streaming=True)
                if cfg
                else load_dataset(repo_id, split="train", streaming=True)
            )
            sentences: list[str] = []
            seen: set[str] = set()
            for row in ds:
                raw_text = str(row.get(field_name, "") or "")
                for m in cjk_clause_re.finditer(raw_text):
                    s = m.group(0)
                    if not (min_len <= len(s) <= max_len) or s in seen:
                        continue
                    # Strict split isolation: never include dev/final_eval target strings
                    if any(ft and ft in s for ft in forbidden_texts):
                        continue
                    seen.add(s)
                    sentences.append(s)
                    if len(sentences) >= max_samples:
                        return sentences, f"{repo_id}" + (f":{cfg}" if cfg else "")
            if sentences:
                return sentences, f"{repo_id}" + (f":{cfg}" if cfg else "")
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"Failed to stream open Chinese pre-training corpus: {last_err}")


def _mine_extra_disjoint_hard_groups(
    prod_dir: Path,
    *,
    target_count: int,
    exclude_texts: set[str],
    forb_index,
    is_leaked_fn,
    seed: int = 2026,
    natural_prior: bool = False,
    layouts: Sequence[str] | str = ("Standard14",),
    lex_max_rank: int | None = None,
) -> list[RerankTrainingGroup]:
    """Mine additional disjoint hard-negative & colloquial groups from `prod_v1`
    using `ProdBeamDecoder`, strictly excluding any eval_v2 / dev / final_eval overlap."""
    norm_layouts = _normalize_mine_layouts(layouts)
    funnel = _load_funnel_module()
    prod_mod = _load_prod_assets_module()
    from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable

    spec_be = importlib.util.spec_from_file_location("typeneo_build_eval_v2_mine", PIPELINE_DIR / "build_eval_v2.py")
    bev2 = importlib.util.module_from_spec(spec_be)
    sys.modules["typeneo_build_eval_v2_mine"] = bev2
    spec_be.loader.exec_module(bev2)

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = prod_mod.ProdBeamDecoder.from_dir(prod_dir, table=table)
    all_lex = bev2.extract_lexicon_with_codes(decoder)
    all_lex.sort(key=lambda r: -float(r["base_log_prob_ln"]))
    if lex_max_rank is not None and int(lex_max_rank) < 0:
        raise ValueError(f"lex_max_rank must be >= 0 when provided, got {lex_max_rank}")
    rank_cap = (
        min(len(all_lex), int(lex_max_rank))
        if lex_max_rank is not None
        else min(len(all_lex), max(35000, target_count * 16))
    )
    pool = [r for r in all_lex[200:rank_cap] if 2 <= int(r["syllable_count"]) <= 6]
    rng = random.Random(seed + 404)
    rng.shuffle(pool)

    cfg = funnel.TouchNoiseConfig(
        mode="gaussian_2d",
        sigma_x=float(prod_mod.RUST_SIGMA_X),
        sigma_y=float(prod_mod.RUST_SIGMA_Y),
    )
    mined: list[RerankTrainingGroup] = []
    seen_local: set[str] = set()
    scanned = 0
    for r in pool:
        if len(mined) >= target_count or scanned >= target_count * 12:
            break
        txt = str(r["text"])
        code = str(r["code"])
        if txt in exclude_texts or txt in seen_local:
            continue
        if forb_index is not None and is_leaked_fn(txt, *forb_index):
            continue
        scanned += 1
        layout_id = norm_layouts[len(mined) % len(norm_layouts)]
        keys = funnel.simulate_touch_sequence(layout_id, code, rng, cfg)
        dec_out = decoder.decode(layout_id, keys, allow_en_whitelist=False)
        full_cands = [c for c in dec_out["candidates"] if bool(c.get("is_full_coverage", False)) and not c.get("is_en_whitelist")]
        if len(full_cands) < 2:
            continue
        full_texts = [str(c["text"]) for c in full_cands[:POOL_TOP_K_FULL_ONLY]]
        if txt not in full_texts:
            continue
        # Prioritize genuine ranking misses (T8 hit, T1 miss) plus 25% colloquial confirmations
        # unless natural_prior=True (keep 100% of valid decoded pools).
        is_hard = full_texts[0] != txt
        if not natural_prior and not is_hard and rng.random() > 0.25:
            continue
        seen_local.add(txt)
        cands = tuple(
            {
                "text": str(c["text"]),
                "is_full_coverage": True,
                "first_pass_score": _f32(float(c["total_score"])),
                "ngram_ln": _f32(float(c["ngram_ln"])),
                "touch_ln": _f32(float(c["touch_ln"])),
                "user_bonus_ln": _f32(float(c["user_bonus_ln"])),
                "label": 1 if str(c["text"]) == txt else 0,
            }
            for c in full_cands[:POOL_TOP_K_FULL_ONLY]
        )
        mined.append(
            RerankTrainingGroup(
                sample_id=f"extra_hn_{len(mined) + 1:04d}",
                query_key=code,
                target_text=txt,
                bucket="ambiguous_hard" if is_hard else "colloquial_short",
                candidates=cands,
                context_prev="",
                is_hard_negative=is_hard,
            )
        )
    print(f"[stage-b-mine] scanned {scanned:,} -> mined {len(mined):,} strictly disjoint hard/colloquial groups", flush=True)
    return mined


def _norm_eval_text(text: str) -> str:
    import re

    return re.sub(r"\s+", "", text.strip().lower())


def _mine_extra_disjoint_ctx_bigram_groups(
    prod_dir: Path,
    *,
    target_count: int,
    exclude_texts: set[str],
    exclude_collocs: set[str] | None = None,
    forb_index=None,
    is_leaked_fn=None,
    seed: int = 2026,
    layouts: Sequence[str] | str = ("Standard14",),
) -> list[RerankTrainingGroup]:
    """Mine disjoint `ctx_bigram_short` / `ctx_bigram_long` groups from `lm.tngm1` 2-grams.

    Uses `decoder.decode(layout_id, keys, prev_word=w1, allow_en_whitelist=False)` so every
    candidate carries its real contextual `first_pass_score`.
    """
    from collections import defaultdict

    norm_layouts = _normalize_mine_layouts(layouts)
    funnel = _load_funnel_module()
    prod_mod = _load_prod_assets_module()
    from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable

    spec_be = importlib.util.spec_from_file_location("typeneo_build_eval_v2_ctx_mine", PIPELINE_DIR / "build_eval_v2.py")
    bev2 = importlib.util.module_from_spec(spec_be)
    sys.modules["typeneo_build_eval_v2_ctx_mine"] = bev2
    spec_be.loader.exec_module(bev2)

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = prod_mod.ProdBeamDecoder.from_dir(prod_dir, table=table)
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
    pool = bigram_pairs[: min(len(bigram_pairs), max(40000, target_count * 20))]
    rng.shuffle(pool)

    cfg = funnel.TouchNoiseConfig(
        mode="gaussian_2d",
        sigma_x=float(prod_mod.RUST_SIGMA_X),
        sigma_y=float(prod_mod.RUST_SIGMA_Y),
    )
    exclude_norm = {_norm_eval_text(t) for t in exclude_texts if t}
    exclude_colloc_norm = {_norm_eval_text(c) for c in (exclude_collocs or set()) if c}
    seen_w2: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    mined: list[RerankTrainingGroup] = []
    scanned = 0
    for _lp, w1, w2, code2, syl2 in pool:
        if len(mined) >= target_count or scanned >= target_count * 12:
            break
        if (w1, w2) in seen_pairs:
            continue
        nw2 = _norm_eval_text(w2)
        ncol = _norm_eval_text(w1 + w2)
        if not nw2 or nw2 in exclude_norm or nw2 in seen_w2 or ncol in exclude_colloc_norm:
            continue
        if forb_index is not None and is_leaked_fn is not None:
            if is_leaked_fn(w2, *forb_index) or is_leaked_fn(w1 + w2, *forb_index):
                continue
        scanned += 1
        layout_id = norm_layouts[len(mined) % len(norm_layouts)]
        keys = funnel.simulate_touch_sequence(layout_id, code2, rng, cfg)
        dec_out = decoder.decode(layout_id, keys, prev_word=w1, allow_en_whitelist=False)
        full_cands = [
            c
            for c in dec_out["candidates"]
            if bool(c.get("is_full_coverage", False)) and not c.get("is_en_whitelist")
        ]
        if len(full_cands) < 2:
            continue
        top_pool = full_cands[:POOL_TOP_K_FULL_ONLY]
        if w2 not in [str(c["text"]) for c in top_pool]:
            continue
        seen_w2.add(nw2)
        seen_pairs.add((w1, w2))
        cands = tuple(
            {
                "text": str(c["text"]),
                "is_full_coverage": True,
                "first_pass_score": _f32(float(c["total_score"])),
                "ngram_ln": _f32(float(c["ngram_ln"])),
                "touch_ln": _f32(float(c["touch_ln"])),
                "user_bonus_ln": _f32(float(c["user_bonus_ln"])),
                "label": 1 if str(c["text"]) == w2 else 0,
            }
            for c in top_pool
        )
        is_hard = str(top_pool[0]["text"]) != w2
        mined.append(
            RerankTrainingGroup(
                sample_id=f"extra_ctx_{len(mined) + 1:04d}",
                query_key=code2,
                target_text=w2,
                bucket="ctx_bigram_long" if syl2 >= 3 else "ctx_bigram_short",
                candidates=cands,
                context_prev=w1,
                is_hard_negative=is_hard,
            )
        )
    print(
        f"[stage-b-ctx-mine] scanned {scanned:,} -> mined {len(mined):,} strictly disjoint ctx bigram groups",
        flush=True,
    )
    return mined


def _convert_fp32_to_fp16_safe(fp32_model):
    """Convert FP32 ONNX model to FP16 while keeping the entire post-LogSoftmax tail
    (including `mean_calibrated` `calib_scale`, `calib_len_beta`, `clamp(1.0)`, mask cast,
    and output `seq_logprob_ln`) strictly in `TensorProto.FLOAT`."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from onnxconverter_common import float16

    fp32_init_map = {init.name: init for init in fp32_model.graph.initializer}
    fp32_const_map: dict[str, "onnx.TensorProto"] = {}
    for n in fp32_model.graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value" and a.HasField("t"):
                    fp32_const_map[n.output[0]] = a.t

    producer_of: dict[str, "onnx.NodeProto"] = {}
    consumers_of: dict[str, list["onnx.NodeProto"]] = {}
    for n in fp32_model.graph.node:
        for o in n.output:
            producer_of[o] = n
        for inp in n.input:
            if inp:
                consumers_of.setdefault(inp, []).append(n)

    # 1. Seed at LogSoftmax (and immediately preceding Cast(to=FLOAT))
    seed_names: set[str] = set()
    seed_nodes: list["onnx.NodeProto"] = []
    for n in fp32_model.graph.node:
        if n.op_type == "LogSoftmax":
            if n.name:
                seed_names.add(n.name)
            seed_nodes.append(n)
            for inp in n.input:
                prod = producer_of.get(inp)
                if prod is not None and prod.op_type == "Cast" and prod.name not in seed_names:
                    seed_names.add(prod.name)
                    seed_nodes.append(prod)

    # 2. BFS forward from seed nodes to graph outputs
    tail_nodes: dict[str, "onnx.NodeProto"] = {}
    queue = list(seed_nodes)
    while queue:
        cur = queue.pop(0)
        key = cur.name or id(cur)
        if key in tail_nodes:
            continue
        tail_nodes[key] = cur
        for o in cur.output:
            for c in consumers_of.get(o, []):
                ckey = c.name or id(c)
                if ckey not in tail_nodes:
                    queue.append(c)

    # 3. Also protect mask/denom helper branch (attention_mask -> Slice -> Cast -> ReduceSum -> Clip)
    #    that feeds into tail_nodes so Div/Mul never mixes FLOAT32 and FLOAT16.
    mask_ops = {"Cast", "Slice", "ReduceSum", "Clip", "Max", "Unsqueeze", "Squeeze", "Reshape", "Shape", "Gather", "Identity"}
    bqueue = list(tail_nodes.values())
    visited_b: set[object] = set(tail_nodes.keys())
    while bqueue:
        cur = bqueue.pop(0)
        for inp in cur.input:
            if not inp or inp in fp32_init_map or inp in fp32_const_map:
                continue
            prod = producer_of.get(inp)
            if prod is None:
                continue
            pkey = prod.name or id(prod)
            if pkey in visited_b or prod.op_type not in mask_ops:
                continue
            # Ensure this ancestor does not depend on any non-mask compute node (e.g., head/encoder)
            stack = [prod]
            ok = True
            seen_chk: set[object] = set()
            while stack and ok:
                chk = stack.pop()
                ck = chk.name or id(chk)
                if ck in seen_chk:
                    continue
                seen_chk.add(ck)
                if chk.op_type == "Constant" or chk.name in seed_names:
                    if chk.name in seed_names:
                        ok = False
                    continue
                if chk.op_type not in mask_ops:
                    ok = False
                    break
                for ci in chk.input:
                    if not ci or ci in fp32_init_map or ci in fp32_const_map or ci in ("attention_mask", "input_ids"):
                        continue
                    cp = producer_of.get(ci)
                    if cp is not None:
                        stack.append(cp)
            if ok:
                visited_b.add(pkey)
                tail_nodes[pkey] = prod
                bqueue.append(prod)

    tail_block_names = [
        n.name for n in tail_nodes.values() if n.op_type != "Constant" and n.name
    ]
    tail_block_set = set(tail_block_names)

    fp16_model = float16.convert_float_to_float16(
        fp32_model,
        keep_io_types=True,
        node_block_list=tail_block_names or None,
    )

    graph = fp16_model.graph

    # 4. fix_a post-pass: keep graph outputs that were FLOAT in fp32_model as FLOAT
    fp32_float_outputs = {
        o.name
        for o in fp32_model.graph.output
        if o.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    }
    for out_vi in graph.output:
        if out_vi.name not in fp32_float_outputs:
            continue
        out_vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        cast_idx = None
        for idx_n, node in enumerate(graph.node):
            if (
                node.op_type == "Cast"
                and list(node.output) == [out_vi.name]
                and any(
                    a.name == "to" and a.i == onnx.TensorProto.FLOAT16
                    for a in node.attribute
                )
            ):
                cast_idx = idx_n
                break
        if cast_idx is not None:
            cast_node = graph.node[cast_idx]
            src_name = cast_node.input[0]
            other_readers = sum(
                1 for idx_n, n in enumerate(graph.node) if idx_n != cast_idx and src_name in n.input
            )
            if other_readers == 0:
                for prod in graph.node:
                    for oi, o_name in enumerate(prod.output):
                        if o_name == src_name:
                            prod.output[oi] = out_vi.name
                del graph.node[cast_idx]
                for vi_i in range(len(graph.value_info) - 1, -1, -1):
                    if graph.value_info[vi_i].name == src_name:
                        del graph.value_info[vi_i]

    # 5. fix_a post-pass for mean_calibrated tail constants & initializers:
    #    Ensure every Constant or initializer (e.g. calib_scale, calib_len_beta, clamp(1.0))
    #    consumed by blocked tail nodes stays TensorProto.FLOAT (never downcast to FLOAT16).
    fp16_init_map = {init.name: init for init in graph.initializer}
    fp16_const_map: dict[str, "onnx.NodeProto"] = {}
    fp16_consumers: dict[str, list["onnx.NodeProto"]] = {}
    for n in graph.node:
        if n.op_type == "Constant" and n.output:
            fp16_const_map[n.output[0]] = n
        for inp in n.input:
            if inp:
                fp16_consumers.setdefault(inp, []).append(n)

    def _restore_init_or_const_to_float(tname: str) -> None:
        restored = False
        if tname in fp16_init_map:
            init = fp16_init_map[tname]
            if init.data_type == onnx.TensorProto.FLOAT16:
                if tname in fp32_init_map:
                    init.CopyFrom(fp32_init_map[tname])
                else:
                    arr = numpy_helper.to_array(init).astype(np.float32)
                    init.CopyFrom(numpy_helper.from_array(arr, name=tname))
                restored = True
        elif tname in fp16_const_map:
            cnode = fp16_const_map[tname]
            for a in cnode.attribute:
                if a.name == "value" and a.HasField("t") and a.t.data_type == onnx.TensorProto.FLOAT16:
                    if tname in fp32_const_map:
                        a.t.CopyFrom(fp32_const_map[tname])
                    else:
                        arr = numpy_helper.to_array(a.t).astype(np.float32)
                        a.t.CopyFrom(numpy_helper.from_array(arr, name=a.t.name))
                    restored = True
        if restored:
            for vi in graph.value_info:
                if (
                    vi.name == tname
                    and vi.type.HasField("tensor_type")
                    and vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16
                ):
                    vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT

    def _is_only_tail_consumer(tname: str, skip_node=None) -> bool:
        return all(
            (cn is skip_node) or (cn.name in tail_block_set)
            for cn in fp16_consumers.get(tname, [])
        )

    for node in list(graph.node):
        if node.name not in tail_block_set:
            continue
        for ii, inp in enumerate(list(node.input)):
            if not inp:
                continue
            # Direct initializer / Constant input downcast to FP16
            if inp in fp16_init_map or inp in fp16_const_map:
                if _is_only_tail_consumer(inp):
                    _restore_init_or_const_to_float(inp)
            # Wrapped by a Cast(FP16 -> FP32) whose input is an initializer / Constant
            else:
                for cand_cast in list(graph.node):
                    if (
                        cand_cast.op_type == "Cast"
                        and list(cand_cast.output) == [inp]
                        and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in cand_cast.attribute)
                    ):
                        raw_src = cand_cast.input[0]
                        if (raw_src in fp16_init_map or raw_src in fp16_const_map) and _is_only_tail_consumer(raw_src, skip_node=cand_cast):
                            _restore_init_or_const_to_float(raw_src)
                            node.input[ii] = raw_src
                        break

    # Remove orphaned Cast nodes created by rewiring above
    used_tensors = {inp for n in graph.node for inp in n.input if inp} | {o.name for o in graph.output}
    for idx_n in range(len(graph.node) - 1, -1, -1):
        n = graph.node[idx_n]
        if n.op_type == "Cast" and all(o not in used_tensors for o in n.output):
            del graph.node[idx_n]
    for vi_i in range(len(graph.value_info) - 1, -1, -1):
        if graph.value_info[vi_i].name not in used_tensors:
            del graph.value_info[vi_i]

    # 6. Collapse Cast(to=FLOAT16) -> Cast(to=FLOAT) round-trips introduced by
    #    onnxconverter_common at fan-out points inside the blocked FP32 tail
    #    (e.g. sum_lp feeding both Div_1 and Mul_6, or mask float feeding Mul_4 and ReduceSum_1).
    graph_output_names = {o.name for o in graph.output}
    changed_rt = True
    while changed_rt:
        changed_rt = False
        consumers_now: dict[str, list["onnx.NodeProto"]] = {}
        producer_now: dict[str, "onnx.NodeProto"] = {}
        for n in graph.node:
            for o in n.output:
                producer_now[o] = n
            for inp in n.input:
                if inp:
                    consumers_now.setdefault(inp, []).append(n)
        for cnode in list(graph.node):
            if (
                cnode.op_type == "Cast"
                and len(cnode.input) == 1
                and len(cnode.output) == 1
                and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT16 for a in cnode.attribute)
            ):
                src = cnode.input[0]
                dst = cnode.output[0]
                if dst in graph_output_names:
                    continue
                prod = producer_now.get(src)
                if prod is None or prod.name not in tail_block_set:
                    continue
                cons = consumers_now.get(dst, [])
                if not cons:
                    continue
                if all(
                    cn.op_type == "Cast"
                    and len(cn.output) == 1
                    and cn.output[0] not in graph_output_names
                    and any(a.name == "to" and a.i == onnx.TensorProto.FLOAT for a in cn.attribute)
                    for cn in cons
                ):
                    for cn in cons:
                        cn_out = cn.output[0]
                        for user in consumers_now.get(cn_out, []):
                            for ii, uinp in enumerate(user.input):
                                if uinp == cn_out:
                                    user.input[ii] = src
                    changed_rt = True
        if changed_rt:
            pruned = True
            while pruned:
                pruned = False
                used_tensors = {inp for n in graph.node for inp in n.input if inp} | graph_output_names
                for idx_n in range(len(graph.node) - 1, -1, -1):
                    n = graph.node[idx_n]
                    if n.op_type == "Cast" and all(o not in used_tensors for o in n.output):
                        del graph.node[idx_n]
                        pruned = True
            used_tensors = {inp for n in graph.node for inp in n.input if inp} | graph_output_names
            for vi_i in range(len(graph.value_info) - 1, -1, -1):
                if graph.value_info[vi_i].name not in used_tensors:
                    del graph.value_info[vi_i]

    # Assert zero Cast(to=FLOAT16) nodes remain on any path from LogSoftmax to outputs
    post_ls_consumers: dict[str, list["onnx.NodeProto"]] = {}
    ls_seeds: list["onnx.NodeProto"] = []
    for n in graph.node:
        if n.op_type == "LogSoftmax":
            ls_seeds.append(n)
        for inp in n.input:
            if inp:
                post_ls_consumers.setdefault(inp, []).append(n)
    seen_ls: set[int] = set()
    q_ls = list(ls_seeds)
    while q_ls:
        cur = q_ls.pop(0)
        if id(cur) in seen_ls:
            continue
        seen_ls.add(id(cur))
        if cur.op_type == "Cast" and any(
            a.name == "to" and a.i == onnx.TensorProto.FLOAT16 for a in cur.attribute
        ):
            raise AssertionError(
                f"FP16 tail integrity violated: unexpected Cast(to=FLOAT16) node {cur.name!r} after LogSoftmax"
            )
        for o in cur.output:
            for c in post_ls_consumers.get(o, []):
                if id(c) not in seen_ls:
                    q_ls.append(c)

    onnx.checker.check_model(fp16_model, full_check=True)
    for out_vi in fp16_model.graph.output:
        if out_vi.name in fp32_float_outputs:
            assert out_vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
                f"FP16 graph output {out_vi.name!r} must remain FLOAT"
            )
    return fp16_model


def _serialize_rerank_group(g: RerankTrainingGroup) -> dict[str, object]:
    """Serialize `RerankTrainingGroup` to plain dict/list (no class pickle coupling)."""
    return {
        "sample_id": str(g.sample_id),
        "query_key": str(g.query_key),
        "target_text": str(g.target_text),
        "bucket": str(g.bucket),
        "candidates": [dict(c) for c in g.candidates],
        "context_prev": str(g.context_prev),
        "is_hard_negative": bool(g.is_hard_negative),
    }


def _deserialize_rerank_group(d: Mapping[str, object]) -> RerankTrainingGroup:
    """Deserialize plain dict/list back into `RerankTrainingGroup`."""
    return RerankTrainingGroup(
        sample_id=str(d["sample_id"]),
        query_key=str(d["query_key"]),
        target_text=str(d["target_text"]),
        bucket=str(d["bucket"]),
        candidates=tuple(dict(c) for c in d["candidates"]),
        context_prev=str(d.get("context_prev", "")),
        is_hard_negative=bool(d.get("is_hard_negative", False)),
    )


def train_and_export_neural_reranker(
    prod_dir: Path,
    out_dir: Path,
    *,
    model_id: str = "typeneo_char_causal_lm_v1",
    layers: int = 2,
    hidden_dim: int = 128,
    num_heads: int = 4,
    max_context_tokens: int = 64,
    max_prev_ctx_chars: int = 8,
    epochs: int = 6,
    pretrain_corpus_samples: int = 0,
    pretrain_corpus_file: Path | None = None,
    pretrain_epochs: int = 2,
    continue_stage_a: bool = False,
    loss_mode: str = "legacy_pairwise",
    score_mode: str = "sum",
    eval_exclude_json: Path | None = None,
    eval_exclude_json_extra: Sequence[Path] | Path | None = None,
    mine_extra_hard_pairs: int = 0,
    mine_ctx_bigram_pairs: int = 0,
    mine_layouts: Sequence[str] | str = ("Standard14",),
    natural_prior: bool = False,
    ft_lr: float | None = None,
    aux_lm_weight: float = 0.1,
    calib_l2: float = 0.0,
    calib_init_scale: float | None = None,
    calib_positive_scale: bool = False,
    freeze_backbone: bool = False,
    unfreeze_last_n_layers: int = -1,
    stage_b_groups_cache: Path | None = None,
    save_stage_a_ckpt: Path | None = None,
    load_stage_a_ckpt: Path | None = None,
    lr: float = 2e-3,
    margin: float = 0.5,
    device: str = "auto",
    seed: int = 2026,
) -> dict[str, object]:
    """Train `CharCausalLMReranker` on isolated `train + hard_neg` splits, export
    FP32/FP16/INT8 ONNX, run parity & dev-set unified-denominator acceptance."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic

    if loss_mode not in ("legacy_pairwise", "joint_listwise"):
        raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")
    if score_mode not in ("sum", "mean_calibrated"):
        raise ValueError(f"Unsupported score_mode: {score_mode!r}")
    if freeze_backbone and not (loss_mode == "joint_listwise" and score_mode == "mean_calibrated"):
        raise ValueError(
            "freeze_backbone=True requires loss_mode='joint_listwise' and score_mode='mean_calibrated'"
        )
    if calib_init_scale is not None and score_mode != "mean_calibrated":
        raise ValueError("calib_init_scale requires score_mode='mean_calibrated'")
    if calib_positive_scale and score_mode != "mean_calibrated":
        raise ValueError("calib_positive_scale=True requires score_mode='mean_calibrated'")
    if unfreeze_last_n_layers < -1:
        raise ValueError(f"unfreeze_last_n_layers must be >= -1, got {unfreeze_last_n_layers}")
    if continue_stage_a:
        if load_stage_a_ckpt is None:
            raise ValueError("continue_stage_a=True requires load_stage_a_ckpt")
        if pretrain_corpus_file is None and pretrain_corpus_samples <= 0:
            raise ValueError(
                "continue_stage_a=True requires pretrain_corpus_file or pretrain_corpus_samples > 0"
            )
        if pretrain_epochs <= 0:
            raise ValueError(f"continue_stage_a=True requires pretrain_epochs > 0, got {pretrain_epochs}")
    norm_mine_layouts = _normalize_mine_layouts(mine_layouts)

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    if device == "auto":
        dev_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev_obj = torch.device(device)
    use_cuda_amp = dev_obj.type == "cuda"

    out_dir.mkdir(parents=True, exist_ok=True)
    splits, vocab_seed_chars = mine_rerank_groups_from_prod(prod_dir, seed=seed)
    assert_split_isolation(splits)

    # Collect all external eval exclusion JSON paths (supports repeatable eval_exclude_json_extra)
    extra_eval_paths: list[Path] = []
    if eval_exclude_json_extra is not None:
        if isinstance(eval_exclude_json_extra, (str, Path)):
            extra_eval_paths = [Path(eval_exclude_json_extra)]
        else:
            extra_eval_paths = [Path(p) for p in eval_exclude_json_extra]
    all_eval_exclude_paths: list[Path] = []
    if eval_exclude_json is not None:
        all_eval_exclude_paths.append(Path(eval_exclude_json))
    all_eval_exclude_paths.extend(extra_eval_paths)
    for ep in all_eval_exclude_paths:
        if not ep.is_file():
            raise FileNotFoundError(f"Explicit eval exclude JSON not found: {ep}")
    existing_eval_paths = list(all_eval_exclude_paths)

    # Load strict exclusion index covering ALL eval JSONs (blocks Stage A + Stage B leakage!)
    forb_index = None
    is_leaked_fn = None
    forbidden_eval_texts: set[str] = {
        g.target_text.strip()
        for sp_name in (SPLIT_DEV, SPLIT_FINAL_EVAL)
        for g in splits[sp_name]
        if len(g.target_text.strip()) >= 2
    }
    forbidden_eval_norm: set[str] = {
        _norm_eval_text(g.target_text)
        for sp_name in (SPLIT_DEV, SPLIT_FINAL_EVAL)
        for g in splits[sp_name]
        if _norm_eval_text(g.target_text)
    }
    forbidden_eval_collocs: set[str] = {
        _norm_eval_text(g.context_prev + g.target_text)
        for sp_name in (SPLIT_DEV, SPLIT_FINAL_EVAL)
        for g in splits[sp_name]
        if g.context_prev.strip()
    }
    if existing_eval_paths:
        spec_cd = importlib.util.spec_from_file_location("typeneo_corpus_dedup_v2", PIPELINE_DIR / "corpus_dedup_v2.py")
        cd_mod = importlib.util.module_from_spec(spec_cd)
        sys.modules["typeneo_corpus_dedup_v2"] = cd_mod
        spec_cd.loader.exec_module(cd_mod)
        forb_index = cd_mod.build_forbidden_index(existing_eval_paths)
        is_leaked_fn = cd_mod.is_leaked
        for ep in existing_eval_paths:
            ext_ds = json.loads(ep.read_text(encoding="utf-8"))
            for sp_name in ("dev", "final_eval"):
                for it in ext_ds.get("splits", {}).get(sp_name, []):
                    if not it.get("is_en_whitelist", False):
                        txt = str(it["text"]).strip()
                        if len(txt) >= 2:
                            forbidden_eval_texts.add(txt)
                        nt = _norm_eval_text(txt)
                        if nt:
                            forbidden_eval_norm.add(nt)
                        pw = str(it.get("prev_word") or "")
                        if pw.strip():
                            forbidden_eval_collocs.add(_norm_eval_text(pw + txt))
        print(
            f"[anti-leakage] Loaded strict exclude index from {[str(p) for p in existing_eval_paths]} "
            f"({len(forbidden_eval_norm):,} norm texts, {len(forbidden_eval_collocs):,} collocs)",
            flush=True,
        )

    # Check if Stage A checkpoint should be loaded
    loaded_ckpt = None
    pretrain_sentences: list[str] = []
    pretrain_source: str | None = None
    pretrain_epoch_losses: list[float] = []
    if load_stage_a_ckpt is not None:
        ckpt_path = Path(load_stage_a_ckpt)
        loaded_ckpt = torch.load(str(ckpt_path), map_location=dev_obj, weights_only=False)
        arch = loaded_ckpt["arch"]
        expected_arch = {
            "layers": int(layers),
            "hidden_dim": int(hidden_dim),
            "num_heads": int(num_heads),
            "max_context_tokens": int(max_context_tokens),
        }
        if arch != expected_arch:
            raise ValueError(f"Stage A checkpoint arch mismatch: {arch} != {expected_arch}")
        pretrain_epoch_losses = [float(x) for x in loaded_ckpt.get("pretrain_epoch_losses", [])]
        pretrain_source = f"checkpoint:{ckpt_path}"
        if not continue_stage_a:
            print(f"[stage-a-ckpt] Loaded checkpoint from {ckpt_path}; skipping Stage A", flush=True)
    need_pretrain_corpus = (
        (pretrain_corpus_file is not None or pretrain_corpus_samples > 0)
        and (load_stage_a_ckpt is None or continue_stage_a)
    )
    if need_pretrain_corpus:
        # Filter against ALL forbidden eval indexes & exact normalized texts/collocations in a single pass
        leaked_dropped = 0
        if pretrain_corpus_file is not None:
            corpus_src = f"file:{pretrain_corpus_file}"
            filtered_pt: list[str] = []
            raw_count = 0
            with Path(pretrain_corpus_file).open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    raw_count += 1
                    if pretrain_corpus_samples > 0 and raw_count > pretrain_corpus_samples:
                        break
                    ns = _norm_eval_text(s)
                    if not ns or ns in forbidden_eval_norm or ns in forbidden_eval_collocs:
                        leaked_dropped += 1
                        continue
                    if forb_index is not None and is_leaked_fn is not None and is_leaked_fn(s, *forb_index):
                        leaked_dropped += 1
                        continue
                    filtered_pt.append(s)
            pretrain_sentences = filtered_pt
        else:
            raw_sents, corpus_src = _collect_open_zh_pretrain_sentences(
                pretrain_corpus_samples,
                forbidden_texts=forbidden_eval_texts,
            )
            filtered_pt = []
            for s in raw_sents:
                ns = _norm_eval_text(s)
                if not ns or ns in forbidden_eval_norm or ns in forbidden_eval_collocs:
                    leaked_dropped += 1
                    continue
                if forb_index is not None and is_leaked_fn is not None and is_leaked_fn(s, *forb_index):
                    leaked_dropped += 1
                    continue
                filtered_pt.append(s)
            pretrain_sentences = filtered_pt
        if loaded_ckpt is not None and continue_stage_a:
            pretrain_source = f"checkpoint:{Path(load_stage_a_ckpt)}+{corpus_src}"
            print(
                f"[stage-a-ckpt] Loaded checkpoint from {load_stage_a_ckpt}; "
                f"continuing Stage A with {corpus_src}",
                flush=True,
            )
        else:
            pretrain_source = corpus_src
        if leaked_dropped:
            print(f"[anti-leakage] Stage A dropped {leaked_dropped} leaked sentences", flush=True)
        print(
            f"[pretrain] collected {len(pretrain_sentences)} clean ZH sentences from {pretrain_source} "
            f"(leaked_dropped={leaked_dropped}, single_pass_verified=True)",
            flush=True,
        )
        if loaded_ckpt is not None and continue_stage_a and not pretrain_sentences:
            raise ValueError(
                f"continue_stage_a=True yielded 0 clean pretraining sentences from {corpus_src} "
                f"(leaked_dropped={leaked_dropped})"
            )

    # Stage B training pool: optionally load plain dict/list cache, else filter & mine fresh
    cache_cfg_expected = {
        "natural_prior": bool(natural_prior),
        "mine_extra_hard_pairs": int(mine_extra_hard_pairs),
        "mine_ctx_bigram_pairs": int(mine_ctx_bigram_pairs),
        "mine_layouts": list(norm_mine_layouts),
        "seed": int(seed),
    }
    cache_loaded = False
    stage_b_filtered_leaked = 0
    stage_b_extra_mined = 0
    stage_b_ctx_bigram_mined = 0
    train_combined: list[RerankTrainingGroup] = []

    if stage_b_groups_cache is not None:
        cache_path = Path(stage_b_groups_cache)
        if cache_path.is_file():
            payload = pickle.loads(cache_path.read_bytes())
            meta = payload.get("meta") if isinstance(payload, dict) else None
            groups_raw = payload.get("groups") if isinstance(payload, dict) else None
            meta_layouts_ok = False
            if isinstance(meta, dict):
                if "mine_layouts" not in meta:
                    meta_layouts_ok = list(norm_mine_layouts) == ["Standard14"]
                else:
                    ml = meta.get("mine_layouts")
                    meta_layouts_ok = (
                        isinstance(ml, list)
                        and all(type(x) is str for x in ml)
                        and ml == list(norm_mine_layouts)
                    )
            meta_ok = (
                isinstance(meta, dict)
                and isinstance(groups_raw, list)
                and all(isinstance(d, dict) for d in groups_raw)
                and type(meta.get("natural_prior")) is bool
                and meta.get("natural_prior") is cache_cfg_expected["natural_prior"]
                and type(meta.get("mine_extra_hard_pairs")) is int
                and meta.get("mine_extra_hard_pairs") == cache_cfg_expected["mine_extra_hard_pairs"]
                and type(meta.get("mine_ctx_bigram_pairs")) is int
                and meta.get("mine_ctx_bigram_pairs") == cache_cfg_expected["mine_ctx_bigram_pairs"]
                and meta_layouts_ok
                and type(meta.get("seed")) is int
                and meta.get("seed") == cache_cfg_expected["seed"]
                and all(
                    type(meta.get(k, 0)) is int
                    for k in ("stage_b_filtered_leaked", "stage_b_extra_mined", "stage_b_ctx_bigram_mined")
                )
            )
            if meta_ok:
                train_combined = [_deserialize_rerank_group(d) for d in groups_raw]
                stage_b_filtered_leaked = int(meta.get("stage_b_filtered_leaked", 0))
                stage_b_extra_mined = int(meta.get("stage_b_extra_mined", 0))
                stage_b_ctx_bigram_mined = int(meta.get("stage_b_ctx_bigram_mined", 0))
                cache_loaded = True
                print(
                    f"[stage-b-cache] Loaded {len(train_combined):,} groups from {cache_path} "
                    f"(filtered={stage_b_filtered_leaked}, extra={stage_b_extra_mined}, ctx={stage_b_ctx_bigram_mined})",
                    flush=True,
                )
            else:
                print(
                    f"[stage-b-cache] Config mismatch in {cache_path}; rebuilding cache",
                    flush=True,
                )

    if not cache_loaded:
        raw_train_combined = list(splits[SPLIT_TRAIN]) + list(splits[SPLIT_HARD_NEG])
        for g in raw_train_combined:
            ng = _norm_eval_text(g.target_text)
            ncol = _norm_eval_text(g.context_prev + g.target_text) if g.context_prev.strip() else ""
            if ng in forbidden_eval_norm or (ncol and ncol in forbidden_eval_collocs):
                stage_b_filtered_leaked += 1
                continue
            if forb_index is not None and is_leaked_fn is not None:
                if is_leaked_fn(g.target_text, *forb_index) or (
                    g.context_prev.strip() and is_leaked_fn(g.context_prev + g.target_text, *forb_index)
                ):
                    stage_b_filtered_leaked += 1
                    continue
            train_combined.append(g)
        if stage_b_filtered_leaked:
            print(f"[anti-leakage] Stage B dropped {stage_b_filtered_leaked} groups overlapping eval splits", flush=True)

        if mine_extra_hard_pairs > 0:
            exclude_all = set(forbidden_eval_texts) | set(forbidden_eval_norm) | {g.target_text.strip() for g in train_combined}
            extra_groups = _mine_extra_disjoint_hard_groups(
                prod_dir,
                target_count=mine_extra_hard_pairs,
                exclude_texts=exclude_all,
                forb_index=forb_index,
                is_leaked_fn=is_leaked_fn,
                seed=seed,
                natural_prior=natural_prior,
                layouts=norm_mine_layouts,
            )
            stage_b_extra_mined = len(extra_groups)
            train_combined.extend(extra_groups)

        if mine_ctx_bigram_pairs > 0:
            exclude_all = set(forbidden_eval_texts) | set(forbidden_eval_norm) | {g.target_text.strip() for g in train_combined}
            exclude_collocs = set(forbidden_eval_collocs) | {
                _norm_eval_text(g.context_prev + g.target_text) for g in train_combined if g.context_prev.strip()
            }
            ctx_groups = _mine_extra_disjoint_ctx_bigram_groups(
                prod_dir,
                target_count=mine_ctx_bigram_pairs,
                exclude_texts=exclude_all,
                exclude_collocs=exclude_collocs,
                forb_index=forb_index,
                is_leaked_fn=is_leaked_fn,
                seed=seed,
                layouts=norm_mine_layouts,
            )
            stage_b_ctx_bigram_mined = len(ctx_groups)
            train_combined.extend(ctx_groups)

        if stage_b_groups_cache is not None:
            cache_path = Path(stage_b_groups_cache)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "meta": {
                    **cache_cfg_expected,
                    "stage_b_filtered_leaked": int(stage_b_filtered_leaked),
                    "stage_b_extra_mined": int(stage_b_extra_mined),
                    "stage_b_ctx_bigram_mined": int(stage_b_ctx_bigram_mined),
                },
                "groups": [_serialize_rerank_group(g) for g in train_combined],
            }
            tmp_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
            tmp_cache.write_bytes(pickle.dumps(cache_payload, protocol=pickle.HIGHEST_PROTOCOL))
            tmp_cache.replace(cache_path)
            print(f"[stage-b-cache] Saved {len(train_combined):,} groups to {cache_path}", flush=True)

    # ALWAYS run full zero-overlap hard assertions AFTER cache load/build
    for g in train_combined:
        ng = _norm_eval_text(g.target_text)
        if ng in forbidden_eval_norm:
            raise AssertionError(f"Stage B overlap with eval text: {g.target_text!r}")
        if g.context_prev.strip():
            ncol = _norm_eval_text(g.context_prev + g.target_text)
            if ncol in forbidden_eval_collocs:
                raise AssertionError(f"Stage B overlap with eval collocation: {g.context_prev + g.target_text!r}")
        if forb_index is not None and is_leaked_fn is not None:
            if is_leaked_fn(g.target_text, *forb_index) or (
                g.context_prev.strip() and is_leaked_fn(g.context_prev + g.target_text, *forb_index)
            ):
                raise AssertionError(
                    f"Stage B anti-leakage violation: context={g.context_prev!r}, target={g.target_text!r}"
                )

    # Vocab: restore exact checkpoint vocab if loading Stage A ckpt, else build from public dict + train_combined
    if loaded_ckpt is not None:
        vocab = CharVocab.from_dict(loaded_ckpt["vocab"])
        if vocab.max_context_tokens != max_context_tokens:
            raise ValueError(
                f"Stage A checkpoint vocab max_context_tokens mismatch: "
                f"{vocab.max_context_tokens} != {max_context_tokens}"
            )
        vocab.max_prev_ctx_chars = max(1, min(32, int(max_prev_ctx_chars)))
    else:
        train_extra_chars: list[str] = []
        for g in train_combined:
            train_extra_chars.extend(list(g.target_text))
            train_extra_chars.extend(list(g.context_prev))
        vocab = CharVocab(
            list(vocab_seed_chars) + train_extra_chars,
            max_context_tokens=max_context_tokens,
            max_prev_ctx_chars=max_prev_ctx_chars,
        )

    model = build_char_causal_lm_reranker(
        vocab_size=len(vocab),
        layers=layers,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        max_context_tokens=max_context_tokens,
        dropout=0.0,
        score_mode=score_mode,
    ).to(dev_obj)

    if loaded_ckpt is not None:
        sd = {k: v for k, v in loaded_ckpt["state_dict"].items() if not k.startswith("calib_")}
        missing_keys, unexpected_keys = model.load_state_dict(sd, strict=False)
        expected_missing = {"calib_scale", "calib_len_beta"} if score_mode == "mean_calibrated" else set()
        bad_missing = sorted(set(missing_keys) - expected_missing)
        if bad_missing or unexpected_keys:
            raise ValueError(
                f"Stage A checkpoint state_dict mismatch: missing={bad_missing}, "
                f"unexpected={sorted(unexpected_keys)}"
            )

    if score_mode == "mean_calibrated":
        if calib_init_scale is not None:
            model.calib_scale.data.fill_(float(calib_init_scale))
        elif freeze_backbone:
            model.calib_scale.data.fill_(0.10)
            model.calib_len_beta.data.fill_(0.0)
        if calib_positive_scale:
            with torch.no_grad():
                model.calib_scale.clamp_(min=0.0)

    # Stage A: Causal LM pre-training on open-source Chinese sentences (CUDA AMP when available)
    if (loaded_ckpt is None or continue_stage_a) and pretrain_sentences and pretrain_epochs > 0:
        pt_enc = [vocab.encode_candidate(s, "") for s in pretrain_sentences]
        pt_batch_sz = 256 if use_cuda_amp else 32
        stage_a_params = [p for n, p in model.named_parameters() if not n.startswith("calib_")]
        pt_opt = torch.optim.AdamW(stage_a_params, lr=lr, weight_decay=0.01)
        total_pt_steps = max(1, pretrain_epochs * ((len(pt_enc) + pt_batch_sz - 1) // pt_batch_sz))
        pt_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pt_opt, T_max=total_pt_steps)
        scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None

        model.train()
        t_pt_start = time.monotonic()
        global_pt_step = 0
        for ep in range(pretrain_epochs):
            random.shuffle(pt_enc)
            ep_loss = 0.0
            steps = 0
            for i in range(0, len(pt_enc), pt_batch_sz):
                chunk = pt_enc[i : i + pt_batch_sz]
                b_ids, b_mask = vocab.pad_batch(chunk)
                ids_t = torch.tensor(b_ids, dtype=torch.long, device=dev_obj)
                mask_t = torch.tensor(b_mask, dtype=torch.long, device=dev_obj)
                pt_opt.zero_grad(set_to_none=True)
                if use_cuda_amp and scaler is not None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                        nll = (-mean_lp).mean()
                    scaler.scale(nll).backward()
                    scaler.unscale_(pt_opt)
                    torch.nn.utils.clip_grad_norm_(stage_a_params, 1.0)
                    scaler.step(pt_opt)
                    scaler.update()
                else:
                    _, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                    nll = (-mean_lp).mean()
                    nll.backward()
                    torch.nn.utils.clip_grad_norm_(stage_a_params, 1.0)
                    pt_opt.step()
                pt_sched.step()
                ep_loss += float(nll.item())
                steps += 1
                global_pt_step += 1
                if global_pt_step % 1000 == 0:
                    elapsed_pt = time.monotonic() - t_pt_start
                    print(
                        f"[pretrain] ep {ep + 1}/{pretrain_epochs} step {global_pt_step:,}/{total_pt_steps:,} "
                        f"avg_nll={ep_loss / max(1, steps):.6f} elapsed={elapsed_pt:.1f}s",
                        flush=True,
                    )
            avg_pt = round(ep_loss / max(1, steps), 6)
            pretrain_epoch_losses.append(avg_pt)
            elapsed_pt = time.monotonic() - t_pt_start
            print(
                f"[pretrain] epoch {ep + 1}/{pretrain_epochs} nll={avg_pt:.6f} elapsed={elapsed_pt:.1f}s",
                flush=True,
            )

    # Optionally save Stage A checkpoint with exact vocab & arch
    if save_stage_a_ckpt is not None:
        ckpt_out = Path(save_stage_a_ckpt)
        ckpt_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "vocab": vocab.to_dict(),
                "arch": {
                    "layers": int(layers),
                    "hidden_dim": int(hidden_dim),
                    "num_heads": int(num_heads),
                    "max_context_tokens": int(max_context_tokens),
                },
                "pretrain_epoch_losses": pretrain_epoch_losses,
            },
            str(ckpt_out),
        )
        print(f"[stage-a-ckpt] Saved checkpoint to {ckpt_out}", flush=True)

    # Stage B: Fine-tuning strictly on train + hard_neg (+ mined disjoint groups)
    if freeze_backbone:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("calib_")
    elif unfreeze_last_n_layers >= 0:
        for p in model.tok_emb.parameters():
            p.requires_grad = False
        for p in model.pos_emb.parameters():
            p.requires_grad = False
        n_layers_total = len(model.encoder.layers)
        freeze_count = n_layers_total if unfreeze_last_n_layers == 0 else max(0, n_layers_total - unfreeze_last_n_layers)
        for layer in model.encoder.layers[:freeze_count]:
            for p in layer.parameters():
                p.requires_grad = False

    effective_ft_lr = (
        float(ft_lr)
        if ft_lr is not None
        else (lr * 0.3 if (pretrain_sentences or loaded_ckpt is not None) else lr)
    )
    train_losses: list[float] = []
    pair_samples: list[tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]] = []
    listwise_groups: list[tuple[list[tuple[list[int], list[int]]], list[float], int, float]] = []

    if loss_mode == "joint_listwise":
        bucket_weights = (
            {}
            if natural_prior
            else {
                "ambiguous_hard": 2.0,
                "colloquial_short": 1.5,
                "ctx_bigram_short": 1.5,
                "ctx_bigram_long": 1.2,
            }
        )
        for g in train_combined:
            full_cands = sorted(
                (c for c in g.candidates if bool(c.get("is_full_coverage", False))),
                key=lambda c: -float(c["first_pass_score"]),
            )[:POOL_TOP_K_FULL_ONLY]
            if len(full_cands) < 2:
                continue
            pos_idxs = [idx for idx, c in enumerate(full_cands) if int(c.get("label", 0)) == 1]
            if not pos_idxs:
                continue
            y_pos = pos_idxs[0]
            encs = [vocab.encode_candidate(str(c["text"]), g.context_prev) for c in full_cands]
            fps = [float(c["first_pass_score"]) for c in full_cands]
            bw = float(bucket_weights.get(g.bucket, 1.0))
            listwise_groups.append((encs, fps, y_pos, bw))

        base_params = [
            p for n, p in model.named_parameters() if not n.startswith("calib_") and p.requires_grad
        ]
        calib_params = [
            p for n, p in model.named_parameters() if n.startswith("calib_") and p.requires_grad
        ]
        param_groups: list[dict[str, object]] = []
        if base_params:
            param_groups.append({"params": base_params, "lr": effective_ft_lr, "weight_decay": 0.01})
        if calib_params:
            param_groups.append(
                {
                    "params": calib_params,
                    "lr": max(effective_ft_lr * 10.0, 5e-3),
                    "weight_decay": float(calib_l2),
                }
            )
        trainable_params = base_params + calib_params
        if not trainable_params:
            raise ValueError("No trainable parameters remain for Stage B optimization")
        optimizer = torch.optim.AdamW(param_groups)
        scaler_b = torch.amp.GradScaler("cuda") if (use_cuda_amp and not freeze_backbone) else None
        group_batch_sz = 32 if use_cuda_amp else 16

        if freeze_backbone:
            model.eval()
        else:
            model.train()
        for ep in range(epochs):
            random.shuffle(listwise_groups)
            ep_loss = 0.0
            steps = 0
            for i in range(0, len(listwise_groups), group_batch_sz):
                chunk = listwise_groups[i : i + group_batch_sz]
                flat_encs: list[tuple[list[int], list[int]]] = []
                flat_fps: list[float] = []
                slices: list[tuple[int, int, int, float]] = []
                pos_flat_indices: list[int] = []
                for encs, fps, y_pos, bw in chunk:
                    s_off = len(flat_encs)
                    flat_encs.extend(encs)
                    flat_fps.extend(fps)
                    e_off = len(flat_encs)
                    slices.append((s_off, e_off, y_pos, bw))
                    pos_flat_indices.append(s_off + y_pos)
                b_ids, b_mask = vocab.pad_batch(flat_encs)
                ids_t = torch.tensor(b_ids, dtype=torch.long, device=dev_obj)
                mask_t = torch.tensor(b_mask, dtype=torch.long, device=dev_obj)
                fp_t = torch.tensor(flat_fps, dtype=torch.float32, device=dev_obj)
                pos_idx_t = torch.tensor(pos_flat_indices, dtype=torch.long, device=dev_obj)

                optimizer.zero_grad(set_to_none=True)
                if freeze_backbone:
                    with torch.no_grad():
                        if use_cuda_amp:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                sum_lp, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                            sum_lp = sum_lp.float()
                            mean_lp = mean_lp.float()
                        else:
                            sum_lp, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                elif use_cuda_amp and scaler_b is not None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        sum_lp, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                else:
                    sum_lp, mean_lp = model.forward_raw_scores(ids_t, mask_t)

                if score_mode == "mean_calibrated":
                    neural_scores = model.calib_scale * mean_lp + model.calib_len_beta * sum_lp
                else:
                    neural_scores = sum_lp
                ce_terms = [
                    bw * F.cross_entropy(
                        (fp_t[s_off:e_off] + neural_scores[s_off:e_off]).unsqueeze(0),
                        torch.tensor([y_pos], dtype=torch.long, device=dev_obj),
                    )
                    for s_off, e_off, y_pos, bw in slices
                ]
                w_sum = max(1e-6, sum(bw for _, _, _, bw in slices))
                listwise_loss = torch.stack(ce_terms).sum() / w_sum
                if freeze_backbone:
                    total_loss = listwise_loss
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                else:
                    aux_lm_loss = float(aux_lm_weight) * (-mean_lp[pos_idx_t]).mean()
                    total_loss = listwise_loss + aux_lm_loss
                    if use_cuda_amp and scaler_b is not None:
                        scaler_b.scale(total_loss).backward()
                        scaler_b.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        scaler_b.step(optimizer)
                        scaler_b.update()
                    else:
                        total_loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                if calib_positive_scale:
                    with torch.no_grad():
                        model.calib_scale.clamp_(min=0.0)
                ep_loss += float(total_loss.item())
                steps += 1
            avg_b = round(ep_loss / max(1, steps), 6)
            train_losses.append(avg_b)
            if score_mode == "mean_calibrated":
                print(
                    f"[stage-b-listwise] epoch {ep + 1}/{epochs} loss={avg_b:.6f} "
                    f"calib_scale={float(model.calib_scale.item()):.4f} "
                    f"calib_len_beta={float(model.calib_len_beta.item()):.4f}",
                    flush=True,
                )
            else:
                print(f"[stage-b-listwise] epoch {ep + 1}/{epochs} loss={avg_b:.6f}", flush=True)
    else:
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters remain for Stage B optimization")
        optimizer = torch.optim.AdamW(trainable_params, lr=effective_ft_lr, weight_decay=0.01)

        # Pre-encode train + hard_neg LM positives and pairwise ranking tuples
        lm_samples: list[tuple[list[int], list[int]]] = [
            vocab.encode_candidate(g.target_text, g.context_prev) for g in train_combined
        ]
        for g in train_combined:
            full_cands = sorted(
                (c for c in g.candidates if bool(c.get("is_full_coverage", False))),
                key=lambda c: -float(c["first_pass_score"]),
            )[:POOL_TOP_K_FULL_ONLY]
            pos_cands = [c for c in full_cands if int(c["label"]) == 1]
            neg_cands = [c for c in full_cands if int(c["label"]) == 0]
            if not pos_cands:
                pos_enc = vocab.encode_candidate(g.target_text, g.context_prev)
            else:
                pos_enc = vocab.encode_candidate(str(pos_cands[0]["text"]), g.context_prev)
            for nc in neg_cands[:3]:
                pair_samples.append((pos_enc, vocab.encode_candidate(str(nc["text"]), g.context_prev)))

        # Training loop strictly on train + hard_neg
        model.train()
        batch_sz = 32
        for ep in range(epochs):
            random.shuffle(lm_samples)
            random.shuffle(pair_samples)
            ep_loss = 0.0
            steps = 0

            # 1. Causal LM NLL updates
            for i in range(0, len(lm_samples), batch_sz):
                chunk = lm_samples[i : i + batch_sz]
                b_ids, b_mask = vocab.pad_batch(chunk)
                ids_t = torch.tensor(b_ids, dtype=torch.long, device=dev_obj)
                mask_t = torch.tensor(b_mask, dtype=torch.long, device=dev_obj)
                _, mean_lp = model.forward_raw_scores(ids_t, mask_t)
                nll = (-mean_lp).mean()
                optimizer.zero_grad()
                nll.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if calib_positive_scale:
                    with torch.no_grad():
                        model.calib_scale.clamp_(min=0.0)
                ep_loss += float(nll.item())
                steps += 1

            # 2. Pairwise smooth margin ranking updates
            for i in range(0, len(pair_samples), batch_sz):
                chunk = pair_samples[i : i + batch_sz]
                p_ids, p_mask = vocab.pad_batch([p for p, _ in chunk])
                n_ids, n_mask = vocab.pad_batch([n for _, n in chunk])
                pos_lp = model(
                    torch.tensor(p_ids, dtype=torch.long, device=dev_obj),
                    torch.tensor(p_mask, dtype=torch.long, device=dev_obj),
                )
                neg_lp = model(
                    torch.tensor(n_ids, dtype=torch.long, device=dev_obj),
                    torch.tensor(n_mask, dtype=torch.long, device=dev_obj),
                )
                rank_loss = F.softplus(margin - (pos_lp - neg_lp)).mean()
                optimizer.zero_grad()
                rank_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if calib_positive_scale:
                    with torch.no_grad():
                        model.calib_scale.clamp_(min=0.0)
                ep_loss += float(rank_loss.item())
                steps += 1

            train_losses.append(round(ep_loss / max(1, steps), 6))

    calib_scale_val = (
        float(model.calib_scale.detach().cpu().item()) if score_mode == "mean_calibrated" else None
    )
    calib_len_beta_val = (
        float(model.calib_len_beta.detach().cpu().item()) if score_mode == "mean_calibrated" else None
    )

    model.eval()
    model_cpu = model.to("cpu")

    # Export ONNX FP32
    fp32_path = out_dir / "rerank_fp32.onnx"
    fp16_path = out_dir / "rerank_fp16.onnx"
    int8_path = out_dir / "rerank_int8.onnx"
    inferred_tmp = out_dir / "_rerank_fp32_inferred.onnx"

    dummy_ids = torch.tensor(
        [[vocab.bos_id, 5, 6, 7, vocab.eos_id], [vocab.bos_id, 8, 9, vocab.eos_id, vocab.pad_id]],
        dtype=torch.long,
    )
    dummy_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.long)
    # Disable MHA fastpath during legacy ONNX opset 17 export to avoid fused
    # aten::_transformer_encoder_layer_fwd which opset 17 cannot lower.
    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                model_cpu,
                (dummy_ids, dummy_mask),
                str(fp32_path),
                dynamo=False,
                opset_version=17,
                input_names=["input_ids", "attention_mask"],
                output_names=["seq_logprob_ln"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "seq_logprob_ln": {0: "batch"},
                },
            )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)

    # Export ONNX FP16 with full tail + mean_calibrated constant/initializer FP32 protection
    fp32_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(fp32_model)
    fp16_model = _convert_fp32_to_fp16_safe(fp32_model)
    onnx.save(fp16_model, str(fp16_path))

    # Export ONNX INT8 dynamic quantization (MatMul/Gemm)
    onnx.shape_inference.infer_shapes_path(str(fp32_path), str(inferred_tmp))
    quantize_dynamic(
        model_input=str(inferred_tmp),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    if inferred_tmp.exists():
        inferred_tmp.unlink()
    onnx.checker.check_model(onnx.load(str(int8_path)))

    # Save char vocab
    vocab_path = out_dir / "char_vocab.json"
    vocab_path.write_text(json.dumps(vocab.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    # Collect dev Top-8 full-coverage candidate texts for parity & acceptance
    dev_groups = splits[SPLIT_DEV]
    flat_items: list[tuple[str, str]] = []
    group_slices: list[tuple[list[int], int, int]] = []
    for grp in dev_groups:
        ordered = sorted(
            [dict(c) for c in grp.candidates],
            key=lambda c: -float(c.get("first_pass_score", 0.0)),
        )
        pool_indices: list[int] = []
        start_i = len(flat_items)
        for idx, c in enumerate(ordered):
            if bool(c.get("is_full_coverage", False)):
                pool_indices.append(idx)
                flat_items.append((str(c["text"]), grp.context_prev))
                if len(pool_indices) == POOL_TOP_K_FULL_ONLY:
                    break
        group_slices.append((pool_indices, start_i, len(flat_items)))

    # PyTorch FP32 reference scores
    pt_scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(flat_items), 32):
            chunk = flat_items[i : i + 32]
            enc = [vocab.encode_candidate(txt, ctx) for txt, ctx in chunk]
            b_ids, b_mask = vocab.pad_batch(enc)
            out_t = model_cpu(
                torch.tensor(b_ids, dtype=torch.long),
                torch.tensor(b_mask, dtype=torch.long),
            )
            pt_scores.extend(float(v) for v in out_t.tolist())

    # ORT inference for FP32, FP16, INT8
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    ort_scores: dict[str, list[float]] = {}
    for label, mpath in (("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)):
        sess = ort.InferenceSession(str(mpath), sess_options=so, providers=["CPUExecutionProvider"])
        ort_scores[label] = _score_texts_ort(sess, vocab, flat_items, batch_size=32)

    pt_vs_ort_fp32_max = max(abs(a - b) for a, b in zip(pt_scores, ort_scores["fp32"])) if pt_scores else 0.0
    assert pt_vs_ort_fp32_max < 1e-4, f"PyTorch vs ORT FP32 mismatch too large: {pt_vs_ort_fp32_max}"

    def unpack_scores(flat_sc: Sequence[float]) -> list[dict[int, float]]:
        out_maps: list[dict[int, float]] = []
        for pool_indices, s_i, e_i in group_slices:
            mp = {orig_idx: float(flat_sc[s_i + k]) for k, orig_idx in enumerate(pool_indices)}
            out_maps.append(mp)
        return out_maps

    def top1_agreement_vs_fp32(variant_scores: Sequence[float]) -> float:
        agree = 0
        total = 0
        for pool_indices, s_i, e_i in group_slices:
            if not pool_indices:
                continue
            f_slice = ort_scores["fp32"][s_i:e_i]
            v_slice = variant_scores[s_i:e_i]
            if int(np.argmax(f_slice)) == int(np.argmax(v_slice)):
                agree += 1
            total += 1
        return agree / max(1, total)

    def quant_loss_vs_fp32(label: str) -> dict[str, object]:
        vs = ort_scores[label]
        diffs = [abs(a - b) for a, b in zip(ort_scores["fp32"], vs)]
        return {
            "float_to_quant_max_abs_err_ln": float(max(diffs)) if diffs else 0.0,
            "float_to_quant_mean_abs_err_ln": float(sum(diffs) / max(1, len(diffs))),
            "top1_agreement_vs_fp32": float(top1_agreement_vs_fp32(vs)),
        }

    # Calibrate gamma_neural on dev set strictly using FP32 ORT scores
    # For P4 (mean_calibrated / joint_listwise), lock gamma_neural = 1.0 directly!
    fp32_maps = unpack_scores(ort_scores["fp32"])
    lock_gamma_one = score_mode == "mean_calibrated" or loss_mode == "joint_listwise"
    gamma_sweep: list[dict[str, object]] = []
    if lock_gamma_one:
        best_gamma = 1.0
        best_dev_metrics = _eval_groups_with_neural_scores(dev_groups, fp32_maps, 1.0)
        best_delta = float(best_dev_metrics["delta_top1"])
        gamma_sweep.append(
            {
                "gamma_neural": 1.0,
                "base_top1": best_dev_metrics["base_top1"],
                "rerank_top1": best_dev_metrics["rerank_top1"],
                "delta_top1": best_dev_metrics["delta_top1"],
                "n_rescued": best_dev_metrics["n_rescued"],
                "n_regressed": best_dev_metrics["n_regressed"],
                "locked": True,
            }
        )
    else:
        gamma_grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0]
        best_gamma = 0.0
        best_delta = -1e9
        best_dev_metrics = {}
        for g_val in gamma_grid:
            m = _eval_groups_with_neural_scores(dev_groups, fp32_maps, g_val)
            gamma_sweep.append(
                {
                    "gamma_neural": g_val,
                    "base_top1": m["base_top1"],
                    "rerank_top1": m["rerank_top1"],
                    "delta_top1": m["delta_top1"],
                    "n_rescued": m["n_rescued"],
                    "n_regressed": m["n_regressed"],
                }
            )
            if float(m["delta_top1"]) > best_delta or (
                float(m["delta_top1"]) == best_delta and g_val < best_gamma
            ):
                best_delta = float(m["delta_top1"])
                best_gamma = g_val
                best_dev_metrics = m

    # Evaluate FP16 & INT8 on dev at calibrated gamma_neural
    variant_dev_metrics: dict[str, dict[str, object]] = {}
    for label in ("fp32", "fp16", "int8"):
        variant_dev_metrics[label] = _eval_groups_with_neural_scores(
            dev_groups, unpack_scores(ort_scores[label]), best_gamma
        )

    # Build variants dict & select canonical mobile artifact (INT8 if agreement >= 0.90, else FP16)
    variants: dict[str, dict[str, object]] = {}
    for label, mpath in (("fp32", fp32_path), ("fp16", fp16_path), ("int8", int8_path)):
        raw_b = mpath.read_bytes()
        ql = quant_loss_vs_fp32(label)
        variants[label] = {
            "file": mpath.name,
            "sha256": sha256_hex(raw_b),
            "size_bytes": len(raw_b),
            "dtype": label,
            **ql,
            "dev_delta_top1": variant_dev_metrics[label]["delta_top1"],
            "dev_base_top1": variant_dev_metrics[label]["base_top1"],
            "dev_rerank_top1": variant_dev_metrics[label]["rerank_top1"],
        }

    canonical_dtype = (
        "int8" if float(variants["int8"]["top1_agreement_vs_fp32"]) >= 0.90 else "fp16"
    )
    canonical_var = variants[canonical_dtype]

    # Self-describing rerank_manifest.json containing BOTH Rust RerankModelManifest AND schema neural_rerank fields
    rerank_manifest = {
        # Rust RerankModelManifest fields
        "schema_version": 1,
        "model_id": model_id,
        "gamma_neural": float(best_gamma),
        "loss_mode": loss_mode,
        "score_mode": score_mode,
        "calib_scale": calib_scale_val,
        "calib_len_beta": calib_len_beta_val,
        "max_pool_size": POOL_TOP_K_FULL_ONLY,
        "latency_guard_ms": 50.0,
        "candidate_biases": {},
        # asset_manifest.schema.json neural_rerank fields
        "runtime": "onnxruntime",
        "file": canonical_var["file"],
        "sha256": canonical_var["sha256"],
        "dtype": canonical_dtype,
        "layers": int(layers),
        "hidden_dim": int(hidden_dim),
        "num_heads": int(num_heads),
        "max_context_tokens": int(max_context_tokens),
        "max_prev_ctx_chars": int(max(1, min(32, max_prev_ctx_chars))),
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "size_bytes_trend_only": int(canonical_var["size_bytes"]),
        "tokenizer": {
            "type": "char_level",
            "file": vocab_path.name,
            "sha256": sha256_hex(vocab_path.read_bytes()),
            "vocab_size": len(vocab),
            "pad_id": vocab.pad_id,
            "unk_id": vocab.unk_id,
            "bos_id": vocab.bos_id,
            "eos_id": vocab.eos_id,
        },
        "variants": variants,
    }
    manifest_path = out_dir / "rerank_manifest.json"
    manifest_path.write_text(json.dumps(rerank_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Validate merged neural_rerank block against prod_v1/asset_manifest.json
    prod_manifest_path = prod_dir / "asset_manifest.json"
    if prod_manifest_path.is_file():
        prod_manifest = json.loads(prod_manifest_path.read_text(encoding="utf-8"))
        merged = dict(prod_manifest)
        merged["neural_rerank"] = {
            "model_id": rerank_manifest["model_id"],
            "runtime": rerank_manifest["runtime"],
            "file": rerank_manifest["file"],
            "sha256": rerank_manifest["sha256"],
            "dtype": rerank_manifest["dtype"],
            "layers": rerank_manifest["layers"],
            "hidden_dim": rerank_manifest["hidden_dim"],
            "max_context_tokens": rerank_manifest["max_context_tokens"],
            "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
            "pool_boundary_strict": POOL_BOUNDARY_STRICT,
            "size_bytes_trend_only": rerank_manifest["size_bytes_trend_only"],
        }
        validate_manifest(merged, DEFAULT_MANIFEST_SCHEMA_PATH)

    # Export float_reference.json (ORT FP32 deterministic ln reference scores)
    ref_cases: list[dict[str, object]] = []
    for grp, (pool_indices, s_i, e_i) in zip(dev_groups, group_slices):
        ordered = sorted(
            [dict(c) for c in grp.candidates],
            key=lambda c: -float(c.get("first_pass_score", 0.0)),
        )
        pool_set = set(pool_indices)
        sc_lookup = {orig_idx: float(ort_scores["fp32"][s_i + k]) for k, orig_idx in enumerate(pool_indices)}
        c_entries: list[dict[str, object]] = []
        for idx, c in enumerate(ordered):
            in_pool = idx in pool_set
            c_entries.append(
                {
                    "text": str(c["text"]),
                    "is_full_coverage": bool(c.get("is_full_coverage", False)),
                    "in_rerank_pool": in_pool,
                    "first_pass_score": _f32(float(c.get("first_pass_score", 0.0))),
                    "neural_ln": _f32(sc_lookup[idx]) if in_pool else None,
                }
            )
        ref_cases.append(
            {
                "sample_id": grp.sample_id,
                "context_prev": grp.context_prev,
                "target_text": grp.target_text,
                "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
                "pool_boundary_strict": POOL_BOUNDARY_STRICT,
                "candidates": c_entries,
            }
        )

    float_ref = {
        "model_id": model_id,
        "fp32_onnx_sha256": variants["fp32"]["sha256"],
        "log_base": "ln",
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "pytorch_vs_ort_fp32_max_abs_err_ln": float(pt_vs_ort_fp32_max),
        "same_quantized_cross_end_max_abs_err": 1e-5,
        "report_float_to_quant_loss_separately": True,
        "cases": ref_cases,
    }
    (out_dir / "float_reference.json").write_text(
        json.dumps(float_ref, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dev_eval_report = {
        "schema_version": 1,
        "model_id": model_id,
        "device_used": str(dev_obj),
        "architecture": {
            "layers": int(layers),
            "hidden_dim": int(hidden_dim),
            "num_heads": int(num_heads),
            "max_context_tokens": int(max_context_tokens),
            "max_prev_ctx_chars": int(max(1, min(32, max_prev_ctx_chars))),
            "vocab_size": len(vocab),
        },
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "pretrain_source": pretrain_source,
        "pretrain_sentence_count": len(pretrain_sentences),
        "pretrain_epochs": int(pretrain_epochs) if pretrain_sentences else 0,
        "continue_stage_a": bool(continue_stage_a),
        "pretrain_epoch_losses": pretrain_epoch_losses,
        "eval_exclude_json_paths": [str(p) for p in existing_eval_paths],
        "loss_mode": loss_mode,
        "score_mode": score_mode,
        "mine_layouts": list(norm_mine_layouts),
        "natural_prior": bool(natural_prior),
        "ft_lr": float(effective_ft_lr),
        "aux_lm_weight": float(aux_lm_weight),
        "calib_l2": float(calib_l2),
        "calib_init_scale": float(calib_init_scale) if calib_init_scale is not None else None,
        "calib_positive_scale": bool(calib_positive_scale),
        "freeze_backbone": bool(freeze_backbone),
        "unfreeze_last_n_layers": int(unfreeze_last_n_layers),
        "calib_scale": calib_scale_val,
        "calib_len_beta": calib_len_beta_val,
        "stage_b_filtered_leaked": stage_b_filtered_leaked,
        "stage_b_extra_mined": stage_b_extra_mined,
        "stage_b_ctx_bigram_mined": stage_b_ctx_bigram_mined,
        "stage_b_total_groups": len(train_combined),
        "train_epochs": int(epochs),
        "train_pair_count": len(pair_samples),
        "train_listwise_group_count": len(listwise_groups),
        "train_epoch_losses": train_losses,
        "calibrated_gamma_neural": float(best_gamma),
        "gamma_neural_locked": bool(lock_gamma_one),
        "gamma_sweep_dev": gamma_sweep,
        "pytorch_vs_ort_fp32_max_abs_err_ln": float(pt_vs_ort_fp32_max),
        "variants": variants,
        "dev_metrics_fp32": variant_dev_metrics["fp32"],
        "dev_metrics_fp16": variant_dev_metrics["fp16"],
        "dev_metrics_int8": variant_dev_metrics["int8"],
        "canonical_dtype": canonical_dtype,
        "pool_top_k_full_only": POOL_TOP_K_FULL_ONLY,
        "pool_boundary_strict": POOL_BOUNDARY_STRICT,
        "final_eval_untouched": True,
    }
    (out_dir / "dev_eval_report.json").write_text(
        json.dumps(dev_eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "model_id": model_id,
        "out_dir": str(out_dir),
        "architecture": dev_eval_report["architecture"],
        "split_sizes": dev_eval_report["split_sizes"],
        "pretrain_sentence_count": len(pretrain_sentences),
        "continue_stage_a": bool(continue_stage_a),
        "pretrain_epoch_losses": pretrain_epoch_losses,
        "loss_mode": loss_mode,
        "score_mode": score_mode,
        "mine_layouts": list(norm_mine_layouts),
        "natural_prior": bool(natural_prior),
        "ft_lr": float(effective_ft_lr),
        "aux_lm_weight": float(aux_lm_weight),
        "calib_l2": float(calib_l2),
        "calib_init_scale": float(calib_init_scale) if calib_init_scale is not None else None,
        "calib_positive_scale": bool(calib_positive_scale),
        "freeze_backbone": bool(freeze_backbone),
        "unfreeze_last_n_layers": int(unfreeze_last_n_layers),
        "calib_scale": calib_scale_val,
        "calib_len_beta": calib_len_beta_val,
        "stage_b_filtered_leaked": stage_b_filtered_leaked,
        "stage_b_extra_mined": stage_b_extra_mined,
        "stage_b_ctx_bigram_mined": stage_b_ctx_bigram_mined,
        "train_listwise_group_count": len(listwise_groups),
        "calibrated_gamma_neural": float(best_gamma),
        "pytorch_vs_ort_fp32_max_abs_err_ln": float(pt_vs_ort_fp32_max),
        "canonical_dtype": canonical_dtype,
        "variants": variants,
        "dev_delta_top1_fp32": best_dev_metrics["delta_top1"],
        "dev_mcnemar_p": best_dev_metrics["mcnemar"]["p_value"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
