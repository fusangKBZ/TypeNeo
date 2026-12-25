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
import random
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import DEFAULT_MANIFEST_SCHEMA_PATH, sha256_hex, validate_manifest

POOL_TOP_K_FULL_ONLY = 8
POOL_BOUNDARY_STRICT = True

SPLIT_TRAIN = "train"
SPLIT_HARD_NEG = "hard_neg"
SPLIT_DEV = "dev"
SPLIT_FINAL_EVAL = "final_eval"
ALL_SPLITS = (SPLIT_TRAIN, SPLIT_HARD_NEG, SPLIT_DEV, SPLIT_FINAL_EVAL)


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
    parser = argparse.ArgumentParser(description="Train & export TypeNeo lightweight reranker skeleton")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--runtime", choices=("onnxruntime", "mnn", "llama_cpp"), default="onnxruntime")
    parser.add_argument("--dtype", choices=("int4", "int8", "fp16", "fp32"), default="fp32")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    summary = run_training_pipeline(args.out_dir, runtime=args.runtime, dtype=args.dtype, seed=args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
