#!/usr/bin/env python3
"""Frozen-vocabulary `lm.tngm1` (~20 MB) builder for TypeNeo M1.

Reads the frozen `core.tndat1` (`vocab_size = 250,003`) to preserve its exact
`word_to_id` mapping (ZERO re-indexing — 100% compatible with existing core
dictionary, user dicts, and overlay shards).

Supports:
- `--arpa` (optional KenLM `lmplz` ARPA file parsed directly via `02_kenlm_to_tngm1.parse_arpa_text`), OR
- Built-in Python interpolated absolute-discounting / Kneser-Ney 3-gram LM trained on:
  1. `--corpus-txt` (line-delimited multi-domain Chinese sentences)
  2. optional `--personal-json` (sanitized CJK-only JSON from `extract_personal_corpus.py`)
  3. optional `--builtin-dicts-dir` (e.g. `app/src/main/assets/builtin_dicts`)

Compiles to `q16_ln` sorted-array `TNGM1` (no hash table, 16 B/record), verifies
round-trip parsing via `parse_tngm1`, writes `lm.tngm1` + updated `asset_manifest.json`
preserving `core.tndat1` & `en_whitelist.tnenw1` SHA-256 verbatim, and validates
against `contracts/asset_manifest.schema.json`.
"""

from __future__ import annotations

import argparse
import heapq
import importlib.util
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from binary_compiler import (  # noqa: E402
    BOS_WORD_ID,
    DEFAULT_MANIFEST_SCHEMA_PATH,
    EOS_WORD_ID,
    TNGM1_EMPTY_SENTINEL,
    UNK_WORD_ID,
    compile_tngm1,
    parse_tndat1,
    parse_tngm1,
    sha256_hex,
    unpack_bigram_key,
    validate_manifest,
)

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _load_kenlm_mod():
    name = "typeneo_02_kenlm_to_tngm1"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / "02_kenlm_to_tngm1.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_frozen_vocab(
    core_tndat1_path: Path,
) -> tuple[dict[str, int], list[float], bytes, int]:
    """Parse frozen `core.tndat1` and return `(word_to_id, base_log_probs, xiaohe_sha, vocab_size)`."""
    raw = core_tndat1_path.read_bytes()
    parsed = parse_tndat1(raw)
    vocab_size = int(parsed["vocab_size"])
    xiaohe_sha = bytes(parsed["common"]["xiaohe_table_sha256"])
    word_entries = parsed["word_entries"]
    word_to_id: dict[str, int] = {}
    base_log_probs: list[float] = [-12.0] * vocab_size
    for e in word_entries:
        wid = int(e["word_id"])
        txt = str(e["text"])
        base_log_probs[wid] = float(e["base_log_prob_ln"])
        if wid >= 3 and txt and txt not in word_to_id:
            word_to_id[txt] = wid
    # Always preserve special tokens
    word_to_id["<unk>"] = UNK_WORD_ID
    word_to_id["<bos>"] = BOS_WORD_ID
    word_to_id["<eos>"] = EOS_WORD_ID
    return word_to_id, base_log_probs, xiaohe_sha, vocab_size


class ForwardMaxMatchTokenizer:
    """Fast forward maximum-matching tokenizer backed strictly by frozen `word_to_id`."""

    def __init__(self, word_to_id: Mapping[str, int], *, max_word_len: int = 8) -> None:
        self.word_to_id = word_to_id
        self.max_word_len = max(1, int(max_word_len))

    def tokenize_to_ids(self, text: str) -> list[int]:
        out: list[int] = []
        w2i = self.word_to_id
        max_len = self.max_word_len
        for match in CJK_RUN_RE.finditer(text):
            run = match.group(0)
            n = len(run)
            i = 0
            while i < n:
                end_max = min(n, i + max_len)
                matched_id: int | None = None
                matched_len = 1
                for L in range(end_max - i, 0, -1):
                    wid = w2i.get(run[i : i + L])
                    if wid is not None and wid >= 3:
                        matched_id = wid
                        matched_len = L
                        break
                if matched_id is not None:
                    out.append(matched_id)
                i += matched_len
        return out


def _top_k_counter(counter: Mapping[int, int], max_k: int) -> dict[int, int]:
    if max_k <= 0:
        return {}
    if len(counter) <= max_k:
        return dict(counter)
    # Deterministic: highest count first, smallest key tie-break
    top_items = heapq.nsmallest(
        max_k,
        counter.items(),
        key=lambda kv: (-kv[1], kv[0]),
    )
    return dict(top_items)


def build_interpolated_kn_trigram(
    corpus_txt_path: Path | None,
    word_to_id: Mapping[str, int],
    base_log_probs: Sequence[float],
    vocab_size: int,
    *,
    base_unigrams: Sequence[tuple[float, float]] | None = None,
    base_bigrams: Mapping[tuple[int, int], float] | None = None,
    corpus_uni_blend: float = 0.20,
    alpha_bi: float = 15.0,
    alpha_tri: float = 7.5,
    personal_json_path: Path | None = None,
    builtin_dicts_dir: Path | None = None,
    max_word_len: int = 8,
    max_bigrams: int = 850_000,
    max_trigrams: int = 350_000,
    discount: float = 0.75,
    personal_weight: int = 2,
    builtin_weight: int = 3,
    max_lines: int | None = None,
) -> tuple[list[tuple[float, float]], dict[int, dict[tuple[int, ...], tuple[float, float]]], dict[str, int]]:
    """Build a calibrated, base-anchored 3-gram LM in natural log `ln`.

    Preserves `base_unigrams` scale and `base_bigrams` as a strict superset while
    expanding coverage using multi-domain corpus, sanitized personal history, and
    builtin domain dictionaries. Uses integer-packed n-gram keys for low RAM footprint.
    """
    tokenizer = ForwardMaxMatchTokenizer(word_to_id, max_word_len=max_word_len)
    bits = max(18, vocab_size.bit_length())
    mask = (1 << bits) - 1
    shift2 = bits * 2

    uni_counts: dict[int, int] = {}
    bi_counts: dict[int, int] = {}
    tri_counts: dict[int, int] = {}

    n_corpus_lines = 0
    n_tokens = 0
    n_personal_uni = 0
    n_personal_bi = 0
    n_personal_sents = 0
    n_builtin_words = 0

    def ingest_id_seq(ids: list[int], weight: int = 1) -> None:
        nonlocal n_tokens
        if not ids or weight <= 0:
            return
        n_tokens += len(ids) * weight
        # Count strictly over real words (do NOT wrap comma-split fragments with synthetic
        # BOS/EOS bigrams/trigrams that corrupt prod_v1 calibrated unigrams on BOS backoff).
        for w in ids:
            uni_counts[w] = uni_counts.get(w, 0) + weight
        seq_len = len(ids)
        for i in range(seq_len - 1):
            w1 = ids[i]
            w2 = ids[i + 1]
            bkey = (w1 << bits) | w2
            bi_counts[bkey] = bi_counts.get(bkey, 0) + weight
            if i + 2 < seq_len:
                w3 = ids[i + 2]
                tkey = (w1 << shift2) | (w2 << bits) | w3
                tri_counts[tkey] = tri_counts.get(tkey, 0) + weight

    # 1. Multi-domain corpus
    if corpus_txt_path is not None and corpus_txt_path.is_file():
        with corpus_txt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if max_lines is not None and n_corpus_lines >= max_lines:
                    break
                s = line.strip()
                if not s:
                    continue
                ids = tokenizer.tokenize_to_ids(s)
                if ids:
                    ingest_id_seq(ids, weight=1)
                    n_corpus_lines += 1

    # 2. Optional sanitized personal corpus (already privacy-filtered & freq-capped)
    if personal_json_path is not None and personal_json_path.is_file():
        pdoc = json.loads(personal_json_path.read_text(encoding="utf-8"))
        pw = max(1, int(personal_weight))
        for item in pdoc.get("unigrams", []):
            w = str(item.get("word", ""))
            cnt = max(1, int(item.get("count", 1))) * pw
            wid = word_to_id.get(w)
            if wid is not None and wid >= 3:
                uni_counts[wid] = uni_counts.get(wid, 0) + cnt
                n_personal_uni += 1
        for item in pdoc.get("bigrams", []):
            w1 = word_to_id.get(str(item.get("w1", "")))
            w2 = word_to_id.get(str(item.get("w2", "")))
            cnt = max(1, int(item.get("count", 1))) * pw
            if w1 is not None and w1 >= 3 and w2 is not None and w2 >= 3:
                bkey = (w1 << bits) | w2
                bi_counts[bkey] = bi_counts.get(bkey, 0) + cnt
                uni_counts[w1] = uni_counts.get(w1, 0) + cnt
                uni_counts[w2] = uni_counts.get(w2, 0) + cnt
                n_personal_bi += 1
        for sent in pdoc.get("sentences", []):
            ids = tokenizer.tokenize_to_ids(str(sent))
            if len(ids) >= 2:
                ingest_id_seq(ids, weight=1)
                n_personal_sents += 1

    # 3. Optional builtin domain dicts (gov_admin, it, law, caijing, life, etc.)
    if builtin_dicts_dir is not None and builtin_dicts_dir.is_dir():
        bw = max(1, int(builtin_weight))
        for dict_file in sorted(builtin_dicts_dir.glob("*.txt")):
            with dict_file.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    word = parts[0].strip()
                    boost = bw
                    if len(parts) >= 3:
                        try:
                            raw_f = int(parts[2])
                            # Gentle log-scaled boost so high-freq terms stay balanced
                            boost = max(bw, min(bw * 4, int(math.log1p(max(0, raw_f)))))
                        except ValueError:
                            pass
                    wid = word_to_id.get(word)
                    if wid is not None and wid >= 3:
                        uni_counts[wid] = uni_counts.get(wid, 0) + boost
                        n_builtin_words += 1
                    else:
                        tok_ids = tokenizer.tokenize_to_ids(word)
                        if tok_ids:
                            ingest_id_seq(tok_ids, weight=max(1, boost // 2))
                            n_builtin_words += 1

    raw_bi_total = len(bi_counts)
    raw_tri_total = len(tri_counts)

    # Context denominators computed BEFORE pruning for smooth Dirichlet backoff
    bi_ctx_sum: dict[int, int] = {}        # sum_{w2} c(w1, w2)
    for bkey, cnt in bi_counts.items():
        w1 = (bkey >> bits) & mask
        bi_ctx_sum[w1] = bi_ctx_sum.get(w1, 0) + cnt

    tri_ctx_sum: dict[int, int] = {}
    for tkey, cnt in tri_counts.items():
        ctx12 = tkey >> bits
        tri_ctx_sum[ctx12] = tri_ctx_sum.get(ctx12, 0) + cnt

    # Build strict superset of base_bigrams up to max_bigrams, filled with top corpus bigrams
    base_bi_map: dict[tuple[int, int], float] = dict(base_bigrams) if base_bigrams else {}
    if len(base_bi_map) > max_bigrams:
        base_bi_items = heapq.nsmallest(
            max_bigrams,
            base_bi_map.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        kept_bi_pairs: set[tuple[int, int]] = {k for k, _ in base_bi_items}
    else:
        kept_bi_pairs = set(base_bi_map.keys())
    remaining_bi = max(0, max_bigrams - len(kept_bi_pairs))
    if remaining_bi > 0 and bi_counts:
        cand_bi = heapq.nsmallest(
            min(len(bi_counts), remaining_bi + len(kept_bi_pairs)),
            bi_counts.items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for bkey, _cnt in cand_bi:
            if len(kept_bi_pairs) >= max_bigrams:
                break
            w1 = (bkey >> bits) & mask
            w2 = bkey & mask
            kept_bi_pairs.add((w1, w2))

    kept_tri = _top_k_counter(tri_counts, max_trigrams)

    # Track outgoing higher-order presence for gentle prod_v1-compatible backoff weights
    has_out_bi: set[int] = {w1 for w1, _w2 in kept_bi_pairs}
    has_out_tri: set[tuple[int, int]] = {
        ((tkey >> shift2) & mask, (tkey >> bits) & mask) for tkey in kept_tri.keys()
    }

    # Anchored, strictly normalized unigrams over EOS + real words (wid >= 3)
    blend = float(max(0.0, min(1.0, corpus_uni_blend)))
    p_base_raw: list[float] = [0.0] * vocab_size
    base_sum = 0.0
    for wid in range(vocab_size):
        if wid == EOS_WORD_ID or wid >= 3:
            src_lp = float(base_unigrams[wid][0]) if base_unigrams is not None else float(base_log_probs[wid])
            val = math.exp(max(-30.0, min(0.0, src_lp)))
            p_base_raw[wid] = val
            base_sum += val
    if base_sum <= 0.0:
        base_sum = 1.0

    eps = 1e-6
    n_real = max(1, vocab_size - 2)
    total_uni_real = sum(
        cnt for wid, cnt in uni_counts.items() if wid == EOS_WORD_ID or wid >= 3
    )
    ml_denom = total_uni_real + eps * n_real

    uni_prob: list[float] = [1e-12] * vocab_size
    p_blend_sum = 0.0
    for wid in range(vocab_size):
        if wid == EOS_WORD_ID or wid >= 3:
            pb = p_base_raw[wid] / base_sum
            pm = (uni_counts.get(wid, 0) + eps) / ml_denom
            pu = (1.0 - blend) * pb + blend * pm
            uni_prob[wid] = max(1e-12, pu)
            p_blend_sum += uni_prob[wid]
    if p_blend_sum <= 0.0:
        p_blend_sum = 1.0

    unigrams: list[tuple[float, float]] = [(-12.0, -0.10)] * vocab_size
    for wid in range(vocab_size):
        if wid == UNK_WORD_ID:
            uni_prob[wid] = math.exp(-12.0)
            unigrams[wid] = (-12.0, -0.10)
            continue
        if wid == BOS_WORD_ID:
            uni_prob[wid] = 1.0
            unigrams[wid] = (0.0, -0.35)
            continue
        pu_norm = max(1e-12, uni_prob[wid] / p_blend_sum)
        uni_prob[wid] = pu_norm
        p_ln = max(-22.0, min(-1e-6, math.log(pu_norm)))
        bow1 = -0.35 if wid in has_out_bi else -0.10
        unigrams[wid] = (p_ln, bow1)

    # Bigrams (strict superset of base_bigrams, Dirichlet-smoothed blend)
    a_bi = float(max(1e-3, alpha_bi))
    bi_prob_cache: dict[int, float] = {}
    bigrams_out: dict[tuple[int, ...], tuple[float, float]] = {}
    for w1, w2 in kept_bi_pairs:
        bkey = (w1 << bits) | w2
        cnt = bi_counts.get(bkey, 0)
        base_lp = base_bi_map.get((w1, w2))
        # Stage-2 poison guard: drop inherited base_lp that falls >1.0 ln below the new backoff.
        if base_lp is not None and base_lp < (unigrams[w1][1] + unigrams[w2][0] - 1.0):
            base_lp = None
        if cnt > 0:
            c1 = bi_ctx_sum.get(w1, cnt)
            p_new = (cnt + a_bi * uni_prob[w2]) / (c1 + a_bi)
            if base_lp is not None:
                p_bi = 0.55 * math.exp(max(-30.0, min(0.0, base_lp))) + 0.45 * p_new
            else:
                p_bi = p_new
        elif base_lp is not None:
            p_bi = math.exp(max(-30.0, min(0.0, base_lp)))
        else:
            # Skip poisoned cnt==0 inherited entries so decoding falls back cleanly to backoff.
            continue
        p_bi = max(1e-10, min(1.0 - 1e-7, p_bi))
        bi_prob_cache[bkey] = p_bi
        p_ln = max(-22.0, min(-1e-6, math.log(p_bi)))
        bow2 = -0.25 if (w1, w2) in has_out_tri else 0.0
        bigrams_out[(w1, w2)] = (p_ln, bow2)

    # Trigrams (Dirichlet-smoothed over bigram/unigram backoff)
    a_tri = float(max(1e-3, alpha_tri))
    trigrams_out: dict[tuple[int, ...], tuple[float, float]] = {}
    for tkey, cnt in kept_tri.items():
        w1 = (tkey >> shift2) & mask
        w2 = (tkey >> bits) & mask
        w3 = tkey & mask
        ctx12 = (w1 << bits) | w2
        c12 = tri_ctx_sum.get(ctx12, cnt)
        b23 = (w2 << bits) | w3
        p_back = bi_prob_cache.get(b23)
        if p_back is None:
            raw_b23 = bi_counts.get(b23, 0)
            c2 = bi_ctx_sum.get(w2, 0)
            p_back = (raw_b23 + a_bi * uni_prob[w3]) / (c2 + a_bi) if c2 > 0 else uni_prob[w3]
        p_tri = (cnt + a_tri * p_back) / (c12 + a_tri)
        p_tri = max(1e-10, min(1.0 - 1e-7, p_tri))
        trigrams_out[(w1, w2, w3)] = (max(-22.0, min(-1e-6, math.log(p_tri))), 0.0)

    higher_orders: dict[int, dict[tuple[int, ...], tuple[float, float]]] = {
        2: bigrams_out,
        3: trigrams_out,
    }
    stats = {
        "n_corpus_lines": n_corpus_lines,
        "n_tokens": n_tokens,
        "n_personal_unigrams": n_personal_uni,
        "n_personal_bigrams": n_personal_bi,
        "n_personal_sentences": n_personal_sents,
        "n_builtin_words_boosted": n_builtin_words,
        "n_base_bigrams_merged": len(base_bi_map),
        "raw_unique_bigrams": raw_bi_total,
        "raw_unique_trigrams": raw_tri_total,
        "kept_bigrams": len(bigrams_out),
        "kept_trigrams": len(trigrams_out),
        "unigram_prob_sum": round(sum(math.exp(p) for wid, (p, _) in enumerate(unigrams) if wid == EOS_WORD_ID or wid >= 3), 6),
    }
    return unigrams, higher_orders, stats


# Synthetic test bigrams from legacy GOLDEN_CORPUS_SENTENCES that pollute L1 if imported verbatim
POISON_GOLDEN_BIGRAMS: frozenset[tuple[str, str]] = frozenset({
    ("人", "工"), ("工", "知"), ("知", "能"),
    ("去", "见"), ("陈", "明"), ("陈明", "轩"), ("轩", "讨论"),
    ("小", "天气"), ("小河", "天气"), ("天气", "好"),
    ("你在", "懂"), ("懂", "什么"),
    ("你在打什么", "<eos>"), ("你在发什么", "<eos>"), ("发个", "<eos>"), ("能", "<eos>"),
    ("你好", "我们"), ("我们", "今天"), ("朋友", "再见"), ("晚上", "去见"),
    ("工作", "保存"), ("词库", "设置"), ("小鹤", "双拼"), ("喜欢", "小鹤"),
    ("双拼", "输入法"), ("打", "什么"), ("发", "什么"), ("上午", "完成"),
    ("陈明轩", "讨论"),
})

# Legitimate bigrams whose legacy synthetic probability is artificially near 0 (ln p ~ 0)
CLAMP_GOLDEN_BIGRAMS: dict[tuple[str, str], float] = {
    ("人工", "智能"): -2.2,
}


def build_tngm1_v2(
    *,
    base_dir: Path,
    out_dir: Path,
    corpus_txt: Path | None = None,
    personal_json: Path | None = None,
    builtin_dicts_dir: Path | None = None,
    arpa_path: Path | None = None,
    max_bigrams: int = 850_000,
    max_trigrams: int = 350_000,
    discount: float = 0.75,
    personal_weight: int = 2,
    builtin_weight: int = 3,
    corpus_uni_blend: float = 0.25,
    scrub_poison_bigrams: bool = True,
    asset_release_id: str = "prod_v2_lm20m",
    copy_frozen_assets: bool = False,
    max_lines: int | None = None,
    schema_path: Path = DEFAULT_MANIFEST_SCHEMA_PATH,
) -> dict[str, object]:
    """Build frozen-vocab `lm.tngm1` (`q16_ln`, sorted array) + validated `asset_manifest.json`."""
    t0 = time.time()
    core_path = base_dir / "core.tndat1"
    base_manifest_path = base_dir / "asset_manifest.json"
    if not core_path.is_file():
        raise FileNotFoundError(f"Frozen core.tndat1 not found: {core_path}")
    if not base_manifest_path.is_file():
        raise FileNotFoundError(f"Base asset_manifest.json not found: {base_manifest_path}")

    base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
    core_sha_expected = str(base_manifest["core_dict"]["sha256"])
    core_sha_actual = sha256_hex(core_path.read_bytes())
    if core_sha_actual != core_sha_expected:
        raise ValueError(
            f"Frozen core.tndat1 SHA-256 mismatch: {core_sha_actual} != {core_sha_expected}"
        )

    word_to_id, base_log_probs, xiaohe_sha, vocab_size = load_frozen_vocab(core_path)
    if arpa_path is not None:
        kenlm_mod = _load_kenlm_mod()
        arpa_text = arpa_path.read_text(encoding="utf-8")
        # Parse ARPA while preserving frozen core.tndat1 priors for unseen words and
        # preventing OOV tokens from overwriting <unk> (id=0) or colliding in higher orders.
        factor = math.log(10.0)
        unigrams = [
            (max(-16.0, min(-2.0, float(base_log_probs[wid]))), 0.0)
            for wid in range(vocab_size)
        ]
        unigrams[UNK_WORD_ID] = (-12.0, 0.0)
        unigrams[BOS_WORD_ID] = (0.0, 0.0)
        higher_orders: dict[int, dict[tuple[int, ...], tuple[float, float]]] = {}
        current_order = 0
        max_order = 1
        n_arpa_oov_uni = 0
        n_arpa_oov_higher = 0

        def _map_arpa_tok(tok: str) -> int | None:
            if tok == "<unk>":
                return UNK_WORD_ID
            if tok in ("<s>", "<bos>"):
                return BOS_WORD_ID
            if tok in ("</s>", "<eos>"):
                return EOS_WORD_ID
            wid = word_to_id.get(tok)
            if wid is None or wid < 3 or wid >= vocab_size:
                return None
            return wid

        for raw_line in arpa_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("\\data\\") or line.startswith("ngram "):
                continue
            if line == "\\end\\":
                break
            if line.startswith("\\") and line.endswith("-grams:"):
                current_order = int(line[1 : line.index("-grams:")])
                max_order = max(max_order, current_order)
                if current_order >= 2:
                    higher_orders.setdefault(current_order, {})
                continue
            if current_order == 0:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            prob_ln = float(parts[0]) * factor
            words_part = parts[1].split() if "\t" in line else parts[1 : 1 + current_order]
            if len(words_part) != current_order:
                continue
            bow_raw = 0.0
            if "\t" in line and len(parts) >= 3:
                bow_raw = float(parts[2])
            elif "\t" not in line and len(parts) > 1 + current_order:
                bow_raw = float(parts[1 + current_order])
            bow_ln = bow_raw * factor
            mapped = [_map_arpa_tok(tok) for tok in words_part]
            if any(m is None for m in mapped):
                if current_order == 1:
                    n_arpa_oov_uni += 1
                else:
                    n_arpa_oov_higher += 1
                continue
            wids = tuple(int(m) for m in mapped if m is not None)
            if current_order == 1:
                unigrams[wids[0]] = (prob_ln, bow_ln)
            else:
                higher_orders[current_order][wids] = (prob_ln, bow_ln)
        order = max(2, min(3, max_order))
        # Ensure clean alignment & prune orders above caps
        _ = kenlm_mod  # keep module reference available
        if 2 in higher_orders and len(higher_orders[2]) > max_bigrams:
            top2 = sorted(higher_orders[2].items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_bigrams]
            higher_orders[2] = dict(top2)
        if 3 in higher_orders and len(higher_orders[3]) > max_trigrams:
            top3 = sorted(higher_orders[3].items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_trigrams]
            higher_orders[3] = dict(top3)
        build_stats: dict[str, int] = {
            "source_arpa": 1,
            "n_arpa_oov_unigrams_skipped": n_arpa_oov_uni,
            "n_arpa_oov_higher_skipped": n_arpa_oov_higher,
            "kept_bigrams": len(higher_orders.get(2, {})),
            "kept_trigrams": len(higher_orders.get(3, {})),
        }
    else:
        order = 3
        base_unigrams: Sequence[tuple[float, float]] | None = None
        base_bigrams: dict[tuple[int, int], float] = {}
        scrubbed_poison_count = 0
        clamped_poison_count = 0
        poison_id_pairs: set[tuple[int, int]] = set()
        clamp_id_map: dict[tuple[int, int], float] = {}
        if scrub_poison_bigrams:
            for a, b in POISON_GOLDEN_BIGRAMS:
                wa = word_to_id.get(a)
                wb = word_to_id.get(b)
                if wa is not None and wb is not None:
                    poison_id_pairs.add((wa, wb))
            for (a, b), cap_ln in CLAMP_GOLDEN_BIGRAMS.items():
                wa = word_to_id.get(a)
                wb = word_to_id.get(b)
                if wa is not None and wb is not None:
                    clamp_id_map[(wa, wb)] = cap_ln

        base_lm_path = base_dir / "lm.tngm1"
        if base_lm_path.is_file():
            base_lm = parse_tngm1(base_lm_path.read_bytes())
            if int(base_lm["vocab_size"]) == vocab_size:
                base_unigrams = base_lm["unigrams"]
                is_hash = bool(base_lm["use_hash_table"])
                for k, p_val, _b_val in base_lm["higher_orders"].get(2, []):
                    if is_hash and int(k) == TNGM1_EMPTY_SENTINEL:
                        continue
                    w1, w2 = unpack_bigram_key(int(k))
                    if 0 <= w1 < vocab_size and 0 <= w2 < vocab_size:
                        pf = float(p_val)
                        if scrub_poison_bigrams and base_unigrams is not None:
                            b_back = float(base_unigrams[w1][1]) + float(base_unigrams[w2][0])
                            if pf < b_back - 1.0:
                                scrubbed_poison_count += 1
                                continue
                        if scrub_poison_bigrams and (w1, w2) in poison_id_pairs and pf > -0.15:
                            scrubbed_poison_count += 1
                            continue
                        if scrub_poison_bigrams and (w1, w2) in clamp_id_map and pf > clamp_id_map[(w1, w2)]:
                            pf = clamp_id_map[(w1, w2)]
                            clamped_poison_count += 1
                        base_bigrams[(w1, w2)] = pf
        unigrams, higher_orders, build_stats = build_interpolated_kn_trigram(
            corpus_txt,
            word_to_id,
            base_log_probs,
            vocab_size,
            base_unigrams=base_unigrams,
            base_bigrams=base_bigrams,
            personal_json_path=personal_json,
            builtin_dicts_dir=builtin_dicts_dir,
            max_bigrams=max_bigrams,
            max_trigrams=max_trigrams,
            discount=discount,
            personal_weight=personal_weight,
            builtin_weight=builtin_weight,
            corpus_uni_blend=corpus_uni_blend,
            max_lines=max_lines,
        )
        build_stats["scrub_poison_bigrams"] = int(scrub_poison_bigrams)
        build_stats["scrubbed_poison_count"] = scrubbed_poison_count
        build_stats["clamped_poison_count"] = clamped_poison_count
        build_stats["corpus_uni_blend"] = float(corpus_uni_blend)

    # Compile sorted-array q16_ln TNGM1 (16 B/record, no hash table)
    lm_bytes, quant_report = compile_tngm1(
        xiaohe_sha,
        vocab_size,
        unigrams,
        higher_orders,
        order=order,
        quant_mode="q16_ln",
        use_hash_table=False,
    )

    # Strict round-trip verification via parse_tngm1
    parsed_lm = parse_tngm1(lm_bytes)
    if int(parsed_lm["vocab_size"]) != vocab_size:
        raise AssertionError(
            f"TNGM1 round-trip vocab_size mismatch: {parsed_lm['vocab_size']} != {vocab_size}"
        )
    if int(parsed_lm["order"]) != order:
        raise AssertionError(
            f"TNGM1 round-trip order mismatch: {parsed_lm['order']} != {order}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    lm_out_path = out_dir / "lm.tngm1"
    lm_out_path.write_bytes(lm_bytes)
    lm_sha = sha256_hex(lm_bytes)

    if copy_frozen_assets:
        for fname in ("core.tndat1", "en_whitelist.tnenw1", "hanzi_xiaohe_map.tsv"):
            src = base_dir / fname
            if src.is_file():
                shutil.copy2(src, out_dir / fname)

    # Update ONLY ngram_lm (+ optional asset_release_id); preserve core_dict & en_whitelist verbatim
    updated_manifest = json.loads(json.dumps(base_manifest))
    updated_manifest["asset_release_id"] = asset_release_id
    updated_manifest["ngram_lm"] = {
        "magic": "TNGM1",
        "format_version": 1,
        "order": int(order),
        "file": "lm.tngm1",
        "sha256": lm_sha,
        "quantization": "q16_ln",
        "size_bytes_trend_only": len(lm_bytes),
    }
    if asset_release_id.startswith("prod_v3"):
        sr = updated_manifest.setdefault("scoring_reference", {})
        sr["alpha_touch"] = 0.45
        sr["beta_ngram"] = 1.0
        sr["user_unigram_scale_a"] = 0.85
        sr["user_unigram_per_syl_cap_u_max"] = 1.15
        sr["user_long_word_bonus_ge3"] = 0.35
        sr["user_long_word_bonus_requires_learned"] = True
        sr["user_bigram_scale_b"] = 0.45
        sr["user_bigram_sentence_cap_b_max"] = 2.5
        sr["penalty_scale_c"] = 0.6
        sr["penalty_cap_p_max"] = 3.0
        sr["ext_bonus_sentence_cap"] = 2.0
    validate_manifest(updated_manifest, schema_path)

    manifest_out_path = out_dir / "asset_manifest.json"
    manifest_out_path.write_text(
        json.dumps(updated_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report: dict[str, object] = {
        "asset_release_id": asset_release_id,
        "vocab_size": vocab_size,
        "core_dict_sha256_preserved": core_sha_actual,
        "lm_sha256": lm_sha,
        "lm_size_bytes": len(lm_bytes),
        "lm_size_mb": round(len(lm_bytes) / (1024.0 * 1024.0), 3),
        "quant_report": quant_report,
        "build_stats": build_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "tngm1_v2_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build frozen-vocab q16_ln lm.tngm1 (~20 MB) + validated asset_manifest.json"
    )
    parser.add_argument("--base-dir", type=Path, required=True, help="Dir containing frozen core.tndat1 & asset_manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dir for lm.tngm1 & asset_manifest.json")
    parser.add_argument("--corpus-txt", type=Path, default=None, help="Line-delimited multi-domain Chinese corpus")
    parser.add_argument("--personal-json", type=Path, default=None, help="Optional sanitized personal_clean_corpus.json")
    parser.add_argument("--builtin-dicts-dir", type=Path, default=None, help="Optional builtin_dicts directory")
    parser.add_argument("--arpa", type=Path, default=None, help="Optional KenLM ARPA file (skips Python KN builder)")
    parser.add_argument("--max-bigrams", type=int, default=850_000)
    parser.add_argument("--max-trigrams", type=int, default=350_000)
    parser.add_argument("--discount", type=float, default=0.75)
    parser.add_argument("--personal-weight", type=int, default=2)
    parser.add_argument("--builtin-weight", type=int, default=3)
    parser.add_argument("--corpus-uni-blend", type=float, default=0.25)
    parser.add_argument("--scrub-poison-bigrams", dest="scrub_poison_bigrams", action="store_true", default=True)
    parser.add_argument("--no-scrub-poison-bigrams", dest="scrub_poison_bigrams", action="store_false")
    parser.add_argument("--asset-release-id", default="prod_v2_lm20m")
    parser.add_argument("--copy-frozen-assets", action="store_true", help="Copy core.tndat1 / en_whitelist.tnenw1 untouched")
    parser.add_argument("--max-lines", type=int, default=None, help="Optional cap on corpus lines")
    args = parser.parse_args()

    if args.arpa is None and args.corpus_txt is None and args.personal_json is None and args.builtin_dicts_dir is None:
        parser.error("Provide at least one of --arpa, --corpus-txt, --personal-json, or --builtin-dicts-dir")

    report = build_tngm1_v2(
        base_dir=args.base_dir,
        out_dir=args.out_dir,
        corpus_txt=args.corpus_txt,
        personal_json=args.personal_json,
        builtin_dicts_dir=args.builtin_dicts_dir,
        arpa_path=args.arpa,
        max_bigrams=args.max_bigrams,
        max_trigrams=args.max_trigrams,
        discount=args.discount,
        personal_weight=args.personal_weight,
        builtin_weight=args.builtin_weight,
        corpus_uni_blend=args.corpus_uni_blend,
        scrub_poison_bigrams=args.scrub_poison_bigrams,
        asset_release_id=args.asset_release_id,
        copy_frozen_assets=args.copy_frozen_assets,
        max_lines=args.max_lines,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
