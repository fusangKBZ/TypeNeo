#!/usr/bin/env python3
"""Build P0 stratified v2 evaluation set (dev=1,800, frozen final_eval=1,200)
from real prod_v1 assets (250k TNDAT1 + 3-gram TNGM1 + 4,097 TNENW1),
with strict SHA-256 + 5-gram MinHash / 8-gram anti-leakage deduplication,
and compute the real no-rerank ProdBeamDecoder L1-L2 baseline report."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_prod_assets as bpa  # noqa: E402
from binary_compiler import unpack_bigram_key  # noqa: E402
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402

ZERO_INITIAL_CODES = frozenset(
    {"aa", "ah", "ai", "an", "ao", "ee", "eg", "ei", "en", "er", "oo", "ou"}
)
NV_LV_CODES = frozenset({"nv", "nt", "lv", "lt"})
TECH_HINT_RE = re.compile(
    r"(接口|代码|数据|系统|模型|网络|服务|算法|缓存|线程|进程|并发|异步|配置|参数|框架|"
    r"部署|编译|终端|键盘|输入|词库|编码|协议|权限|安全|隐私|同步|备份|版本|模块|函数|"
    r"脚本|容器|镜像|日志|调试|测试|评估|评测|指标|延迟|吞吐|内存|显卡|算力|权重|量化|"
    r"矩阵|向量|索引|查询|数据库|服务器|客户端|浏览器|应用|插件|组件|像素|渲染|动画|界面)"
)
PII_PATTERNS = (
    re.compile(r"\b\d{11}\b"),
    re.compile(r"\b\d{17}[\dXx]\b"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)

BUCKET_TARGETS_DEV = {
    "colloquial_short": 540,  # 30%
    "mixed_en_tech": 360,     # 20%
    "long_zero_nvlv": 360,    # 20%
    "proper_wprev": 270,      # 15%
    "ambiguous_hard": 270,    # 15%
}
BUCKET_TARGETS_TEST = {
    "colloquial_short": 360,
    "mixed_en_tech": 240,
    "long_zero_nvlv": 240,
    "proper_wprev": 180,
    "ambiguous_hard": 180,
}

# Fixed MinHash hash parameters (deterministic across runs)
_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_SEEDS = [(i * 2654435761 + 1013904223) % _MINHASH_PRIME for i in range(32)]
_MINHASH_B = [(i * 40503 + 12345) % _MINHASH_PRIME for i in range(32)]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def _is_clean_text(text: str) -> bool:
    if not text or len(text) > 40:
        return False
    for pat in PII_PATTERNS:
        if pat.search(text):
            return False
    return True


def _text_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def _char_ngrams(text: str, n: int) -> set[str]:
    t = _normalize_text(text)
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def minhash_signature(text: str, n: int = 5) -> tuple[int, ...]:
    grams = _char_ngrams(text, n)
    if not grams:
        return (0,) * len(_MINHASH_SEEDS)
    g_hashes = [
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % _MINHASH_PRIME
        for g in grams
    ]
    sig = []
    for a, b in zip(_MINHASH_SEEDS, _MINHASH_B):
        sig.append(min((a * h + b) % _MINHASH_PRIME for h in g_hashes))
    return tuple(sig)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    return sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)


def has_leakage_vs_index(
    text: str,
    code: str,
    seen_ct: set[tuple[str, str]],
    seen_text_sha: set[str],
    seen_8grams: set[str],
    seen_sigs_by_prefix: dict[str, list[tuple[int, ...]]],
    *,
    minhash_threshold: float = 0.70,
) -> bool:
    norm = _normalize_text(text)
    if (code, text) in seen_ct:
        return True
    h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    if h in seen_text_sha:
        return True
    if len(norm) >= 8:
        for g in _char_ngrams(norm, 8):
            if g in seen_8grams:
                return True
    if len(norm) >= 5:
        sig = minhash_signature(norm, 5)
        bucket_key = norm[:2]
        for prev_sig in seen_sigs_by_prefix.get(bucket_key, ()):
            if minhash_jaccard(sig, prev_sig) >= minhash_threshold:
                return True
    return False


def register_in_index(
    text: str,
    code: str,
    seen_ct: set[tuple[str, str]],
    seen_text_sha: set[str],
    seen_8grams: set[str],
    seen_sigs_by_prefix: dict[str, list[tuple[int, ...]]],
) -> None:
    norm = _normalize_text(text)
    seen_ct.add((code, text))
    seen_text_sha.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
    if len(norm) >= 8:
        for g in _char_ngrams(norm, 8):
            seen_8grams.add(g)
    if len(norm) >= 5:
        seen_sigs_by_prefix[norm[:2]].append(minhash_signature(norm, 5))


def extract_lexicon_with_codes(decoder: bpa.ProdBeamDecoder) -> list[dict[str, object]]:
    """Traverse Double-Array Trie in core.tndat1 to recover exact (code, text, log_prob) triples."""
    c = decoder.parsed_core
    db, dc = c["dat_base"], c["dat_check"]
    pi, pw = c["posting_index"], c["posting_word_ids"]
    word_entries = decoder.word_entries
    n_nodes = len(dc)

    records: list[dict[str, object]] = []
    # Iterative DFS to avoid recursion limit: (node_idx, code_str)
    stack: list[tuple[int, str]] = [(0, "")]
    while stack:
        node, prefix = stack.pop()
        base = db[node]
        if len(prefix) >= 2 and len(prefix) % 2 == 0:
            entries = decoder._terminal_entries(node)
            if entries:
                for we in entries:
                    wid = int(we["word_id"])
                    if wid < 3:
                        continue
                    txt = str(we["text"])
                    sc = int(we["syllable_count"])
                    if len(prefix) == sc * 2 and _is_clean_text(txt):
                        records.append(
                            {
                                "word_id": wid,
                                "text": txt,
                                "code": prefix,
                                "syllable_count": sc,
                                "base_log_prob_ln": float(we["base_log_prob_ln"]),
                            }
                        )
        # Expand lowercase ASCII letters a..z
        for ch_ord in range(97, 123):
            nxt = base + ch_ord
            if 0 <= nxt < n_nodes and dc[nxt] == node:
                stack.append((nxt, prefix + chr(ch_ord)))
    return records


def build_prev_word_map(decoder: bpa.ProdBeamDecoder) -> dict[str, list[str]]:
    """Build real target_word -> [prev_word] map from lm.tngm1 2-gram tables."""
    # lm_maps[2] holds bigram probabilities keyed by pack_bigram_key(prev_wid, cur_wid)
    prev_map: dict[int, list[tuple[float, int]]] = defaultdict(list)
    if 2 in decoder.lm_maps:
        bg_map = decoder.lm_maps[2]
        for key, val in bg_map.items():
            if isinstance(key, int):
                w1, w2 = unpack_bigram_key(key)
                if w1 >= 3 and w2 >= 3:
                    lp = float(val[0]) if isinstance(val, (tuple, list)) else float(val)
                    prev_map[w2].append((lp, w1))
    out: dict[str, list[str]] = {}
    we = decoder.word_entries
    for w2, lst in prev_map.items():
        if w2 >= len(we):
            continue
        lst.sort(key=lambda x: -x[0])
        tgt_txt = str(we[w2]["text"])
        prevs = [str(we[w1]["text"]) for _lp, w1 in lst[:3] if w1 < len(we) and len(str(we[w1]["text"])) <= 4]
        if prevs:
            out[tgt_txt] = prevs
    return out


def _contains_zero_or_nvlv(code: str) -> bool:
    for i in range(0, len(code), 2):
        syl = code[i : i + 2]
        if syl in ZERO_INITIAL_CODES or syl in NV_LV_CODES:
            return True
    return False


def _simulate_keys(funnel, layout_id: str, code: str, rng: random.Random, noise_mode: str):
    rust_sx = float(bpa.RUST_SIGMA_X)
    rust_sy = float(bpa.RUST_SIGMA_Y)
    cfg = funnel.TouchNoiseConfig(mode=noise_mode, sigma_x=rust_sx, sigma_y=rust_sy)
    return funnel.simulate_touch_sequence(layout_id, code, rng, cfg)


def evaluate_baseline_no_rerank(
    decoder: bpa.ProdBeamDecoder,
    funnel,
    items: Sequence[Mapping[str, object]],
    *,
    layout_id: str,
    noise_mode: str = "gaussian_2d",
    seed: int = 2026,
) -> dict[str, object]:
    rng = random.Random(seed + (11 if layout_id == "Standard14" else 29))
    total = len(items)
    t1 = t3 = t5 = t8 = 0
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "t1": 0, "t3": 0, "t5": 0, "t8": 0})

    for it in items:
        code = str(it["code"])
        target = str(it["text"])
        bucket = str(it["bucket"])
        allow_en = bool(it.get("is_en_whitelist", False))
        prev_word = it.get("prev_word")
        keys = _simulate_keys(funnel, layout_id, code, rng, noise_mode)
        out = decoder.decode(
            layout_id,
            keys,
            prev_word=str(prev_word) if prev_word else None,
            allow_en_whitelist=allow_en,
        )
        full_cands = [
            str(c["text"])
            for c in out["candidates"]
            if bool(c.get("is_full_coverage", False))
        ]
        # Exact match (case-insensitive for EN whitelist tokens)
        if allow_en:
            full_norm = [c.lower() for c in full_cands]
            tgt_norm = target.lower()
            pos = full_norm.index(tgt_norm) if tgt_norm in full_norm else -1
        else:
            pos = full_cands.index(target) if target in full_cands else -1

        b = by_bucket[bucket]
        b["n"] += 1
        if pos >= 0:
            if pos < 1:
                t1 += 1
                b["t1"] += 1
            if pos < 3:
                t3 += 1
                b["t3"] += 1
            if pos < 5:
                t5 += 1
                b["t5"] += 1
            if pos < 8:
                t8 += 1
                b["t8"] += 1

    bucket_report = {}
    for bk, st in sorted(by_bucket.items()):
        n = max(1, st["n"])
        bucket_report[bk] = {
            "n_samples": st["n"],
            "top1": round(st["t1"] / n, 6),
            "top3": round(st["t3"] / n, 6),
            "top5": round(st["t5"] / n, 6),
            "top8": round(st["t8"] / n, 6),
            "rerank_ceiling_t8_minus_t1": round((st["t8"] - st["t1"]) / n, 6),
        }

    denom = max(1, total)
    return {
        "layout_id": layout_id,
        "noise_mode": noise_mode,
        "overall": {
            "n_samples": total,
            "top1": round(t1 / denom, 6),
            "top3": round(t3 / denom, 6),
            "top5": round(t5 / denom, 6),
            "top8": round(t8 / denom, 6),
            "rerank_ceiling_t8_minus_t1": round((t8 - t1) / denom, 6),
        },
        "by_bucket": bucket_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TypeNeo P0 stratified eval_v2 dataset & baseline report")
    parser.add_argument("--prod-dir", type=Path, required=True)
    parser.add_argument("--out-dataset", type=Path, required=True)
    parser.add_argument("--out-baseline", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    import importlib.util

    spec = importlib.util.spec_from_file_location("typeneo_funnel", SCRIPT_DIR / "04_funnel_benchmark.py")
    funnel = importlib.util.module_from_spec(spec)
    sys.modules["typeneo_funnel"] = funnel
    spec.loader.exec_module(funnel)

    table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)
    decoder = bpa.ProdBeamDecoder.from_dir(args.prod_dir, table=table)
    rng = random.Random(args.seed)

    print("Extracting full lexicon with exact DAT Xiaohe codes...")
    all_lex = extract_lexicon_with_codes(decoder)
    print(f"  Recovered {len(all_lex):,} valid (code, text) entries from core.tndat1")
    prev_word_map = build_prev_word_map(decoder)
    print(f"  Recovered {len(prev_word_map):,} bigram prev_word mappings from lm.tngm1")

    # Sort descending by base_log_prob_ln (most frequent first)
    all_lex.sort(key=lambda r: -float(r["base_log_prob_ln"]))

    # Anti-leakage global index across ALL splits
    seen_ct: set[tuple[str, str]] = set()
    seen_sha: set[str] = set()
    seen_8g: set[str] = set()
    seen_sigs: dict[str, list[tuple[int, ...]]] = defaultdict(list)

    def try_add(target_list: list[dict[str, object]], item: dict[str, object]) -> bool:
        txt, code = str(item["text"]), str(item["code"])
        if not item.get("is_en_whitelist", False):
            if has_leakage_vs_index(txt, code, seen_ct, seen_sha, seen_8g, seen_sigs):
                return False
            register_in_index(txt, code, seen_ct, seen_sha, seen_8g, seen_sigs)
        else:
            if (code, txt.lower()) in seen_ct:
                return False
            seen_ct.add((code, txt.lower()))
        target_list.append(item)
        return True

    # Partition candidate pools cleanly
    pool_short_12 = [r for r in all_lex if 1 <= int(r["syllable_count"]) <= 2]
    pool_short_3 = [r for r in all_lex if int(r["syllable_count"]) == 3]
    pool_tech = [r for r in all_lex if TECH_HINT_RE.search(str(r["text"]))]
    pool_long_zn = [
        r for r in all_lex
        if int(r["syllable_count"]) >= 4 and _contains_zero_or_nvlv(str(r["code"]))
    ]
    pool_long_any = [r for r in all_lex if int(r["syllable_count"]) >= 4]
    pool_proper = [
        r for r in all_lex
        if int(r["syllable_count"]) >= 3 and str(r["text"]) in prev_word_map
    ]
    pool_proper_fallback = [
        r for r in all_lex
        if 3 <= int(r["syllable_count"]) <= 5 and -13.0 <= float(r["base_log_prob_ln"]) <= -9.0
    ]
    # English whitelist pool (valid alpha words length 2..10)
    en_entries = [
        e for e in decoder.parsed_en["entries"]
        if str(e["lower"]).isalpha() and 2 <= len(str(e["lower"])) <= 10
    ]

    print(
        f"Pools -> short12={len(pool_short_12):,}, short3={len(pool_short_3):,}, "
        f"tech={len(pool_tech):,}, long_zn={len(pool_long_zn):,}, proper_bg={len(pool_proper):,}, en={len(en_entries):,}"
    )

    # Shuffle pools deterministically within frequency bands so we keep realistic distributions
    def banded_shuffle(lst: list, band: int = 2000) -> list:
        out = []
        for i in range(0, min(len(lst), 60000), band):
            chunk = list(lst[i : i + band])
            rng.shuffle(chunk)
            out.extend(chunk)
        return out

    pool_short_12 = banded_shuffle(pool_short_12[:8000], 1000)
    pool_short_3 = banded_shuffle(pool_short_3[:8000], 1000)
    pool_tech = banded_shuffle(pool_tech, 1000)
    pool_long_zn = banded_shuffle(pool_long_zn[:12000], 1500)
    pool_long_any = banded_shuffle(pool_long_any[:12000], 1500)
    pool_proper = banded_shuffle(pool_proper[:10000], 1500)
    pool_proper_fallback = banded_shuffle(pool_proper_fallback[:10000], 1500)
    en_shuffled = list(en_entries[:1200])
    rng.shuffle(en_shuffled)

    dev_items: list[dict[str, object]] = []
    test_items: list[dict[str, object]] = []

    def fill_bucket(bucket: str, src_pool: list[dict[str, object]], n_dev: int, n_test: int, *, is_short_flag: bool = False, attach_prev: bool = False):
        cur_dev, cur_test = 0, 0
        for r in src_pool:
            if cur_dev >= n_dev and cur_test >= n_test:
                break
            txt = str(r["text"])
            prev_w = prev_word_map[txt][0] if (attach_prev and txt in prev_word_map) else None
            rec = {
                "code": str(r["code"]),
                "text": txt,
                "bucket": bucket,
                "syllable_count": int(r["syllable_count"]),
                "is_short_word": bool(is_short_flag and int(r["syllable_count"]) <= 2),
                "is_en_whitelist": False,
                "is_hard_neg": False,
                "prev_word": prev_w,
                "has_zero_or_nvlv": _contains_zero_or_nvlv(str(r["code"])),
            }
            if cur_dev < n_dev:
                if try_add(dev_items, rec):
                    cur_dev += 1
            elif cur_test < n_test:
                if try_add(test_items, rec):
                    cur_test += 1
        return cur_dev, cur_test

    # 1. colloquial_short (540 dev / 360 test; mix 1-2 char + 3 char)
    fill_bucket("colloquial_short", pool_short_12, 300, 200, is_short_flag=True)
    fill_bucket("colloquial_short", pool_short_3, 240, 160, is_short_flag=False)

    # 2. mixed_en_tech (360 dev / 240 test; half EN whitelist + half Chinese tech terms)
    en_dev_t, en_test_t = 180, 120
    cd, ct = 0, 0
    for e in en_shuffled:
        if cd >= en_dev_t and ct >= en_test_t:
            break
        rec = {
            "code": str(e["lower"]),
            "text": str(e["display"]),
            "bucket": "mixed_en_tech",
            "syllable_count": len(str(e["lower"])),
            "is_short_word": False,
            "is_en_whitelist": True,
            "is_hard_neg": False,
            "prev_word": None,
            "has_zero_or_nvlv": False,
        }
        if cd < en_dev_t:
            if try_add(dev_items, rec):
                cd += 1
        elif ct < en_test_t:
            if try_add(test_items, rec):
                ct += 1
    fill_bucket("mixed_en_tech", pool_tech, 180, 120)

    # 3. long_zero_nvlv (360 dev / 240 test; prioritize zero-initial & nv/lv 4+ char)
    cd3, ct3 = fill_bucket("long_zero_nvlv", pool_long_zn, 360, 240)
    if cd3 < 360 or ct3 < 240:
        fill_bucket("long_zero_nvlv", pool_long_any, 360 - cd3, 240 - ct3)

    # 4. proper_wprev (270 dev / 180 test; prioritize real bigram prev_word context)
    cd4, ct4 = fill_bucket("proper_wprev", pool_proper, 270, 180, attach_prev=True)
    if cd4 < 270 or ct4 < 180:
        fill_bucket("proper_wprev", pool_proper_fallback, 270 - cd4, 180 - ct4)

    # 5. ambiguous_hard (270 dev / 180 test) — MINE REAL T8-hit / T1-miss under gaussian_2d Standard14!
    print("Mining genuine ambiguous_hard cases (T8 hit, T1 miss under Standard14 gaussian_2d)...")
    hard_candidates_pool = banded_shuffle(all_lex[300:18000], 2000)
    mine_rng = random.Random(args.seed + 99)
    hard_dev_n, hard_test_n = 0, 0
    scanned = 0
    for r in hard_candidates_pool:
        if hard_dev_n >= BUCKET_TARGETS_DEV["ambiguous_hard"] and hard_test_n >= BUCKET_TARGETS_TEST["ambiguous_hard"]:
            break
        if int(r["syllable_count"]) < 2 or int(r["syllable_count"]) > 6:
            continue
        code = str(r["code"])
        txt = str(r["text"])
        if (code, txt) in seen_ct:
            continue
        scanned += 1
        keys = _simulate_keys(funnel, "Standard14", code, mine_rng, "gaussian_2d")
        out = decoder.decode("Standard14", keys, allow_en_whitelist=False)
        full_cands = [str(c["text"]) for c in out["candidates"] if bool(c.get("is_full_coverage", False))]
        if txt in full_cands[:8] and (not full_cands or full_cands[0] != txt):
            rec = {
                "code": code,
                "text": txt,
                "bucket": "ambiguous_hard",
                "syllable_count": int(r["syllable_count"]),
                "is_short_word": False,
                "is_en_whitelist": False,
                "is_hard_neg": True,
                "prev_word": prev_word_map[txt][0] if txt in prev_word_map else None,
                "has_zero_or_nvlv": _contains_zero_or_nvlv(code),
            }
            if hard_dev_n < BUCKET_TARGETS_DEV["ambiguous_hard"]:
                if try_add(dev_items, rec):
                    hard_dev_n += 1
            elif hard_test_n < BUCKET_TARGETS_TEST["ambiguous_hard"]:
                if try_add(test_items, rec):
                    hard_test_n += 1
    print(f"  Scanned {scanned:,} candidates -> mined dev={hard_dev_n}, test={hard_test_n} genuine hard cases")

    # Assign stable sample IDs
    for idx, it in enumerate(dev_items, 1):
        it["sample_id"] = f"dev2_{idx:04d}"
    for idx, it in enumerate(test_items, 1):
        it["sample_id"] = f"test2_{idx:04d}"

    # Verify strict zero (code, text) and normalized text overlap across dev vs final_eval
    dev_texts = {_normalize_text(str(x["text"])) for x in dev_items if not x["is_en_whitelist"]}
    test_texts = {_normalize_text(str(x["text"])) for x in test_items if not x["is_en_whitelist"]}
    assert not (dev_texts & test_texts), "Exact text leakage detected between dev and final_eval!"

    # Compute frozen SHA-256 lock over canonical final_eval payload
    test_canon = json.dumps(test_items, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    frozen_test_sha256 = hashlib.sha256(test_canon).hexdigest()

    # Count summaries
    def bucket_counts(lst):
        cnt = defaultdict(int)
        for x in lst:
            cnt[str(x["bucket"])] += 1
        return dict(sorted(cnt.items()))

    dataset_payload = {
        "schema_version": "typeneo_eval_v2_stratified",
        "created_at_epoch": int(time.time()),
        "seed": args.seed,
        "anti_leakage": {
            "exact_ct_dedup": True,
            "sha256_norm_dedup": True,
            "minhash_5gram_threshold": 0.70,
            "exact_8gram_overlap_blocked": True,
            "dev_vs_test_exact_overlap_count": len(dev_texts & test_texts),
        },
        "frozen_test_sha256": frozen_test_sha256,
        "split_sizes": {
            "dev": len(dev_items),
            "final_eval": len(test_items),
        },
        "dev_short_word_guard_count": sum(1 for x in dev_items if x["is_short_word"]),
        "test_short_word_guard_count": sum(1 for x in test_items if x["is_short_word"]),
        "bucket_counts": {
            "dev": bucket_counts(dev_items),
            "final_eval": bucket_counts(test_items),
        },
        "splits": {
            "dev": dev_items,
            "final_eval": test_items,
        },
    }

    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    args.out_dataset.write_text(json.dumps(dataset_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out_dataset} (dev={len(dev_items)}, final_eval={len(test_items)}, frozen_sha256={frozen_test_sha256[:16]}...)")

    # Run real P0 no-rerank baseline evaluation on dev + final_eval
    print("Running real ProdBeamDecoder no-rerank baseline funnel (Standard14 & LowConflict14, gaussian_2d)...")
    baseline_report = {
        "schema_version": "typeneo_p0_baseline_v2",
        "created_at_epoch": int(time.time()),
        "dataset_split_sizes": dataset_payload["split_sizes"],
        "frozen_test_sha256": frozen_test_sha256,
        "results": {
            "Standard14": {
                "dev": evaluate_baseline_no_rerank(decoder, funnel, dev_items, layout_id="Standard14", seed=args.seed),
                "final_eval": evaluate_baseline_no_rerank(decoder, funnel, test_items, layout_id="Standard14", seed=args.seed),
            },
            "LowConflict14": {
                "dev": evaluate_baseline_no_rerank(decoder, funnel, dev_items, layout_id="LowConflict14", seed=args.seed),
                "final_eval": evaluate_baseline_no_rerank(decoder, funnel, test_items, layout_id="LowConflict14", seed=args.seed),
            },
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out_baseline.write_text(json.dumps(baseline_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out_baseline} in {baseline_report['elapsed_sec']:.1f}s")
    for lay in ("Standard14", "LowConflict14"):
        for sp in ("dev", "final_eval"):
            ov = baseline_report["results"][lay][sp]["overall"]
            print(f"  [{lay:13s} {sp:10s}] n={ov['n_samples']} T1={ov['top1']:.4f} T3={ov['top3']:.4f} T5={ov['top5']:.4f} T8={ov['top8']:.4f} ceiling={ov['rerank_ceiling_t8_minus_t1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
