#!/usr/bin/env python3
"""P1 multi-domain Chinese corpus streaming & anti-leakage deduplication pipeline.

Default domain mix (500,000 sentences, configurable to 2M / 5M):
- wiki       35%  (wikimedia/wikipedia 20231101.zh, fallback pleisto/wikipedia-cn-20230720-filtered)
- colloquial 30%  (BelleGroup/train_0.5M_CN, alpaca-zh, firefly-train-1.1M, ruozhiba)
- tech_web   25%  (Chinese-DeepSeek-R1-Distill-data-110k, CodeFeedback, alpaca-zh instruction)
- news       10%  (opencsg/chinese-fineweb-edu-v2, pleisto/wikipedia-cn-20230720-filtered)

All sources verified ungated (HTTP 200) on HuggingFace with exact column schemas.

Anti-leakage guarantees against eval_v2_stratified.json (dev + frozen final_eval):
- Exact normalized SHA-256 hash exclusion
- Exact 8-gram substring overlap exclusion
- Length-indexed 4..7 char sliding substring containment exclusion (blocks short eval leaks)
- Character 5-gram MinHash (Jaccard >= 0.70) exclusion
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from pathlib import Path

_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_SEEDS = [(i * 2654435761 + 1013904223) % _MINHASH_PRIME for i in range(32)]
_MINHASH_B = [(i * 40503 + 12345) % _MINHASH_PRIME for i in range(32)]

CLAUSE_RE = re.compile(r"[\u4e00-\u9fff]{4,48}")
PII_PATTERNS = (
    re.compile(r"\b\d{11}\b"),
    re.compile(r"\b\d{17}[\dXx]\b"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
)

DOMAIN_WEIGHTS = {
    "wiki": 0.35,
    "colloquial": 0.30,
    "tech_web": 0.25,
    "news": 0.10,
}

# Verified ungated streaming HuggingFace datasets & exact column names
DOMAIN_SOURCES = {
    "wiki": [
        ("wikimedia/wikipedia", "20231101.zh", "text"),
        ("pleisto/wikipedia-cn-20230720-filtered", None, "completion"),
    ],
    "colloquial": [
        ("BelleGroup/train_0.5M_CN", None, "output"),
        ("shibing624/alpaca-zh", None, "output"),
        ("YeungNLP/firefly-train-1.1M", None, "target"),
        ("LooksJuicy/ruozhiba", None, "instruction"),
    ],
    "tech_web": [
        ("Congliu/Chinese-DeepSeek-R1-Distill-data-110k", None, "content"),
        ("m-a-p/CodeFeedback-Filtered-Instruction", None, "answer"),
        ("shibing624/alpaca-zh", None, "instruction"),
    ],
    "news": [
        ("opencsg/chinese-fineweb-edu-v2", None, "text"),
        ("pleisto/wikipedia-cn-20230720-filtered", None, "completion"),
    ],
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def _char_ngrams(t: str, n: int) -> set[str]:
    if len(t) < n:
        return {t} if t else set()
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def _minhash_sig(t: str, n: int = 5) -> tuple[int, ...]:
    grams = _char_ngrams(t, n)
    if not grams:
        return (0,) * len(_MINHASH_SEEDS)
    hs = [
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % _MINHASH_PRIME
        for g in grams
    ]
    return tuple(min((a * h + b) % _MINHASH_PRIME for h in hs) for a, b in zip(_MINHASH_SEEDS, _MINHASH_B))


def _has_pii(text: str) -> bool:
    return any(p.search(text) for p in PII_PATTERNS)


def build_forbidden_index(eval_dataset_path: Path):
    ds = json.loads(eval_dataset_path.read_text(encoding="utf-8"))
    forb_sha: set[str] = set()
    forb_8g: set[str] = set()
    forb_sub_by_len: dict[int, set[str]] = defaultdict(set)
    forb_sigs: dict[str, list[tuple[int, ...]]] = defaultdict(list)

    for sp in ("dev", "final_eval"):
        for it in ds["splits"].get(sp, []):
            if it.get("is_en_whitelist", False):
                continue
            t = _norm(str(it["text"]))
            if not t:
                continue
            forb_sha.add(hashlib.sha256(t.encode("utf-8")).hexdigest())
            if len(t) >= 8:
                for g in _char_ngrams(t, 8):
                    forb_8g.add(g)
            elif len(t) >= 4:
                forb_sub_by_len[len(t)].add(t)
            if len(t) >= 5:
                forb_sigs[t[:2]].append(_minhash_sig(t, 5))
    return forb_sha, forb_8g, dict(forb_sub_by_len), forb_sigs


def is_leaked(
    text: str,
    forb_sha: set[str],
    forb_8g: set[str],
    forb_sub_by_len: dict[int, set[str]],
    forb_sigs: dict[str, list[tuple[int, ...]]],
    threshold: float = 0.70,
) -> bool:
    t = _norm(text)
    if not t:
        return True
    if hashlib.sha256(t.encode("utf-8")).hexdigest() in forb_sha:
        return True
    tlen = len(t)
    if tlen >= 8:
        for i in range(tlen - 7):
            if t[i : i + 8] in forb_8g:
                return True
    # Length-indexed sliding substring containment check for 4..7 char eval items
    for sub_len, sub_set in forb_sub_by_len.items():
        if tlen < sub_len:
            continue
        for i in range(tlen - sub_len + 1):
            if t[i : i + sub_len] in sub_set:
                return True
    if tlen >= 5 and t[:2] in forb_sigs:
        sig = _minhash_sig(t, 5)
        for ps in forb_sigs[t[:2]]:
            jac = sum(1 for a, b in zip(sig, ps) if a == b) / len(sig)
            if jac >= threshold:
                return True
    return False


def collect_mixed_corpus(
    total_samples: int,
    eval_dataset_path: Path,
    *,
    min_len: int = 4,
    max_len: int = 48,
) -> tuple[list[str], dict[str, object]]:
    from datasets import load_dataset

    t0 = time.time()
    forb_sha, forb_8g, forb_sub_by_len, forb_sigs = build_forbidden_index(eval_dataset_path)
    seen_global: set[str] = set()
    sentences: list[str] = []
    stats: dict[str, object] = {
        "total_target": total_samples,
        "domain_weights": DOMAIN_WEIGHTS,
        "domain_collected": {},
        "domain_sources_used": {},
        "filtered_leaked": 0,
        "filtered_pii": 0,
        "filtered_dup": 0,
        "forbidden_short_sub_buckets": {str(k): len(v) for k, v in sorted(forb_sub_by_len.items())},
        "forbidden_8gram_count": len(forb_8g),
        "forbidden_sha_count": len(forb_sha),
    }

    for domain, weight in DOMAIN_WEIGHTS.items():
        target_n = int(round(total_samples * weight))
        collected = 0
        used_sources: list[str] = []
        for repo_id, cfg, field_name in DOMAIN_SOURCES[domain]:
            if collected >= target_n:
                break
            label = f"{repo_id}" + (f":{cfg}" if cfg else "")
            try:
                ds = (
                    load_dataset(repo_id, cfg, split="train", streaming=True)
                    if cfg
                    else load_dataset(repo_id, split="train", streaming=True)
                )
                used_sources.append(label)
                for row in ds:
                    raw_text = str(row.get(field_name, "") or "")
                    if not raw_text:
                        continue
                    for m in CLAUSE_RE.finditer(raw_text):
                        s = m.group(0)
                        if not (min_len <= len(s) <= max_len):
                            continue
                        if _has_pii(s):
                            stats["filtered_pii"] += 1
                            continue
                        if s in seen_global:
                            stats["filtered_dup"] += 1
                            continue
                        if is_leaked(s, forb_sha, forb_8g, forb_sub_by_len, forb_sigs):
                            stats["filtered_leaked"] += 1
                            continue
                        seen_global.add(s)
                        sentences.append(s)
                        collected += 1
                        if collected >= target_n:
                            break
                    if collected >= target_n:
                        break
            except Exception as exc:
                print(f"[warn] domain={domain} source={label} skipped: {exc}", flush=True)
                continue
        stats["domain_collected"][domain] = collected
        stats["domain_sources_used"][domain] = used_sources
        print(f"[corpus] {domain:10s}: collected {collected:,}/{target_n:,} from {used_sources}", flush=True)

    stats["total_collected"] = len(sentences)
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    return sentences, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deduped P1 mixed-domain Chinese pretraining corpus")
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument("--out-txt", type=Path, required=True)
    parser.add_argument("--out-stats", type=Path, required=True)
    parser.add_argument("--total-samples", type=int, default=500000)
    args = parser.parse_args()

    sents, stats = collect_mixed_corpus(args.total_samples, args.eval_dataset)
    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text("\n".join(sents) + "\n", encoding="utf-8")
    args.out_stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved {len(sents):,} deduped sentences to {args.out_txt} "
        f"(leaked filtered: {stats['filtered_leaked']:,}, dup: {stats['filtered_dup']:,}, pii: {stats['filtered_pii']:,})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
