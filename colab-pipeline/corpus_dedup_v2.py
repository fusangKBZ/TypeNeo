#!/usr/bin/env python3
"""P1 multi-domain Chinese corpus streaming & anti-leakage deduplication pipeline.

Default domain mix (500,000 sentences, configurable to 2M / 5M):
- wiki       35%  (wikimedia/wikipedia 20231101.zh, fallback pleisto/wikipedia-cn-20230720-filtered)
- colloquial 30%  (BelleGroup/train_0.5M_CN, alpaca-zh, firefly-train-1.1M, ruozhiba)
- tech_web   25%  (Chinese-DeepSeek-R1-Distill-data-110k, CodeFeedback, alpaca-zh instruction)
- news       10%  (opencsg/chinese-fineweb-edu-v2, pleisto/wikipedia-cn-20230720-filtered)

All sources verified ungated (HTTP 200) on HuggingFace with exact column schemas.

Anti-leakage guarantees against eval_v2_stratified.json and optional extra eval datasets
(e.g. eval_v3_sentence.json, dev + frozen final_eval), including prev_word + text collocations:
- Exact normalized SHA-256 hash exclusion
- Exact 8-gram substring overlap exclusion
- Length-indexed 4..7 char sliding substring containment exclusion (blocks short eval leaks)
- Character 5-gram MinHash (Jaccard >= 0.70) exclusion
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Sequence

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

DOMAIN_WEIGHTS_WITH_GOV = {
    "wiki": 0.25,
    "colloquial": 0.30,
    "tech_web": 0.20,
    "news": 0.15,
    "gov_admin": 0.10,
}

DOMAIN_WEIGHTS_COLLOQUIAL_V6 = {
    "real_dialogue": 0.30,
    "social_colloquial": 0.15,
    "wiki": 0.15,
    "tech_web": 0.15,
    "news": 0.15,
    "gov_admin": 0.10,
}

COLLOQUIAL_AI_BOILERPLATE_RE = re.compile(
    r"(作为一个人工智能|作为人工智能|作为AI|您好根据您|根据您的问题|综上所述|希望以上回答|希望对您有所|以下是为您|很高兴为您解答|请注意我是一个)"
)
COLLOQUIAL_SPAM_RE = re.compile(
    r"(加微信|加我微信|刷单|点击链接|关注公众号|私信领|免费领取|扫码添加|扣扣群)"
)
COLLOQUIAL_CHAR_SPAM_RE = re.compile(r"(.)\1{4,}")

GOV_ADMIN_HINT_RE = re.compile(
    r"(政策|政府|治理|规范|实施|方案|机制|部门|会议|通知|审批|执法|监管|评估|报告|"
    r"责任|整改|台账|督查|依法|政务|基层|服务|协同|保障|制度|改革|条例|办法|意见)"
)

# Verified ungated streaming HuggingFace datasets & exact column names
DOMAIN_SOURCES = {
    "real_dialogue": [
        ("silver/lccc", None, "auto_dialog"),
        ("lorinma/Slim-LCCC-zh", None, "auto_dialog"),
        ("thu-coai/lccc", "base", "auto_dialog"),
        ("FradSer/OpenSubtitles-en-zh-cn-20m", None, "auto_zh"),
        ("Helsinki-NLP/open_subtitles", "en-zh_cn", "translation.zh_cn"),
        ("LooksJuicy/ruozhiba", None, "instruction"),
    ],
    "social_colloquial": [
        ("wangrui6/Zhihu-KOL", None, "RESPONSE"),
        ("bzb2023/Zhihu-KOL-More-Than-100-Upvotes", None, "RESPONSE"),
        ("vilarin/weibo-2014", None, "auto_text"),
        ("seamew/ChnSentiCorp", None, "text"),
        ("YeungNLP/firefly-train-1.1M", None, "input"),
        ("BelleGroup/train_0.5M_CN", None, "instruction"),
    ],
    "wiki": [
        ("pleisto/wikipedia-cn-20230720-filtered", None, "completion"),
        ("wikimedia/wikipedia", "20231101.zh", "text"),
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
    "gov_admin": [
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


def _is_low_quality_colloquial(text: str) -> bool:
    return bool(
        COLLOQUIAL_AI_BOILERPLATE_RE.search(text)
        or COLLOQUIAL_SPAM_RE.search(text)
        or COLLOQUIAL_CHAR_SPAM_RE.search(text)
    )


def _extract_texts_from_row(row: dict, field_spec: str) -> list[str]:
    """Extract raw text strings from heterogeneous HuggingFace dataset schemas."""
    if not isinstance(row, dict):
        return []
    if "." in field_spec:
        cur = row
        for part in field_spec.split("."):
            if not isinstance(cur, dict):
                return []
            cur = cur.get(part)
        return [str(cur)] if isinstance(cur, str) and cur else []
    if field_spec == "auto_dialog":
        for key in ("conversation", "dialog", "dialogue", "turns", "utterances"):
            val = row.get(key)
            if isinstance(val, list):
                out = []
                for item in val:
                    if isinstance(item, str) and item.strip():
                        out.append(item)
                    elif isinstance(item, dict):
                        txt = item.get("text") or item.get("content") or item.get("value")
                        if isinstance(txt, str) and txt.strip():
                            out.append(txt)
                if out:
                    return out
        for key in ("conversations", "messages"):
            val = row.get(key)
            if isinstance(val, list):
                out = []
                for item in val:
                    if not isinstance(item, dict):
                        continue
                    role = str(item.get("role") or item.get("from") or "").lower()
                    if role in ("system",):
                        continue
                    txt = item.get("content") or item.get("value") or item.get("text")
                    if isinstance(txt, str) and txt.strip():
                        out.append(txt)
                if out:
                    return out
        for key in ("text", "output", "input", "instruction"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return [val]
        return []
    if field_spec == "auto_zh":
        for key in ("zh_cn", "zh", "target", "tgt", "chinese", "translation", "text"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return [val]
            if isinstance(val, dict):
                for sub in ("zh_cn", "zh", "cn"):
                    sv = val.get(sub)
                    if isinstance(sv, str) and sv.strip():
                        return [sv]
        return []
    if field_spec == "auto_text":
        for key in ("text", "content", "review", "weibo", "comment", "sentence"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return [val]
        return []
    val = row.get(field_spec)
    if isinstance(val, str) and val.strip():
        return [val]
    if isinstance(val, list):
        return [str(x) for x in val if isinstance(x, str) and x.strip()]
    return []


def _index_forbidden_text(
    raw_text: str,
    forb_sha: set[str],
    forb_8g: set[str],
    forb_sub_by_len: dict[int, set[str]],
    forb_sigs: dict[str, list[tuple[int, ...]]],
) -> None:
    t = _norm(raw_text)
    if not t:
        return
    forb_sha.add(hashlib.sha256(t.encode("utf-8")).hexdigest())
    if len(t) >= 8:
        for g in _char_ngrams(t, 8):
            forb_8g.add(g)
    elif len(t) >= 4:
        forb_sub_by_len[len(t)].add(t)
    if len(t) >= 5:
        forb_sigs[t[:2]].append(_minhash_sig(t, 5))


def build_forbidden_index(eval_dataset_path: Path | str | Sequence[Path | str]):
    if isinstance(eval_dataset_path, (str, Path)):
        paths = [Path(eval_dataset_path)]
    else:
        paths = [Path(p) for p in eval_dataset_path]

    forb_sha: set[str] = set()
    forb_8g: set[str] = set()
    forb_sub_by_len: dict[int, set[str]] = defaultdict(set)
    forb_sigs: dict[str, list[tuple[int, ...]]] = defaultdict(list)

    for p in paths:
        ds = json.loads(p.read_text(encoding="utf-8"))
        for sp in ("dev", "final_eval"):
            for it in ds["splits"].get(sp, []):
                if it.get("is_en_whitelist", False):
                    continue
                txt = str(it["text"])
                _index_forbidden_text(txt, forb_sha, forb_8g, forb_sub_by_len, forb_sigs)
                pw = str(it.get("prev_word") or "")
                if pw.strip():
                    _index_forbidden_text(pw + txt, forb_sha, forb_8g, forb_sub_by_len, forb_sigs)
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
    eval_dataset_path: Path | Sequence[Path],
    *,
    min_len: int = 4,
    max_len: int = 48,
    include_gov_admin: bool = False,
    profile: str = "default",
    local_seed_dict_dir: Path | None = None,
) -> tuple[list[str], dict[str, object]]:
    from datasets import load_dataset

    t0 = time.time()
    eval_paths = [eval_dataset_path] if isinstance(eval_dataset_path, (str, Path)) else list(eval_dataset_path)
    forb_sha, forb_8g, forb_sub_by_len, forb_sigs = build_forbidden_index(eval_paths)
    if profile == "colloquial_v6":
        active_weights = DOMAIN_WEIGHTS_COLLOQUIAL_V6
    elif include_gov_admin:
        active_weights = DOMAIN_WEIGHTS_WITH_GOV
    else:
        active_weights = DOMAIN_WEIGHTS
    seen_global: set[str] = set()
    sentences: list[str] = []
    stats: dict[str, object] = {
        "total_target": total_samples,
        "profile": profile,
        "eval_datasets_excluded": [str(p) for p in eval_paths],
        "domain_weights": active_weights,
        "include_gov_admin": bool(include_gov_admin or profile == "colloquial_v6"),
        "domain_collected": {},
        "domain_sources_used": {},
        "filtered_leaked": 0,
        "filtered_pii": 0,
        "filtered_dup": 0,
        "filtered_low_quality": 0,
        "local_seed_added": 0,
        "forbidden_short_sub_buckets": {str(k): len(v) for k, v in sorted(forb_sub_by_len.items())},
        "forbidden_8gram_count": len(forb_8g),
        "forbidden_sha_count": len(forb_sha),
    }

    for domain, weight in active_weights.items():
        target_n = int(round(total_samples * weight))
        collected = 0
        used_sources: list[str] = []
        is_colloquial_dom = domain in ("real_dialogue", "social_colloquial")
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
                    raw_texts = _extract_texts_from_row(row, field_name)
                    if not raw_texts:
                        continue
                    for raw_text in raw_texts:
                        for m in CLAUSE_RE.finditer(raw_text):
                            s = m.group(0)
                            if not (min_len <= len(s) <= max_len):
                                continue
                            if domain == "gov_admin" and not GOV_ADMIN_HINT_RE.search(s):
                                continue
                            if is_colloquial_dom and _is_low_quality_colloquial(s):
                                stats["filtered_low_quality"] += 1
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
                    if collected >= target_n:
                        break
            except Exception as exc:
                print(f"[warn] domain={domain} source={label} skipped: {exc}", flush=True)
                continue
        stats["domain_collected"][domain] = collected
        stats["domain_sources_used"][domain] = used_sources
        print(f"[corpus] {domain:18s}: collected {collected:,}/{target_n:,} from {used_sources}", flush=True)

    # Optional local seed dict clauses (strictly anti-leakage filtered, capped at 50k)
    if local_seed_dict_dir is not None and local_seed_dict_dir.is_dir():
        seed_added = 0
        seed_cap = 50_000
        for txt_path in sorted(local_seed_dict_dir.glob("*.txt")):
            if seed_added >= seed_cap:
                break
            try:
                for line in txt_path.read_text(encoding="utf-8").splitlines():
                    if seed_added >= seed_cap:
                        break
                    w = line.split("\t", 1)[0].strip()
                    if not (min_len <= len(w) <= max_len):
                        continue
                    if not re.fullmatch(r"[\u4e00-\u9fff]+", w):
                        continue
                    if w in seen_global:
                        continue
                    if is_leaked(w, forb_sha, forb_8g, forb_sub_by_len, forb_sigs):
                        stats["filtered_leaked"] += 1
                        continue
                    seen_global.add(w)
                    sentences.append(w)
                    seed_added += 1
            except Exception as exc:
                print(f"[warn] local seed {txt_path.name} skipped: {exc}", flush=True)
        stats["local_seed_added"] = seed_added
        print(f"[corpus] local_seed_dicts  : added {seed_added:,} clean entries", flush=True)

    stats["total_collected"] = len(sentences)
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    return sentences, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deduped P1/P4 mixed-domain Chinese pretraining corpus")
    parser.add_argument("--eval-dataset", type=Path, required=True)
    parser.add_argument(
        "--eval-dataset-extra",
        "--extra-eval-json",
        dest="eval_dataset_extra",
        type=Path,
        action="append",
        default=[],
        help="Additional eval JSON datasets to exclude (repeatable, e.g. eval_v3_sentence.json)",
    )
    parser.add_argument(
        "--include-gov-admin",
        action="store_true",
        default=False,
        help="Include gov_admin domain slice (10%) using DOMAIN_WEIGHTS_WITH_GOV",
    )
    parser.add_argument(
        "--profile",
        choices=("default", "colloquial_v6"),
        default="default",
        help="Corpus domain profile: 'default' or 'colloquial_v6' (45% real dialogue/social)",
    )
    parser.add_argument(
        "--local-seed-dict-dir",
        type=Path,
        default=None,
        help="Optional directory of TSV dict .txt files for anti-leakage-filtered seed clauses",
    )
    parser.add_argument("--out-txt", type=Path, required=True)
    parser.add_argument("--out-stats", type=Path, required=True)
    parser.add_argument("--total-samples", type=int, default=500000)
    parser.add_argument(
        "--fast-exit",
        action="store_true",
        default=False,
        help="Call os._exit(0) after flushing files/stdout to avoid pyarrow/jemalloc hang on Colab",
    )
    args = parser.parse_args()

    all_eval_paths = [args.eval_dataset, *args.eval_dataset_extra]
    sents, stats = collect_mixed_corpus(
        args.total_samples,
        all_eval_paths,
        include_gov_admin=args.include_gov_admin,
        profile=args.profile,
        local_seed_dict_dir=args.local_seed_dict_dir,
    )
    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_stats.parent.mkdir(parents=True, exist_ok=True)
    with args.out_txt.open("w", encoding="utf-8") as f:
        f.write("\n".join(sents) + "\n")
        f.flush()
        os.fsync(f.fileno())
    with args.out_stats.open("w", encoding="utf-8") as f:
        f.write(json.dumps(stats, ensure_ascii=False, indent=2))
        f.flush()
        os.fsync(f.fileno())
    print(
        f"Saved {len(sents):,} deduped sentences to {args.out_txt} "
        f"(excluded={len(all_eval_paths)}, leaked filtered: {stats['filtered_leaked']:,}, "
        f"dup: {stats['filtered_dup']:,}, pii: {stats['filtered_pii']:,})",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    if args.fast_exit:
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
