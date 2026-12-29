#!/usr/bin/env python3
"""Privacy-safe personal typing corpus extractor for TypeNeo `UserDictSnapshot`.

Reads a device-exported `user_dict.json` (`UserDictSnapshot`) and emits a strictly
sanitized, frequency-capped CJK-only JSON corpus suitable for blending into M1
`lm.tngm1` construction WITHOUT exposing contacts, local-only entries, digits,
ASCII, emails, phone numbers, IDs, or non-CJK text.

Privacy contract:
- Drops ANY entry with `(source_flags & 0x04) != 0` (`SOURCE_CONTACTS`).
- Drops ANY entry with `(allowed_flows & 0x02) == 0` (local-only restricted entries;
  requires `FLOW_OFFLINE_ASR_HOTWORD`).
- Unigrams must match `^[\\u4e00-\\u9fff]{2,12}$`.
- Bigrams split on `\\t`, `|`, or whitespace into exactly 2 parts, where BOTH `w1`
  and `w2` match `^[\\u4e00-\\u9fff]{1,8}$` and `len(w1) + len(w2) >= 2`.
- Per-entry counts are capped at `--max-freq-cap` (default 15).
- NEVER prints raw personal words to stdout or stderr; logs aggregate counts only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Mapping

SOURCE_CONTACTS = 0x04
FLOW_OFFLINE_ASR_HOTWORD = 0x02

UNIGRAM_CJK_RE = re.compile(r"^[\u4e00-\u9fff]{2,12}$")
BIGRAM_PART_CJK_RE = re.compile(r"^[\u4e00-\u9fff]{1,8}$")
BIGRAM_SPLIT_RE = re.compile(r"[\t|\s\u2192]+")


def _parse_flag_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip(), 0)
    except (TypeError, ValueError):
        return None


def _extract_entry_count(entry: Mapping[str, object], max_freq_cap: int) -> int:
    raw_freq = entry.get("freq", 0)
    try:
        cnt = int(raw_freq)
    except (TypeError, ValueError):
        return 0
    if cnt <= 0:
        return 0
    return min(cnt, max_freq_cap)


def extract_personal_corpus(
    snapshot: Mapping[str, object],
    *,
    max_freq_cap: int = 15,
) -> tuple[dict[str, object], dict[str, int]]:
    """Filter a `UserDictSnapshot` mapping into a sanitized CJK-only corpus dict.

    Returns `(corpus_payload, aggregate_stats)`. Raw personal words are never logged.
    """
    if max_freq_cap < 1:
        raise ValueError(f"max_freq_cap must be >= 1, got {max_freq_cap}")

    stats: dict[str, int] = {
        "n_unigrams": 0,
        "n_bigrams": 0,
        "n_sentences": 0,
        "n_dropped_contacts": 0,
        "n_dropped_local_only": 0,
        "n_dropped_non_cjk": 0,
        "n_dropped_empty_freq": 0,
    }

    uni_counts: dict[str, int] = {}
    bi_counts: dict[tuple[str, str], int] = {}

    raw_unigrams = snapshot.get("unigrams", [])
    if isinstance(raw_unigrams, list):
        for entry in raw_unigrams:
            if not isinstance(entry, Mapping):
                stats["n_dropped_non_cjk"] += 1
                continue
            source_flags = _parse_flag_int(entry.get("source_flags", 0))
            allowed_flows = _parse_flag_int(entry.get("allowed_flows", 0))
            if source_flags is None or allowed_flows is None:
                stats["n_dropped_non_cjk"] += 1
                continue
            if (source_flags & SOURCE_CONTACTS) != 0:
                stats["n_dropped_contacts"] += 1
                continue
            if (allowed_flows & FLOW_OFFLINE_ASR_HOTWORD) == 0:
                stats["n_dropped_local_only"] += 1
                continue
            word = str(entry.get("key", "")).strip()
            if not UNIGRAM_CJK_RE.match(word):
                stats["n_dropped_non_cjk"] += 1
                continue
            cnt = _extract_entry_count(entry, max_freq_cap)
            if cnt <= 0:
                stats["n_dropped_empty_freq"] += 1
                continue
            uni_counts[word] = min(max_freq_cap, uni_counts.get(word, 0) + cnt)

    raw_bigrams = snapshot.get("bigrams", [])
    if isinstance(raw_bigrams, list):
        for entry in raw_bigrams:
            if not isinstance(entry, Mapping):
                stats["n_dropped_non_cjk"] += 1
                continue
            source_flags = _parse_flag_int(entry.get("source_flags", 0))
            allowed_flows = _parse_flag_int(entry.get("allowed_flows", 0))
            if source_flags is None or allowed_flows is None:
                stats["n_dropped_non_cjk"] += 1
                continue
            if (source_flags & SOURCE_CONTACTS) != 0:
                stats["n_dropped_contacts"] += 1
                continue
            if (allowed_flows & FLOW_OFFLINE_ASR_HOTWORD) == 0:
                stats["n_dropped_local_only"] += 1
                continue
            raw_key = str(entry.get("key", "")).strip()
            parts = [p for p in BIGRAM_SPLIT_RE.split(raw_key) if p]
            if (
                len(parts) != 2
                or not BIGRAM_PART_CJK_RE.match(parts[0])
                or not BIGRAM_PART_CJK_RE.match(parts[1])
                or (len(parts[0]) + len(parts[1])) < 2
            ):
                stats["n_dropped_non_cjk"] += 1
                continue
            cnt = _extract_entry_count(entry, max_freq_cap)
            if cnt <= 0:
                stats["n_dropped_empty_freq"] += 1
                continue
            pair = (parts[0], parts[1])
            bi_counts[pair] = min(max_freq_cap, bi_counts.get(pair, 0) + cnt)

    unigrams_out = [
        {"word": w, "count": uni_counts[w]}
        for w in sorted(uni_counts.keys())
    ]
    bigrams_out = [
        {"w1": w1, "w2": w2, "count": bi_counts[(w1, w2)]}
        for w1, w2 in sorted(bi_counts.keys())
    ]

    seen_sents: set[str] = set()
    sentences: list[str] = []
    for item in bigrams_out:
        s = f"{item['w1']}{item['w2']}"
        if s not in seen_sents:
            seen_sents.add(s)
            sentences.append(s)
    for item in unigrams_out:
        s = str(item["word"])
        if s not in seen_sents:
            seen_sents.add(s)
            sentences.append(s)

    stats["n_unigrams"] = len(unigrams_out)
    stats["n_bigrams"] = len(bigrams_out)
    stats["n_sentences"] = len(sentences)

    payload: dict[str, object] = {
        "schema_version": 1,
        "max_freq_cap": int(max_freq_cap),
        "unigrams": unigrams_out,
        "bigrams": bigrams_out,
        "sentences": sentences,
    }
    return payload, stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract a privacy-safe, CJK-only, capped personal corpus from UserDictSnapshot JSON"
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to user_dict.json")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output personal_clean_corpus.json path")
    parser.add_argument("--max-freq-cap", type=int, default=15, help="Per-entry frequency cap (default: 15)")
    args = parser.parse_args()

    snapshot = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(snapshot, Mapping):
        raise ValueError("Expected top-level JSON object for UserDictSnapshot")

    payload, stats = extract_personal_corpus(snapshot, max_freq_cap=args.max_freq_cap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Aggregate-only output: NEVER print any raw personal text!
    print(json.dumps(stats, ensure_ascii=True, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
