"""Xiaohe Shuangpin 410-syllable validator, encoder, and 14-key collision analyzer.

Loads and validates `contracts/xiaohe_syllable_table.json` and exposes exact
`Standard14` / `LowConflict14` mappings aligned with `rust-core`.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

XIAOHE_SYLLABLE_COUNT = 410
FULL_PINYIN_MAP_COUNT = 411

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XIAOHE_TABLE_PATH = REPO_ROOT / "contracts" / "xiaohe_syllable_table.json"

LAYOUT_STANDARD_14 = "Standard14"
LAYOUT_LOW_CONFLICT_14 = "LowConflict14"

# Exact key IDs (0..13) matching rust-core/crates/typeneo-core/src/xiaohe_table.rs
STANDARD_14_KEYS: tuple[tuple[str, int, str], ...] = (
    ("QW", 0, "qw"),
    ("ER", 1, "er"),
    ("TY", 2, "ty"),
    ("UI", 3, "ui"),
    ("OP", 4, "op"),
    ("AS", 5, "as"),
    ("DF", 6, "df"),
    ("GH", 7, "gh"),
    ("JK", 8, "jk"),
    ("L", 9, "l"),
    ("ZX", 10, "zx"),
    ("CV", 11, "cv"),
    ("BN", 12, "bn"),
    ("M", 13, "m"),
)

LOW_CONFLICT_14_KEYS: tuple[tuple[str, int, str], ...] = (
    ("QW", 0, "qw"),
    ("ER", 1, "er"),
    ("TY", 2, "ty"),
    ("UI", 3, "ui"),
    ("OP", 4, "op"),
    ("AS", 5, "as"),
    ("DG", 6, "dg"),
    ("FH", 7, "fh"),
    ("JK", 8, "jk"),
    ("L", 9, "l"),
    ("ZX", 10, "zx"),
    ("CV", 11, "cv"),
    ("BN", 12, "bn"),
    ("M", 13, "m"),
)

_TONE_MARK_MAP = {
    "ā": "a", "á": "a", "ǎ": "a", "à": "a",
    "ē": "e", "é": "e", "ě": "e", "è": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
    "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u",
    "ǖ": "ü", "ǘ": "ü", "ǚ": "ü", "ǜ": "ü",
    "ń": "n", "ň": "n", "ǹ": "n",
}


def get_layout_keys(layout_id: str) -> tuple[tuple[str, int, str], ...]:
    if layout_id == LAYOUT_STANDARD_14:
        return STANDARD_14_KEYS
    if layout_id == LAYOUT_LOW_CONFLICT_14:
        return LOW_CONFLICT_14_KEYS
    raise ValueError(f"Unsupported layout_id: {layout_id!r}")


def strip_pinyin_tone(syllable: str) -> str:
    """Normalize a full pinyin syllable by removing tone marks/digits and lowercasing."""
    s = syllable.strip().lower()
    while s and s[-1] in "12345":
        s = s[:-1]
    out_chars: list[str] = []
    for ch in s:
        if ch in _TONE_MARK_MAP:
            out_chars.append(_TONE_MARK_MAP[ch])
        else:
            out_chars.append(ch)
    normalized = unicodedata.normalize("NFC", "".join(out_chars))
    return normalized.replace("u:", "ü").replace("v", "ü") if normalized in ("nu:", "lu:", "nv", "lv", "nu:e", "lu:e", "nve", "lve") else normalized


@dataclass(frozen=True)
class XiaoheTable:
    raw_bytes: bytes
    sha256_hex: str
    sha256_bytes: bytes
    canonical_codes: tuple[str, ...]
    canonical_code_set: frozenset[str]
    code_to_display: dict[str, str]
    full_to_code: dict[str, str]
    ascii_aliases: dict[str, str]
    forbidden_errata: tuple[dict[str, str], ...]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_XIAOHE_TABLE_PATH) -> "XiaoheTable":
        p = Path(path)
        raw_bytes = p.read_bytes()
        data = json.loads(raw_bytes.decode("utf-8"))
        return cls.from_raw(raw_bytes, data)

    @classmethod
    def from_raw(cls, raw_bytes: bytes, data: Mapping[str, object]) -> "XiaoheTable":
        if data.get("syllable_count") != XIAOHE_SYLLABLE_COUNT:
            raise ValueError(
                f"Expected syllable_count={XIAOHE_SYLLABLE_COUNT}, got {data.get('syllable_count')!r}"
            )
        by_initial = data.get("canonical_syllables_by_initial")
        if not isinstance(by_initial, Mapping):
            raise ValueError("canonical_syllables_by_initial must be an object")

        codes_set: set[str] = set()
        for codes in by_initial.values():
            if not isinstance(codes, list):
                raise ValueError("canonical_syllables_by_initial values must be lists")
            for code in codes:
                if (
                    not isinstance(code, str)
                    or len(code) != 2
                    or not (code.isascii() and code.islower() and code.isalpha())
                ):
                    raise ValueError(f"Invalid canonical code: {code!r}")
                codes_set.add(code)

        if len(codes_set) != XIAOHE_SYLLABLE_COUNT:
            raise ValueError(
                f"Expected {XIAOHE_SYLLABLE_COUNT} unique canonical codes, got {len(codes_set)}"
            )

        code_to_display = data.get("code_to_display_pinyin")
        if not isinstance(code_to_display, Mapping) or len(code_to_display) != XIAOHE_SYLLABLE_COUNT:
            raise ValueError(
                f"Expected {XIAOHE_SYLLABLE_COUNT} code_to_display_pinyin entries"
            )
        for code in codes_set:
            if code not in code_to_display:
                raise ValueError(f"Missing display pinyin for canonical code {code!r}")

        full_to_code = data.get("full_pinyin_to_code")
        if not isinstance(full_to_code, Mapping) or len(full_to_code) != FULL_PINYIN_MAP_COUNT:
            raise ValueError(
                f"Expected {FULL_PINYIN_MAP_COUNT} full_pinyin_to_code entries, got {len(full_to_code) if isinstance(full_to_code, Mapping) else type(full_to_code)}"
            )
        for py, code in full_to_code.items():
            if code not in codes_set:
                raise ValueError(f"full_pinyin_to_code[{py!r}] = {code!r} is not canonical")

        ascii_aliases = data.get("ascii_pinyin_aliases")
        if not isinstance(ascii_aliases, Mapping):
            raise ValueError("ascii_pinyin_aliases must be an object")
        for alias, code in ascii_aliases.items():
            if code not in codes_set:
                raise ValueError(f"ascii_pinyin_aliases[{alias!r}] = {code!r} is not canonical")

        errata_raw = data.get("forbidden_errata_assert")
        if not isinstance(errata_raw, list) or not errata_raw:
            raise ValueError("forbidden_errata_assert must be a non-empty list")
        errata_tuple: list[dict[str, str]] = []
        for item in errata_raw:
            if not isinstance(item, Mapping):
                raise ValueError("Each forbidden_errata_assert entry must be an object")
            bad = str(item["bad_code"])
            word = str(item["word"])
            correct = str(item["correct_code"])
            if correct not in codes_set:
                raise ValueError(f"Errata correct_code {correct!r} for {word!r} is not canonical")
            # Confirm full pinyin of the corrected display maps back to correct_code (not bad_code)
            display_py = str(code_to_display[correct])
            if full_to_code.get(display_py) != correct:
                raise ValueError(
                    f"Errata mismatch for {word!r}: display {display_py!r} maps to {full_to_code.get(display_py)!r}, expected {correct!r}"
                )
            if bad == correct:
                raise ValueError(f"Errata bad_code equals correct_code for {word!r}: {bad!r}")
            errata_tuple.append({"bad_code": bad, "word": word, "correct_code": correct})

        digest = hashlib.sha256(raw_bytes).digest()
        canonical_codes = tuple(sorted(codes_set))
        return cls(
            raw_bytes=raw_bytes,
            sha256_hex=digest.hex(),
            sha256_bytes=digest,
            canonical_codes=canonical_codes,
            canonical_code_set=frozenset(canonical_codes),
            code_to_display={str(k): str(v) for k, v in code_to_display.items()},
            full_to_code={str(k): str(v) for k, v in full_to_code.items()},
            ascii_aliases={str(k): str(v) for k, v in ascii_aliases.items()},
            forbidden_errata=tuple(errata_tuple),
        )

    def is_valid_syllable(self, code: str) -> bool:
        return len(code) == 2 and code.lower() in self.canonical_code_set

    def syllable_id(self, code: str) -> int:
        """Return 1-based canonical syllable ID (1..410); raises KeyError if invalid."""
        lower = code.lower()
        if lower not in self.canonical_code_set:
            raise KeyError(f"Invalid Xiaohe syllable code: {code!r}")
        return self.canonical_codes.index(lower) + 1

    def full_pinyin_to_code(self, pinyin: str) -> str:
        """Convert a full pinyin syllable (with optional tone) to its 2-char Xiaohe code."""
        raw_lower = pinyin.strip().lower()
        while raw_lower and raw_lower[-1] in "12345":
            raw_lower = raw_lower[:-1]
        if raw_lower in self.full_to_code:
            return self.full_to_code[raw_lower]
        if raw_lower in self.ascii_aliases:
            return self.ascii_aliases[raw_lower]
        stripped = strip_pinyin_tone(pinyin)
        if stripped in self.full_to_code:
            return self.full_to_code[stripped]
        if stripped in self.ascii_aliases:
            return self.ascii_aliases[stripped]
        raise ValueError(f"Unknown full pinyin syllable: {pinyin!r}")

    def word_pinyin_to_xiaohe(self, pinyin_seq: Sequence[str] | str) -> str:
        """Convert full pinyin sequence (list or whitespace/apostrophe-separated str) to concatenated Xiaohe codes."""
        if isinstance(pinyin_seq, str):
            tokens = [t for t in pinyin_seq.replace("'", " ").split() if t]
        else:
            tokens = list(pinyin_seq)
        return "".join(self.full_pinyin_to_code(tok) for tok in tokens)

    def validate_lexicon_errata(self, word_to_codes: Mapping[str, Iterable[str]]) -> None:
        """Assert no lexicon word carries a forbidden errata code."""
        for err in self.forbidden_errata:
            word = err["word"]
            bad = err["bad_code"]
            correct = err["correct_code"]
            if word in word_to_codes:
                codes = list(word_to_codes[word])
                if bad in codes:
                    raise AssertionError(
                        f"Forbidden errata code {bad!r} found for {word!r}; expected {correct!r}"
                    )

    def convert_lexicon_to_xiaohe(
        self,
        entries: Sequence[tuple[str, Sequence[str] | str, float]],
    ) -> list[dict[str, object]]:
        """Convert `(word, full_pinyin, freq_ln)` entries to validated Xiaohe lexicon records."""
        out: list[dict[str, object]] = []
        word_codes_map: dict[str, list[str]] = defaultdict(list)
        for word, py, freq_ln in entries:
            if isinstance(py, str):
                tokens = [t for t in py.replace("'", " ").split() if t]
            else:
                tokens = list(py)
            codes = [self.full_pinyin_to_code(tok) for tok in tokens]
            for c in codes:
                if not self.is_valid_syllable(c):
                    raise ValueError(f"Encoded non-canonical syllable {c!r} for {word!r}")
            joined = "".join(codes)
            word_codes_map[word].append(joined)
            out.append(
                {
                    "word": word,
                    "full_pinyin": tokens,
                    "syllables": codes,
                    "code": joined,
                    "syllable_count": len(codes),
                    "base_log_prob_ln": float(freq_ln),
                }
            )
        self.validate_lexicon_errata(word_codes_map)
        return out

    def enumerate_valid_syllables_for_key_pair(
        self, layout_id: str, key1: str, key2: str
    ) -> list[str]:
        c1s = letters_for_key_id(layout_id, key1)
        c2s = letters_for_key_id(layout_id, key2)
        out: list[str] = []
        for c1 in c1s:
            for c2 in c2s:
                cand = f"{c1}{c2}"
                if cand in self.canonical_code_set:
                    out.append(cand)
        return out


def letters_for_key_id(layout_id: str, key_id: str) -> list[str]:
    upper = key_id.upper()
    for kid, _idx, letters in get_layout_keys(layout_id):
        if kid == upper:
            return list(letters)
    if len(key_id) == 1 and key_id.isascii() and key_id.isalpha():
        return [key_id.lower()]
    return []


def key_id_for_char(layout_id: str, ch: str) -> str | None:
    lower = ch.lower()
    for kid, _idx, letters in get_layout_keys(layout_id):
        if lower in letters:
            return kid
    return None


def key_index_for_char(layout_id: str, ch: str) -> int | None:
    lower = ch.lower()
    for _kid, idx, letters in get_layout_keys(layout_id):
        if lower in letters:
            return idx
    return None


def encode_14key_seq(layout_id: str, text: str) -> bytes | None:
    """Encode ASCII letters to bytes of 14-key IDs (0..13)."""
    out = bytearray()
    for ch in text:
        idx = key_index_for_char(layout_id, ch)
        if idx is None:
            return None
        out.append(idx)
    return bytes(out)


def encode_14key_ids(layout_id: str, code: str) -> tuple[str, ...]:
    """Encode ASCII letters to tuple of 14-key labels (e.g. ('DF', 'AS'))."""
    ids: list[str] = []
    for ch in code:
        kid = key_id_for_char(layout_id, ch)
        if kid is None:
            raise ValueError(f"Character {ch!r} cannot be mapped under layout {layout_id!r}")
        ids.append(kid)
    return tuple(ids)


def _analyze_layout_collisions(
    table: XiaoheTable,
    layout_id: str,
    syllable_weights: Mapping[str, float],
    words: Sequence[tuple[str, str, float]],
) -> dict[str, object]:
    # 1. Static 410-syllable key-pair collision table
    pair_to_syllables: dict[str, list[str]] = defaultdict(list)
    for code in table.canonical_codes:
        k1, k2 = encode_14key_ids(layout_id, code)
        pair_to_syllables[f"{k1} {k2}"].append(code)

    colliding_syl_pairs = {
        k: v for k, v in pair_to_syllables.items() if len(v) > 1
    }
    max_syl_group = max((len(v) for v in pair_to_syllables.values()), default=0)

    # 2. Token-weighted syllable ambiguity on identical corpus text
    total_tokens = sum(syllable_weights.values())
    weighted_ambiguity = 0.0
    weighted_collision_tokens = 0.0
    for code, w in syllable_weights.items():
        k1, k2 = encode_14key_ids(layout_id, code)
        group_size = len(pair_to_syllables[f"{k1} {k2}"])
        weighted_ambiguity += w * group_size
        if group_size > 1:
            weighted_collision_tokens += w

    # 3. Lexicon word-level collision groups
    seq_to_words: dict[str, list[str]] = defaultdict(list)
    for word, code, _weight in words:
        key_seq = " ".join(encode_14key_ids(layout_id, code))
        seq_to_words[key_seq].append(word)

    colliding_word_groups = {
        k: sorted(v) for k, v in seq_to_words.items() if len(v) > 1
    }
    colliding_word_count = sum(len(v) for v in colliding_word_groups.values())
    unique_word_keys = len(seq_to_words)

    return {
        "layout_id": layout_id,
        "canonical_syllable_count": len(table.canonical_codes),
        "unique_syllable_key_pairs": len(pair_to_syllables),
        "colliding_syllable_key_pairs": len(colliding_syl_pairs),
        "syllable_collision_pair_ratio": round(
            len(colliding_syl_pairs) / max(1, len(pair_to_syllables)), 6
        ),
        "avg_syllables_per_key_pair": round(
            len(table.canonical_codes) / max(1, len(pair_to_syllables)), 6
        ),
        "max_syllables_in_key_pair": max_syl_group,
        "corpus_syllable_tokens": total_tokens,
        "weighted_avg_syllable_ambiguity": round(
            weighted_ambiguity / max(1e-12, total_tokens), 6
        ),
        "weighted_syllable_collision_rate": round(
            weighted_collision_tokens / max(1e-12, total_tokens), 6
        ),
        "lexicon_word_count": len(words),
        "unique_word_key_seqs": unique_word_keys,
        "colliding_word_key_seqs": len(colliding_word_groups),
        "colliding_word_entries": colliding_word_count,
        "word_collision_rate": round(
            colliding_word_count / max(1, len(words)), 6
        ),
        "da_key_pair": " ".join(encode_14key_ids(layout_id, "da")),
        "fa_key_pair": " ".join(encode_14key_ids(layout_id, "fa")),
        "top_colliding_syllable_groups": sorted(
            (
                {"key_pair": k, "syllables": v, "count": len(v)}
                for k, v in colliding_syl_pairs.items()
            ),
            key=lambda x: (-int(x["count"]), str(x["key_pair"])),
        )[:20],
        "colliding_word_groups_sample": sorted(
            (
                {"key_seq": k, "words": v, "count": len(v)}
                for k, v in colliding_word_groups.items()
            ),
            key=lambda x: (-int(x["count"]), str(x["key_seq"])),
        )[:20],
    }


def build_collision_matrix(
    table: XiaoheTable,
    lexicon_entries: Sequence[Mapping[str, object]],
    corpus_texts_with_codes: Sequence[Sequence[str]] | None = None,
) -> dict[str, object]:
    """Compare Standard14 vs LowConflict14 on identical text and lexicon."""
    syllable_weights: Counter[str] = Counter()
    words: list[tuple[str, str, float]] = []
    for entry in lexicon_entries:
        word = str(entry["word"])
        code = str(entry["code"])
        weight = float(entry.get("corpus_count", 1.0))
        words.append((word, code, weight))
        syls = entry.get("syllables")
        if isinstance(syls, list):
            for s in syls:
                syllable_weights[str(s)] += weight
        else:
            for i in range(0, len(code), 2):
                syllable_weights[code[i : i + 2]] += weight

    if corpus_texts_with_codes:
        for seq in corpus_texts_with_codes:
            for s in seq:
                if table.is_valid_syllable(s):
                    syllable_weights[s.lower()] += 1.0

    std_stats = _analyze_layout_collisions(
        table, LAYOUT_STANDARD_14, syllable_weights, words
    )
    low_stats = _analyze_layout_collisions(
        table, LAYOUT_LOW_CONFLICT_14, syllable_weights, words
    )

    return {
        "xiaohe_syllable_count": len(table.canonical_codes),
        "xiaohe_table_sha256": table.sha256_hex,
        "layouts": {
            LAYOUT_STANDARD_14: std_stats,
            LAYOUT_LOW_CONFLICT_14: low_stats,
        },
        "delta_low_minus_std": {
            "unique_syllable_key_pairs": int(low_stats["unique_syllable_key_pairs"])
            - int(std_stats["unique_syllable_key_pairs"]),
            "colliding_syllable_key_pairs": int(low_stats["colliding_syllable_key_pairs"])
            - int(std_stats["colliding_syllable_key_pairs"]),
            "weighted_avg_syllable_ambiguity": round(
                float(low_stats["weighted_avg_syllable_ambiguity"])
                - float(std_stats["weighted_avg_syllable_ambiguity"]),
                6,
            ),
            "weighted_syllable_collision_rate": round(
                float(low_stats["weighted_syllable_collision_rate"])
                - float(std_stats["weighted_syllable_collision_rate"]),
                6,
            ),
            "colliding_word_entries": int(low_stats["colliding_word_entries"])
            - int(std_stats["colliding_word_entries"]),
            "word_collision_rate": round(
                float(low_stats["word_collision_rate"])
                - float(std_stats["word_collision_rate"]),
                6,
            ),
        },
    }
