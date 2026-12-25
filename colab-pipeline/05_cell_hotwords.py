"""Step 5 (A1-05): Zero-real-user-data curated cell dictionary & TNSHD1 compiler.

Strictly implements `TNSHD1` (header 112B, 32B sorted ASCII Xiaohe index records,
8-byte-aligned sections) per `contracts/binary_format_spec.md` §4 & C-5.

Also includes:
- C-5 bitmask merge helper (`source_flags` bitwise OR, `allowed_flows` bitwise AND so
  `CONTACTS` always stays `LOCAL_ONLY`)
- Zero-real-user-data PII validator (`assert_zero_real_user_data`)
- Curated public cell dictionary packs (tech/AI, medical, travel, finance)
- Incremental hotword delta compiler producing `TNSHD1` + manifest summary
- Synthetic-only personalization test generator (fake contacts/apps/user hotwords)
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from binary_compiler import (
    COMMON_HEADER_SIZE,
    FLOW_ALL,
    FLOW_LOCAL_DECODE,
    FORMAT_VERSION_V1,
    SOURCE_APPS,
    SOURCE_CONTACTS,
    SOURCE_EXT,
    SOURCE_USER,
    TNGM1_XXH3_SEED,
    _check_align8,
    _pad_align8,
    _pack_common_header,
    _parse_common_header,
    sha256_hex,
)
from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable
from xxh3 import xxh3_64_with_seed

MAGIC_TNSHD1 = "TNSHD1"
TNSHD1_HEADER_SIZE = 112
TNSHD1_INDEX_RECORD_SIZE = 32

# PII detectors to guard zero-real-user-data curated cell/hotword packs
_RE_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_RE_ID_CARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_RE_BANK_CARD = re.compile(r"(?<!\d)\d{16,19}(?!\d)")


@dataclass(frozen=True)
class TnshdEntry:
    word: str
    xiaohe_code: str
    freq_score_ln: float
    source_flags: int = SOURCE_EXT
    allowed_flows: int = FLOW_ALL


def compute_shard_id_hash(shard_name: str) -> int:
    return int(xxh3_64_with_seed(shard_name.encode("utf-8"), TNGM1_XXH3_SEED))


def merge_tnshd_entries(entries: Sequence[TnshdEntry]) -> list[TnshdEntry]:
    """Merge duplicate `(word, xiaohe_code)` entries using C-5 bitmask rules:
    `source_flags` = bitwise OR (union), `allowed_flows` = bitwise AND (intersection).
    Enforces that any entry carrying `SOURCE_CONTACTS` is restricted to `FLOW_LOCAL_DECODE`.
    """
    merged: dict[tuple[str, str], TnshdEntry] = {}
    for e in entries:
        key = (e.word, e.xiaohe_code)
        eff_flows = e.allowed_flows & FLOW_LOCAL_DECODE if (e.source_flags & SOURCE_CONTACTS) else e.allowed_flows
        prev = merged.get(key)
        if prev is None:
            merged[key] = TnshdEntry(
                word=e.word,
                xiaohe_code=e.xiaohe_code,
                freq_score_ln=float(e.freq_score_ln),
                source_flags=int(e.source_flags),
                allowed_flows=int(eff_flows),
            )
        else:
            new_src = prev.source_flags | int(e.source_flags)
            new_flows = prev.allowed_flows & int(eff_flows)
            if new_src & SOURCE_CONTACTS:
                new_flows &= FLOW_LOCAL_DECODE
            merged[key] = TnshdEntry(
                word=e.word,
                xiaohe_code=e.xiaohe_code,
                freq_score_ln=max(prev.freq_score_ln, float(e.freq_score_ln)),
                source_flags=new_src,
                allowed_flows=new_flows,
            )
    return list(merged.values())


def assert_zero_real_user_data(entries: Sequence[TnshdEntry]) -> None:
    """Reject obvious PII patterns so real user data never enters curated cell shards."""
    for e in entries:
        if _RE_PHONE.search(e.word):
            raise ValueError(f"Potential phone number in curated shard entry: {e.word!r}")
        if _RE_EMAIL.search(e.word):
            raise ValueError(f"Potential email address in curated shard entry: {e.word!r}")
        if _RE_ID_CARD.search(e.word):
            raise ValueError(f"Potential ID card number in curated shard entry: {e.word!r}")
        if _RE_BANK_CARD.search(e.word):
            raise ValueError(f"Potential bank card number in curated shard entry: {e.word!r}")


def _validate_xiaohe_codes(table: XiaoheTable, entries: Sequence[TnshdEntry]) -> None:
    errata_map: dict[str, list[str]] = {}
    for e in entries:
        code = e.xiaohe_code
        if not code or len(code) % 2 != 0 or not (code.isascii() and code.islower() and code.isalpha()):
            raise ValueError(f"Invalid Xiaohe code {code!r} for word {e.word!r}")
        syls = [code[i : i + 2] for i in range(0, len(code), 2)]
        for s in syls:
            if s not in table.canonical_code_set:
                raise ValueError(f"Non-canonical Xiaohe syllable {s!r} in {code!r} for word {e.word!r}")
        errata_map[e.word] = syls
    table.validate_lexicon_errata(errata_map)


def compile_tnshd1(
    table: XiaoheTable,
    entries: Sequence[TnshdEntry],
    *,
    shard_id_hash: int,
    default_source_flags: int = SOURCE_EXT,
    default_allowed_flows: int = FLOW_ALL,
    enforce_zero_pii: bool = True,
) -> bytes:
    """Compile a spec-compliant little-endian 8-byte-aligned `TNSHD1` overlay shard."""
    if enforce_zero_pii:
        assert_zero_real_user_data(entries)
    merged = merge_tnshd_entries(entries)
    _validate_xiaohe_codes(table, merged)

    # Sort ascending by ASCII Xiaohe code bytes, tie-break by descending score then UTF-8 word
    merged.sort(key=lambda e: (e.xiaohe_code.encode("ascii"), -e.freq_score_ln, e.word.encode("utf-8")))

    payload = bytearray()
    string_pool = bytearray()

    index_offset = TNSHD1_HEADER_SIZE + len(payload)
    for e in merged:
        code_b = e.xiaohe_code.encode("ascii")
        word_b = e.word.encode("utf-8")
        if len(code_b) > 0xFFFF or len(word_b) > 0xFFFF:
            raise ValueError(f"Entry exceeds u16 length limit: {e.word!r}")
        code_off = len(string_pool)
        string_pool.extend(code_b)
        word_off = len(string_pool)
        string_pool.extend(word_b)
        payload.extend(
            struct.pack(
                "<IHHIHHfIII",
                code_off,
                len(code_b),
                0,  # reserved0
                word_off,
                len(word_b),
                0,  # reserved1
                float(e.freq_score_ln),
                int(e.source_flags),
                int(e.allowed_flows),
                0,  # reserved2
            )
        )
    _pad_align8(payload)

    string_pool_offset = TNSHD1_HEADER_SIZE + len(payload)
    payload.extend(string_pool)
    _pad_align8(payload)

    eff_default_flows = (
        default_allowed_flows & FLOW_LOCAL_DECODE
        if (default_source_flags & SOURCE_CONTACTS)
        else default_allowed_flows
    )

    common = _pack_common_header(
        MAGIC_TNSHD1,
        TNSHD1_HEADER_SIZE,
        0,
        len(payload),
        table.sha256_bytes,
    )
    ext = struct.pack(
        "<QIIIIQQQ",
        int(shard_id_hash) & 0xFFFF_FFFF_FFFF_FFFF,
        int(default_source_flags),
        int(eff_default_flows),
        len(merged),
        0,  # reserved0
        index_offset,
        string_pool_offset,
        0,  # reserved1
    )
    header = common + ext
    assert len(header) == TNSHD1_HEADER_SIZE
    return header + bytes(payload)


def parse_tnshd1(buf: bytes) -> dict[str, object]:
    """Parse and validate a `TNSHD1` overlay shard blob."""
    common = _parse_common_header(buf, MAGIC_TNSHD1, TNSHD1_HEADER_SIZE, 0x00)
    (
        shard_id_hash,
        default_source_flags,
        default_allowed_flows,
        entry_count,
        reserved0,
        index_offset,
        string_pool_offset,
        reserved1,
    ) = struct.unpack_from("<QIIIIQQQ", buf, COMMON_HEADER_SIZE)

    if reserved0 != 0 or reserved1 != 0:
        raise ValueError("TNSHD1 reserved header fields must be 0")
    _check_align8(index_offset, "trie_or_sorted_index_offset")
    _check_align8(string_pool_offset, "string_pool_offset")

    pool = buf[string_pool_offset:]
    entries: list[dict[str, object]] = []
    prev_code = b""
    for i in range(entry_count):
        (
            code_off,
            code_len,
            res0,
            word_off,
            word_len,
            res1,
            freq_ln,
            src_flags,
            allow_flows,
            res2,
        ) = struct.unpack_from("<IHHIHHfIII", buf, index_offset + i * TNSHD1_INDEX_RECORD_SIZE)
        if res0 != 0 or res1 != 0 or res2 != 0:
            raise ValueError("TNSHD1 index record reserved fields must be 0")
        if code_len % 2 != 0:
            raise ValueError(f"TNSHD1 code_len must be even, got {code_len}")
        code_b = pool[code_off : code_off + code_len]
        if i > 0 and code_b < prev_code:
            raise ValueError("TNSHD1 index records are not sorted by Xiaohe code")
        prev_code = code_b
        word = pool[word_off : word_off + word_len].decode("utf-8")
        entries.append(
            {
                "xiaohe_code": code_b.decode("ascii"),
                "word": word,
                "freq_score_ln": float(freq_ln),
                "source_flags": int(src_flags),
                "allowed_flows": int(allow_flows),
            }
        )

    return {
        "common": common,
        "shard_id_hash": int(shard_id_hash),
        "default_source_flags": int(default_source_flags),
        "default_allowed_flows": int(default_allowed_flows),
        "entry_count": int(entry_count),
        "entries": entries,
        "offsets": {
            "trie_or_sorted_index_offset": int(index_offset),
            "string_pool_offset": int(string_pool_offset),
        },
    }


def lookup_tnshd1(
    parsed: Mapping[str, object],
    xiaohe_code: str,
    *,
    readable_source_mask: int = 0xFFFFFFFF,
    required_flow_mask: int = FLOW_LOCAL_DECODE,
) -> list[dict[str, object]]:
    """Binary-search lookup against parsed `TNSHD1` enforcing source & flow masks."""
    entries: Sequence[dict[str, object]] = parsed["entries"]  # type: ignore[assignment]
    if not entries:
        return []
    lo, hi = 0, len(entries) - 1
    first = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        cur = str(entries[mid]["xiaohe_code"])
        if cur == xiaohe_code:
            first = mid
            hi = mid - 1
        elif cur < xiaohe_code:
            lo = mid + 1
        else:
            hi = mid - 1
    if first == -1:
        return []

    hits: list[dict[str, object]] = []
    i = first
    while i < len(entries) and str(entries[i]["xiaohe_code"]) == xiaohe_code:
        e = entries[i]
        if (int(e["source_flags"]) & readable_source_mask) and (
            (int(e["allowed_flows"]) & required_flow_mask) == required_flow_mask
        ):
            hits.append(dict(e))
        i += 1
    return hits


# ==================== Curated Public Cell Packs ====================

CURATED_CELL_PACKS: dict[str, tuple[tuple[str, tuple[str, ...], float], ...]] = {
    "tech_ai": (
        ("深度学习", ("shen", "du", "xue", "xi"), 1.25),
        ("机器学习", ("ji", "qi", "xue", "xi"), 1.20),
        ("大语言模型", ("da", "yu", "yan", "mo", "xing"), 1.35),
        ("语音识别", ("yu", "yin", "shi", "bie"), 1.15),
        ("知识图谱", ("zhi", "shi", "tu", "pu"), 1.05),
        ("边缘计算", ("bian", "yuan", "ji", "suan"), 1.00),
        ("量化推理", ("liang", "hua", "tui", "li"), 1.10),
        ("神经精排", ("shen", "jing", "jing", "pai"), 1.20),
        ("输入法", ("shu", "ru", "fa"), 1.30),
        ("双拼方案", ("shuang", "pin", "fang", "an"), 1.10),
    ),
    "medical": (
        ("心血管", ("xin", "xue", "guan"), 1.10),
        ("核磁共振", ("he", "ci", "gong", "zhen"), 1.05),
        ("体检报告", ("ti", "jian", "bao", "gao"), 1.00),
        ("抗生素", ("kang", "sheng", "su"), 0.95),
    ),
    "travel": (
        ("登机牌", ("deng", "ji", "pai"), 1.05),
        ("高铁站", ("gao", "tie", "zhan"), 1.15),
        ("行李托运", ("xing", "li", "tuo", "yun"), 0.95),
        ("民宿预订", ("min", "su", "yu", "ding"), 0.90),
    ),
    "finance": (
        ("汇率换算", ("hui", "lv", "huan", "suan"), 1.00),
        ("季度财报", ("ji", "du", "cai", "bao"), 1.05),
        ("风险评估", ("feng", "xian", "ping", "gu"), 1.00),
        ("现金流", ("xian", "jin", "liu"), 1.10),
    ),
}


def build_curated_cell_entries(
    table: XiaoheTable,
    pack_name: str,
) -> list[TnshdEntry]:
    if pack_name not in CURATED_CELL_PACKS:
        raise ValueError(f"Unknown curated cell pack: {pack_name!r}")
    out: list[TnshdEntry] = []
    for word, pinyin_toks, score_ln in CURATED_CELL_PACKS[pack_name]:
        code = table.word_pinyin_to_xiaohe(pinyin_toks)
        out.append(
            TnshdEntry(
                word=word,
                xiaohe_code=code,
                freq_score_ln=score_ln,
                source_flags=SOURCE_EXT,
                allowed_flows=FLOW_ALL,
            )
        )
    assert_zero_real_user_data(out)
    return out


def compile_incremental_hotword_shard(
    table: XiaoheTable,
    *,
    shard_name: str,
    base_entries: Sequence[TnshdEntry],
    delta_entries: Sequence[TnshdEntry],
    out_path: Path | None = None,
) -> tuple[bytes, dict[str, object]]:
    """Compile an incremental cell/hotword `TNSHD1` shard combining base + delta entries."""
    combined = merge_tnshd_entries(list(base_entries) + list(delta_entries))
    shard_id_hash = compute_shard_id_hash(shard_name)
    blob = compile_tnshd1(
        table,
        combined,
        shard_id_hash=shard_id_hash,
        default_source_flags=SOURCE_EXT,
        default_allowed_flows=FLOW_ALL,
        enforce_zero_pii=True,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(blob)

    manifest_entry = {
        "magic": MAGIC_TNSHD1,
        "format_version": FORMAT_VERSION_V1,
        "shard_name": shard_name,
        "shard_id_hash": f"0x{shard_id_hash:016x}",
        "entry_count": len(combined),
        "size_bytes_trend_only": len(blob),
        "sha256": sha256_hex(blob),
        "zero_real_user_data": True,
        "file": str(out_path) if out_path is not None else f"{shard_name}.tnshd1",
    }
    return blob, manifest_entry


# ==================== Synthetic-Only Personalization Test Generator ====================


def generate_synthetic_personalization_suite(
    table: XiaoheTable,
) -> dict[str, object]:
    """Generate strictly synthetic personalization test fixtures (zero real user data)."""
    fake_contacts = [
        ("陈明轩", ("chen", "ming", "xuan"), 1.6),
        ("林子墨", ("lin", "zi", "mo"), 1.4),
        ("周予安", ("zhou", "yu", "an"), 1.3),
    ]
    fake_apps = [
        ("星图笔记", ("xing", "tu", "bi", "ji"), 1.1),
        ("云舟日历", ("yun", "zhou", "ri", "li"), 1.0),
    ]
    fake_user_words = [
        ("量化部署", ("liang", "hua", "bu", "shu"), 1.2),
        ("小河测试", ("xiao", "he", "ce", "shi"), 0.9),
    ]

    contact_entries = [
        TnshdEntry(
            word=w,
            xiaohe_code=table.word_pinyin_to_xiaohe(py),
            freq_score_ln=sc,
            source_flags=SOURCE_CONTACTS,
            allowed_flows=FLOW_LOCAL_DECODE,  # CONTACTS must stay LOCAL_ONLY
        )
        for w, py, sc in fake_contacts
    ]
    app_entries = [
        TnshdEntry(
            word=w,
            xiaohe_code=table.word_pinyin_to_xiaohe(py),
            freq_score_ln=sc,
            source_flags=SOURCE_APPS,
            allowed_flows=FLOW_ALL,
        )
        for w, py, sc in fake_apps
    ]
    user_entries = [
        TnshdEntry(
            word=w,
            xiaohe_code=table.word_pinyin_to_xiaohe(py),
            freq_score_ln=sc,
            source_flags=SOURCE_USER,
            allowed_flows=FLOW_LOCAL_DECODE,
        )
        for w, py, sc in fake_user_words
    ]
    all_entries = contact_entries + app_entries + user_entries
    assert_zero_real_user_data(all_entries)

    return {
        "synthetic_only": True,
        "contains_real_user_data": False,
        "entries": [
            {
                "word": e.word,
                "xiaohe_code": e.xiaohe_code,
                "freq_score_ln": e.freq_score_ln,
                "source_flags": e.source_flags,
                "allowed_flows": e.allowed_flows,
            }
            for e in all_entries
        ],
        "expected_local_only_words": [e.word for e in contact_entries + user_entries],
        "expected_cloud_allowed_words": [e.word for e in app_entries],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile curated cell/hotword TNSHD1 shard")
    parser.add_argument("--pack", choices=tuple(CURATED_CELL_PACKS.keys()), default="tech_ai")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--xiaohe-table", type=Path, default=DEFAULT_XIAOHE_TABLE_PATH)
    args = parser.parse_args()

    table = XiaoheTable.load(args.xiaohe_table)
    base = build_curated_cell_entries(table, args.pack)
    _blob, info = compile_incremental_hotword_shard(
        table,
        shard_name=f"cell_{args.pack}_v1",
        base_entries=base,
        delta_entries=[],
        out_path=args.out,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
