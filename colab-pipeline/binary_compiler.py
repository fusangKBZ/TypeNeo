"""Spec-compliant little-endian 8-byte-aligned binary asset compiler (C-5c v1).

Implements exact writers and readers for:
- `TNDAT1` (header 144B, 16B posting_index, 24B word_entry, UTF-8 pool, unk_word_id=0)
- `TNGM1`  (header 216B, XXH3-64 seed 0x544E_474D_3030_3031, sentinel remap,
            f32_ln/q16_ln/q8_ln/f32_log10/q16_log10/q8_log10 with LN_10 conversion)
- `TNENW1` (header 120B, dual Standard14/LowConflict14 16B index records + posting_ids + 20B entries)
- `asset_manifest.json` validated against `contracts/asset_manifest.schema.json` (Draft 2020-12)
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

try:
    from .xiaohe_encoder import (
        LAYOUT_LOW_CONFLICT_14,
        LAYOUT_STANDARD_14,
        XiaoheTable,
        encode_14key_seq,
    )
    from .xxh3 import xxh3_64_with_seed
except ImportError:
    from xiaohe_encoder import (
        LAYOUT_LOW_CONFLICT_14,
        LAYOUT_STANDARD_14,
        XiaoheTable,
        encode_14key_seq,
    )
    from xxh3 import xxh3_64_with_seed

FORMAT_VERSION_V1 = 1
COMMON_HEADER_SIZE = 64
TNDAT1_HEADER_SIZE = 144
TNGM1_HEADER_SIZE = 216
TNENW1_HEADER_SIZE = 120

TNDAT1_POSTING_INDEX_SIZE = 16
TNDAT1_WORD_ENTRY_SIZE = 24
TNGM1_NGRAM_RECORD_SIZE = 16
TNENW1_INDEX_RECORD_SIZE = 16
TNENW1_ENTRY_RECORD_SIZE = 20

MAGIC_TNDAT1 = "TNDAT1"
MAGIC_TNGM1 = "TNGM1"
MAGIC_TNENW1 = "TNENW1"

TNGM1_XXH3_SEED = 0x544E_474D_3030_3031
TNGM1_EMPTY_SENTINEL = 0xFFFF_FFFF_FFFF_FFFF
TNGM1_REMAPPED_KEY = 0xFFFF_FFFF_FFFF_FFFE
LN_10 = 2.302585092994046

QUANT_MODE_TO_ID: dict[str, int] = {
    "f32_ln": 0,
    "q16_ln": 1,
    "q8_ln": 2,
    "f32_log10": 3,
    "q16_log10": 4,
    "q8_log10": 5,
}
ID_TO_QUANT_MODE: dict[int, str] = {v: k for k, v in QUANT_MODE_TO_ID.items()}

SOURCE_CORE = 1 << 0
SOURCE_EXT = 1 << 1
SOURCE_CONTACTS = 1 << 2
SOURCE_APPS = 1 << 3
SOURCE_USER = 1 << 4

FLOW_LOCAL_DECODE = 1 << 0
FLOW_OFFLINE_ASR_HOTWORD = 1 << 1
FLOW_CLOUD_ASR_HOTWORD = 1 << 2
FLOW_SYSTEM_ASR_HOTWORD = 1 << 3
FLOW_ALL = 0x0F

UNK_WORD_ID = 0
BOS_WORD_ID = 1
EOS_WORD_ID = 2

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_SCHEMA_PATH = REPO_ROOT / "contracts" / "asset_manifest.schema.json"

DEFAULT_SCORING_REFERENCE: dict[str, object] = {
    "log_base": "ln",
    "log10_to_ln_factor": LN_10,
    "alpha_touch": 1.0,
    "beta_ngram": 1.0,
    "gamma_neural": 0.0,
    "user_unigram_scale_a": 0.25,
    "user_unigram_per_syl_cap_u_max": 0.7,
    "user_long_word_bonus_ge3": 0.35,
    "user_long_word_bonus_requires_learned": True,
    "user_bigram_scale_b": 0.45,
    "user_bigram_sentence_cap_b_max": 2.5,
    "penalty_scale_c": 0.6,
    "penalty_cap_p_max": 3.0,
    "ext_bonus_sentence_cap": 1.2,
    "unseen_bonus_value": 0.0,
}

DEFAULT_PRECISION_CONTRACT: dict[str, object] = {
    "same_quantized_cross_end_max_abs_err": 1e-5,
    "report_float_to_quant_loss_separately": True,
}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pad_align8(buf: bytearray) -> None:
    rem = len(buf) & 7
    if rem:
        buf.extend(b"\x00" * (8 - rem))


def _check_align8(off: int, label: str) -> None:
    if off % 8 != 0:
        raise ValueError(f"{label} offset {off} is not 8-byte aligned")


def _write_magic(magic: str) -> bytes:
    raw = magic.encode("ascii")
    if len(raw) > 6:
        raise ValueError(f"Magic too long: {magic!r}")
    return raw.ljust(6, b"\x00")


def _strip_magic(raw: bytes) -> str:
    end = raw.find(b"\x00")
    if end != -1:
        raw = raw[:end]
    return raw.decode("ascii")


def _pack_common_header(
    magic: str,
    header_size: int,
    flags: int,
    payload_size: int,
    xiaohe_table_sha256: bytes,
) -> bytes:
    if len(xiaohe_table_sha256) != 32:
        raise ValueError("xiaohe_table_sha256 must be exactly 32 bytes")
    if header_size % 8 != 0:
        raise ValueError(f"header_size {header_size} must be 8-byte aligned")
    header = struct.pack(
        "<6sHIIQ32s8s",
        _write_magic(magic),
        FORMAT_VERSION_V1,
        header_size,
        flags,
        payload_size,
        xiaohe_table_sha256,
        b"\x00" * 8,
    )
    assert len(header) == COMMON_HEADER_SIZE
    return header


def _parse_common_header(
    buf: bytes,
    expected_magic: str,
    expected_header_size: int,
    allowed_flags_mask: int,
) -> dict[str, object]:
    if len(buf) < COMMON_HEADER_SIZE:
        raise ValueError(f"Buffer truncated: {len(buf)} < {COMMON_HEADER_SIZE}")
    magic_raw, version, header_size, flags, payload_size, table_sha, reserved = struct.unpack_from(
        "<6sHIIQ32s8s", buf, 0
    )
    magic = _strip_magic(magic_raw)
    if magic != expected_magic:
        raise ValueError(f"Invalid magic: expected {expected_magic!r}, got {magic!r}")
    if version != FORMAT_VERSION_V1:
        raise ValueError(f"Unsupported format_version: {version}")
    if header_size != expected_header_size:
        raise ValueError(
            f"Invalid header_size: expected {expected_header_size}, got {header_size}"
        )
    if flags & ~allowed_flags_mask:
        raise ValueError(f"Unknown flags: {flags:#x}")
    if reserved != b"\x00" * 8:
        raise ValueError("reserved_common must be all zero bytes")
    if header_size + payload_size != len(buf):
        raise ValueError(
            f"Size mismatch: header_size({header_size}) + payload_size({payload_size}) != file_len({len(buf)})"
        )
    return {
        "magic": magic,
        "format_version": version,
        "header_size": header_size,
        "flags": flags,
        "payload_size": payload_size,
        "xiaohe_table_sha256": table_sha,
    }


def remap_sentinel_key(raw_key: int) -> int:
    raw_key &= 0xFFFF_FFFF_FFFF_FFFF
    return TNGM1_REMAPPED_KEY if raw_key == TNGM1_EMPTY_SENTINEL else raw_key


def pack_bigram_key(w1: int, w2: int) -> int:
    raw = (w1 & 0xFFFF_FFFF) | ((w2 & 0xFFFF_FFFF) << 32)
    return remap_sentinel_key(raw)


def unpack_bigram_key(key: int) -> tuple[int, int]:
    """Inverse of `pack_bigram_key(w1, w2)`: low 32 bits = w1 (prev), high 32 bits = w2 (cur)."""
    return int(key & 0xFFFF_FFFF), int((key >> 32) & 0xFFFF_FFFF)


def hash_ngram_key(word_ids: Sequence[int]) -> int:
    """Deterministic key encoding matching binary_format_spec.md §3.3."""
    if len(word_ids) == 2:
        return pack_bigram_key(int(word_ids[0]), int(word_ids[1]))
    if 3 <= len(word_ids) <= 5:
        raw = struct.pack(f"<{len(word_ids)}I", *[int(w) & 0xFFFF_FFFF for w in word_ids])
        return remap_sentinel_key(xxh3_64_with_seed(raw, TNGM1_XXH3_SEED))
    raise ValueError(f"hash_ngram_key expects 2..5 word IDs, got {len(word_ids)}")


# ==================== Double-Array Trie Builder ====================

def build_double_array_trie(keys_to_posting_idx: Mapping[bytes, int]) -> tuple[list[int], list[int]]:
    """Build a compact Double-Array Trie over ASCII Xiaohe byte keys.

    Terminal transitions use `term_byte = 0x00` leading to a leaf node with
    negative `base = -(posting_idx + 1)` and `check = parent_node`.
    """
    # Build pointer trie first. Node dicts map byte -> child_node_id; terminal stored at key -1.
    children: list[dict[int, int]] = [{}]
    for key, posting_idx in sorted(keys_to_posting_idx.items()):
        if not key:
            raise ValueError("Trie key must be non-empty")
        if any(b == 0 for b in key):
            raise ValueError(f"Trie key must not contain NUL byte: {key!r}")
        node = 0
        for b in key:
            nxt = children[node].get(b)
            if nxt is None:
                nxt = len(children)
                children.append({})
                children[node][b] = nxt
            node = nxt
        children[node][0] = -(posting_idx + 1)  # sentinel value stored directly as base

    # Allocate base/check arrays using Darts sliding next_check_pos heuristic
    base: list[int] = [0]
    check: list[int] = [-1]
    used_bases: set[int] = set()
    max_used = 0

    def ensure_capacity(max_idx: int) -> None:
        if max_idx >= len(base):
            new_len = max(len(base) * 2, max_idx + 1)
            extend = new_len - len(base)
            base.extend([0] * extend)
            check.extend([-1] * extend)

    # BFS placement from root (trie_node=0 -> dat_node=0)
    # Two-tier Darts sliding next_check_pos hints (terminal 0 vs ASCII alpha >= 97)
    queue: list[tuple[int, int]] = [(0, 0)]
    ncp_term = 1
    ncp_alpha = 98
    head = 0
    while head < len(queue):
        trie_node, dat_node = queue[head]
        head += 1
        edge_map = children[trie_node]
        if not edge_map:
            continue
        labels = sorted(edge_map.keys())
        first_label = labels[0]
        is_term = first_label == 0
        if is_term:
            search_start = ncp_term
            started_at_hint = True
        else:
            started_at_hint = first_label + 1 <= ncp_alpha
            search_start = ncp_alpha if started_at_hint else first_label + 1
        pos = search_start - 1
        nonzero_num = 0
        first_empty_seen = False
        check_len = len(check)
        while True:
            pos += 1
            if pos < check_len and check[pos] != -1:
                nonzero_num += 1
                continue
            if not first_empty_seen:
                if started_at_hint:
                    if is_term:
                        ncp_term = pos
                    else:
                        ncp_alpha = pos
                first_empty_seen = True
            b = pos - first_label
            if b < 1 or b in used_bases:
                continue
            ok = True
            for lbl in labels[1:]:
                slot = b + lbl
                if slot < check_len and check[slot] != -1:
                    ok = False
                    break
            if ok:
                break
        if started_at_hint and nonzero_num / max(1, pos - search_start + 1) >= 0.85:
            if is_term:
                ncp_term = pos
            else:
                ncp_alpha = pos

        used_bases.add(b)
        base[dat_node] = b
        max_slot = b + labels[-1]
        if max_slot >= check_len:
            ensure_capacity(max_slot)
        if max_slot > max_used:
            max_used = max_slot
        for lbl in labels:
            slot = b + lbl
            check[slot] = dat_node
            target = edge_map[lbl]
            if lbl == 0:
                base[slot] = target  # negative: -(posting_idx + 1)
            else:
                queue.append((target, slot))

    del base[max_used + 1 :]
    del check[max_used + 1 :]
    return base, check


def dat_lookup(dat_base: Sequence[int], dat_check: Sequence[int], key: bytes) -> int | None:
    """Lookup exact key in Double-Array Trie; returns `posting_idx` or None."""
    n = len(dat_base)
    if n == 0:
        return None
    curr = 0
    for b in key:
        if dat_base[curr] < 0:
            return None
        nxt = dat_base[curr] + b
        if nxt < 0 or nxt >= n or dat_check[nxt] != curr:
            return None
        curr = nxt
    if dat_base[curr] < 0:
        return None
    term = dat_base[curr] + 0
    if 0 <= term < n and dat_check[term] == curr and dat_base[term] < 0:
        return (-dat_base[term]) - 1
    return None


# ==================== 1. TNDAT1 Core Dictionary ====================

@dataclass(frozen=True)
class TndatWordEntry:
    word_id: int
    text: str
    code: str  # 2*syllable_count lowercase ASCII Xiaohe code; "" for special tokens
    syllable_count: int
    base_log_prob_ln: float
    source_flags: int = SOURCE_CORE
    allowed_flows: int = FLOW_ALL


def compile_tndat1(
    xiaohe_table: XiaoheTable,
    words: Sequence[TndatWordEntry],
    use_indirect: bool = True,
) -> bytes:
    """Compile a spec-compliant `TNDAT1` binary blob."""
    if len(words) < 3:
        raise ValueError("TNDAT1 requires at least <unk>=0, <bos>=1, <eos>=2")
    for idx, w in enumerate(words):
        if w.word_id != idx:
            raise ValueError(f"word_id must be contiguous 0..N-1; got {w.word_id} at index {idx}")
    if words[0].text != "<unk>" or words[1].text != "<bos>" or words[2].text != "<eos>":
        raise ValueError("First 3 word entries must be <unk>, <bos>, <eos>")

    # Group real words by Xiaohe ASCII code
    code_to_word_ids: dict[str, list[int]] = {}
    for w in words[3:]:
        if w.syllable_count <= 0 or len(w.code) != w.syllable_count * 2:
            raise ValueError(f"Invalid code/syllable_count for word {w.text!r}: {w.code!r}")
        for i in range(0, len(w.code), 2):
            syl = w.code[i : i + 2]
            if not xiaohe_table.is_valid_syllable(syl):
                raise ValueError(f"Non-canonical syllable {syl!r} in word {w.text!r}")
        code_to_word_ids.setdefault(w.code, []).append(w.word_id)

    sorted_codes = sorted(code_to_word_ids.keys())

    # If direct mode (flags & 0x01 == 0), reorder word_entries? Wait: word_id MUST stay aligned with TNGM1.
    # For direct mode we still allow contiguous groups if caller ordered them; otherwise indirect mode is mandatory.
    posting_index: list[tuple[int, int]] = []
    posting_word_ids: list[int] = []
    key_to_posting_idx: dict[bytes, int] = {}

    for p_idx, code in enumerate(sorted_codes):
        wids = code_to_word_ids[code]
        if use_indirect:
            off = len(posting_word_ids)
            posting_word_ids.extend(wids)
            posting_index.append((off, len(wids)))
        else:
            # Verify contiguous word IDs in word_entries
            if wids != list(range(wids[0], wids[0] + len(wids))):
                raise ValueError(
                    f"Direct mode (flags=0) requires contiguous word_ids per code, failed for {code!r}: {wids}"
                )
            posting_index.append((wids[0], len(wids)))
        key_to_posting_idx[code.encode("ascii")] = p_idx

    dat_base, dat_check = build_double_array_trie(key_to_posting_idx)

    payload = bytearray()

    syllable_table_offset = TNDAT1_HEADER_SIZE + len(payload)
    for sid, code in enumerate(xiaohe_table.canonical_codes, start=1):
        payload.extend(struct.pack("<H2s", sid, code.encode("ascii")))
    _pad_align8(payload)

    dat_base_offset = TNDAT1_HEADER_SIZE + len(payload)
    if dat_base:
        payload.extend(struct.pack(f"<{len(dat_base)}i", *dat_base))
    _pad_align8(payload)

    dat_check_offset = TNDAT1_HEADER_SIZE + len(payload)
    if dat_check:
        payload.extend(struct.pack(f"<{len(dat_check)}i", *dat_check))
    _pad_align8(payload)

    posting_index_offset = TNDAT1_HEADER_SIZE + len(payload)
    for off, cnt in posting_index:
        payload.extend(struct.pack("<QII", off, cnt, 0))
    _pad_align8(payload)

    if use_indirect:
        posting_word_ids_offset = TNDAT1_HEADER_SIZE + len(payload)
        if posting_word_ids:
            payload.extend(struct.pack(f"<{len(posting_word_ids)}I", *posting_word_ids))
        _pad_align8(payload)
    else:
        posting_word_ids_offset = 0

    string_pool = bytearray()
    word_entries_offset = TNDAT1_HEADER_SIZE + len(payload)
    for w in words:
        raw_utf8 = w.text.encode("utf-8")
        if len(raw_utf8) > 0xFFFF:
            raise ValueError(f"Word UTF-8 length exceeds u16: {w.text!r}")
        utf8_off = len(string_pool)
        string_pool.extend(raw_utf8)
        payload.extend(
            struct.pack(
                "<IIHBBfII",
                w.word_id,
                utf8_off,
                len(raw_utf8),
                w.syllable_count,
                0,
                float(w.base_log_prob_ln),
                w.source_flags,
                w.allowed_flows,
            )
        )
    _pad_align8(payload)

    string_pool_offset = TNDAT1_HEADER_SIZE + len(payload)
    payload.extend(string_pool)
    _pad_align8(payload)

    flags = 0x01 if use_indirect else 0x00
    common = _pack_common_header(
        MAGIC_TNDAT1,
        TNDAT1_HEADER_SIZE,
        flags,
        len(payload),
        xiaohe_table.sha256_bytes,
    )
    ext = struct.pack(
        "<IIIIIIQQQQQQQ",
        len(words),
        UNK_WORD_ID,
        len(xiaohe_table.canonical_codes),
        len(dat_base),
        len(posting_index),
        0,  # reserved0
        syllable_table_offset,
        dat_base_offset,
        dat_check_offset,
        posting_index_offset,
        posting_word_ids_offset,
        word_entries_offset,
        string_pool_offset,
    )
    header = common + ext
    assert len(header) == TNDAT1_HEADER_SIZE
    return header + bytes(payload)


def parse_tndat1(buf: bytes) -> dict[str, object]:
    """Parse and validate a `TNDAT1` binary blob."""
    common = _parse_common_header(buf, MAGIC_TNDAT1, TNDAT1_HEADER_SIZE, 0x01)
    (
        vocab_size,
        unk_word_id,
        syllable_count,
        dat_node_count,
        posting_index_count,
        reserved0,
        syllable_table_offset,
        dat_base_offset,
        dat_check_offset,
        posting_index_offset,
        posting_word_ids_offset,
        word_entries_offset,
        string_pool_offset,
    ) = struct.unpack_from("<IIIIIIQQQQQQQ", buf, COMMON_HEADER_SIZE)

    if reserved0 != 0:
        raise ValueError("TNDAT1 reserved0 must be 0")
    if unk_word_id != 0:
        raise ValueError(f"TNDAT1 unk_word_id must be 0, got {unk_word_id}")
    if syllable_count != 410:
        raise ValueError(f"TNDAT1 syllable_count must be 410, got {syllable_count}")

    use_indirect = bool(int(common["flags"]) & 0x01)
    for name, off in [
        ("syllable_table_offset", syllable_table_offset),
        ("dat_base_offset", dat_base_offset),
        ("dat_check_offset", dat_check_offset),
        ("posting_index_offset", posting_index_offset),
        ("word_entries_offset", word_entries_offset),
        ("string_pool_offset", string_pool_offset),
    ]:
        _check_align8(off, name)
    if use_indirect:
        _check_align8(posting_word_ids_offset, "posting_word_ids_offset")
    elif posting_word_ids_offset != 0:
        raise ValueError("posting_word_ids_offset must be 0 when flags & 0x01 == 0")

    syllables = []
    for i in range(syllable_count):
        sid, code_b = struct.unpack_from("<H2s", buf, syllable_table_offset + i * 4)
        syllables.append((sid, code_b.decode("ascii")))

    dat_base = list(struct.unpack_from(f"<{dat_node_count}i", buf, dat_base_offset)) if dat_node_count else []
    dat_check = list(struct.unpack_from(f"<{dat_node_count}i", buf, dat_check_offset)) if dat_node_count else []

    posting_index = []
    max_indirect = 0
    for i in range(posting_index_count):
        off, cnt, res = struct.unpack_from("<QII", buf, posting_index_offset + i * TNDAT1_POSTING_INDEX_SIZE)
        if res != 0:
            raise ValueError("posting_index reserved must be 0")
        posting_index.append((off, cnt))
        if use_indirect:
            max_indirect = max(max_indirect, off + cnt)

    posting_word_ids: list[int] = []
    if use_indirect and max_indirect > 0:
        posting_word_ids = list(struct.unpack_from(f"<{max_indirect}I", buf, posting_word_ids_offset))

    pool = buf[string_pool_offset:]
    word_entries = []
    for i in range(vocab_size):
        wid, uoff, ulen, syl_cnt, res, blp, sflags, aflows = struct.unpack_from(
            "<IIHBBfII", buf, word_entries_offset + i * TNDAT1_WORD_ENTRY_SIZE
        )
        if res != 0:
            raise ValueError("word_entry reserved must be 0")
        text = pool[uoff : uoff + ulen].decode("utf-8")
        word_entries.append(
            {
                "word_id": wid,
                "text": text,
                "syllable_count": syl_cnt,
                "base_log_prob_ln": blp,
                "source_flags": sflags,
                "allowed_flows": aflows,
            }
        )

    return {
        "common": common,
        "vocab_size": vocab_size,
        "unk_word_id": unk_word_id,
        "syllables": syllables,
        "dat_base": dat_base,
        "dat_check": dat_check,
        "posting_index": posting_index,
        "posting_word_ids": posting_word_ids,
        "word_entries": word_entries,
        "offsets": {
            "syllable_table_offset": syllable_table_offset,
            "dat_base_offset": dat_base_offset,
            "dat_check_offset": dat_check_offset,
            "posting_index_offset": posting_index_offset,
            "posting_word_ids_offset": posting_word_ids_offset,
            "word_entries_offset": word_entries_offset,
            "string_pool_offset": string_pool_offset,
        },
    }


# ==================== 2. TNGM1 N-Gram Language Model ====================

def _compute_affine_params(values: Sequence[float], q_max: int) -> tuple[float, float]:
    if not values:
        return (0.0, 1.0)
    min_v = min(values)
    max_v = max(values)
    span = max_v - min_v
    if span <= 0.0:
        return (float(struct.unpack("<f", struct.pack("<f", min_v))[0]), 1.0)
    p_min = float(struct.unpack("<f", struct.pack("<f", min_v))[0])
    scale = float(struct.unpack("<f", struct.pack("<f", span / q_max))[0])
    if scale == 0.0:
        scale = 1.0
    return (p_min, scale)


def _quantize(val: float, p_min: float, p_scale: float, q_max: int) -> int:
    q = round((val - p_min) / p_scale)
    if q < 0:
        return 0
    if q > q_max:
        return q_max
    return int(q)


def compile_tngm1(
    xiaohe_table_sha256: bytes,
    vocab_size: int,
    unigrams: Sequence[tuple[float, float]],
    higher_orders: Mapping[int, Mapping[tuple[int, ...], tuple[float, float]]],
    order: int = 3,
    quant_mode: str = "f32_ln",
    use_hash_table: bool = False,
    hash_load_factor: float = 0.65,
) -> tuple[bytes, dict[str, object]]:
    """Compile a spec-compliant `TNGM1` binary blob.

    Input `unigrams` and `higher_orders` values are ALWAYS provided in natural log `ln`:
    - `unigrams[word_id] = (prob_ln, bow_ln)`
    - `higher_orders[n][(w1, ..., wn)] = (prob_ln, bow_ln)` for `2 <= n <= order`

    If `quant_mode` is `*_log10`, values are stored divided by `LN_10` so a loader
    multiplying back by `LN_10` recovers `ln`. Returns `(blob, quant_report)`.
    """
    if not (2 <= order <= 5):
        raise ValueError(f"TNGM1 order must be 2..5, got {order}")
    if quant_mode not in QUANT_MODE_TO_ID:
        raise ValueError(f"Unknown quant_mode: {quant_mode!r}")
    if len(unigrams) != vocab_size:
        raise ValueError(f"Expected {vocab_size} unigrams, got {len(unigrams)}")

    quant_id = QUANT_MODE_TO_ID[quant_mode]
    is_log10 = quant_mode.endswith("_log10")
    is_q16 = quant_mode.startswith("q16_")
    is_q8 = quant_mode.startswith("q8_")
    needs_quant = is_q16 or is_q8
    q_max = 65535 if is_q16 else (255 if is_q8 else 1)

    def to_stored(ln_val: float) -> float:
        return (ln_val / LN_10) if is_log10 else ln_val

    def to_ln_f32(stored_val: float) -> float:
        val = (stored_val * LN_10) if is_log10 else stored_val
        return struct.unpack("<f", struct.pack("<f", val))[0]

    # Collect stored values per order 1..order to compute affine quantization params
    quant_params: list[tuple[float, float, float, float]] = []
    max_abs_err = 0.0
    sum_abs_err = 0.0
    count_err = 0

    def record_err(orig_ln: float, q_val: int, p_min: float, p_scale: float) -> None:
        nonlocal max_abs_err, sum_abs_err, count_err
        deq_stored = p_min + q_val * p_scale
        deq_ln = to_ln_f32(deq_stored)
        err = abs(orig_ln - deq_ln)
        if err > max_abs_err:
            max_abs_err = err
        sum_abs_err += err
        count_err += 1

    if needs_quant:
        u_probs = [to_stored(p) for p, _ in unigrams]
        u_bows = [to_stored(b) for _, b in unigrams]
        up_min, up_scale = _compute_affine_params(u_probs, q_max)
        ub_min, ub_scale = _compute_affine_params(u_bows, q_max)
        quant_params.append((up_min, up_scale, ub_min, ub_scale))
        for n in range(2, order + 1):
            table_map = higher_orders.get(n, {})
            probs = [to_stored(v[0]) for v in table_map.values()]
            p_min, p_scale = _compute_affine_params(probs, q_max)
            if n < order:
                bows = [to_stored(v[1]) for v in table_map.values()]
                b_min, b_scale = _compute_affine_params(bows, q_max)
            else:
                b_min, b_scale = (0.0, 0.0)
            quant_params.append((p_min, p_scale, b_min, b_scale))

    payload = bytearray()
    order_counts = [0] * 5
    order_slot_counts = [0] * 5
    order_offsets = [0] * 5

    # Order 1 (unigram_table)
    order_counts[0] = vocab_size
    order_slot_counts[0] = vocab_size
    order_offsets[0] = TNGM1_HEADER_SIZE + len(payload)
    if not needs_quant:
        for p_ln, b_ln in unigrams:
            payload.extend(struct.pack("<ff", to_stored(p_ln), to_stored(b_ln)))
    else:
        up_min, up_scale, ub_min, ub_scale = quant_params[0]
        fmt = "<HH" if is_q16 else "<BB"
        for p_ln, b_ln in unigrams:
            qp = _quantize(to_stored(p_ln), up_min, up_scale, q_max)
            qb = _quantize(to_stored(b_ln), ub_min, ub_scale, q_max)
            record_err(p_ln, qp, up_min, up_scale)
            record_err(b_ln, qb, ub_min, ub_scale)
            payload.extend(struct.pack(fmt, qp, qb))
    _pad_align8(payload)

    # Orders 2..order
    for n in range(2, order + 1):
        table_map = higher_orders.get(n, {})
        items: list[tuple[int, float, float]] = []
        seen_keys: dict[int, tuple[int, ...]] = {}
        for words_tuple, (p_ln, b_ln) in table_map.items():
            if len(words_tuple) != n:
                raise ValueError(f"Expected {n}-tuple key for order {n}, got {words_tuple!r}")
            key = hash_ngram_key(words_tuple)
            if key in seen_keys:
                raise ValueError(
                    f"Key collision at order {n}: {seen_keys[key]} and {words_tuple} -> {key:#x}"
                )
            seen_keys[key] = words_tuple
            items.append((key, p_ln, b_ln if n < order else 0.0))

        order_counts[n - 1] = len(items)
        order_offsets[n - 1] = TNGM1_HEADER_SIZE + len(payload) if items or use_hash_table else 0

        if use_hash_table:
            if not items:
                slot_count = 0
                order_offsets[n - 1] = 0
                slots: list[tuple[int, float, float] | None] = []
            else:
                # Strictly greater than count for guaranteed empty sentinel slots
                min_slots = max(len(items) + 1, int(len(items) / hash_load_factor) + 1)
                slot_count = min_slots
                slots = [None] * slot_count
                for rec in items:
                    idx = rec[0] % slot_count
                    while slots[idx] is not None:
                        idx = (idx + 1) % slot_count
                    slots[idx] = rec
            order_slot_counts[n - 1] = slot_count
            ordered_records: Sequence[tuple[int, float, float] | None] = slots
        else:
            items.sort(key=lambda r: r[0])
            order_slot_counts[n - 1] = len(items)
            ordered_records = items

        is_highest = n == order
        if needs_quant:
            p_min, p_scale, b_min, b_scale = quant_params[n - 1]
        for rec in ordered_records:
            if rec is None:
                payload.extend(struct.pack("<QQ", TNGM1_EMPTY_SENTINEL, 0))
                continue
            key, p_ln, b_ln = rec
            if not needs_quant:
                p_s = to_stored(p_ln)
                b_s = 0.0 if is_highest else to_stored(b_ln)
                payload.extend(struct.pack("<Qff", key, p_s, b_s))
            elif is_q16:
                qp = _quantize(to_stored(p_ln), p_min, p_scale, q_max)
                record_err(p_ln, qp, p_min, p_scale)
                if is_highest:
                    payload.extend(struct.pack("<QH6s", key, qp, b"\x00" * 6))
                else:
                    qb = _quantize(to_stored(b_ln), b_min, b_scale, q_max)
                    record_err(b_ln, qb, b_min, b_scale)
                    payload.extend(struct.pack("<QHHI", key, qp, qb, 0))
            else:  # q8
                qp = _quantize(to_stored(p_ln), p_min, p_scale, q_max)
                record_err(p_ln, qp, p_min, p_scale)
                if is_highest:
                    payload.extend(struct.pack("<QB7s", key, qp, b"\x00" * 7))
                else:
                    qb = _quantize(to_stored(b_ln), b_min, b_scale, q_max)
                    record_err(b_ln, qb, b_min, b_scale)
                    payload.extend(struct.pack("<QBB6s", key, qp, qb, b"\x00" * 6))
        _pad_align8(payload)

    quant_table_offset = 0
    if needs_quant:
        quant_table_offset = TNGM1_HEADER_SIZE + len(payload)
        for p_min, p_scale, b_min, b_scale in quant_params:
            payload.extend(struct.pack("<ffff", p_min, p_scale, b_min, b_scale))
        _pad_align8(payload)

    flags = 0x01 if use_hash_table else 0x00
    common = _pack_common_header(
        MAGIC_TNGM1,
        TNGM1_HEADER_SIZE,
        flags,
        len(payload),
        xiaohe_table_sha256,
    )
    ext = struct.pack(
        "<BBHIIIII5Q5Q5QQ",
        order,
        quant_id,
        0,  # reserved0
        vocab_size,
        UNK_WORD_ID,
        BOS_WORD_ID,
        EOS_WORD_ID,
        0,  # reserved1
        *order_counts,
        *order_slot_counts,
        *order_offsets,
        quant_table_offset,
    )
    header = common + ext
    assert len(header) == TNGM1_HEADER_SIZE

    report = {
        "quant_mode": quant_mode,
        "use_hash_table": use_hash_table,
        "order": order,
        "vocab_size": vocab_size,
        "order_counts": order_counts,
        "order_slot_counts": order_slot_counts,
        "float_to_quant_max_abs_err_ln": float(max_abs_err),
        "float_to_quant_mean_abs_err_ln": float(sum_abs_err / max(1, count_err)),
    }
    return header + bytes(payload), report


def parse_tngm1(buf: bytes) -> dict[str, object]:
    """Parse a `TNGM1` blob and convert all scores to natural log `ln` (`f32`)."""
    common = _parse_common_header(buf, MAGIC_TNGM1, TNGM1_HEADER_SIZE, 0x01)
    fields = struct.unpack_from("<BBHIIIII5Q5Q5QQ", buf, COMMON_HEADER_SIZE)
    order = int(fields[0])
    quant_id = int(fields[1])
    reserved0 = int(fields[2])
    vocab_size = int(fields[3])
    unk_id, bos_id, eos_id, reserved1 = (int(x) for x in fields[4:8])
    order_counts = [int(x) for x in fields[8:13]]
    order_slot_counts = [int(x) for x in fields[13:18]]
    order_offsets = [int(x) for x in fields[18:23]]
    quant_table_offset = int(fields[23])

    if not (2 <= order <= 5):
        raise ValueError(f"Invalid TNGM1 order: {order}")
    if quant_id not in ID_TO_QUANT_MODE:
        raise ValueError(f"Invalid TNGM1 quant_mode: {quant_id}")
    if reserved0 != 0 or reserved1 != 0:
        raise ValueError("TNGM1 reserved header fields must be 0")
    if (unk_id, bos_id, eos_id) != (0, 1, 2):
        raise ValueError(f"Invalid special word IDs: {(unk_id, bos_id, eos_id)}")

    quant_mode = ID_TO_QUANT_MODE[quant_id]
    is_log10 = quant_mode.endswith("_log10")
    is_q16 = quant_mode.startswith("q16_")
    is_q8 = quant_mode.startswith("q8_")
    needs_quant = is_q16 or is_q8
    is_hash = bool(int(common["flags"]) & 0x01)

    for i, off in enumerate(order_offsets):
        if off != 0:
            _check_align8(off, f"order_offsets[{i}]")
    if quant_table_offset != 0:
        _check_align8(quant_table_offset, "quant_table_offset")

    def to_ln(stored_val: float) -> float:
        v = (stored_val * LN_10) if is_log10 else stored_val
        return struct.unpack("<f", struct.pack("<f", v))[0]

    quant_params: list[tuple[float, float, float, float]] = []
    if needs_quant:
        if quant_table_offset == 0:
            raise ValueError("Missing quant_table_offset for quantized TNGM1")
        for i in range(order):
            qp = struct.unpack_from("<ffff", buf, quant_table_offset + i * 16)
            quant_params.append(tuple(float(x) for x in qp))

    # Unigrams
    unigrams: list[tuple[float, float]] = []
    u_off = order_offsets[0]
    if not needs_quant:
        for i in range(vocab_size):
            p, b = struct.unpack_from("<ff", buf, u_off + i * 8)
            unigrams.append((to_ln(p), to_ln(b)))
    elif is_q16:
        p_min, p_scale, b_min, b_scale = quant_params[0]
        for i in range(vocab_size):
            qp, qb = struct.unpack_from("<HH", buf, u_off + i * 4)
            unigrams.append((to_ln(p_min + qp * p_scale), to_ln(b_min + qb * b_scale)))
    else:
        p_min, p_scale, b_min, b_scale = quant_params[0]
        for i in range(vocab_size):
            qp, qb = struct.unpack_from("<BB", buf, u_off + i * 2)
            unigrams.append((to_ln(p_min + qp * p_scale), to_ln(b_min + qb * b_scale)))

    # Higher orders
    higher_orders: dict[int, list[tuple[int, float, float]]] = {}
    for n in range(2, order + 1):
        slot_cnt = order_slot_counts[n - 1]
        off = order_offsets[n - 1]
        is_highest = n == order
        recs: list[tuple[int, float, float]] = []
        if needs_quant:
            p_min, p_scale, b_min, b_scale = quant_params[n - 1]
        for s in range(slot_cnt):
            rec_off = off + s * TNGM1_NGRAM_RECORD_SIZE
            key = struct.unpack_from("<Q", buf, rec_off)[0]
            if is_hash and key == TNGM1_EMPTY_SENTINEL:
                recs.append((key, 0.0, 0.0))
                continue
            if not needs_quant:
                p, b = struct.unpack_from("<ff", buf, rec_off + 8)
                recs.append((key, to_ln(p), 0.0 if is_highest else to_ln(b)))
            elif is_q16:
                if is_highest:
                    qp = struct.unpack_from("<H", buf, rec_off + 8)[0]
                    recs.append((key, to_ln(p_min + qp * p_scale), 0.0))
                else:
                    qp, qb, res = struct.unpack_from("<HHI", buf, rec_off + 8)
                    if res != 0:
                        raise ValueError("TNGM1 q16 reserved field must be 0")
                    recs.append((key, to_ln(p_min + qp * p_scale), to_ln(b_min + qb * b_scale)))
            else:
                if is_highest:
                    qp = struct.unpack_from("<B", buf, rec_off + 8)[0]
                    recs.append((key, to_ln(p_min + qp * p_scale), 0.0))
                else:
                    qp, qb = struct.unpack_from("<BB", buf, rec_off + 8)
                    recs.append((key, to_ln(p_min + qp * p_scale), to_ln(b_min + qb * b_scale)))
        higher_orders[n] = recs

    return {
        "common": common,
        "order": order,
        "quant_mode": quant_mode,
        "use_hash_table": is_hash,
        "vocab_size": vocab_size,
        "order_counts": order_counts,
        "order_slot_counts": order_slot_counts,
        "order_offsets": order_offsets,
        "quant_table_offset": quant_table_offset,
        "quant_params": quant_params,
        "unigrams": unigrams,
        "higher_orders": higher_orders,
    }


def lookup_tngm1(parsed: Mapping[str, object], word_ids: Sequence[int]) -> tuple[float, float] | None:
    """Lookup a 1..order ngram from a parsed TNGM1 dict; returns `(prob_ln, bow_ln)`."""
    n = len(word_ids)
    if n == 1:
        unigrams = parsed["unigrams"]
        wid = int(word_ids[0])
        if 0 <= wid < len(unigrams):
            return unigrams[wid]
        return None
    if n < 2 or n > int(parsed["order"]):
        return None
    table: Sequence[tuple[int, float, float]] = parsed["higher_orders"][n]
    if not table:
        return None
    key = hash_ngram_key(word_ids)
    if parsed["use_hash_table"]:
        length = len(table)
        idx = key % length
        for _ in range(length):
            k, p, b = table[idx]
            if k == key:
                return (p, b)
            if k == TNGM1_EMPTY_SENTINEL:
                return None
            idx = (idx + 1) % length
        return None
    lo, hi = 0, len(table) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        k, p, b = table[mid]
        if k == key:
            return (p, b)
        if k < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


# ==================== 3. TNENW1 English Whitelist ====================

@dataclass(frozen=True)
class TnenwEntry:
    display: str
    lower: str
    freq_prior_ln: float
    min_key_len: int = 2


def compile_tnenw1(
    xiaohe_table_sha256: bytes,
    entries: Sequence[TnenwEntry],
) -> bytes:
    """Compile a spec-compliant `TNENW1` binary blob with dual 14-key pre-indexes."""
    # Validate entries
    seen_lower: set[str] = set()
    for e in entries:
        if not e.lower or not e.lower.isascii() or not e.lower.isalpha():
            raise ValueError(f"TNENW1 lower key must be ASCII alpha: {e.lower!r}")
        if e.lower != e.lower.lower():
            raise ValueError(f"TNENW1 lower key must be lowercase: {e.lower!r}")
        if e.lower in seen_lower:
            raise ValueError(f"Duplicate TNENW1 entry: {e.lower!r}")
        seen_lower.add(e.lower)
        if not (2 <= len(e.lower) <= 24):
            raise ValueError(f"TNENW1 word length must be 2..24: {e.lower!r}")

    posting_ids: list[int] = []

    def build_layout_index(layout_id: str) -> list[tuple[bytes, int, int]]:
        buckets: dict[bytes, list[int]] = {}
        for idx, e in enumerate(entries):
            seq = encode_14key_seq(layout_id, e.lower)
            if seq is not None and 2 <= len(seq) <= 24:
                buckets.setdefault(seq, []).append(idx)
        records: list[tuple[bytes, int, int]] = []
        for seq in sorted(buckets.keys()):
            ids = buckets[seq]
            # Highest freq_prior_ln first within a collision group
            ids.sort(key=lambda i: (-entries[i].freq_prior_ln, entries[i].lower))
            off = len(posting_ids)
            posting_ids.extend(ids)
            records.append((seq, off, len(ids)))
        return records

    std14_index = build_layout_index(LAYOUT_STANDARD_14)
    low14_index = build_layout_index(LAYOUT_LOW_CONFLICT_14)

    payload = bytearray()
    string_pool = bytearray()

    std14_index_offset = TNENW1_HEADER_SIZE + len(payload)
    for seq, pid_off, pid_cnt in std14_index:
        seq_off = len(string_pool)
        string_pool.extend(seq)
        payload.extend(struct.pack("<IB3sIHH", seq_off, len(seq), b"\x00\x00\x00", pid_off, pid_cnt, 0))
    _pad_align8(payload)

    lowconflict14_index_offset = TNENW1_HEADER_SIZE + len(payload)
    for seq, pid_off, pid_cnt in low14_index:
        seq_off = len(string_pool)
        string_pool.extend(seq)
        payload.extend(struct.pack("<IB3sIHH", seq_off, len(seq), b"\x00\x00\x00", pid_off, pid_cnt, 0))
    _pad_align8(payload)

    entry_array_offset = TNENW1_HEADER_SIZE + len(payload)
    for e in entries:
        disp_b = e.display.encode("utf-8")
        low_b = e.lower.encode("utf-8")
        disp_off = len(string_pool)
        string_pool.extend(disp_b)
        low_off = len(string_pool)
        string_pool.extend(low_b)
        payload.extend(
            struct.pack(
                "<IIfHHB3s",
                disp_off,
                low_off,
                float(e.freq_prior_ln),
                len(disp_b),
                len(low_b),
                e.min_key_len,
                b"\x00\x00\x00",
            )
        )
    _pad_align8(payload)

    posting_ids_offset = TNENW1_HEADER_SIZE + len(payload)
    if posting_ids:
        payload.extend(struct.pack(f"<{len(posting_ids)}I", *posting_ids))
    _pad_align8(payload)

    string_pool_offset = TNENW1_HEADER_SIZE + len(payload)
    payload.extend(string_pool)
    _pad_align8(payload)

    common = _pack_common_header(
        MAGIC_TNENW1,
        TNENW1_HEADER_SIZE,
        0,
        len(payload),
        xiaohe_table_sha256,
    )
    ext = struct.pack(
        "<IIIIQQQQQ",
        len(entries),
        len(std14_index),
        len(low14_index),
        0,  # reserved0
        std14_index_offset,
        lowconflict14_index_offset,
        entry_array_offset,
        posting_ids_offset,
        string_pool_offset,
    )
    header = common + ext
    assert len(header) == TNENW1_HEADER_SIZE
    return header + bytes(payload)


def parse_tnenw1(buf: bytes) -> dict[str, object]:
    """Parse and validate a `TNENW1` binary blob."""
    common = _parse_common_header(buf, MAGIC_TNENW1, TNENW1_HEADER_SIZE, 0x00)
    (
        entry_count,
        std14_count,
        low14_count,
        reserved0,
        std14_offset,
        low14_offset,
        entry_offset,
        posting_ids_offset,
        string_pool_offset,
    ) = struct.unpack_from("<IIIIQQQQQ", buf, COMMON_HEADER_SIZE)

    if reserved0 != 0:
        raise ValueError("TNENW1 reserved0 must be 0")
    for name, off in [
        ("std14_index_offset", std14_offset),
        ("lowconflict14_index_offset", low14_offset),
        ("entry_array_offset", entry_offset),
        ("posting_ids_offset", posting_ids_offset),
        ("string_pool_offset", string_pool_offset),
    ]:
        _check_align8(off, name)

    pool = buf[string_pool_offset:]

    def read_index(off: int, count: int) -> list[dict[str, object]]:
        recs: list[dict[str, object]] = []
        for i in range(count):
            seq_off, seq_len, res0, pid_off, pid_cnt, res1 = struct.unpack_from(
                "<IB3sIHH", buf, off + i * TNENW1_INDEX_RECORD_SIZE
            )
            if res0 != b"\x00\x00\x00" or res1 != 0:
                raise ValueError("TNENW1 index record reserved bytes must be 0")
            key_seq = pool[seq_off : seq_off + seq_len]
            if any(b > 13 for b in key_seq):
                raise ValueError(f"Invalid 14-key byte in TNENW1: {list(key_seq)}")
            recs.append(
                {
                    "key_seq": key_seq,
                    "posting_id_offset": pid_off,
                    "posting_count": pid_cnt,
                }
            )
        return recs

    std14_index = read_index(std14_offset, std14_count)
    low14_index = read_index(low14_offset, low14_count)

    entries: list[dict[str, object]] = []
    for i in range(entry_count):
        d_off, l_off, prior, d_len, l_len, min_k, res = struct.unpack_from(
            "<IIfHHB3s", buf, entry_offset + i * TNENW1_ENTRY_RECORD_SIZE
        )
        if res != b"\x00\x00\x00":
            raise ValueError("TNENW1 entry reserved bytes must be 0")
        entries.append(
            {
                "display": pool[d_off : d_off + d_len].decode("utf-8"),
                "lower": pool[l_off : l_off + l_len].decode("utf-8"),
                "freq_prior_ln": prior,
                "min_key_len": min_k,
            }
        )

    total_pids = max(
        [r["posting_id_offset"] + r["posting_count"] for r in std14_index]
        + [r["posting_id_offset"] + r["posting_count"] for r in low14_index]
        + [0]
    )
    posting_ids = list(struct.unpack_from(f"<{total_pids}I", buf, posting_ids_offset)) if total_pids else []

    return {
        "common": common,
        "entries": entries,
        "std14_index": std14_index,
        "lowconflict14_index": low14_index,
        "posting_ids": posting_ids,
        "offsets": {
            "std14_index_offset": std14_offset,
            "lowconflict14_index_offset": low14_offset,
            "entry_array_offset": entry_offset,
            "posting_ids_offset": posting_ids_offset,
            "string_pool_offset": string_pool_offset,
        },
    }


def lookup_tnenw1(parsed: Mapping[str, object], layout_id: str, word_or_key_seq: str | bytes) -> list[dict[str, object]]:
    """Binary-search lookup against parsed TNENW1 for `Standard14` or `LowConflict14`."""
    if isinstance(word_or_key_seq, str):
        key_seq = encode_14key_seq(layout_id, word_or_key_seq.lower())
        if key_seq is None:
            return []
    else:
        key_seq = bytes(word_or_key_seq)
    index = parsed["std14_index"] if layout_id == LAYOUT_STANDARD_14 else parsed["lowconflict14_index"]
    lo, hi = 0, len(index) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        cur = index[mid]["key_seq"]
        if cur == key_seq:
            start = int(index[mid]["posting_id_offset"])
            end = start + int(index[mid]["posting_count"])
            pids = parsed["posting_ids"][start:end]
            entries = parsed["entries"]
            return [entries[i] for i in pids if len(key_seq) >= int(entries[i]["min_key_len"])]
        if cur < key_seq:
            lo = mid + 1
        else:
            hi = mid - 1
    return []


# ==================== 4. Asset Manifest ====================

def build_asset_manifest(
    *,
    asset_release_id: str,
    xiaohe_table_sha256_hex: str,
    core_dict_file: str,
    core_dict_bytes: bytes,
    vocab_size: int,
    ngram_lm_file: str,
    ngram_lm_bytes: bytes,
    ngram_order: int,
    ngram_quantization: str,
    en_whitelist_file: str | None = None,
    en_whitelist_bytes: bytes | None = None,
    en_whitelist_entry_count: int | None = None,
    scoring_reference: Mapping[str, object] | None = None,
    precision_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    manifest: dict[str, object] = {
        "schema_version": 1,
        "binary_spec_version": 1,
        "xiaohe_syllable_count": 410,
        "endianness": "little",
        "asset_release_id": asset_release_id,
        "xiaohe_syllable_table_sha256": xiaohe_table_sha256_hex,
        "core_dict": {
            "magic": MAGIC_TNDAT1,
            "format_version": FORMAT_VERSION_V1,
            "file": core_dict_file,
            "sha256": sha256_hex(core_dict_bytes),
            "vocab_size": int(vocab_size),
            "unk_word_id": UNK_WORD_ID,
            "size_bytes_trend_only": len(core_dict_bytes),
        },
        "ngram_lm": {
            "magic": MAGIC_TNGM1,
            "format_version": FORMAT_VERSION_V1,
            "order": int(ngram_order),
            "file": ngram_lm_file,
            "sha256": sha256_hex(ngram_lm_bytes),
            "quantization": ngram_quantization,
            "size_bytes_trend_only": len(ngram_lm_bytes),
        },
        "neural_rerank": None,
        "scoring_reference": dict(scoring_reference or DEFAULT_SCORING_REFERENCE),
        "precision_contract": dict(precision_contract or DEFAULT_PRECISION_CONTRACT),
    }
    if en_whitelist_file is not None and en_whitelist_bytes is not None:
        manifest["en_whitelist"] = {
            "magic": MAGIC_TNENW1,
            "format_version": FORMAT_VERSION_V1,
            "file": en_whitelist_file,
            "sha256": sha256_hex(en_whitelist_bytes),
            "entry_count": int(en_whitelist_entry_count or 0),
            "layout_indexes": [LAYOUT_STANDARD_14, LAYOUT_LOW_CONFLICT_14],
        }
    return manifest


def validate_manifest(
    manifest: Mapping[str, object],
    schema_path: Path | str = DEFAULT_MANIFEST_SCHEMA_PATH,
) -> None:
    """Validate an asset manifest dict against Draft 2020-12 schema."""
    import jsonschema

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(dict(manifest))
