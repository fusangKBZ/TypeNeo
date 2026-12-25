"""Pure-Python XXH3-64 implementation matching Cyan4973/xxHash v0.8.2 spec.

Zero external C dependencies so Colab and Windows Python environments produce
bit-identical 64-bit hashes matching Rust `xxhash_rust::xxh3::xxh3_64_with_seed`.
"""

from __future__ import annotations

import struct

_MASK32 = 0xFFFF_FFFF
_MASK64 = 0xFFFF_FFFF_FFFF_FFFF

# XXH3 primes (from xxhash.h)
_PRIME32_1 = 0x9E37_79B1
_PRIME32_2 = 0x85EB_CA77
_PRIME32_3 = 0xC2B2_AE3D
_PRIME64_1 = 0x9E37_79B1_85EB_CA87
_PRIME64_2 = 0xC2B2_AE3D_27D4_EB4F
_PRIME64_3 = 0x1656_67B1_9E37_79F9
_PRIME64_4 = 0x85EB_CA77_C2B2_AE63
_PRIME64_5 = 0x27D4_EB2F_1656_67C5
_PRIME_MX1 = 0x1656_6791_9E37_79F9
_PRIME_MX2 = 0x9FB2_1C65_1E98_DF25

_SECRET_DEFAULT_SIZE = 192
_SECRET_CONSUME_RATE = 8
_STRIPE_LEN = 64
_MIDSIZE_MAX = 240
_MIDSIZE_STARTOFFSET = 3
_MIDSIZE_LASTOFFSET = 17
_ACC_NB = 8

# Canonical 192-byte default secret from Cyan4973/xxHash xxhash.h (XXH3_kSecret)
K_SECRET = bytes(
    [
        0xB8, 0xFE, 0x6C, 0x39, 0x23, 0xA4, 0x4B, 0xBE, 0x7C, 0x01, 0x81, 0x2C, 0xF7, 0x21, 0xAD, 0x1C,
        0xDE, 0xD4, 0x6D, 0xE9, 0x83, 0x90, 0x97, 0xDB, 0x72, 0x40, 0xA4, 0xA4, 0xB7, 0xB3, 0x67, 0x1F,
        0xCB, 0x79, 0xE6, 0x4E, 0xCC, 0xC0, 0xE5, 0x78, 0x82, 0x5A, 0xD0, 0x7D, 0xCC, 0xFF, 0x72, 0x21,
        0xB8, 0x08, 0x46, 0x74, 0xF7, 0x43, 0x24, 0x8E, 0xE0, 0x35, 0x90, 0xE6, 0x81, 0x3A, 0x26, 0x4C,
        0x3C, 0x28, 0x52, 0xBB, 0x91, 0xC3, 0x00, 0xCB, 0x88, 0xD0, 0x65, 0x8B, 0x1B, 0x53, 0x2E, 0xA3,
        0x71, 0x64, 0x48, 0x97, 0xA2, 0x0D, 0xF9, 0x4E, 0x38, 0x19, 0xEF, 0x46, 0xA9, 0xDE, 0xAC, 0xD8,
        0xA8, 0xFA, 0x76, 0x3F, 0xE3, 0x9C, 0x34, 0x3F, 0xF9, 0xDC, 0xBB, 0xC7, 0xC7, 0x0B, 0x4F, 0x1D,
        0x8A, 0x51, 0xE0, 0x4B, 0xCD, 0xB4, 0x59, 0x31, 0xC8, 0x9F, 0x7E, 0xC9, 0xD9, 0x78, 0x73, 0x64,
        0xEA, 0xC5, 0xAC, 0x83, 0x34, 0xD3, 0xEB, 0xC3, 0xC5, 0x81, 0xA0, 0xFF, 0xFA, 0x13, 0x63, 0xEB,
        0x17, 0x0D, 0xDD, 0x51, 0xB7, 0xF0, 0xDA, 0x49, 0xD3, 0x16, 0x55, 0x26, 0x29, 0xD4, 0x68, 0x9E,
        0x2B, 0x16, 0xBE, 0x58, 0x7D, 0x47, 0xA1, 0xFC, 0x8F, 0xF8, 0xB8, 0xD1, 0x7A, 0xD0, 0x31, 0xCE,
        0x45, 0xCB, 0x3A, 0x8F, 0x95, 0x16, 0x04, 0x28, 0xAF, 0xD7, 0xFB, 0xCA, 0xBB, 0x4B, 0x40, 0x7E,
    ]
)

assert len(K_SECRET) == _SECRET_DEFAULT_SIZE


def _read_le32(buf: bytes, off: int) -> int:
    return struct.unpack_from("<I", buf, off)[0]


def _read_le64(buf: bytes, off: int) -> int:
    return struct.unpack_from("<Q", buf, off)[0]


def _rotl64(x: int, r: int) -> int:
    x &= _MASK64
    return ((x << r) | (x >> (64 - r))) & _MASK64


def _bswap32(x: int) -> int:
    return struct.unpack(">I", struct.pack("<I", x & _MASK32))[0]


def _bswap64(x: int) -> int:
    return struct.unpack(">Q", struct.pack("<Q", x & _MASK64))[0]


def _mul128_fold64(lhs: int, rhs: int) -> int:
    product = (lhs & _MASK64) * (rhs & _MASK64)
    return ((product & _MASK64) ^ (product >> 64)) & _MASK64


def _xxh64_avalanche(h: int) -> int:
    h &= _MASK64
    h ^= h >> 33
    h = (h * _PRIME64_2) & _MASK64
    h ^= h >> 29
    h = (h * _PRIME64_3) & _MASK64
    h ^= h >> 32
    return h


def _xxh3_avalanche(h: int) -> int:
    h &= _MASK64
    h ^= h >> 37
    h = (h * _PRIME_MX1) & _MASK64
    h ^= h >> 32
    return h


def _rrmxmx(h: int, length: int) -> int:
    h &= _MASK64
    h ^= _rotl64(h, 49) ^ _rotl64(h, 24)
    h = (h * _PRIME_MX2) & _MASK64
    h ^= (h >> 35) + (length & _MASK64)
    h = (h * _PRIME_MX2) & _MASK64
    return (h ^ (h >> 28)) & _MASK64


def _mix16b(data: bytes, data_off: int, secret: bytes, secret_off: int, seed: int) -> int:
    input_lo = _read_le64(data, data_off)
    input_hi = _read_le64(data, data_off + 8)
    s_lo = (_read_le64(secret, secret_off) + seed) & _MASK64
    s_hi = (_read_le64(secret, secret_off + 8) - seed) & _MASK64
    return _mul128_fold64(input_lo ^ s_lo, input_hi ^ s_hi)


def _init_custom_secret(seed: int) -> bytes:
    seed &= _MASK64
    out = bytearray(_SECRET_DEFAULT_SIZE)
    nb_rounds = _SECRET_DEFAULT_SIZE // 16
    for i in range(nb_rounds):
        off = i * 16
        lo = (_read_le64(K_SECRET, off) + seed) & _MASK64
        hi = (_read_le64(K_SECRET, off + 8) - seed) & _MASK64
        struct.pack_into("<QQ", out, off, lo, hi)
    return bytes(out)


def _len_0(secret: bytes, seed: int) -> int:
    return _xxh64_avalanche(
        (seed ^ _read_le64(secret, 56) ^ _read_le64(secret, 64)) & _MASK64
    )


def _len_1to3(data: bytes, secret: bytes, seed: int) -> int:
    n = len(data)
    c1 = data[0]
    c2 = data[n >> 1]
    c3 = data[n - 1]
    combined = ((c1 << 16) | (c2 << 24) | c3 | (n << 8)) & _MASK32
    bitflip = ((_read_le32(secret, 0) ^ _read_le32(secret, 4)) + seed) & _MASK64
    return _xxh64_avalanche(combined ^ bitflip)


def _len_4to8(data: bytes, secret: bytes, seed: int) -> int:
    n = len(data)
    seed_mixed = (seed ^ (_bswap32(seed & _MASK32) << 32)) & _MASK64
    input1 = _read_le32(data, 0)
    input2 = _read_le32(data, n - 4)
    bitflip = ((_read_le64(secret, 8) ^ _read_le64(secret, 16)) - seed_mixed) & _MASK64
    input64 = (input2 + (input1 << 32)) & _MASK64
    keyed = (input64 ^ bitflip) & _MASK64
    return _rrmxmx(keyed, n)


def _len_9to16(data: bytes, secret: bytes, seed: int) -> int:
    n = len(data)
    bitflip1 = ((_read_le64(secret, 24) ^ _read_le64(secret, 32)) + seed) & _MASK64
    bitflip2 = ((_read_le64(secret, 40) ^ _read_le64(secret, 48)) - seed) & _MASK64
    input_lo = (_read_le64(data, 0) ^ bitflip1) & _MASK64
    input_hi = (_read_le64(data, n - 8) ^ bitflip2) & _MASK64
    acc = (
        n
        + _bswap64(input_lo)
        + input_hi
        + _mul128_fold64(input_lo, input_hi)
    ) & _MASK64
    return _xxh3_avalanche(acc)


def _len_17to128(data: bytes, secret: bytes, seed: int) -> int:
    n = len(data)
    acc = (n * _PRIME64_1) & _MASK64
    if n > 32:
        if n > 64:
            if n > 96:
                acc = (acc + _mix16b(data, 48, secret, 96, seed)) & _MASK64
                acc = (acc + _mix16b(data, n - 64, secret, 112, seed)) & _MASK64
            acc = (acc + _mix16b(data, 32, secret, 64, seed)) & _MASK64
            acc = (acc + _mix16b(data, n - 48, secret, 80, seed)) & _MASK64
        acc = (acc + _mix16b(data, 16, secret, 32, seed)) & _MASK64
        acc = (acc + _mix16b(data, n - 32, secret, 48, seed)) & _MASK64
    acc = (acc + _mix16b(data, 0, secret, 0, seed)) & _MASK64
    acc = (acc + _mix16b(data, n - 16, secret, 16, seed)) & _MASK64
    return _xxh3_avalanche(acc)


def _len_129to240(data: bytes, secret: bytes, seed: int) -> int:
    n = len(data)
    acc = (n * _PRIME64_1) & _MASK64
    nb_rounds = n // 16
    for i in range(8):
        acc = (acc + _mix16b(data, 16 * i, secret, 16 * i, seed)) & _MASK64
    acc = _xxh3_avalanche(acc)
    for i in range(8, nb_rounds):
        acc = (
            acc
            + _mix16b(
                data,
                16 * i,
                secret,
                16 * (i - 8) + _MIDSIZE_STARTOFFSET,
                seed,
            )
        ) & _MASK64
    acc = (
        acc
        + _mix16b(
            data,
            n - 16,
            secret,
            136 - _MIDSIZE_LASTOFFSET,
            seed,
        )
    ) & _MASK64
    return _xxh3_avalanche(acc)


def _accumulate_512(acc: list[int], data: bytes, data_off: int, secret: bytes, secret_off: int) -> None:
    for i in range(_ACC_NB):
        data_val = _read_le64(data, data_off + 8 * i)
        data_key = (data_val ^ _read_le64(secret, secret_off + 8 * i)) & _MASK64
        acc[i ^ 1] = (acc[i ^ 1] + data_val) & _MASK64
        acc[i] = (acc[i] + ((data_key & _MASK32) * (data_key >> 32))) & _MASK64


def _scramble_acc(acc: list[int], secret: bytes, secret_off: int) -> None:
    for i in range(_ACC_NB):
        key64 = _read_le64(secret, secret_off + 8 * i)
        acc64 = acc[i]
        acc64 ^= acc64 >> 47
        acc64 ^= key64
        acc[i] = (acc64 * _PRIME32_1) & _MASK64


def _merge_accs(acc: list[int], secret: bytes, secret_off: int, start: int) -> int:
    result64 = start & _MASK64
    for i in range(4):
        result64 = (
            result64
            + _mul128_fold64(
                acc[2 * i] ^ _read_le64(secret, secret_off + 16 * i),
                acc[2 * i + 1] ^ _read_le64(secret, secret_off + 16 * i + 8),
            )
        ) & _MASK64
    return _xxh3_avalanche(result64)


def _hash_long(data: bytes, secret: bytes) -> int:
    n = len(data)
    acc = [
        _PRIME32_3,
        _PRIME64_1,
        _PRIME64_2,
        _PRIME64_3,
        _PRIME64_4,
        _PRIME32_2,
        _PRIME64_5,
        _PRIME32_1,
    ]
    nb_stripes_per_block = (len(secret) - _STRIPE_LEN) // _SECRET_CONSUME_RATE
    block_len = _STRIPE_LEN * nb_stripes_per_block
    nb_blocks = (n - 1) // block_len

    for blk in range(nb_blocks):
        blk_off = blk * block_len
        for s in range(nb_stripes_per_block):
            _accumulate_512(
                acc,
                data,
                blk_off + s * _STRIPE_LEN,
                secret,
                s * _SECRET_CONSUME_RATE,
            )
        _scramble_acc(acc, secret, len(secret) - _STRIPE_LEN)

    last_blk_off = nb_blocks * block_len
    nb_stripes = ((n - 1) - last_blk_off) // _STRIPE_LEN
    for s in range(nb_stripes):
        _accumulate_512(
            acc,
            data,
            last_blk_off + s * _STRIPE_LEN,
            secret,
            s * _SECRET_CONSUME_RATE,
        )
    # Last stripe overlaps the end of input
    _accumulate_512(
        acc,
        data,
        n - _STRIPE_LEN,
        secret,
        len(secret) - _STRIPE_LEN - 7,
    )
    return _merge_accs(acc, secret, 11, (n * _PRIME64_1) & _MASK64)


def xxh3_64_with_seed(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Compute XXH3-64 hash with a 64-bit seed."""
    buf = bytes(data)
    seed &= _MASK64
    n = len(buf)
    if n <= 16:
        if n > 8:
            return _len_9to16(buf, K_SECRET, seed)
        if n >= 4:
            return _len_4to8(buf, K_SECRET, seed)
        if n > 0:
            return _len_1to3(buf, K_SECRET, seed)
        return _len_0(K_SECRET, seed)
    if n <= 128:
        return _len_17to128(buf, K_SECRET, seed)
    if n <= _MIDSIZE_MAX:
        return _len_129to240(buf, K_SECRET, seed)
    secret = K_SECRET if seed == 0 else _init_custom_secret(seed)
    return _hash_long(buf, secret)
