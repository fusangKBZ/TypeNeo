"""Step 2 (A1-02): ARPA / KenLM text model to `TNGM1` compiler.

Supports:
- Parsing standard KenLM/SRILM ARPA files (1..5-gram, log10 probabilities & backoff weights)
- Building a deterministic smoothed N-gram model directly from a tokenized corpus (no C++ kenlm required)
- Compiling to `TNGM1` with any of the 6 spec quantization modes (`f32_ln`, `q16_ln`, `q8_ln`,
  `f32_log10`, `q16_log10`, `q8_log10`) and sorted-array or open-addressing hash-table layout
- Reporting float-to-quantization loss separately per `precision_contract`
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Mapping, Sequence

try:
    from .binary_compiler import (
        BOS_WORD_ID,
        EOS_WORD_ID,
        LN_10,
        UNK_WORD_ID,
        compile_tngm1,
        sha256_hex,
    )
    from .xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable
except ImportError:
    from binary_compiler import (
        BOS_WORD_ID,
        EOS_WORD_ID,
        LN_10,
        UNK_WORD_ID,
        compile_tngm1,
        sha256_hex,
    )
    from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable


def parse_arpa_text(
    arpa_text: str,
    word_to_id: Mapping[str, int],
    *,
    input_log_base: str = "log10",
) -> tuple[int, list[tuple[float, float]], dict[int, dict[tuple[int, ...], tuple[float, float]]]]:
    """Parse an ARPA N-gram model text and convert scores to unified natural log `ln`.

    Special tokens `<s>` -> `BOS_WORD_ID (1)`, `</s>` -> `EOS_WORD_ID (2)`,
    `<unk>` -> `UNK_WORD_ID (0)`.
    """
    if input_log_base not in ("log10", "ln"):
        raise ValueError(f"Unsupported input_log_base: {input_log_base!r}")
    factor = LN_10 if input_log_base == "log10" else 1.0

    vocab_size = max(word_to_id.values()) + 1
    unigrams: list[tuple[float, float]] = [(-12.0, 0.0) for _ in range(vocab_size)]
    higher_orders: dict[int, dict[tuple[int, ...], tuple[float, float]]] = {}
    max_order = 1
    current_order = 0

    def map_token(tok: str) -> int:
        if tok == "<unk>":
            return UNK_WORD_ID
        if tok in ("<s>", "<bos>"):
            return BOS_WORD_ID
        if tok in ("</s>", "<eos>"):
            return EOS_WORD_ID
        return word_to_id.get(tok, UNK_WORD_ID)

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

        wids = tuple(map_token(tok) for tok in words_part)
        if current_order == 1:
            unigrams[wids[0]] = (prob_ln, bow_ln)
        else:
            higher_orders[current_order][wids] = (prob_ln, bow_ln)

    return max(2, max_order), unigrams, higher_orders


def build_ngram_model_from_corpus(
    tokenized_sentences: Sequence[Sequence[str]],
    word_to_id: Mapping[str, int],
    *,
    order: int = 3,
    smoothing_k: float = 0.1,
) -> tuple[list[tuple[float, float]], dict[int, dict[tuple[int, ...], tuple[float, float]]]]:
    """Build deterministic add-k smoothed N-gram probabilities in natural log `ln`."""
    if not (2 <= order <= 5):
        raise ValueError(f"Order must be 2..5, got {order}")
    vocab_size = max(word_to_id.values()) + 1

    uni_counts: Counter[int] = Counter()
    ctx_counts: dict[int, Counter[tuple[int, ...]]] = {n: Counter() for n in range(2, order + 1)}
    ngram_counts: dict[int, Counter[tuple[int, ...]]] = {n: Counter() for n in range(2, order + 1)}

    for sent in tokenized_sentences:
        seq = [BOS_WORD_ID] + [word_to_id.get(tok, UNK_WORD_ID) for tok in sent] + [EOS_WORD_ID]
        for w in seq:
            uni_counts[w] += 1
        for n in range(2, order + 1):
            for i in range(len(seq) - n + 1):
                ng = tuple(seq[i : i + n])
                ngram_counts[n][ng] += 1
                ctx_counts[n][ng[:-1]] += 1

    total_uni = sum(uni_counts.values()) + smoothing_k * vocab_size
    unigrams: list[tuple[float, float]] = []
    # Slight deterministic backoff weight so higher-order fallback is realistic
    for wid in range(vocab_size):
        p = (uni_counts.get(wid, 0) + smoothing_k) / total_uni
        bow = -0.35 if wid in ctx_counts.get(2, {}) else -0.15
        unigrams.append((math.log(p), bow))

    higher_orders: dict[int, dict[tuple[int, ...], tuple[float, float]]] = {}
    for n in range(2, order + 1):
        tbl: dict[tuple[int, ...], tuple[float, float]] = {}
        for ng, cnt in sorted(ngram_counts[n].items()):
            denom = ctx_counts[n][ng[:-1]] + smoothing_k * vocab_size
            p = (cnt + smoothing_k) / denom
            bow = 0.0 if n == order else -0.25
            tbl[ng] = (math.log(p), bow)
        higher_orders[n] = tbl

    return unigrams, higher_orders


def export_arpa(
    unigrams: Sequence[tuple[float, float]],
    higher_orders: Mapping[int, Mapping[tuple[int, ...], tuple[float, float]]],
    id_to_word: Mapping[int, str],
    *,
    order: int = 3,
) -> str:
    """Export an in-memory `ln` N-gram model to standard log10 ARPA text."""
    lines = ["\\data\\", f"ngram 1={len(unigrams)}"]
    for n in range(2, order + 1):
        lines.append(f"ngram {n}={len(higher_orders.get(n, {}))}")
    lines.append("")
    lines.append("\\1-grams:")
    for wid, (p_ln, b_ln) in enumerate(unigrams):
        tok = id_to_word.get(wid, "<unk>")
        if tok == "<bos>":
            tok = "<s>"
        elif tok == "<eos>":
            tok = "</s>"
        lines.append(f"{p_ln / LN_10:.7f}\t{tok}\t{b_ln / LN_10:.7f}")
    for n in range(2, order + 1):
        lines.append("")
        lines.append(f"\\{n}-grams:")
        for ng, (p_ln, b_ln) in sorted(higher_orders.get(n, {}).items()):
            toks = []
            for wid in ng:
                tok = id_to_word.get(wid, "<unk>")
                if tok == "<bos>":
                    tok = "<s>"
                elif tok == "<eos>":
                    tok = "</s>"
                toks.append(tok)
            if n < order:
                lines.append(f"{p_ln / LN_10:.7f}\t{' '.join(toks)}\t{b_ln / LN_10:.7f}")
            else:
                lines.append(f"{p_ln / LN_10:.7f}\t{' '.join(toks)}")
    lines.append("")
    lines.append("\\end\\")
    lines.append("")
    return "\n".join(lines)


def compile_arpa_to_tngm1(
    arpa_path: Path,
    vocab_json_path: Path,
    out_path: Path,
    *,
    xiaohe_table_path: Path = DEFAULT_XIAOHE_TABLE_PATH,
    quant_mode: str = "q16_ln",
    use_hash_table: bool = False,
    input_log_base: str = "log10",
) -> dict[str, object]:
    table = XiaoheTable.load(xiaohe_table_path)
    vocab_records = json.loads(vocab_json_path.read_text(encoding="utf-8"))
    word_to_id: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    for rec in vocab_records:
        word_to_id.setdefault(str(rec["word"]), int(rec["word_id"]))

    order, unigrams, higher_orders = parse_arpa_text(
        arpa_path.read_text(encoding="utf-8"),
        word_to_id,
        input_log_base=input_log_base,
    )
    blob, report = compile_tngm1(
        table.sha256_bytes,
        len(unigrams),
        unigrams,
        higher_orders,
        order=order,
        quant_mode=quant_mode,
        use_hash_table=use_hash_table,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    report["output_file"] = str(out_path)
    report["size_bytes"] = len(blob)
    report["sha256"] = sha256_hex(blob)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile ARPA N-gram model to TNGM1")
    parser.add_argument("--arpa", type=Path, required=True, help="Input ARPA file path")
    parser.add_argument("--vocab", type=Path, required=True, help="zh_lexicon_xiaohe.json path")
    parser.add_argument("--out", type=Path, required=True, help="Output .tngm1 file path")
    parser.add_argument("--xiaohe-table", type=Path, default=DEFAULT_XIAOHE_TABLE_PATH)
    parser.add_argument(
        "--quant-mode",
        choices=("f32_ln", "q16_ln", "q8_ln", "f32_log10", "q16_log10", "q8_log10"),
        default="q16_ln",
    )
    parser.add_argument("--hash-table", action="store_true", help="Emit open-addressing hash table")
    parser.add_argument("--input-log-base", choices=("log10", "ln"), default="log10")
    args = parser.parse_args()
    report = compile_arpa_to_tngm1(
        args.arpa,
        args.vocab,
        args.out,
        xiaohe_table_path=args.xiaohe_table,
        quant_mode=args.quant_mode,
        use_hash_table=args.hash_table,
        input_log_base=args.input_log_base,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
