#!/usr/bin/env python3
"""Non-blocking asset/binary size trend report (Decision C / W0-03).

Always exits 0 — file sizes never block Release Decision A or B.
"""

from __future__ import annotations

import argparse
from pathlib import Path

TRACKED_ARTIFACTS: tuple[tuple[str, str, bool], ...] = (
    ("Core Lexicon (TNDAT1)", "app/src/main/assets/core_assets/core.tndat1", True),
    ("Language Model (TNGM1)", "app/src/main/assets/core_assets/lm.tngm1", True),
    ("EN Whitelist (TNENW1)", "app/src/main/assets/core_assets/en_whitelist.tnenw1", True),
    ("Hanzi-Xiaohe Map (TSV)", "app/src/main/assets/core_assets/hanzi_xiaohe_map.tsv", True),
    ("Rust FFI SO (arm64-v8a)", "app/src/main/jniLibs/arm64-v8a/librust_ime_core.so", True),
    ("Rust FFI SO (x86_64)", "app/src/main/jniLibs/x86_64/librust_ime_core.so", True),
    ("P3.5 Fusion Head MLP", "assets-prebuilt/rerank_v2_fusion/fusion_head_unified_pmi_mlp.onnx", False),
    ("P3.5 Backbone FP16 (gitignored)", "assets-prebuilt/rerank_v2_500k/rerank_fp16.onnx", False),
    ("Debug APK (com.typeneo.ime.dev)", "app/build/outputs/apk/debug/app-debug.apk", False),
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Non-blocking TypeNeo artifact size trend report")
    ap.add_argument("--root", type=Path, default=Path("."), help="Repository root path")
    args = ap.parse_args()

    print("## Artifact Size Trend Report (Non-Blocking · Decision C)")
    print("| Artifact | Path | Bytes | MiB | Status |")
    print("| :--- | :--- | ---: | ---: | :---: |")

    for label, rel, expected in TRACKED_ARTIFACTS:
        p = args.root / rel
        if p.is_file():
            size = p.stat().st_size
            mib = size / (1024.0 * 1024.0)
            print(f"| {label} | `{rel}` | {size:,} | {mib:.2f} | OK |")
        else:
            note = "MISSING" if expected else "ABSENT (optional)"
            print(f"| {label} | `{rel}` | — | — | {note} |")

    print("\n> Note: Per M3 Decision C, size figures are trend-only and NEVER block builds or releases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
