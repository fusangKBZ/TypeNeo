#!/usr/bin/env python3
"""Criterion first-pass decode regression gate (W0-03).

Checks ONLY the 3 first-pass decode benchmarks (excludes neural ONNX benches):
  - <= 5.0 ms: PASS
  - (5.0, 8.0] ms: WARN (review, non-blocking)
  - > 8.0 ms: FAIL (blocking, exit code 1)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIRST_PASS_BENCHES: tuple[str, ...] = (
    "single_key_and_syllable_decode",
    "long_sentence_12char_24key_decode",
    "long_sentence_24key_with_personal_and_touch_ema",
)
WARN_MS = 5.0
FAIL_MS = 8.0


def main() -> int:
    ap = argparse.ArgumentParser(description="TypeNeo Criterion first-pass latency gate")
    ap.add_argument(
        "--criterion-dir",
        type=Path,
        default=Path("rust-core/target/criterion"),
        help="Path to Criterion output directory",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    rows: list[dict[str, object]] = []
    any_fail = False
    any_missing = False

    print("## Criterion First-Pass Decode Gate")
    print("| Benchmark | Mean (ms) | Median (ms) | Status |")
    print("| :--- | ---: | ---: | :---: |")

    for name in FIRST_PASS_BENCHES:
        est_path = args.criterion_dir / name / "new" / "estimates.json"
        if not est_path.is_file():
            any_missing = True
            print(f"| `{name}` | N/A | N/A | MISSING |")
            rows.append({"bench": name, "status": "MISSING", "mean_ms": None, "median_ms": None})
            continue
        data = json.loads(est_path.read_text(encoding="utf-8"))
        mean_ms = float(data["mean"]["point_estimate"]) / 1_000_000.0
        median_ms = float(data["median"]["point_estimate"]) / 1_000_000.0
        if mean_ms > FAIL_MS:
            status = "FAIL"
            any_fail = True
        elif mean_ms > WARN_MS:
            status = "WARN (review)"
        else:
            status = "PASS"
        print(f"| `{name}` | {mean_ms:.4f} | {median_ms:.4f} | **{status}** |")
        rows.append(
            {
                "bench": name,
                "mean_ms": round(mean_ms, 6),
                "median_ms": round(median_ms, 6),
                "status": status,
            }
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"warn_ms": WARN_MS, "fail_ms": FAIL_MS, "results": rows}, indent=2),
            encoding="utf-8",
        )

    if any_fail or any_missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
