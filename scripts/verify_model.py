"""Verify deployed KWS service predictions against golden reference samples."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Check KWS /predict against golden samples.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--expected", default="samples/expected.json", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    if not args.expected.is_file():
        raise SystemExit(f"Expected mapping file not found: {args.expected}")

    expected_map: dict[str, str] = json.loads(args.expected.read_text(encoding="utf-8"))
    if not expected_map:
        raise SystemExit("Expected mapping file is empty.")

    samples_dir = args.expected.parent
    endpoint = f"{args.url.rstrip('/')}/predict"
    results: list[dict[str, object]] = []
    passed = 0

    for filename, expected_label in expected_map.items():
        sample_path = samples_dir / filename
        if not sample_path.is_file():
            results.append(
                {
                    "file": filename,
                    "expected": expected_label,
                    "predicted": None,
                    "confidence": None,
                    "latency_ms": None,
                    "passed": False,
                    "error": f"File not found: {sample_path}",
                }
            )
            continue

        try:
            with sample_path.open("rb") as audio_file:
                response = requests.post(
                    endpoint,
                    files={"file": (sample_path.name, audio_file, "audio/wav")},
                    timeout=args.timeout,
                )
            response.raise_for_status()
            payload = response.json()
            predicted = payload.get("label")
            is_match = predicted == expected_label
            if is_match:
                passed += 1
            results.append(
                {
                    "file": filename,
                    "expected": expected_label,
                    "predicted": predicted,
                    "confidence": payload.get("confidence"),
                    "latency_ms": payload.get("latency_ms"),
                    "passed": is_match,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "file": filename,
                    "expected": expected_label,
                    "predicted": None,
                    "confidence": None,
                    "latency_ms": None,
                    "passed": False,
                    "error": str(exc),
                }
            )

    total = len(expected_map)
    summary = {
        "passed": passed,
        "total": total,
        "all_passed": passed == total,
        "samples": results,
    }
    output = json.dumps(summary, indent=2)
    print(output)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")

    if passed != total:
        print(f"Golden-sample check FAILED: {passed}/{total} passed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
