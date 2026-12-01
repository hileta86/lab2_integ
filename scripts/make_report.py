"""Build consolidated JSON summary and Markdown report for GitHub Actions Job Summary."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown report from CI metrics.")
    parser.add_argument("--metrics", default="metrics", type=Path)
    parser.add_argument("--artifacts", default="artifacts", type=Path)
    parser.add_argument("--out", default="metrics/report.md", type=Path)
    args = parser.parse_args()

    train_metrics = read_json(args.artifacts / "metrics.json")
    model_info = read_json(args.metrics / "model_info.json")
    verify_data = read_json(args.metrics / "verify.json")
    latency_data = read_json(args.metrics / "latency.json")

    commit = (os.getenv("GITHUB_SHA") or "local")[:7]
    event = os.getenv("GITHUB_EVENT_NAME") or "local"
    epochs_raw = train_metrics.get("epochs", os.getenv("EPOCHS"))
    epochs = int(epochs_raw) if epochs_raw is not None else None
    min_accuracy_raw = os.getenv("MIN_ACCURACY")
    min_accuracy = float(min_accuracy_raw) if min_accuracy_raw else None

    accuracy = train_metrics.get("accuracy", model_info.get("accuracy"))
    model_size_kb = train_metrics.get("model_size_kb", model_info.get("model_size_kb"))

    server_ms = latency_data.get("server_ms", {}) if isinstance(latency_data, dict) else {}
    client_ms = latency_data.get("client_ms", {}) if isinstance(latency_data, dict) else {}

    golden_passed = verify_data.get("passed")
    golden_total = verify_data.get("total")
    golden_ok = bool(verify_data.get("all_passed")) if verify_data else False
    accuracy_ok = (
        accuracy is not None and (min_accuracy is None or float(accuracy) >= min_accuracy)
    )
    overall_ok = golden_ok and accuracy_ok

    consolidated = {
        "commit": commit,
        "event": event,
        "epochs": epochs,
        "accuracy": accuracy,
        "min_accuracy": min_accuracy,
        "model_size_kb": model_size_kb,
        "latency_ms": server_ms,
        "client_latency_ms": client_ms,
        "golden_samples": {
            "passed": golden_passed,
            "total": golden_total,
        },
    }

    args.metrics.mkdir(parents=True, exist_ok=True)
    summary_json_path = args.metrics / "summary.json"
    summary_json_path.write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")

    status_badge = "PASS" if overall_ok else "FAIL"
    acc_text = f"{accuracy}%" if accuracy is not None else "N/A"
    gate_text = f">= {min_accuracy}%" if min_accuracy is not None else "N/A"
    size_text = f"{model_size_kb} KB" if model_size_kb is not None else "N/A"
    golden_text = (
        f"{golden_passed}/{golden_total}"
        if golden_passed is not None and golden_total is not None
        else "N/A"
    )

    lines: list[str] = [
        f"## ML Pipeline Verification Report ({status_badge})",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Commit | `{commit}` |",
        f"| Trigger event | `{event}` |",
        f"| Epochs | {epochs if epochs is not None else 'N/A'} |",
        f"| Test accuracy | {acc_text} (gate: {gate_text}) |",
        f"| Model size | {size_text} |",
        f"| Golden samples | {golden_text} |",
    ]

    if isinstance(server_ms, dict) and server_ms:
        lines.append(
            f"| Server latency (mean / p50 / p95) | "
            f"{server_ms.get('mean')} / {server_ms.get('p50')} / {server_ms.get('p95')} ms |"
        )
    if isinstance(client_ms, dict) and client_ms:
        lines.append(
            f"| Client latency (mean / p50 / p95) | "
            f"{client_ms.get('mean')} / {client_ms.get('p50')} / {client_ms.get('p95')} ms |"
        )

    samples = verify_data.get("samples", [])
    if isinstance(samples, list) and samples:
        lines.extend(
            [
                "",
                "### Golden Samples Check",
                "",
                "| Sample | Expected | Predicted | Confidence | Latency (ms) | Status |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for item in samples:
            if not isinstance(item, dict):
                continue
            status = "PASS" if item.get("passed") else "FAIL"
            conf = item.get("confidence")
            conf_str = f"{conf:.4f}" if isinstance(conf, (int, float)) else "N/A"
            lat = item.get("latency_ms")
            lat_str = f"{lat:.2f}" if isinstance(lat, (int, float)) else "N/A"
            lines.append(
                f"| `{item.get('file')}` | `{item.get('expected')}` | "
                f"`{item.get('predicted')}` | {conf_str} | {lat_str} | {status} |"
            )

    lines.extend(
        [
            "",
            "### Consolidated Metrics (`summary.json`)",
            "",
            "```json",
            json.dumps(consolidated, indent=2),
            "```",
            "",
        ]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
