from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect transformer experiment metrics into one comparison table.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/transformer"))
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict] = []

    if not args.artifacts_dir.exists():
        raise SystemExit(f"Artifacts directory does not exist: {args.artifacts_dir}")

    for run_dir in sorted(path for path in args.artifacts_dir.iterdir() if path.is_dir()):
        metrics_path = run_dir / "metrics.json"
        dry_run_path = run_dir / "dry_run_summary.json"

        if metrics_path.exists():
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            payload["artifact_dir"] = str(run_dir)
            payload["status"] = "trained"
            rows.append(payload)
        elif dry_run_path.exists():
            payload = json.loads(dry_run_path.read_text(encoding="utf-8"))
            payload["artifact_dir"] = str(run_dir)
            payload["status"] = "dry-run"
            rows.append(payload)

    if not rows:
        raise SystemExit(f"No metrics.json or dry_run_summary.json files found under {args.artifacts_dir}")

    frame = pd.DataFrame(rows)
    sort_col = "f1" if "f1" in frame.columns else frame.columns[0]
    frame = frame.sort_values(by=sort_col, ascending=False).reset_index(drop=True)

    key_cols = [
        col
        for col in [
            "model_name",
            "run_name",
            "sample_size",
            "max_length",
            "epochs",
            "batch_size",
            "f1",
            "roc_auc",
            "accuracy",
            "precision",
            "recall",
            "status",
            "run_started_at_utc",
            "artifact_dir",
        ]
        if col in frame.columns
    ]
    display_frame = frame[key_cols] if key_cols else frame
    print(display_frame.to_string(index=False))

    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        display_frame.to_csv(args.output_path, index=False)
        print(f"\nSaved comparison table to {args.output_path}")


if __name__ == "__main__":
    main()
