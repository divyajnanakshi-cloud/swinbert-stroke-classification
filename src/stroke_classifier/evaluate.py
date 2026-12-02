"""Score a predictions CSV produced by ``stroke_classifier.infer``.

Usage::

    python -m stroke_classifier.evaluate --pred outputs/val_pred.csv --out outputs/val_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from stroke_classifier.metrics import attribute_metrics


def attributes_in(df: pd.DataFrame) -> list[str]:
    """Attributes that have both ``ground_truth_<a>`` and ``pred_<a>`` columns."""
    return [c[len("pred_"):] for c in df.columns
            if c.startswith("pred_") and f"ground_truth_{c[len('pred_'):]}" in df.columns]


def evaluate_predictions(df: pd.DataFrame) -> dict[str, float]:
    """Per-attribute accuracy / macro-F1; rows whose clip failed to load are dropped."""
    attrs = attributes_in(df)
    if not attrs:
        raise ValueError("No ground_truth_<attr> / pred_<attr> column pairs found")
    pred_cols = [f"pred_{a}" for a in attrs]
    ok = ~df[pred_cols].isin(["Error", "Not Found"]).any(axis=1)
    df = df[ok]
    y_true = df[[f"ground_truth_{a}" for a in attrs]].astype(str).to_numpy()
    y_pred = df[pred_cols].astype(str).to_numpy()
    metrics = attribute_metrics(y_true, y_pred, attrs)
    metrics["num_clips"] = int(len(df))
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", required=True, help="CSV written by stroke_classifier.infer --csv")
    parser.add_argument("--out", default=None, help="optional JSON file for the metrics")
    args = parser.parse_args(argv)

    metrics = evaluate_predictions(pd.read_csv(args.pred))
    text = json.dumps(metrics, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
