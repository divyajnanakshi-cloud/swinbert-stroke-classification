"""Predict technique attributes for clips with a trained model.

Single clip::

    python -m stroke_classifier.infer --model-dir outputs/run/best --video clip.mp4

A whole split (writes ``ground_truth_<attr>`` and ``pred_<attr>`` columns)::

    python -m stroke_classifier.infer --model-dir outputs/run/best \\
        --csv data/splits/val.csv --out outputs/val_pred.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from stroke_classifier.labels import LABELS_FILE, LabelSpace

log = logging.getLogger(__name__)


class Predictor:
    """Load a saved model directory and predict attribute labels for clips."""

    def __init__(self, model_dir: str | Path, num_frames: int = 16, device: str | None = None) -> None:
        import torch
        from transformers import AutoImageProcessor

        from stroke_classifier.model import StrokeClassifier
        from stroke_classifier.video import processor_input_size

        model_dir = Path(model_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = StrokeClassifier.load(model_dir, map_location=self.device).to(self.device).eval()
        self.labels = LabelSpace.load(model_dir / LABELS_FILE)
        proc = AutoImageProcessor.from_pretrained(model_dir)
        self.size = processor_input_size(proc)
        self.mean, self.std = proc.image_mean, proc.image_std
        self.num_frames = num_frames

    def predict(self, video_path: str | Path) -> dict[str, str]:
        from stroke_classifier.video import read_clip, to_pixel_values

        frames = read_clip(video_path, self.num_frames)
        pixels = to_pixel_values(frames, self.size, self.mean, self.std).unsqueeze(0).to(self.device)
        return self.labels.decode(self.model.predict(pixels)[0])


def predict_table(predictor: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Add ``pred_<attr>`` (and ``ground_truth_<attr>`` when present) columns."""
    attrs = predictor.labels.attributes
    preds: dict[str, list[str]] = {a: [] for a in attrs}
    for i, path in enumerate(df["video_path"], 1):
        log.info("[%d/%d] %s", i, len(df), path)
        try:
            result = predictor.predict(path)
        except Exception as exc:  # noqa: BLE001
            log.error("Failed on %s: %s", path, exc)
            result = {a: "Error" for a in attrs}
        for a in attrs:
            preds[a].append(result[a])
    out = df.copy()
    for a in attrs:
        if a in out.columns:
            out[f"ground_truth_{a}"] = out[a]
        out[f"pred_{a}"] = preds[a]
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="single clip")
    src.add_argument("--csv", help="split CSV with a video_path column")
    parser.add_argument("--out", default="outputs/predictions.csv", help="output CSV for --csv mode")
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    predictor = Predictor(args.model_dir, args.num_frames, args.device)
    if args.video:
        print(json.dumps(predictor.predict(args.video), indent=2))
        return
    out = predict_table(predictor, pd.read_csv(args.csv))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    log.info("Predictions saved to %s", args.out)


if __name__ == "__main__":
    main()
