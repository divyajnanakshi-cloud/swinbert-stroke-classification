"""Dataset preparation: cut stroke clips, resize them, and build train/val/test splits.

Pipeline (all steps are idempotent; existing outputs are skipped):

1. ``cut_clips``     - read the annotation sheet and cut one clip per stroke from the
                       raw match/practice video (with a short pre-roll for context).
2. ``resize_clips``  - rescale every clip so its short edge is ``short_edge`` pixels.
3. ``build_splits``  - join clips back to their annotation rows, shuffle with a fixed
                       seed and write ``train.csv`` / ``val.csv`` / ``test.csv`` with a
                       ``video_path`` column plus one column per attribute.

Run with ``python -m stroke_classifier.data.prepare --config configs/default.yaml``.
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

log = logging.getLogger(__name__)

# Columns in the annotation sheet that describe *where* a stroke is, not *how* it was played.
SOURCE_COL = "video source"
START_COL = "time start"
END_COL = "time end"
STROKE_COL = "stroke number"
LOCATION_COLS = (SOURCE_COL, START_COL, END_COL, STROKE_COL)


# --------------------------------------------------------------------------- helpers
def convert_to_seconds(time_str: str) -> float | None:
    """Convert an annotation timestamp to seconds.

    Supported formats (the fractional part is in hundredths of a second):

    * ``"12.5"``      -> 12.5
    * ``"12:50"``     -> 12.5   (seconds:hundredths)
    * ``"1:12:50"``   -> 72.5   (minutes:seconds:hundredths)

    Returns ``None`` for anything that cannot be parsed.
    """
    try:
        parts = str(time_str).strip().split(":")
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            seconds, hundredths = parts
            return float(seconds) + float(hundredths) / 100
        if len(parts) == 3:
            minutes, seconds, hundredths = parts
            return int(minutes) * 60 + float(seconds) + float(hundredths) / 100
    except ValueError:
        pass
    log.error("Could not parse time %r", time_str)
    return None


def clip_name(video_source: str, stroke_number: Any, tag: str = "lift") -> str:
    """File name of the clip for one stroke, e.g. ``match01_lift_3.mp4``."""
    return f"{Path(str(video_source)).stem}_{tag}_{stroke_number}.mp4"


def parse_clip_name(filename: str, tag: str = "lift") -> tuple[str, str]:
    """Inverse of :func:`clip_name`: return ``(source_video_file, stroke_number)``."""
    stem = Path(filename).stem
    marker = f"_{tag}_"
    if marker not in stem:
        raise ValueError(f"{filename!r} does not contain {marker!r}")
    source, stroke = stem.rsplit(marker, 1)
    return f"{source}.mp4", stroke


def short_edge_size(width: int, height: int, short_edge: int) -> tuple[int, int]:
    """New ``(width, height)`` so the shorter side equals ``short_edge``.

    Aspect ratio is preserved; videos already smaller than ``short_edge`` are kept
    as they are (no upscaling). Dimensions are rounded to even numbers so common
    codecs accept them.
    """
    if min(width, height) <= short_edge:
        return width, height
    scale = short_edge / min(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    return new_w - new_w % 2, new_h - new_h % 2


def split_records(
    records: Sequence[Any], train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[Any], list[Any], list[Any]]:
    """Shuffle deterministically and split into train / val / test lists."""
    if not 0 < train_ratio < 1 or not 0 <= val_ratio < 1 or train_ratio + val_ratio > 1:
        raise ValueError("Ratios must satisfy 0 < train, 0 <= val and train + val <= 1")
    items = list(records)
    random.Random(seed).shuffle(items)
    n_train = int(len(items) * train_ratio)
    n_val = int(len(items) * val_ratio)
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


def match_clips_to_annotations(
    annotations: pd.DataFrame, clip_files: Sequence[str], clip_dir: str | Path, tag: str = "lift"
) -> pd.DataFrame:
    """Attach each clip file to its own annotation row.

    Clips are matched on *both* the source video and the stroke number, so several
    strokes cut from the same video keep their individual labels.

    Returns a frame with a ``video_path`` column followed by the annotation columns
    (location columns removed).
    """
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in annotations.to_dict("records"):
        lookup.setdefault((str(rec[SOURCE_COL]), str(rec[STROKE_COL])), rec)

    rows = []
    for fname in sorted(clip_files):
        try:
            key = parse_clip_name(fname, tag)
        except ValueError:
            log.warning("Skipping unrecognised clip name %s", fname)
            continue
        if key not in lookup:
            log.warning("No annotation row for clip %s", fname)
            continue
        rows.append({"video_path": str(Path(clip_dir) / fname), **lookup[key]})

    out = pd.DataFrame(rows)
    return out.drop(columns=[c for c in LOCATION_COLS if c in out.columns])


# --------------------------------------------------------------------------- video steps
def cut_clips(annotations: pd.DataFrame, raw_dir: str | Path, clip_dir: str | Path,
              tag: str = "lift", pre_roll: float = 1.0) -> int:
    """Cut one clip per annotated stroke. Returns the number of clips written."""
    try:  # moviepy >= 2
        from moviepy import VideoFileClip
    except ImportError:  # moviepy 1.x
        from moviepy.video.io.VideoFileClip import VideoFileClip

    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for _, row in annotations.iterrows():
        source = str(row[SOURCE_COL])
        start, end = convert_to_seconds(row[START_COL]), convert_to_seconds(row[END_COL])
        if start is None or end is None:
            log.warning("Skipping %s: invalid time format", source)
            continue
        start = max(0.0, start - pre_roll)
        out_path = clip_dir / clip_name(source, row[STROKE_COL], tag)
        src_path = Path(raw_dir) / source
        if out_path.exists():
            continue
        if not src_path.exists():
            log.warning("Source video not found: %s", src_path)
            continue
        try:
            with VideoFileClip(str(src_path)) as video:
                if end > video.duration:
                    log.warning("End %.2fs beyond duration of %s, skipping", end, source)
                    continue
                cut = video.subclipped(start, end) if hasattr(video, "subclipped") else video.subclip(start, end)
                cut.write_videofile(str(out_path), codec="libx264", audio=False, logger=None)
                written += 1
        except Exception as exc:  # noqa: BLE001 - keep going over a large batch
            log.error("Failed to cut %s: %s", source, exc)
    return written


def resize_clips(input_dir: str | Path, output_dir: str | Path, short_edge: int = 256) -> int:
    """Rescale every ``.mp4`` in ``input_dir`` to the given short edge."""
    import cv2

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for in_path in sorted(Path(input_dir).glob("*.mp4")):
        out_path = output_dir / in_path.name
        if out_path.exists():
            continue
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            log.error("Cannot open %s", in_path)
            continue
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        size = short_edge_size(width, height, short_edge)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 cap.get(cv2.CAP_PROP_FPS), size)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, size))
        cap.release()
        writer.release()
        written += 1
    return written


def build_splits(annotations: pd.DataFrame, video_dir: str | Path, split_dir: str | Path,
                 tag: str = "lift", train_ratio: float = 0.8, val_ratio: float = 0.1,
                 seed: int = 42) -> dict[str, int]:
    """Write ``train.csv``, ``val.csv`` and ``test.csv``; return their sizes."""
    clip_files = [p.name for p in Path(video_dir).glob("*.mp4")]
    table = match_clips_to_annotations(annotations, clip_files, video_dir, tag)
    train, val, test = split_records(table.to_dict("records"), train_ratio, val_ratio, seed)
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        pd.DataFrame(rows, columns=table.columns).to_csv(split_dir / f"{name}.csv", index=False)
        sizes[name] = len(rows)
    return sizes


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    from stroke_classifier.config import load_config

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--steps", nargs="+", default=["cut", "resize", "split"],
                        choices=["cut", "resize", "split"])
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    d = load_config(args.config, args.set)["data"]
    annotations = pd.read_csv(d["annotations_csv"])
    if "cut" in args.steps:
        log.info("Cut %d clips", cut_clips(annotations, d["raw_video_dir"], d["clip_dir"],
                                            d["clip_tag"], d["pre_roll_seconds"]))
    if "resize" in args.steps:
        log.info("Resized %d clips", resize_clips(d["clip_dir"], d["resized_dir"], d["short_edge"]))
    if "split" in args.steps:
        sizes = build_splits(annotations, d["resized_dir"], d["split_dir"], d["clip_tag"],
                             d["train_ratio"], d["val_ratio"], d["seed"])
        log.info("Split sizes: %s", sizes)


if __name__ == "__main__":
    main()
