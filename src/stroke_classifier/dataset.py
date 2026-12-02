"""PyTorch dataset and collator for annotated stroke clips."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from stroke_classifier.labels import LabelSpace
from stroke_classifier.video import IMAGENET_MEAN, IMAGENET_STD, read_clip, to_pixel_values

log = logging.getLogger(__name__)


class StrokeClipDataset(Dataset):
    """One item per clip: frames, per-attribute class indices and a text description.

    Args:
        table: split CSV path or DataFrame with a ``video_path`` column plus one column
            per attribute in ``label_space``.
        label_space: attribute vocabularies (build it from the training split).
        num_frames: frames sampled uniformly per clip.
        size: model input ``(height, width)``.
        mean, std: per-channel normalisation (taken from the encoder's image processor).
        loader: ``(path, num_frames) -> uint8 [T, H, W, 3]``; injectable for tests.
    """

    def __init__(
        self,
        table: str | Path | pd.DataFrame,
        label_space: LabelSpace,
        num_frames: int = 16,
        size: tuple[int, int] = (224, 224),
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        loader: Callable[[str, int], np.ndarray] = read_clip,
    ) -> None:
        df = table if isinstance(table, pd.DataFrame) else pd.read_csv(table)
        missing = {"video_path", *label_space.attributes} - set(df.columns)
        if missing:
            raise ValueError(f"Split table is missing columns: {sorted(missing)}")
        self.records = df.to_dict("records")
        self.labels = label_space
        self.num_frames = num_frames
        self.size = tuple(size)
        self.mean, self.std = mean, std
        self.loader = loader

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any] | None:
        rec = self.records[idx]
        try:
            frames = self.loader(str(rec["video_path"]), self.num_frames)
        except Exception as exc:  # noqa: BLE001 - a corrupt clip should not stop training
            log.warning("Skipping %s: %s", rec["video_path"], exc)
            return None
        return {
            "pixel_values": to_pixel_values(frames, self.size, self.mean, self.std),
            "class_labels": torch.tensor(self.labels.encode(rec), dtype=torch.long),
            "text": self.labels.describe(rec),
        }


class StrokeCollator:
    """Batch items, tokenise the text targets and mask padding with ``-100``."""

    def __init__(self, tokenizer: Any, max_length: int = 50) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, items: list[dict[str, Any] | None]) -> dict[str, torch.Tensor]:
        items = [it for it in items if it is not None]
        if not items:
            raise RuntimeError("Every clip in this batch failed to load")
        batch = {
            "pixel_values": torch.stack([it["pixel_values"] for it in items]),
            "class_labels": torch.stack([it["class_labels"] for it in items]),
        }
        tok = self.tokenizer(
            [it["text"] for it in items],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = tok.input_ids.clone()
        labels[tok.attention_mask == 0] = -100
        batch["labels"] = labels
        return batch
