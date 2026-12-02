"""Video decoding and frame preprocessing shared by training and inference."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

# ImageNet statistics, used by the TimeSformer image processor.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def sample_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Pick ``num_frames`` indices spread uniformly over a clip.

    Short clips are padded by repeating the last frame, so the model always sees a
    fixed-length sequence.
    """
    if total_frames <= 0:
        raise ValueError("Clip has no frames")
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if total_frames >= num_frames:
        return np.linspace(0, total_frames - 1, num_frames).round().astype(int).tolist()
    return list(range(total_frames)) + [total_frames - 1] * (num_frames - total_frames)


def read_clip(path: str | Path, num_frames: int = 16) -> np.ndarray:
    """Decode a clip and return ``num_frames`` RGB frames as ``uint8 [T, H, W, 3]``."""
    import cv2

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"Could not decode any frames from {path}")
    idx = sample_frame_indices(len(frames), num_frames)
    return np.stack([frames[i] for i in idx])


def to_pixel_values(
    frames: np.ndarray,
    size: tuple[int, int] = (224, 224),
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
):
    """Convert ``uint8 [T, H, W, 3]`` frames to a normalised float tensor ``[T, 3, h, w]``.

    Steps: scale to [0, 1], resize to ``size`` (height, width), normalise per channel.
    """
    import torch
    import torch.nn.functional as F

    video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    video = F.interpolate(video, size=tuple(size), mode="bilinear", align_corners=False)
    mean_t = torch.tensor(mean, dtype=video.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=video.dtype).view(1, 3, 1, 1)
    return (video - mean_t) / std_t


def processor_input_size(processor: object, default: int = 224) -> tuple[int, int]:
    """Model input ``(height, width)`` from a Hugging Face image processor.

    Prefers ``crop_size`` (the final size TimeSformer/VideoMAE expect), then ``size``.
    """
    for attr in ("crop_size", "size"):
        spec = getattr(processor, attr, None) or {}
        if "height" in spec and "width" in spec:
            return int(spec["height"]), int(spec["width"])
        if "shortest_edge" in spec:
            return int(spec["shortest_edge"]), int(spec["shortest_edge"])
    return default, default
