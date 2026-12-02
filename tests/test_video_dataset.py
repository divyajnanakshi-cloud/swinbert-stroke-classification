import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from stroke_classifier.dataset import StrokeClipDataset, StrokeCollator  # noqa: E402
from stroke_classifier.labels import LabelSpace  # noqa: E402
from stroke_classifier.video import (  # noqa: E402
    processor_input_size,
    read_clip,
    sample_frame_indices,
    to_pixel_values,
)


def test_sample_frame_indices_uniform():
    idx = sample_frame_indices(100, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 99
    assert idx == sorted(idx)


def test_sample_frame_indices_pads_short_clips():
    assert sample_frame_indices(3, 5) == [0, 1, 2, 2, 2]
    with pytest.raises(ValueError):
        sample_frame_indices(0, 4)


def test_to_pixel_values_shape_and_normalisation():
    frames = np.full((4, 32, 48, 3), 255, dtype=np.uint8)
    px = to_pixel_values(frames, size=(16, 16), mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    assert px.shape == (4, 3, 16, 16)
    assert torch.allclose(px, torch.ones_like(px))


def test_read_clip_from_synthetic_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
    for i in range(10):
        writer.write(np.full((24, 32, 3), i * 20, dtype=np.uint8))
    writer.release()
    frames = read_clip(path, num_frames=16)
    assert frames.shape == (16, 24, 32, 3)


def test_processor_input_size():
    class Proc:
        crop_size = {"height": 224, "width": 224}
        size = {"shortest_edge": 256}

    assert processor_input_size(Proc()) == (224, 224)
    assert processor_input_size(object()) == (224, 224)


class FakeTokenizer:
    """Whitespace tokenizer that mimics the HF call signature used by the collator."""

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        ids = torch.zeros(len(texts), max_length, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, text in enumerate(texts):
            toks = [len(w) + 1 for w in text.split()][:max_length]
            ids[row, : len(toks)] = torch.tensor(toks)
            mask[row, : len(toks)] = 1
        return type("Enc", (), {"input_ids": ids, "attention_mask": mask})()


def test_dataset_and_collator():
    df = pd.DataFrame(
        {"video_path": ["a.mp4", "missing.mp4"], "leg_stance": ["wide", "narrow"], "movement": ["good", "poor"]}
    )
    labels = LabelSpace.from_records(df.to_dict("records"), ["leg_stance", "movement"])

    def loader(path, n):
        if "missing" in path:
            raise FileNotFoundError(path)
        return np.zeros((n, 20, 20, 3), dtype=np.uint8)

    ds = StrokeClipDataset(df, labels, num_frames=4, size=(8, 8), loader=loader)
    items = [ds[0], ds[1]]
    assert items[1] is None
    batch = StrokeCollator(FakeTokenizer(), max_length=10)(items)
    assert batch["pixel_values"].shape == (1, 4, 3, 8, 8)
    assert batch["class_labels"].tolist() == [[1, 0]]
    # "leg_stance: wide, movement: good" -> 4 tokens, the rest is masked padding
    assert (batch["labels"][0, 4:] == -100).all()
    assert (batch["labels"][0, :4] != -100).all()


def test_dataset_requires_attribute_columns():
    labels = LabelSpace({"leg_stance": ["wide"]})
    with pytest.raises(ValueError):
        StrokeClipDataset(pd.DataFrame({"video_path": ["a"]}), labels)
