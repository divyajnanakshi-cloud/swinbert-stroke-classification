import numpy as np
import pandas as pd
import pytest

from stroke_classifier.config import apply_override, load_config
from stroke_classifier.evaluate import evaluate_predictions
from stroke_classifier.labels import LabelSpace
from stroke_classifier.metrics import attribute_metrics

RECORDS = [
    {"leg_stance": "wide", "movement": "good"},
    {"leg_stance": "narrow", "movement": "poor"},
    {"leg_stance": "wide", "movement": "average"},
]


def test_label_space_sorted_and_round_trip(tmp_path):
    ls = LabelSpace.from_records(RECORDS, ["leg_stance", "movement"])
    assert ls.classes == {"leg_stance": ["narrow", "wide"], "movement": ["average", "good", "poor"]}
    assert ls.encode(RECORDS[0]) == [1, 1]
    assert ls.decode([0, 2]) == {"leg_stance": "narrow", "movement": "poor"}
    assert ls.describe(RECORDS[1]) == "leg_stance: narrow, movement: poor"
    ls.save(tmp_path / "labels.json")
    assert LabelSpace.load(tmp_path / "labels.json") == ls


def test_label_space_unknown_class():
    ls = LabelSpace.from_records(RECORDS, ["leg_stance"])
    with pytest.raises(KeyError):
        ls.encode({"leg_stance": "crossed"})


def test_attribute_metrics():
    y_true = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
    y_pred = np.array([[0, 1], [1, 0], [1, 0], [1, 0]])
    m = attribute_metrics(y_true, y_pred, ["a", "b"])
    assert m["a/accuracy"] == pytest.approx(0.75)
    assert m["b/accuracy"] == pytest.approx(0.75)
    assert m["mean_accuracy"] == pytest.approx(0.75)
    assert m["exact_match"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        attribute_metrics(y_true, y_pred, ["a"])


def test_evaluate_predictions_skips_failed_clips():
    df = pd.DataFrame(
        {
            "video_path": ["a", "b", "c"],
            "ground_truth_leg_stance": ["wide", "narrow", "wide"],
            "pred_leg_stance": ["wide", "wide", "Error"],
        }
    )
    m = evaluate_predictions(df)
    assert m["num_clips"] == 2
    assert m["leg_stance/accuracy"] == pytest.approx(0.5)


def test_default_config_and_overrides():
    cfg = load_config(overrides=["train.epochs=3", "model.pooling=cls"])
    assert cfg["train"]["epochs"] == 3
    assert cfg["model"]["pooling"] == "cls"
    assert "overall lift" in cfg["attributes"]
    with pytest.raises(ValueError):
        apply_override(cfg, "no_equals_sign")
