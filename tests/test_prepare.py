import pandas as pd
import pytest

from stroke_classifier.data.prepare import (
    clip_name,
    convert_to_seconds,
    match_clips_to_annotations,
    parse_clip_name,
    short_edge_size,
    split_records,
)


@pytest.mark.parametrize(
    "text, expected",
    [("12.5", 12.5), ("12:50", 12.5), ("1:12:50", 72.5), (" 3 ", 3.0), ("bad", None), ("1:2:3:4", None)],
)
def test_convert_to_seconds(text, expected):
    assert convert_to_seconds(text) == expected


def test_clip_name_round_trip():
    name = clip_name("match_01.mp4", 3, tag="lift")
    assert name == "match_01_lift_3.mp4"
    assert parse_clip_name(name, "lift") == ("match_01.mp4", "3")


def test_parse_clip_name_rejects_other_files():
    with pytest.raises(ValueError):
        parse_clip_name("random.mp4", "lift")


@pytest.mark.parametrize(
    "w, h, expected",
    [(1920, 1080, (454, 256)), (1080, 1920, (256, 454)), (200, 100, (200, 100)), (512, 512, (256, 256))],
)
def test_short_edge_size(w, h, expected):
    assert short_edge_size(w, h, 256) == expected


def test_split_records_is_deterministic_and_complete():
    data = list(range(100))
    a = split_records(data, 0.8, 0.1, seed=1)
    b = split_records(data, 0.8, 0.1, seed=1)
    assert a == b
    assert [len(s) for s in a] == [80, 10, 10]
    assert sorted(a[0] + a[1] + a[2]) == data


def test_split_records_validates_ratios():
    with pytest.raises(ValueError):
        split_records([1, 2], 0.9, 0.2)


def test_match_clips_uses_stroke_number():
    # Two strokes from the same source video must keep their own labels.
    ann = pd.DataFrame(
        {
            "video source": ["m1.mp4", "m1.mp4", "m2.mp4"],
            "time start": ["1.0", "5.0", "2.0"],
            "time end": ["2.0", "6.0", "3.0"],
            "stroke number": [1, 2, 1],
            "leg_stance": ["wide", "narrow", "wide"],
        }
    )
    clips = ["m1_lift_2.mp4", "m1_lift_1.mp4", "m3_lift_1.mp4", "notes.mp4"]
    table = match_clips_to_annotations(ann, clips, "clips", "lift")
    assert list(table.columns) == ["video_path", "leg_stance"]
    by_path = dict(zip(table.video_path.str.replace("\\", "/"), table.leg_stance))
    assert by_path == {"clips/m1_lift_1.mp4": "wide", "clips/m1_lift_2.mp4": "narrow"}
