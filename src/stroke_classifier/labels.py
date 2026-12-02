"""Per-attribute label vocabularies.

Each technique attribute (``squat_position``, ``leg_stance``, ...) is an independent
categorical target. Classes are stored **sorted**, so index <-> label mapping is the
same in training, evaluation and inference (and matches scikit-learn's
``LabelEncoder`` ordering).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

LABELS_FILE = "label_space.json"


@dataclass
class LabelSpace:
    """Ordered mapping ``attribute -> sorted list of class names``."""

    classes: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]], attributes: Sequence[str]) -> "LabelSpace":
        """Collect the classes seen for each attribute in ``records``."""
        seen: dict[str, set[str]] = {a: set() for a in attributes}
        for rec in records:
            for attr in attributes:
                seen[attr].add(str(rec[attr]))
        return cls({a: sorted(seen[a]) for a in attributes})

    @property
    def attributes(self) -> list[str]:
        return list(self.classes)

    def num_classes(self) -> dict[str, int]:
        return {a: len(c) for a, c in self.classes.items()}

    def encode(self, record: Mapping[str, object]) -> list[int]:
        """Class index for every attribute of one record (in attribute order)."""
        out = []
        for attr, names in self.classes.items():
            value = str(record[attr])
            if value not in names:
                raise KeyError(f"Unknown class {value!r} for attribute {attr!r}")
            out.append(names.index(value))
        return out

    def decode(self, indices: Sequence[int]) -> dict[str, str]:
        """Inverse of :meth:`encode`."""
        return {attr: names[int(i)] for (attr, names), i in zip(self.classes.items(), indices)}

    def describe(self, record: Mapping[str, object]) -> str:
        """Text target for the GPT-2 decoder, e.g. ``"leg_stance: wide, movement: good"``."""
        return ", ".join(f"{attr}: {record[attr]}" for attr in self.classes)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.classes, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LabelSpace":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
