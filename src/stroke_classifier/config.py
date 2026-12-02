"""Configuration loading (YAML -> nested dict with dotted-key overrides)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML config and apply ``key.sub=value`` overrides.

    Args:
        path: YAML file. Defaults to ``configs/default.yaml``.
        overrides: strings like ``"train.epochs=3"``; values are parsed as YAML
            so numbers and booleans keep their type.
    """
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


def apply_override(cfg: dict[str, Any], item: str) -> dict[str, Any]:
    """Set a nested value in ``cfg`` in place from a ``"a.b.c=value"`` string."""
    if "=" not in item:
        raise ValueError(f"Override must look like key=value, got {item!r}")
    key, raw = item.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set {key!r}: {part!r} is not a section")
    node[parts[-1]] = yaml.safe_load(raw)
    return cfg

