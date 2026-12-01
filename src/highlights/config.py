"""Load YAML configs so no paths or hyperparameters are hardcoded in code."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file into a plain dict.

    Example:
        >>> cfg = load_config("configs/spotting.yaml")
        >>> cfg["features"]["fps"]
        2
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} must be a YAML mapping, got {type(cfg).__name__}")
    return cfg
