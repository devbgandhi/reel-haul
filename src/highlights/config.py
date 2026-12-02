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


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides from the command line, in place.

    Lets one config file drive many experiments without copying it:
        --set train.epochs=100 model.name=transformer model.window_seconds=30

    Values are parsed as YAML, so ``100`` becomes an int, ``1e-4`` a float, ``true`` a bool.
    """
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override {item!r} must look like section.key=value")
        *parents, leaf = key.split(".")
        node = cfg
        for p in parents:
            node = node.setdefault(p, {})
        value = yaml.safe_load(raw)
        if isinstance(value, str):  # YAML 1.1 reads "1e-4" as a string; try a number
            try:
                value = float(value)
            except ValueError:
                pass
        node[leaf] = value
    return cfg
