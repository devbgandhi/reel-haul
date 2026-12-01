from pathlib import Path

from highlights.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load() -> None:
    spotting = load_config(ROOT / "configs/spotting.yaml")
    highlights = load_config(ROOT / "configs/highlights.yaml")
    assert spotting["features"]["fps"] == 2
    assert "Goal" in highlights["classes"]
