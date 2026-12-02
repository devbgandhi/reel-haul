from pathlib import Path

from highlights.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_configs_load() -> None:
    spotting = load_config(ROOT / "configs/spotting.yaml")
    highlights = load_config(ROOT / "configs/highlights.yaml")
    assert spotting["features"]["fps"] == 2
    assert "Goal" in highlights["classes"]


def test_overrides_parse_types_and_nest() -> None:
    from highlights.config import apply_overrides

    cfg = {"train": {"epochs": 30}}
    apply_overrides(cfg, ["train.epochs=100", "train.lr=1e-4", "model.name=transformer"])
    assert cfg == {"train": {"epochs": 100, "lr": 1e-4}, "model": {"name": "transformer"}}
