from pathlib import Path

from highlights.train import main

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_smoke_run_saves_checkpoint(tmp_path) -> None:
    summary = main([
        "--config", str(ROOT / "configs/spotting.yaml"),
        "--synthetic", "--max-steps", "3", "--device", "cpu",
        "--checkpoint-dir", str(tmp_path),
    ])
    assert summary["steps"] == 3
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "history.json").exists()
