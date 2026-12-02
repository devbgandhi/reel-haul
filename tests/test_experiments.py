from pathlib import Path

from highlights.experiments import main

ROOT = Path(__file__).resolve().parents[1]


def test_ablation_runs_and_summarises_on_synthetic_data(tmp_path) -> None:
    results = tmp_path / "ablation.md"
    main(["run", "--config", str(ROOT / "configs/spotting.yaml"), "--out", str(tmp_path / "runs"),
          "--only", "baseline", "+lr_decay+gaussian", "--results", str(results),
          "--synthetic", "--max-steps", "3", "--device", "cpu"])
    md = results.read_text()
    assert "| baseline |" in md and "| +lr_decay+gaussian |" in md
    assert "+0.00" in md  # the baseline row compares to itself
