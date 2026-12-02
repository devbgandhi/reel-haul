"""End-to-end pipeline on a tiny synthetic video, with a stub model and stub extractor.

The real extractor and a real checkpoint are too slow / not available in CI, but every
other stage (validation, score curves, NMS, thresholds, FFmpeg, events.json) is real.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from highlights.config import load_config
from highlights.data.labels import CLASS_TO_IDX
from highlights.features.pca import PCAReducer
from highlights.pipeline import VideoRejected, run_pipeline, validate_video

ROOT = Path(__file__).resolve().parents[1]
GOAL = CLASS_TO_IDX["Goal"]
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


class CentreFrameModel(torch.nn.Module):
    """Logits = the first 17 feature values of the window's centre frame, scaled up."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))  # so .parameters() has a device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 20 * x[:, x.shape[1] // 2, :17] - 10


def fake_extractor(goal_at_seconds: float | None):
    def extract(video, pca, batch_size, progress=None):
        n = 2 * 40  # 40 s at 2 fps
        feats = np.zeros((n, 512), np.float32)
        if goal_at_seconds is not None:
            feats[int(goal_at_seconds * 2), GOAL] = 1.0  # sigmoid(10) ≈ 1 → confident goal
        if progress:
            progress(n, n)
        return feats
    return extract


@pytest.fixture
def video(tmp_path) -> Path:
    path = tmp_path / "match.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=40:size=160x120:rate=10", "-c:v", "libx264",
                    "-g", "10", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _cfgs():
    cfg = ROOT / "configs"
    return load_config(cfg / "spotting.yaml"), load_config(cfg / "highlights.yaml")


def _pca() -> PCAReducer:
    return PCAReducer(np.zeros(2048), np.zeros(2048), np.zeros((512, 2048)), np.ones(512), False)


def test_pipeline_produces_reel_and_events(video, tmp_path) -> None:
    spot, hl = _cfgs()
    seen = []
    res = run_pipeline(video, spot, hl, tmp_path / "out", model=CentreFrameModel(), pca=_pca(),
                       extractor=fake_extractor(20.0), progress=lambda f, m: seen.append(f))
    assert [e["class"] for e in res.events] == ["Goal"]
    assert res.events[0]["timestamp"] == 20.0
    assert res.reel_path is not None and res.reel_path.exists()
    assert json.loads(res.events_path.read_text())[0]["class"] == "Goal"
    assert seen[0] == 0.0 and seen[-1] == 1.0


def test_pipeline_without_events_returns_no_reel(video, tmp_path) -> None:
    spot, hl = _cfgs()
    res = run_pipeline(video, spot, hl, tmp_path / "out", model=CentreFrameModel(), pca=_pca(),
                       extractor=fake_extractor(None))
    assert res.reel_path is None and res.events == []


def test_too_long_video_rejected(video) -> None:
    with pytest.raises(VideoRejected, match="limit"):
        validate_video(video, max_minutes=0.5)


def test_unreadable_file_rejected(tmp_path) -> None:
    bad = tmp_path / "notes.mp4"
    bad.write_text("not a video")
    with pytest.raises(VideoRejected, match="Couldn't read"):
        validate_video(bad, max_minutes=10)


def test_reel_thresholds_prefer_tuned_file(tmp_path) -> None:
    from highlights.pipeline import reel_thresholds

    _, hl = _cfgs()
    tuned = tmp_path / "tuned.json"
    tuned.write_text(json.dumps({"classes": {"Goal": {"threshold": 0.33},
                                             "Red card": {"threshold": None}}}))
    hl["thresholds_file"] = str(tuned)
    thr = reel_thresholds(hl)
    assert thr["Goal"] == 0.33  # tuned value wins
    assert thr["Red card"] == hl["classes"]["Red card"]["threshold"]  # unreachable → YAML
