import numpy as np
import torch

from highlights.data.labels import CLASS_TO_IDX
from highlights.postprocess import class_thresholds, nms_1d, score_curves, spot_events

GOAL = CLASS_TO_IDX["Goal"]


def test_nms_keeps_peak_and_suppresses_neighbours() -> None:
    scores = np.array([0.1, 0.8, 0.9, 0.7, 0.1, 0.1, 0.6])
    assert nms_1d(scores, window_frames=4, threshold=0.0) == [(2, 0.9), (6, 0.6)]


def test_nms_respects_threshold() -> None:
    scores = np.array([0.1, 0.8, 0.9, 0.7, 0.1, 0.1, 0.6])
    assert nms_1d(scores, window_frames=4, threshold=0.65) == [(2, 0.9)]


def test_one_goal_bump_gives_one_detection() -> None:
    """A realistic score bump around one goal must not become 10 detections."""
    fps, n = 2, 600
    scores = np.zeros((n, 17), dtype=np.float32)
    centre = 300  # 150 s
    bump = np.exp(-0.5 * ((np.arange(n) - centre) / 4.0) ** 2)  # ~±4 s wide bump
    scores[:, GOAL] = 0.95 * bump
    dets = spot_events(scores, fps=fps, nms_window_seconds=30, thresholds=0.5)
    assert len(dets) == 1
    assert dets[0].label == "Goal" and dets[0].seconds == 150.0


def test_two_separate_goals_both_kept() -> None:
    scores = np.zeros((600, 17), dtype=np.float32)
    scores[100, GOAL] = 0.9  # 50 s
    scores[400, GOAL] = 0.8  # 200 s
    dets = spot_events(scores, fps=2, nms_window_seconds=30, thresholds=0.5)
    assert [d.seconds for d in dets] == [50.0, 200.0]


def test_class_thresholds_ignore_unlisted_classes() -> None:
    thr = class_thresholds({"Goal": 0.5})
    assert thr[GOAL] == 0.5
    assert np.isinf(thr[CLASS_TO_IDX["Throw-in"]])
    scores = np.zeros((100, 17), dtype=np.float32)
    scores[50, CLASS_TO_IDX["Throw-in"]] = 0.99
    assert spot_events(scores, fps=2, nms_window_seconds=30, thresholds=thr) == []


def test_score_curves_one_row_per_frame() -> None:
    class Mean(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=1)[:, :17]

    feats = np.random.default_rng(0).normal(size=(50, 32)).astype(np.float32)
    scores = score_curves(Mean(), feats, window_frames=30, batch_size=16)
    assert scores.shape == (50, 17)
    assert ((scores >= 0) & (scores <= 1)).all()


def test_smoothing_removes_lone_spike_but_keeps_real_bump() -> None:
    from highlights.postprocess import smooth_scores

    scores = np.zeros((100, 17), dtype=np.float32)
    scores[20, GOAL] = 0.9  # one-frame noise spike
    scores[60:66, GOAL] = 0.8  # 3 s of consistent evidence
    smoothed = smooth_scores(scores, window_frames=4)
    assert smoothed.shape == scores.shape
    assert smoothed[20, GOAL] < 0.25  # spike diluted
    assert smoothed[62, GOAL] > 0.75  # real bump survives
    dets = spot_events(scores, fps=2, nms_window_seconds=30, thresholds=0.5, smooth_seconds=2)
    assert [d.seconds for d in dets] == [31.0]  # only the real event, frame 62 = 31 s
