import numpy as np

from highlights.data.dataset import (
    NUM_CLASSES,
    HalfMatch,
    SpottingWindowDataset,
    events_to_frame_targets,
    make_synthetic_halves,
    sliding_windows,
    window_targets,
)
from highlights.data.labels import Event

GOAL = Event(half=1, seconds=10.0, label="Goal", class_idx=2, visible=True)
SECOND_HALF_CORNER = Event(half=2, seconds=5.0, label="Corner", class_idx=13, visible=True)


def test_frame_targets_place_event_on_right_frame_and_half() -> None:
    t = events_to_frame_targets([GOAL, SECOND_HALF_CORNER], half=1, num_frames=40, fps=2)
    assert t.shape == (40, NUM_CLASSES)
    assert t[20, 2] == 1  # 10 s * 2 fps = frame 20
    assert t.sum() == 1  # the second-half corner is ignored


def test_frame_targets_drop_events_past_the_end() -> None:
    t = events_to_frame_targets([GOAL], half=1, num_frames=10, fps=2)
    assert t.sum() == 0


def test_window_targets_mark_radius_around_event() -> None:
    frame_t = events_to_frame_targets([GOAL], half=1, num_frames=40, fps=2)
    w = window_targets(frame_t, radius_frames=4)
    positives = np.flatnonzero(w[:, 2])
    assert positives.tolist() == list(range(16, 25))  # frame 20 ± 4


def test_sliding_windows_one_per_frame_centred() -> None:
    feats = np.arange(10, dtype=np.float32).reshape(10, 1)  # row value = frame index
    windows = sliding_windows(feats, window_frames=4)
    assert windows.shape == (10, 4, 1)
    # Window for frame 5 covers frames 3..6, i.e. 2 before, the centre, 1 after.
    assert windows[5, :, 0].tolist() == [3, 4, 5, 6]
    assert windows[0, :, 0].tolist() == [0, 0, 0, 1]  # zero-padded at the start


def test_dataset_item_shapes_and_stride() -> None:
    feats = np.random.default_rng(0).normal(size=(40, 8)).astype(np.float32)
    ds = SpottingWindowDataset(
        [HalfMatch(feats, [GOAL], half=1, name="g")],
        fps=2, window_seconds=15, target_radius_seconds=2, stride_seconds=1,
    )
    assert len(ds) == 20  # 40 frames, one window every 2 frames
    window, target = ds[10]  # centre frame 20 = the goal
    assert window.shape == (30, 8)
    assert target.shape == (NUM_CLASSES,)
    assert target[2] == 1


def test_synthetic_halves_have_events() -> None:
    halves = make_synthetic_halves(num_halves=2, num_frames=100, dim=16, events_per_half=3)
    assert len(halves) == 2
    assert all(h.features.shape == (100, 16) and len(h.events) == 3 for h in halves)


def test_gaussian_targets_peak_on_event_and_fade() -> None:
    from highlights.data.dataset import gaussian_window_targets

    frame_t = events_to_frame_targets([GOAL], half=1, num_frames=40, fps=2)  # goal at frame 20
    g = gaussian_window_targets(frame_t, radius_frames=4)[:, 2]
    assert g[20] == 1.0
    assert 0 < g[24] < g[22] < g[20]  # fades with distance
    assert g[25] == 0 and g[15] == 0  # zero outside the radius
    assert np.allclose(g[16:25], g[16:25][::-1])  # symmetric


def test_dataset_rejects_unknown_target_shape() -> None:
    import pytest

    feats = np.zeros((10, 4), np.float32)
    with pytest.raises(ValueError, match="target_shape"):
        SpottingWindowDataset([HalfMatch(feats, [], 1, "g")], fps=2, window_seconds=5,
                              target_radius_seconds=2, stride_seconds=1, target_shape="box")
