"""Per-class score curves -> confidence threshold + temporal NMS -> discrete events.

The problem this solves, with an example
----------------------------------------
The model scores *every* moment of a half (one sliding window per 0.5 s frame). Around a
real goal at 34:12 the Goal score doesn't spike at a single frame. It rises and falls over
several seconds, because every window whose centre is near 34:12 "sees" the goal:

    34:08 0.31 | 34:10 0.72 | 34:11 0.93 | 34:12 0.97 | 34:13 0.90 | 34:15 0.55 ...

If we kept every frame above 0.5 we'd report ~10 goals a second apart. **Temporal NMS**
(non-maximum suppression) fixes that: take the highest score (34:12, 0.97), keep it, wipe
out everything within ±window/2 of it, then repeat with the next-highest remaining score.
One real goal → one detection.

Two different thresholds are used, for two different jobs:
* **Evaluation (mAP):** threshold 0.0, i.e. keep every NMS peak. Average precision sweeps
  over all confidence levels itself, so filtering low scores first would only hurt recall.
  This matches the official sn-spotting NetVLAD++ baseline (NMS_threshold = 0.0).
* **Highlight reel:** per-class thresholds from ``configs/highlights.yaml``. Here we must
  commit to a yes/no, and a false "goal" in the reel is worse than a missed shot.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from highlights.data.dataset import sliding_windows
from highlights.data.labels import CLASS_TO_IDX, CLASSES_V2


@dataclass(frozen=True)
class Detection:
    """One spotted event."""

    half: int  # 1 or 2 (for a raw uploaded video we use half=1 and seconds = video time)
    seconds: float  # time from the start of the half / video
    class_idx: int
    label: str
    confidence: float  # sigmoid score in [0, 1]


@torch.no_grad()
def score_curves(
    model: nn.Module,
    features: np.ndarray,
    window_frames: int,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Run the model on one window centred on every frame: (N, D) features -> (N, C) scores.

    Example: a 45-min half at 2 fps has N = 5400 frames → 5400 windows of 30 frames each
    → a (5400, 17) array where ``scores[t, 2]`` is P(goal at frame t).
    """
    model.eval()
    windows = sliding_windows(features.astype(np.float32, copy=False), window_frames)
    out = []
    for start in range(0, len(windows), batch_size):
        # sliding_windows returns a strided *view*; torch needs a contiguous copy per batch.
        batch = torch.from_numpy(np.ascontiguousarray(windows[start : start + batch_size]))
        out.append(torch.sigmoid(model(batch.to(device))).cpu().numpy())
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(out).astype(np.float32)


def nms_1d(scores: np.ndarray, window_frames: int, threshold: float) -> list[tuple[int, float]]:
    """Greedy temporal NMS on one class's score curve.

    Repeatedly: take the highest remaining score; stop if it's below ``threshold``; keep it;
    suppress every frame within ``window_frames // 2`` on either side. Same logic as
    ``get_spot_from_NMS`` in the official sn-spotting baseline.

    Returns (frame, score) pairs, highest score first.

    Example (window 4 → suppress ±2 frames):
        scores = [0.1, 0.8, 0.9, 0.7, 0.1, 0.1, 0.6]
        → [(2, 0.9), (6, 0.6)]   (frames 1 and 3 are suppressed by the peak at 2)
    """
    s = np.asarray(scores, dtype=np.float64).copy()
    half_w = max(window_frames // 2, 0)
    kept: list[tuple[int, float]] = []
    while s.size:
        idx = int(np.argmax(s))
        best = s[idx]
        # -inf marks "already suppressed"; it also ends the loop when threshold is 0.0.
        if not np.isfinite(best) or best < threshold:
            break
        kept.append((idx, float(best)))
        s[max(0, idx - half_w) : idx + half_w + 1] = -np.inf
    return kept


def smooth_scores(scores: np.ndarray, window_frames: int) -> np.ndarray:
    """Moving average over time, per class. ``window_frames`` <= 1 returns the input.

    Why: raw score curves are jagged, e.g. 0.20, 0.85, 0.30, 0.80, 0.25 around one shot.
    NMS then picks whichever spike is highest, which may be a second off the true moment,
    and a lone noise spike can become a false detection. Averaging over ~1-2 s gives one
    clean bump whose peak sits at the centre of the evidence. Too much smoothing blurs two
    nearby events together, so the width is tuned on validation mAP.
    """
    if window_frames <= 1 or len(scores) == 0:
        return scores
    kernel = np.ones(window_frames, dtype=np.float64) / window_frames
    # mode="same" keeps the length; edges are averaged with implicit zeros, which slightly
    # lowers scores in the first/last second of a half, where nothing happens anyway.
    return np.stack(
        [np.convolve(scores[:, c], kernel, mode="same") for c in range(scores.shape[1])], axis=1
    ).astype(np.float32)


def class_thresholds(
    per_class: Mapping[str, float] | float, default: float = float("inf")
) -> np.ndarray:
    """Build a (17,) threshold array from either one number or a {class name: threshold} map.

    Classes missing from the map get ``default``. With the default of +inf they are never
    kept, which is how the reel ignores e.g. throw-ins.

        >>> class_thresholds({"Goal": 0.5})[2]
        0.5
    """
    if isinstance(per_class, int | float):
        return np.full(len(CLASSES_V2), float(per_class))
    out = np.full(len(CLASSES_V2), default, dtype=np.float64)
    for name, thr in per_class.items():
        if name not in CLASS_TO_IDX:
            raise KeyError(f"Unknown class {name!r}; expected one of {CLASSES_V2}")
        out[CLASS_TO_IDX[name]] = float(thr)
    return out


def spot_events(
    scores: np.ndarray,
    fps: float,
    nms_window_seconds: float,
    thresholds: np.ndarray | float,
    half: int = 1,
    smooth_seconds: float = 0.0,
) -> list[Detection]:
    """Turn a (N, C) score array for one half into a chronological list of detections."""
    scores = smooth_scores(scores, int(round(smooth_seconds * fps)))
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (scores.shape[1],))
    window_frames = int(round(nms_window_seconds * fps))
    detections = [
        Detection(half=half, seconds=frame / fps, class_idx=c, label=CLASSES_V2[c],
                  confidence=conf)
        for c in range(scores.shape[1])
        if np.isfinite(thr[c])  # skip classes we were told to ignore without running NMS
        for frame, conf in nms_1d(scores[:, c], window_frames, thr[c])
    ]
    return sorted(detections, key=lambda d: (d.half, d.seconds, d.class_idx))
