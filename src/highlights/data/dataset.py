"""Sliding windows over per-half feature arrays -> (window, target) training pairs.

The core idea, with an example
------------------------------
A match half is a feature array of shape (N, 512): one row every 0.5 s (2 fps).
A 45-minute half has N ≈ 5400 rows.

We train the model on short *windows* of that array. With ``window_seconds = 15`` a
window is 30 rows. Each window is labelled by asking, for each of the 17 classes:

    "Did an event of this class happen within ``target_radius_seconds`` of the
     window's CENTRE?"

So the window centred on 34:12 (rows 34:04.5 → 34:19.5) gets Goal = 1 if a goal was
annotated between 34:10 and 34:14 (radius 2 s), else 0. Because the label is about the
centre, we can later slide the window across the whole half, one row at a time, and read
off a score curve per class. The peaks of that curve are the predicted event times.

Why centre-based labels instead of "anything in the window"? If any event in the
15 s counted, the score would be high for the entire 15 s around a goal, and we
couldn't tell *when* the goal happened. A small radius pushes the model to localise.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from highlights.data.labels import CLASSES_V2, Event, load_labels

NUM_CLASSES = len(CLASSES_V2)


@dataclass
class HalfMatch:
    """Features and labels for one half of one game."""

    features: np.ndarray  # (num_frames, feature_dim)
    events: list[Event]  # events for the whole game; filtered by ``half`` when used
    half: int  # 1 or 2
    name: str  # e.g. "england_epl/2014-2015/... Chelsea 1 - 1 Burnley"


def events_to_frame_targets(
    events: list[Event], half: int, num_frames: int, fps: float, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    """Mark each event at its exact frame: returns a (num_frames, num_classes) 0/1 matrix.

    Example: a goal at 790.5 s with fps=2 → row round(1581.0) = 1581, column 2 (Goal) = 1.
    Events past the end of the feature array are dropped. That can happen because
    labels and features sometimes disagree by a second or two at the very end of a half.
    """
    targets = np.zeros((num_frames, num_classes), dtype=np.float32)
    for e in events:
        if e.half != half:
            continue
        frame = int(round(e.seconds * fps))
        if 0 <= frame < num_frames:
            targets[frame, e.class_idx] = 1.0
    return targets


def window_targets(frame_targets: np.ndarray, radius_frames: int) -> np.ndarray:
    """For every centre frame t: 1 if the class has an event anywhere in [t - r, t + r].

    Uses a cumulative sum so it's O(N), not O(N * r). The count of events in
    [lo, hi) is ``cumsum[hi] - cumsum[lo]``.
    """
    n = frame_targets.shape[0]
    cumsum = np.concatenate(
        [np.zeros((1, frame_targets.shape[1]), dtype=np.float32), frame_targets.cumsum(axis=0)]
    )
    centres = np.arange(n)
    lo = np.clip(centres - radius_frames, 0, n)
    hi = np.clip(centres + radius_frames + 1, 0, n)
    return ((cumsum[hi] - cumsum[lo]) > 0).astype(np.float32)


def gaussian_window_targets(frame_targets: np.ndarray, radius_frames: int) -> np.ndarray:
    """Soft version of ``window_targets``: 1.0 exactly on the event, fading with distance.

    Why: with hard targets, a window centred 0.5 s from a goal and one 2 s away are both
    "100% goal", so the model has no reason to prefer the exact moment. That costs
    precision on the *tight* metric (±1 s). A Gaussian (σ = radius / 2) says "the closer,
    the more goal":

        distance:  0 s   0.5 s   1 s    1.5 s   2 s    >2 s
        target:    1.00  0.88    0.61   0.32    0.14   0      (radius 2 s at 2 fps)

    BCE works fine with soft targets between 0 and 1.
    """
    n, c = frame_targets.shape
    out = np.zeros((n, c), dtype=np.float32)
    sigma = max(radius_frames / 2, 1e-6)
    offsets = np.arange(-radius_frames, radius_frames + 1)
    bump = np.exp(-0.5 * (offsets / sigma) ** 2).astype(np.float32)
    for frame, cls in zip(*np.nonzero(frame_targets), strict=True):
        lo, hi = max(0, frame - radius_frames), min(n, frame + radius_frames + 1)
        seg = bump[lo - (frame - radius_frames) : hi - (frame - radius_frames)]
        out[lo:hi, cls] = np.maximum(out[lo:hi, cls], seg)  # overlapping events: keep the max
    return out


def pad_features(features: np.ndarray, window_frames: int) -> np.ndarray:
    """Zero-pad the start and end so every frame (even the first) can be a window centre.

    After padding, the window centred on original frame t is ``padded[t : t + window_frames]``.
    """
    before = window_frames // 2
    after = window_frames - 1 - before
    return np.pad(features, ((before, after), (0, 0)))


def sliding_windows(features: np.ndarray, window_frames: int) -> np.ndarray:
    """All windows of a half, one per frame: (num_frames, window_frames, dim).

    Used at inference time to score every moment of a match. This is a *view* (no copy),
    so it's cheap even for a full half.
    """
    padded = pad_features(features, window_frames)
    view = np.lib.stride_tricks.sliding_window_view(padded, window_frames, axis=0)
    return view.transpose(0, 2, 1)  # (N, dim, W) -> (N, W, dim)


class SpottingWindowDataset(Dataset):
    """PyTorch dataset of (window, target) pairs across many halves.

    Windows are created lazily in ``__getitem__`` from the padded feature arrays, so
    memory use is roughly the size of the features. A precomputed copy of every
    window would be about 30x larger.
    """

    def __init__(
        self,
        halves: list[HalfMatch],
        fps: float,
        window_seconds: float,
        target_radius_seconds: float,
        stride_seconds: float,
        target_shape: str = "hard",
    ) -> None:
        self.window_frames = int(round(window_seconds * fps))
        radius_frames = int(round(target_radius_seconds * fps))
        stride = max(1, int(round(stride_seconds * fps)))

        self.padded: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        index: list[np.ndarray] = []
        for i, h in enumerate(halves):
            n = len(h.features)
            self.padded.append(pad_features(h.features.astype(np.float32), self.window_frames))
            frame_t = events_to_frame_targets(h.events, h.half, n, fps)
            if target_shape == "gaussian":
                self.targets.append(gaussian_window_targets(frame_t, radius_frames))
            elif target_shape == "hard":
                self.targets.append(window_targets(frame_t, radius_frames))
            else:
                raise ValueError(f"target_shape must be 'hard' or 'gaussian', got {target_shape!r}")
            centres = np.arange(0, n, stride)
            index.append(np.stack([np.full_like(centres, i), centres], axis=1))
        # (num_windows, 2) array of (half index, centre frame); compact even for 1M+ windows.
        self.index = np.concatenate(index) if index else np.zeros((0, 2), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        half_i, centre = self.index[idx]
        window = self.padded[half_i][centre : centre + self.window_frames]
        return torch.from_numpy(window), torch.from_numpy(self.targets[half_i][centre])

    def positive_fraction(self) -> np.ndarray:
        """Per-class fraction of windows labelled 1, used to weight the loss."""
        if len(self) == 0:
            return np.zeros(NUM_CLASSES, dtype=np.float32)
        rows = [self.targets[h][c] for h, c in self.index]
        return np.stack(rows).mean(axis=0)


# ---------------------------------------------------------------------------
# Loading halves: real SoccerNet data or synthetic data for smoke tests
# ---------------------------------------------------------------------------


def list_games(split: str) -> list[str]:
    """Official SoccerNet game list for a split ("train", "valid", "test")."""
    from SoccerNet.utils import getListGames  # needs the `train` extra

    return list(getListGames(split))


def load_halves(soccernet_dir: str | Path, games: list[str], feature_file: str) -> list[HalfMatch]:
    """Load ``{1,2}_<feature_file>`` + ``Labels-v2.json`` for each game directory."""
    root = Path(soccernet_dir)
    halves: list[HalfMatch] = []
    for game in games:
        game_dir = root / game
        events = load_labels(game_dir / "Labels-v2.json")
        for half in (1, 2):
            feats = np.load(game_dir / f"{half}_{feature_file}")
            halves.append(HalfMatch(features=feats, events=events, half=half, name=game))
    return halves


def make_synthetic_halves(
    num_halves: int = 4,
    num_frames: int = 600,
    dim: int = 512,
    fps: float = 2.0,
    events_per_half: int = 8,
    seed: int = 0,
) -> list[HalfMatch]:
    """Random features with a learnable "signature" planted around each fake event.

    Pure noise would give the model nothing to learn, so a falling loss would mean
    nothing. Instead, each class gets a fixed random pattern that's added to the
    features for ±3 frames around its events. If the training loop works, loss
    drops quickly on this data. That makes it a cheap check of the code, not the model.
    """
    rng = np.random.default_rng(seed)
    signatures = rng.normal(0, 1.0, size=(NUM_CLASSES, dim)).astype(np.float32)
    halves = []
    for h in range(num_halves):
        feats = rng.normal(0, 1.0, size=(num_frames, dim)).astype(np.float32)
        frames = rng.choice(np.arange(10, num_frames - 10), size=events_per_half, replace=False)
        classes = rng.integers(0, NUM_CLASSES, size=events_per_half)
        events = []
        for f, c in zip(frames, classes, strict=True):
            feats[f - 3 : f + 4] += 2.0 * signatures[c]
            events.append(
                Event(half=1, seconds=f / fps, label=CLASSES_V2[c], class_idx=int(c), visible=True)
            )
        halves.append(HalfMatch(features=feats, events=events, half=1, name=f"synthetic_{h}"))
    return halves
