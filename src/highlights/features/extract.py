"""Raw video -> 2 fps frames -> ResNet-152 (avg_pool, 2048-d) -> SoccerNet PCA -> (N, 512).

This must reproduce SoccerNet's extraction (sn-spotting ``Features/VideoFeatureExtractor.py``
with ``SoccerNet.DataLoader.FrameCV``) step by step. If any step differs, the model gets
inputs from a different "language" than it was trained on and silently outputs garbage.

| Step          | SoccerNet (official)                               | Here                        |
|---------------|----------------------------------------------------|-----------------------------|
| Decode        | OpenCV, frames stay **BGR**                        | same                        |
| Frame rate    | keep frame i when ``i % (video_fps / 2) < 1``      | same rule (``keep_frame``)  |
| Transform     | "crop": resize to height 224, centre-crop width 224 | same (``crop_224``)        |
| Preprocess    | ``keras.applications.resnet.preprocess_input``     | same function               |
| Backbone      | Keras ResNet-152, ImageNet, ``avg_pool`` output    | same weights file           |
| Reduce        | ``x - average`` then ``pca.transform``             | same numbers (``pca.py``)   |

Two subtle points worth knowing for an interview:

* **The BGR quirk.** ``preprocess_input`` expects RGB and flips it to BGR (the order the
  original Caffe weights were trained on). OpenCV frames are *already* BGR, so SoccerNet's
  frames got flipped to RGB before entering a network that expects BGR. That's arguably a
  bug in the original pipeline, but the model was trained on those features, so we
  reproduce it exactly. Do not "fix" it here.
* **Keras on PyTorch.** SoccerNet used TensorFlow 2.3. Keras 3 can run on a PyTorch backend
  and loads the identical ImageNet weight file, so we get the same network without
  installing TensorFlow (a big win for a CPU Hugging Face Space). Expect tiny float
  differences (~1e-5), not different features.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from highlights.config import load_config
from highlights.features.pca import PCAReducer, ensure_pca

FEATURE_FPS = 2.0
INPUT_SIZE = 224


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def keep_frame(i_frame: int, video_fps: float, target_fps: float = FEATURE_FPS) -> bool:
    """SoccerNet's frame-dropping rule (FrameCV): keep frame ``i`` (1-based) if
    ``i % (video_fps / target_fps) < 1``.

    Example at 25 fps → ratio 12.5: keeps frames 13, 25, 38, 50, ... i.e. one every 0.5 s.
    """
    return (i_frame % (video_fps / target_fps)) < 1


def crop_224(frame: np.ndarray) -> np.ndarray:
    """SoccerNet's "crop" transform: resize to height 224 keeping aspect ratio, then
    keep the central 224 columns.

    A 16:9 frame → 398x224 → drop 87 px each side → 224x224 (the middle of the pitch).

    Deviation from the original, on purpose: the original crashes on frames narrower than
    224 px after resizing (portrait phone video). For those we resize to width 224 and
    crop the central 224 rows instead. Landscape video is processed exactly as SoccerNet did.
    """
    import cv2

    h, w = frame.shape[:2]
    if w * INPUT_SIZE / h >= INPUT_SIZE:  # landscape or square: the SoccerNet path
        new_w = int(w * INPUT_SIZE / h)  # imutils.resize computes width the same way
        frame = cv2.resize(frame, (new_w, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        off = (new_w - INPUT_SIZE) // 2
        return frame[:, off : off + INPUT_SIZE]
    new_h = int(h * INPUT_SIZE / w)  # portrait fallback
    frame = cv2.resize(frame, (INPUT_SIZE, new_h), interpolation=cv2.INTER_AREA)
    off = (new_h - INPUT_SIZE) // 2
    return frame[off : off + INPUT_SIZE]


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    num_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.num_frames / self.fps if self.fps else 0.0


def video_info(path: str | Path) -> VideoInfo:
    """Read fps / frame count / size from the container. Raises if OpenCV can't open it."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {path} (unsupported format or corrupt file)")
        return VideoInfo(
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            num_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def iter_frames(path: str | Path, batch_size: int = 32) -> Iterator[np.ndarray]:
    """Yield batches (B, 224, 224, 3) of BGR uint8 frames sampled at 2 fps.

    Streams in batches instead of loading the whole video like FrameCV does, so a
    90-minute match doesn't need ~2 GB of RAM just for frames.
    """
    import cv2

    info = video_info(path)
    if info.fps <= 0:
        raise ValueError(f"Video {path} reports fps={info.fps}; cannot sample at 2 fps")
    cap = cv2.VideoCapture(str(path))
    batch: list[np.ndarray] = []
    i_frame = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i_frame += 1  # FrameCV increments before testing, so the first frame is i=1
            if keep_frame(i_frame, info.fps):
                batch.append(crop_224(frame))
                if len(batch) == batch_size:
                    yield np.stack(batch)
                    batch = []
    finally:
        cap.release()
    if batch:
        yield np.stack(batch)


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------

_BACKBONE: Any = None


def load_backbone() -> Any:
    """Keras ResNet-152 (ImageNet) truncated at ``avg_pool`` → 2048-d per frame. Cached.

    First call downloads ~240 MB of weights to ``~/.keras/models``.
    """
    global _BACKBONE
    if _BACKBONE is None:
        os.environ.setdefault("KERAS_BACKEND", "torch")  # must be set before importing keras
        import keras
        from keras.applications.resnet import ResNet152

        base = ResNet152(include_top=True, weights="imagenet")  # same call as sn-spotting
        _BACKBONE = keras.Model(base.input, base.get_layer("avg_pool").output)
        _BACKBONE.trainable = False
    return _BACKBONE


def backbone_features(frames_bgr: np.ndarray) -> np.ndarray:
    """(B, 224, 224, 3) BGR uint8 → (B, 2048). Passes BGR on purpose (see module docstring)."""
    os.environ.setdefault("KERAS_BACKEND", "torch")
    from keras.applications.resnet import preprocess_input

    x = preprocess_input(frames_bgr.astype(np.float32))
    return np.asarray(load_backbone().predict(x, verbose=0), dtype=np.float64)


# ---------------------------------------------------------------------------
# Full extraction + consistency check
# ---------------------------------------------------------------------------


def extract_features(
    video: str | Path,
    pca: PCAReducer,
    batch_size: int = 32,
    progress: Any = None,
) -> np.ndarray:
    """Video file → (N, 512) float32 features, one row per 0.5 s, in SoccerNet's space.

    ``progress``: optional callable ``progress(done_frames, total_frames)`` for UIs.
    """
    total = int(video_info(video).duration * FEATURE_FPS)
    rows, done = [], 0
    for batch in iter_frames(video, batch_size):
        rows.append(pca.transform(backbone_features(batch)))
        done += len(batch)
        if progress is not None:
            progress(done, total)
    if not rows:
        raise ValueError(f"No frames could be read from {video}")
    return np.concatenate(rows)


@dataclass(frozen=True)
class ConsistencyReport:
    """How plausible new features look next to the SoccerNet training distribution."""

    shape_ok: bool  # (N, 512) with N > 0
    finite: bool  # no NaN / inf
    has_negatives: bool  # raw ResNet outputs are all >= 0 (ReLU); PCA output is not
    frac_within_5sd: float  # share of values within 5 SoccerNet std devs of 0
    max_abs_z: float  # most extreme value, in SoccerNet std devs (informational)

    @property
    def ok(self) -> bool:
        return (self.shape_ok and self.finite and self.has_negatives
                and self.frac_within_5sd >= 0.9)


def check_consistency(features: np.ndarray, pca: PCAReducer, dim: int = 512) -> ConsistencyReport:
    """Cheap sanity check that new features live in the same space as the training features.

    The reference comes for free from the PCA: it was fitted on SoccerNet, so on SoccerNet
    data each output dim d has mean ≈ 0 and std ``sqrt(explained_variance[d])`` (dim 0:
    std ≈ 16, dim 500: std ≈ 0.33). Example: a value of 8.0 is unremarkable in dim 0 but
    20 std devs out in dim 500.

    What it catches: wrong shape (2048 vs 512), NaNs, skipped PCA (all values >= 0) and
    wildly wrong scaling (e.g. pixels in [0, 1] instead of [0, 255]).
    What it can't catch: subtle mistakes such as RGB vs BGR. Those still give plausible
    numbers, just *different* plausible numbers. The only real proof is extracting a
    SoccerNet video and comparing frame by frame with the official .npy (see
    ``compare_to_reference`` and ``tests/test_features.py``).
    """
    shape_ok = features.ndim == 2 and features.shape[1] == dim and len(features) > 0
    finite = bool(np.isfinite(features).all())
    if not (shape_ok and finite):
        return ConsistencyReport(shape_ok, finite, False, 0.0, float("nan"))
    z = np.abs(features) / np.sqrt(pca.explained_variance)
    return ConsistencyReport(shape_ok, finite, bool((features < 0).any()),
                             float((z <= 5).mean()), float(z.max()))


def compare_to_reference(ours: np.ndarray, official: np.ndarray) -> dict[str, float]:
    """Frame-by-frame agreement between our features and SoccerNet's for the *same* video.

    Returns the mean cosine similarity of matching rows (1.0 = identical direction) and the
    relative error. A correct pipeline should give cosine > 0.95. Re-encoding differences
    between our copy of the video and theirs cost a little, a wrong step costs a lot.
    """
    n = min(len(ours), len(official))
    a, b = ours[:n].astype(np.float64), official[:n].astype(np.float64)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    rel = np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12)
    return {"mean_cosine": float(cos.mean()), "relative_error": float(rel), "frames": n}


def main() -> None:
    p = argparse.ArgumentParser(description="Extract SoccerNet-compatible features from a video.")
    p.add_argument("video")
    p.add_argument("--out", default=None, help="output .npy (default: <video>.npy)")
    p.add_argument("--config", default="configs/spotting.yaml")
    args = p.parse_args()
    cfg = load_config(args.config)
    pca = ensure_pca(cfg)
    feats = extract_features(args.video, pca, cfg["features"]["extractor"]["batch_size"])
    out = Path(args.out or Path(args.video).with_suffix(".npy"))
    np.save(out, feats)
    print(f"saved {feats.shape} to {out}; {check_consistency(feats, pca)}")


if __name__ == "__main__":
    main()
