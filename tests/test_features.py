"""Feature extraction must match SoccerNet's, or the model silently produces garbage.

Fast tests cover the deterministic steps (frame sampling, crop, PCA, safety). The slow
test runs the real ResNet-152 on a tiny synthetic video and needs the PCA file
(`make pca`) plus a one-time ~240 MB weight download; it's skipped if they're missing.

Optional strongest check, once you have a SoccerNet video (NDA):
    export SOCCERNET_REF_VIDEO=.../1_224p.mkv
    export SOCCERNET_REF_NPY=.../1_ResNET_TF2_PCA512.npy
    pytest -k reference
"""

import io
import os
import pickle
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from highlights.features.extract import (
    check_consistency,
    compare_to_reference,
    crop_224,
    iter_frames,
    keep_frame,
)
from highlights.features.pca import PCAReducer, SafeUnpickler

ROOT = Path(__file__).resolve().parents[1]
PCA_FILE = ROOT / "models" / "pca_512_TF2.npz"
TRAIN_FEATURES = sorted((ROOT / "data" / "soccernet").rglob("*_ResNET_TF2_PCA512.npy"))[:4]


def _toy_pca(dim_in: int = 16, dim_out: int = 4) -> PCAReducer:
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(dim_in, dim_in)))
    return PCAReducer(average=rng.normal(size=dim_in), mean=np.zeros(dim_in),
                      components=q[:dim_out], explained_variance=np.ones(dim_out), whiten=False)


def test_keep_frame_samples_two_per_second() -> None:
    for fps in (25, 30, 50, 29.97):
        kept = sum(keep_frame(i, fps) for i in range(1, int(fps * 60) + 1))
        assert abs(kept - 120) <= 1, fps  # 60 s at 2 fps


def test_crop_matches_soccernet_for_16_9() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, 640:] = 255  # right half white → the centre crop is half black, half white
    out = crop_224(frame)
    assert out.shape == (224, 224, 3)
    assert out[:, :100].max() == 0 and out[:, 124:].min() == 255


def test_crop_handles_portrait_video() -> None:
    assert crop_224(np.zeros((1920, 1080, 3), np.uint8)).shape == (224, 224, 3)


def test_pca_transform_formula() -> None:
    pca = _toy_pca()
    x = np.random.default_rng(1).normal(size=(5, 16))
    expected = (x - pca.average - pca.mean) @ pca.components.T
    assert np.allclose(pca.transform(x), expected, atol=1e-5)


def test_pca_npz_roundtrip(tmp_path) -> None:
    pca = _toy_pca()
    pca.save(tmp_path / "p.npz")
    loaded = PCAReducer.load(tmp_path / "p.npz")
    assert np.allclose(loaded.components, pca.components) and loaded.whiten is False


class _Evil:
    """Classic pickle attack: unpickling calls os.system("echo pwned")."""

    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_unpickler_refuses_code() -> None:
    with pytest.raises(pickle.UnpicklingError, match="system"):
        SafeUnpickler(io.BytesIO(pickle.dumps(_Evil()))).load()


def test_consistency_flags_raw_2048_and_nan() -> None:
    pca = _toy_pca(dim_out=4)
    good = np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)
    assert check_consistency(good, pca, dim=4).ok
    assert not check_consistency(np.abs(good), pca, dim=4).ok  # all >= 0: PCA skipped
    assert not check_consistency(good * 100, pca, dim=4).ok  # wrong scale
    bad = good.copy()
    bad[0, 0] = np.nan
    assert not check_consistency(bad, pca, dim=4).ok
    assert not check_consistency(good, pca, dim=512).ok  # wrong shape


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_iter_frames_count_and_shape(tmp_path) -> None:
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=10:size=640x360:rate=25", "-pix_fmt", "yuv420p",
                    str(video)], check=True)
    batches = list(iter_frames(video, batch_size=8))
    frames = np.concatenate(batches)
    assert frames.shape == (20, 224, 224, 3) and frames.dtype == np.uint8  # 10 s × 2 fps


@pytest.mark.slow
@pytest.mark.skipif(not PCA_FILE.exists() or shutil.which("ffmpeg") is None,
                    reason="run `make pca` first")
def test_new_video_features_match_training_shape_and_range(tmp_path) -> None:
    from highlights.features.extract import extract_features

    video = tmp_path / "pitch.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "color=c=0x2e7d32:size=1280x720:rate=25:duration=6",
                    "-vf", "drawbox=x='mod(t*200,1200)':y=300:w=40:h=80:color=white:t=fill",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    pca = PCAReducer.load(PCA_FILE)
    feats = extract_features(video, pca)
    assert feats.shape == (12, 512) and feats.dtype == np.float32
    report = check_consistency(feats, pca)
    assert report.ok, report
    for path in TRAIN_FEATURES:  # if SoccerNet features are downloaded, compare ranges too
        train = np.load(path)
        assert train.shape[1] == feats.shape[1]
        lo, hi = np.percentile(train, [0.1, 99.9])
        inside = ((feats >= lo * 2) & (feats <= hi * 2)).mean()
        assert inside > 0.95, (path.name, inside)
        assert check_consistency(train, pca).ok  # the check itself accepts real training data


@pytest.mark.slow
@pytest.mark.skipif(not (os.environ.get("SOCCERNET_REF_VIDEO") and PCA_FILE.exists()),
                    reason="set SOCCERNET_REF_VIDEO and SOCCERNET_REF_NPY (needs NDA video)")
def test_reference_video_matches_official_features() -> None:
    from highlights.features.extract import extract_features

    ours = extract_features(os.environ["SOCCERNET_REF_VIDEO"], PCAReducer.load(PCA_FILE))
    official = np.load(os.environ["SOCCERNET_REF_NPY"])
    assert abs(len(ours) - len(official)) <= 2
    result = compare_to_reference(ours, official)
    assert result["mean_cosine"] > 0.95, result
