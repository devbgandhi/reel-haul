import json
import shutil
import subprocess

import pytest

from highlights.data.labels import CLASS_TO_IDX
from highlights.postprocess import Detection
from highlights.reel import Clip, make_reel, merge_clips, plan_clips, probe_duration

CFG = {
    "Goal": {"pre": 10, "post": 8},
    "Shots on target": {"pre": 6, "post": 4},
    "Yellow card": {"pre": 5, "post": 4},
}


def det(label: str, seconds: float, conf: float) -> Detection:
    return Detection(half=1, seconds=seconds, class_idx=CLASS_TO_IDX[label], label=label,
                     confidence=conf)


def test_overlapping_clips_merge() -> None:
    clips = plan_clips(
        [det("Goal", 120, 0.95), det("Shots on target", 126, 0.7), det("Yellow card", 400, 0.65)],
        CFG, video_duration=600,
    )
    assert [(c.start, c.end) for c in clips] == [(110, 130), (395, 404)]
    assert len(clips[0].events) == 2


def test_merge_joins_small_gaps_only() -> None:
    merged = merge_clips([Clip(0, 10), Clip(10.5, 20), Clip(30, 40)], gap_seconds=1.0)
    assert [(c.start, c.end) for c in merged] == [(0, 20), (30, 40)]


def test_clips_clamped_to_video_bounds() -> None:
    clips = plan_clips([det("Goal", 3, 0.9), det("Goal", 58, 0.9)], CFG, video_duration=60)
    assert [(c.start, c.end) for c in clips] == [(0, 11), (48, 60)]


def test_unlisted_classes_dropped() -> None:
    assert plan_clips([det("Corner", 100, 0.99)], CFG, video_duration=600) == []


def test_max_length_keeps_most_confident_and_stays_chronological() -> None:
    dets = [det("Yellow card", 50, 0.6), det("Goal", 300, 0.9), det("Goal", 500, 0.8)]
    clips = plan_clips(dets, CFG, video_duration=600, max_seconds=40)  # room for two 18 s goals
    assert [c.events[0].seconds for c in clips] == [300, 500]
    assert sum(c.duration for c in clips) <= 40


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("stream_copy", [False, True])
def test_make_reel_on_tiny_synthetic_video(tmp_path, stream_copy) -> None:
    src = tmp_path / "match.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i", "testsrc=duration=60:size=160x120:rate=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=60",
         # keyframe every 1 s so stream-copy cuts land close to the requested times
         "-c:v", "libx264", "-g", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
         str(src)],
        check=True,
    )
    out = tmp_path / "reel" / "reel.mp4"
    clips = make_reel(src, [det("Goal", 20, 0.9), det("Yellow card", 45, 0.7)], CFG, out,
                      stream_copy=stream_copy)
    expected = sum(c.duration for c in clips)  # [10, 28] + [40, 49] = 27 s
    assert expected == 27
    assert abs(probe_duration(out) - expected) < 1.5
    events = json.loads((out.parent / "events.json").read_text())
    assert [e["class"] for e in events] == ["Goal", "Yellow card"]
    assert events[1]["reel_timestamp"] == 18 + 5  # after the 18 s goal clip, 5 s pre-roll


def test_make_reel_with_no_events_writes_no_video(tmp_path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "match.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=5:size=64x48:rate=5", str(src)], check=True)
    out = tmp_path / "reel.mp4"
    assert make_reel(src, [], CFG, out) == []
    assert not out.exists()
    assert json.loads((tmp_path / "events.json").read_text()) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stream_copy_falls_back_to_reencode_for_webm(tmp_path) -> None:
    """VP8 (like Theora in .ogv) can't be stream-copied into .mp4; make_reel must re-encode
    instead of failing."""
    src = tmp_path / "match.webm"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=30:size=160x120:rate=10",
                    "-c:v", "libvpx", "-g", "10", str(src)], check=True)
    out = tmp_path / "reel.mp4"
    clips = make_reel(src, [det("Goal", 15, 0.9)], CFG, out, stream_copy=True)
    assert out.exists() and abs(probe_duration(out) - clips[0].duration) < 1.5
