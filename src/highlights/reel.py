"""Detections -> clip plan -> FFmpeg cut + concat -> one highlight reel (+ events.json).

Example
-------
Detections (video seconds):  Goal @ 120 s (0.95),  Shot on target @ 126 s (0.70),
                             Yellow card @ 400 s (0.65)
Padding from highlights.yaml:  Goal 10 s before / 8 s after,  Shot 6/4,  Yellow 5/4

    Goal   -> [110, 128]
    Shot   -> [120, 130]   overlaps the goal clip -> merged into [110, 130]
    Yellow -> [395, 404]

Reel = [110-130] + [395-404] = 29 s. Merging matters: without it the viewer would see
the same 8 seconds of the goal twice.

If the plan exceeds ``max_seconds`` we keep the *most confident* events first, so a weak
"shot off target" never pushes out a confident goal. The kept clips are then played in
match order, not confidence order, because a reel should follow the story of the game.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from highlights.postprocess import Detection


@dataclass
class Clip:
    """One continuous segment of the source video in the reel."""

    start: float
    end: float
    events: list[Detection] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------------------
# Planning (pure Python, no FFmpeg; easy to unit test)
# ---------------------------------------------------------------------------


def merge_clips(clips: Iterable[Clip], gap_seconds: float = 0.0) -> list[Clip]:
    """Sort clips by start and merge any that overlap (or are within ``gap_seconds``)."""
    merged: list[Clip] = []
    for c in sorted(clips, key=lambda c: c.start):
        if merged and c.start <= merged[-1].end + gap_seconds:
            last = merged[-1]
            last.end = max(last.end, c.end)
            last.events.extend(c.events)
        else:
            merged.append(Clip(c.start, c.end, list(c.events)))
    return merged


def plan_clips(
    detections: Iterable[Detection],
    class_cfg: Mapping[str, Mapping[str, float]],
    video_duration: float,
    max_seconds: float | None = None,
    gap_seconds: float = 1.0,
) -> list[Clip]:
    """Choose which events go in the reel and where each clip starts and ends.

    Args:
        detections: already thresholded + NMS'd events (see ``postprocess.spot_events``).
        class_cfg: ``{"Goal": {"pre": 10, "post": 8, ...}, ...}``. Classes not listed are
            dropped.
        video_duration: clips are clamped to [0, video_duration].
        max_seconds: total reel length cap; None means no cap.
        gap_seconds: clips separated by less than this are joined, because a 0.5 s jump
            cut looks like a glitch.

    Returns:
        Merged clips in chronological order.
    """
    candidates = [d for d in detections if d.label in class_cfg]
    # Most confident first, so the length cap drops the weakest events.
    candidates.sort(key=lambda d: d.confidence, reverse=True)

    kept: list[Clip] = []
    for d in candidates:
        pad = class_cfg[d.label]
        clip = Clip(
            start=max(0.0, d.seconds - float(pad["pre"])),
            end=min(video_duration, d.seconds + float(pad["post"])),
            events=[d],
        )
        if clip.duration <= 0:
            continue
        trial = merge_clips([*kept, clip], gap_seconds)
        if max_seconds is not None and sum(c.duration for c in trial) > max_seconds:
            continue  # this event doesn't fit; a later, shorter one might
        kept.append(clip)
    return merge_clips(kept, gap_seconds)


def events_payload(clips: Sequence[Clip]) -> list[dict[str, Any]]:
    """Events in the reel as JSON-ready dicts, chronological, with their reel position."""
    out, reel_t = [], 0.0
    for clip in clips:
        for d in sorted(clip.events, key=lambda d: d.seconds):
            out.append({
                "class": d.label,
                "timestamp": round(d.seconds, 2),
                "time": f"{int(d.seconds) // 60:02d}:{int(d.seconds) % 60:02d}",
                "confidence": round(d.confidence, 4),
                "reel_timestamp": round(reel_t + d.seconds - clip.start, 2),
            })
        reel_t += clip.duration
    return out


def write_events_json(clips: Sequence[Clip], path: str | Path) -> Path:
    """Write ``events.json``: [{class, timestamp, time, confidence, reel_timestamp}, ...]."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(events_payload(clips), indent=2))
    return path


# ---------------------------------------------------------------------------
# FFmpeg
# ---------------------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    """Run a command; on failure raise with FFmpeg's stderr, which explains the problem."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}):\n{proc.stderr[-2000:]}")
    return proc.stdout


def require_ffmpeg() -> None:
    """Fail early with a clear message instead of a confusing FileNotFoundError later."""
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not found on PATH; install FFmpeg.")


def probe_duration(video: str | Path) -> float:
    """Video length in seconds, read from the container metadata by ffprobe."""
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(video)])
    return float(out.strip())


def cut_clip(video: str | Path, clip: Clip, out: str | Path, stream_copy: bool) -> None:
    """Cut [clip.start, clip.end] out of ``video`` into ``out``.

    Stream copy vs. re-encode, the trade-off:
    * ``stream_copy=True`` (``-c copy``) copies compressed packets as they are, so a
      90-min match is cut in well under a second. But video can only *start* on a
      keyframe (often every 2-10 s in phone footage), so the clip may start a few seconds
      early. That's fine for highlights, since a little extra build-up never hurts.
    * ``stream_copy=False`` decodes and re-encodes with x264: frame-accurate, but slow on
      the CPU-only Hugging Face Space.

    ``-ss`` before ``-i`` makes FFmpeg seek in the input instead of decoding from 0:00.
    """
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{clip.start:.3f}", "-i", str(video),
           "-t", f"{clip.duration:.3f}", "-map", "0:v:0", "-map", "0:a:0?"]
    if stream_copy:
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    else:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k"]
    _run([*cmd, str(out)])


def concat_clips(parts: Sequence[Path], out: str | Path) -> None:
    """Join clips with FFmpeg's concat demuxer (no re-encode).

    This works because every part comes from the same source with the same settings, so
    codecs, resolution and timebase all match.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for p in parts:
            # Escape single quotes for the concat list syntax: ' -> '\''
            f.write("file '" + str(Path(p).resolve()).replace("'", "'\\''") + "'\n")
        list_path = f.name
    try:
        _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_path,
              "-c", "copy", "-movflags", "+faststart", str(out)])
    finally:
        Path(list_path).unlink(missing_ok=True)


def make_reel(
    video: str | Path,
    detections: Iterable[Detection],
    class_cfg: Mapping[str, Mapping[str, float]],
    out_path: str | Path,
    max_seconds: float | None = None,
    stream_copy: bool = True,
) -> list[Clip]:
    """Plan clips, cut them, and join them into ``out_path`` (+ ``events.json`` next to it).

    Returns the clips used. If no event qualifies, nothing is written and [] is returned,
    and the caller decides what to tell the user.
    """
    require_ffmpeg()
    out_path = Path(out_path)
    clips = plan_clips(detections, class_cfg, probe_duration(video), max_seconds)
    write_events_json(clips, out_path.with_name("events.json"))
    if not clips:
        return []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _cut_and_join(video, clips, out_path, stream_copy)
    except RuntimeError:
        if not stream_copy:
            raise
        # Stream copy fails when the source codec can't live in the output container,
        # e.g. Theora/Vorbis (.ogv) or VP9 (.webm) copied into .mp4. Re-encoding to H.264/AAC
        # always works, just slower. All parts must be redone so their codecs match for concat.
        _cut_and_join(video, clips, out_path, stream_copy=False)
    return clips


def _cut_and_join(video: str | Path, clips: Sequence[Clip], out_path: Path,
                  stream_copy: bool) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for i, clip in enumerate(clips):
            part = Path(tmp) / f"clip_{i:03d}{out_path.suffix or '.mp4'}"
            cut_clip(video, clip, part, stream_copy)
            parts.append(part)
        concat_clips(parts, out_path)
