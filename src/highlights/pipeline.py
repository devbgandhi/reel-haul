"""End to end: video file -> events JSON + highlight .mp4.

    python -m highlights.pipeline data/samples/match.mp4            # = make reel VIDEO=...

    video ──► features (N×512, 2 fps) ──► model score curves (N×17) ──► thresholds + NMS
          ──► highlight events ──► FFmpeg clips ──► reel.mp4 + events.json

An uploaded amateur video is treated as one continuous "half": every timestamp is
seconds from the start of the file.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from highlights.config import load_config
from highlights.evaluate import load_checkpoint, window_seconds_for
from highlights.features.extract import (
    ConsistencyReport,
    check_consistency,
    extract_features,
    video_info,
)
from highlights.features.pca import PCAReducer, ensure_pca
from highlights.postprocess import Detection, class_thresholds, score_curves, spot_events
from highlights.reel import Clip, events_payload, make_reel

# progress(fraction in [0, 1], message)
Progress = Callable[[float, str], None]


class VideoRejected(ValueError):
    """The upload can't be processed (too long, unreadable...). Message is user-facing."""


@dataclass
class PipelineResult:
    reel_path: Path | None  # None when no event passed the thresholds
    events_path: Path
    events: list[dict[str, Any]]  # what's in the reel (see reel.events_payload)
    detections: list[Detection]  # every highlight-class detection above threshold
    consistency: ConsistencyReport
    timings: dict[str, float] = field(default_factory=dict)


def reel_thresholds(hl_cfg: dict[str, Any]) -> dict[str, float]:
    """Per-class reel thresholds: validation-tuned values where available, else the YAML.

    ``make tune`` writes ``thresholds_file`` (see ``evaluate.tune_thresholds``). A class whose
    target precision was unreachable on validation keeps its hand-set YAML value.
    """
    out = {name: float(c["threshold"]) for name, c in hl_cfg["classes"].items()}
    path = hl_cfg.get("thresholds_file")
    if path and Path(path).exists():
        tuned = json.loads(Path(path).read_text())["classes"]
        for name, r in tuned.items():
            if name in out and r.get("threshold") is not None:
                out[name] = float(r["threshold"])
    return out


def validate_video(path: str | Path, max_minutes: float | None) -> float:
    """Return duration in seconds, or raise ``VideoRejected`` with a clear message."""
    try:
        info = video_info(path)
    except ValueError as e:
        raise VideoRejected(
            "Couldn't read this video. Please upload an MP4, MOV, MKV, AVI, WebM or OGV file."
        ) from e
    if info.num_frames <= 0 or info.fps <= 0:
        raise VideoRejected("This video has no readable frames. Is the file complete?")
    if max_minutes is not None and info.duration > max_minutes * 60:
        raise VideoRejected(
            f"This video is {info.duration / 60:.1f} min long; the limit here is "
            f"{max_minutes:g} min. Trim it first (e.g. one half or a 10-minute segment)."
        )
    return info.duration


def run_pipeline(
    video: str | Path,
    spot_cfg: dict[str, Any],
    hl_cfg: dict[str, Any],
    out_dir: str | Path,
    model: nn.Module | None = None,
    pca: PCAReducer | None = None,
    max_minutes: float | None = None,
    progress: Progress | None = None,
    extractor: Callable[..., np.ndarray] = extract_features,
) -> PipelineResult:
    """Run every stage. ``model`` / ``pca`` can be passed in so the app loads them once."""
    say = progress or (lambda f, m: None)
    timings: dict[str, float] = {}
    t = time.time()

    validate_video(video, max_minutes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model or load_checkpoint(hl_cfg["model"]["checkpoint"], device)
    pca = pca or ensure_pca(spot_cfg)

    # 1. Features: the slow part on CPU (~0.3 s per sampled frame), so it gets 0-80 %.
    say(0.0, "Extracting features")
    feats = extractor(
        video, pca, spot_cfg["features"]["extractor"]["batch_size"],
        progress=lambda done, total: say(0.8 * done / max(total, 1),
                                         f"Extracting features ({done}/{total} frames)"),
    )
    consistency = check_consistency(feats, pca, spot_cfg["features"]["dim"])
    timings["features"] = time.time() - t

    # 2. Model score curves → thresholded, NMS'd detections for the reel classes.
    say(0.8, "Spotting events")
    t = time.time()
    fps = spot_cfg["features"]["fps"]
    window_frames = int(round(window_seconds_for(model, spot_cfg) * fps))
    scores = score_curves(model, feats, window_frames, next(model.parameters()).device)
    classes = hl_cfg["classes"]
    thresholds = class_thresholds(reel_thresholds(hl_cfg))
    pp = spot_cfg["postprocess"]
    detections = spot_events(scores, fps, pp["nms_window_seconds"], thresholds, half=1,
                             smooth_seconds=pp.get("smooth_seconds", 0.0))
    timings["spotting"] = time.time() - t

    # 3. Cut and join clips.
    say(0.9, "Cutting highlight reel")
    t = time.time()
    out_dir = Path(out_dir)
    reel = hl_cfg["reel"]
    clips: list[Clip] = make_reel(video, detections, classes, out_dir / "reel.mp4",
                                  reel.get("max_seconds"), reel.get("stream_copy", True))
    timings["reel"] = time.time() - t
    say(1.0, "Done")
    return PipelineResult(
        reel_path=out_dir / "reel.mp4" if clips else None,
        events_path=out_dir / "events.json",
        events=events_payload(clips),
        detections=detections,
        consistency=consistency,
        timings=timings,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Video -> highlight reel + events.json")
    p.add_argument("video")
    p.add_argument("--config", default="configs/spotting.yaml")
    p.add_argument("--highlights-config", default="configs/highlights.yaml")
    p.add_argument("--checkpoint", default=None, help="override model.checkpoint")
    p.add_argument("--out", default=None, help="output dir (default: outputs/<video name>)")
    args = p.parse_args()

    spot_cfg, hl_cfg = load_config(args.config), load_config(args.highlights_config)
    if args.checkpoint:
        hl_cfg["model"]["checkpoint"] = args.checkpoint
    out = Path(args.out or Path(hl_cfg["reel"]["output_dir"]) / Path(args.video).stem)
    res = run_pipeline(args.video, spot_cfg, hl_cfg, out,
                       progress=lambda f, m: print(f"[{100 * f:5.1f}%] {m}"))
    if not res.consistency.ok:
        print(f"WARNING: features look unlike SoccerNet's ({res.consistency}); "
              "detections may be unreliable.")
    for e in res.events:
        print(f"{e['time']}  {e['class']:<18} conf={e['confidence']:.2f}")
    print(f"reel: {res.reel_path or 'none (no event passed the thresholds)'}; "
          f"events: {res.events_path}; timings: "
          + ", ".join(f"{k}={v:.1f}s" for k, v in res.timings.items()))


if __name__ == "__main__":
    main()
