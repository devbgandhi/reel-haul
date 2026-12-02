"""SoccerNet tight/loose average-mAP, scored by the *official* evaluation code.

    # Score the best checkpoint on the test split and write results/results_table.md
    python -m highlights.evaluate --config configs/spotting.yaml

How the metric works, with an example
-------------------------------------
For each class, predictions are matched to ground-truth events. A predicted goal at 34:15
counts as a hit for a real goal at 34:12 only if it lies within a tolerance δ around it.
For one δ, average precision (AP) summarises the precision/recall trade-off over all
confidence thresholds. mAP is the mean AP over the 17 classes.

"Average-mAP" then averages mAP over several tolerances:
* **loose:** δ = 5, 10, ..., 60 s, the original SoccerNet-v2 metric. A goal spotted
  "somewhere in the right minute" scores well.
* **tight:** δ = 1, 2, 3, 4, 5 s, the stricter metric from the 2022+ challenges.

We don't re-implement any of this. We write predictions in the official JSON format and
call ``SoccerNet.Evaluation.ActionSpotting.evaluate``, so our numbers are directly
comparable with published results.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

from highlights.config import load_config
from highlights.data.dataset import NUM_CLASSES, HalfMatch, list_games, load_halves
from highlights.data.labels import CLASSES_V2, Event
from highlights.models.spotting import build_model
from highlights.postprocess import Detection, score_curves, spot_events

PREDICTION_FILE = "results_spotting.json"
LABEL_FILE = "Labels-v2.json"


# ---------------------------------------------------------------------------
# Official JSON formats
# ---------------------------------------------------------------------------


def _game_time(half: int, seconds: float) -> str:
    """(1, 790.5) -> "1 - 13:10", the clock format SoccerNet uses."""
    total = int(seconds)
    return f"{half} - {total // 60:02d}:{total % 60:02d}"


def detections_to_json(game: str, detections: Iterable[Detection]) -> dict[str, Any]:
    """Detections for one game -> the official ``results_spotting.json`` structure.

    Same keys as the sn-spotting baseline: gameTime, label, position (ms), half, confidence.
    """
    return {
        "UrlLocal": game,
        "predictions": [
            {
                "gameTime": _game_time(d.half, d.seconds),
                "label": d.label,
                "position": str(int(d.seconds * 1000)),
                "half": str(d.half),
                "confidence": str(d.confidence),
            }
            for d in detections
        ],
    }


def events_to_labels_json(events: Iterable[Event]) -> dict[str, Any]:
    """Events -> a minimal ``Labels-v2.json``. Only used for synthetic data in tests;
    real games copy their original label file."""
    return {
        "annotations": [
            {
                "gameTime": _game_time(e.half, e.seconds),
                "label": e.label,
                "position": str(int(round(e.seconds * 1000))),
                "visibility": "visible" if e.visible else "not shown",
            }
            for e in events
        ]
    }


# ---------------------------------------------------------------------------
# Inference over whole games
# ---------------------------------------------------------------------------


def predict_halves(
    model: nn.Module,
    halves: Sequence[HalfMatch],
    fps: float,
    window_seconds: float,
    nms_window_seconds: float,
    threshold: float,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
) -> dict[str, list[Detection]]:
    """Score every frame of every half, run NMS, and group detections by game name."""
    window_frames = int(round(window_seconds * fps))
    by_game: dict[str, list[Detection]] = defaultdict(list)
    for h in halves:
        scores = score_curves(model, h.features, window_frames, device, batch_size)
        by_game[h.name].extend(spot_events(scores, fps, nms_window_seconds, threshold, h.half))
    return dict(by_game)


def write_predictions(predictions: dict[str, list[Detection]], out_dir: str | Path) -> None:
    """Write ``<out_dir>/<game>/results_spotting.json`` for every game."""
    for game, dets in predictions.items():
        path = Path(out_dir) / game / PREDICTION_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(detections_to_json(game, dets), indent=2))


# ---------------------------------------------------------------------------
# Scoring with the official code
# ---------------------------------------------------------------------------


def official_average_map(
    halves: Sequence[HalfMatch],
    predictions: dict[str, list[Detection]],
    metrics: Sequence[str] = ("loose", "tight"),
    labels_root: str | Path | None = None,
    fps: float = 2,
) -> dict[str, dict[str, Any]]:
    """Score ``predictions`` against the labels of exactly the games in ``halves``.

    Why the temp folder: ``evaluate(split="test")`` insists on all 100 test games being on
    disk. With ``dataset=None`` it instead scores whichever games it finds in the folder we
    give it. Copying in just the games we have lets the same official code score
    (a) 2 synthetic games in a unit test, (b) the validation set after every epoch,
    (c) the full test split.

    ``labels_root``: SoccerNet folder to copy the original ``Labels-v2.json`` from. If None
    (synthetic data) the labels file is rebuilt from the events.
    """
    from SoccerNet.Evaluation.ActionSpotting import evaluate  # heavy import, only when needed
    from SoccerNet.Evaluation.utils import EVENT_DICTIONARY_V2

    games = {h.name: h.events for h in halves}  # both halves share the game's events
    with tempfile.TemporaryDirectory() as tmp:
        labels_dir, preds_dir = Path(tmp) / "labels", Path(tmp) / "preds"
        for game, events in games.items():
            dst = labels_dir / game / LABEL_FILE
            dst.parent.mkdir(parents=True, exist_ok=True)
            if labels_root is not None:
                shutil.copy(Path(labels_root) / game / LABEL_FILE, dst)
            else:
                dst.write_text(json.dumps(events_to_labels_json(events)))
        write_predictions({g: predictions.get(g, []) for g in games}, preds_dir)

        results = {}
        for metric in metrics:
            r = evaluate(
                SoccerNet_path=str(labels_dir),
                Predictions_path=str(preds_dir),
                prediction_file=PREDICTION_FILE,
                label_files=LABEL_FILE,
                dataset=None,
                version=2,
                framerate=fps,
                metric=metric,
                EVENT_DICTIONARY=EVENT_DICTIONARY_V2,
            )
            results[metric] = {
                "a_mAP": float(r["a_mAP"]),
                "a_mAP_per_class": [float(x) for x in r["a_mAP_per_class"]],
            }
    return results


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------


def results_markdown(
    results: dict[str, dict[str, Any]], split: str, num_games: int, highlight_classes: set[str]
) -> str:
    """Render overall + per-class average-mAP as Markdown. Highlight classes are bold."""
    metrics = list(results)
    lines = [
        "# Results",
        "",
        f"SoccerNet-v2 action spotting, **{split}** split ({num_games} games), scored with the "
        "official `SoccerNet.Evaluation.ActionSpotting.evaluate`. Values are average-mAP in %.",
        "",
        "| Metric | Average-mAP |",
        "|---|---|",
        *[f"| {m} | {100 * results[m]['a_mAP']:.2f} |" for m in metrics],
        "",
        "## Per-class average-AP",
        "",
        "Classes in **bold** go into the highlight reel (`configs/highlights.yaml`).",
        "",
        "| Class | " + " | ".join(metrics) + " |",
        "|---|" + "---|" * len(metrics),
    ]
    for c, name in enumerate(CLASSES_V2):
        label = f"**{name}**" if name in highlight_classes else name
        vals = " | ".join(f"{100 * results[m]['a_mAP_per_class'][c]:.2f}" for m in metrics)
        lines.append(f"| {label} | {vals} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Rebuild the model from the config stored *inside* the checkpoint, then load weights.

    Using the checkpoint's own config (not the current YAML) guarantees the architecture
    matches the weights even if someone edits ``configs/spotting.yaml`` later.
    """
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["config"], NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint with SoccerNet average-mAP.")
    p.add_argument("--config", default="configs/spotting.yaml")
    p.add_argument("--highlights-config", default="configs/highlights.yaml")
    p.add_argument("--checkpoint", default=None, help="default: <checkpoint_dir>/best.pt")
    p.add_argument("--split", default="test", choices=["train", "valid", "test"])
    p.add_argument("--max-games", type=int, default=None, help="only N games (quick check)")
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, dict[str, Any]]:
    args = parse_args(argv)
    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = args.checkpoint or Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"
    model = load_checkpoint(ckpt, device)

    root = cfg["paths"]["soccernet_dir"]
    games = [g for s in cfg["splits"][args.split] for g in list_games(s)]
    games = games[: args.max_games] if args.max_games else games
    halves = load_halves(root, games, cfg["features"]["file_name"])

    pp = cfg["postprocess"]
    preds = predict_halves(
        model, halves, cfg["features"]["fps"], cfg["model"]["window_seconds"],
        pp["nms_window_seconds"], pp["eval_threshold"], device, cfg["train"]["batch_size"],
    )
    write_predictions(preds, Path(cfg["paths"]["predictions_dir"]) / args.split)
    results = official_average_map(halves, preds, ("loose", "tight"), root,
                                   cfg["features"]["fps"])

    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"metrics_{args.split}.json").write_text(json.dumps(results, indent=2))
    highlight = set(load_config(args.highlights_config)["classes"])
    (out / "results_table.md").write_text(
        results_markdown(results, args.split, len(games), highlight)
    )
    for m, r in results.items():
        print(f"{args.split} {m} average-mAP: {100 * r['a_mAP']:.2f}")
    print(f"wrote {out / 'results_table.md'}")
    return results


if __name__ == "__main__":
    main()
