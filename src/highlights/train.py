"""Training CLI.

    # Full run (Kaggle GPU)
    python -m highlights.train --config configs/spotting.yaml

    # CPU smoke test on synthetic data, no download needed (= make smoke)
    python -m highlights.train --config configs/spotting.yaml --synthetic --max-steps 20

    # Smoke test on real data: 2 games per split
    python -m highlights.train --config configs/spotting.yaml --max-games 2 --max-steps 20

After each epoch we compute validation loss *and* the official SoccerNet average-mAP on
the validation games. The best checkpoint is chosen by val average-mAP and saved to
``<checkpoint_dir>/best.pt``.

Why choose by mAP and not by loss? Loss measures "are the per-window probabilities
right?", but what we care about is "are the spotted events at the right time, ranked
sensibly?". The two usually move together, but not always. A model can lower its loss by
being slightly more confident everywhere without finding a single extra goal. mAP is the
number we report, so it's the number we select on.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from highlights.config import apply_overrides, load_config
from highlights.data.dataset import (
    NUM_CLASSES,
    HalfMatch,
    SpottingWindowDataset,
    list_games,
    load_halves,
    make_synthetic_halves,
)
from highlights.evaluate import official_average_map, predict_halves
from highlights.models.spotting import build_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the action-spotting model.")
    p.add_argument("--config", default="configs/spotting.yaml")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N optimizer steps")
    p.add_argument("--max-games", type=int, default=None, help="use only N games per split")
    p.add_argument("--synthetic", action="store_true", help="fake data; no download needed")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--checkpoint-dir", default=None, help="override paths.checkpoint_dir")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. --set train.epochs=100 model.name=transformer")
    return p.parse_args(argv)


def set_seed(seed: int) -> None:
    """Fix all random number generators so two runs with the same config match."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_datasets(
    cfg: dict[str, Any], synthetic: bool, max_games: int | None
) -> tuple[SpottingWindowDataset, SpottingWindowDataset, list[HalfMatch]]:
    """Create the train and validation window datasets from config.

    Also returns the raw validation halves, which the per-epoch mAP evaluation needs.
    """
    fps = cfg["features"]["fps"]
    ds_kwargs = dict(
        fps=fps,
        window_seconds=cfg["model"]["window_seconds"],
        target_radius_seconds=cfg["model"]["target_radius_seconds"],
        stride_seconds=cfg["train"]["stride_seconds"],
        target_shape=cfg["model"].get("target_shape", "hard"),
    )
    if synthetic:
        dim = cfg["features"]["dim"]
        train_halves = make_synthetic_halves(num_halves=6, dim=dim, fps=fps, seed=0)
        val_halves = make_synthetic_halves(num_halves=2, dim=dim, fps=fps, seed=1)
    else:
        root, feat = cfg["paths"]["soccernet_dir"], cfg["features"]["file_name"]
        halves = {}
        for name in ("train", "valid"):
            games = [g for s in cfg["splits"][name] for g in list_games(s)]
            halves[name] = load_halves(root, games[:max_games] if max_games else games, feat)
        train_halves, val_halves = halves["train"], halves["valid"]
    return (
        SpottingWindowDataset(train_halves, **ds_kwargs),
        SpottingWindowDataset(val_halves, **ds_kwargs),
        val_halves,
    )


def compute_pos_weight(ds: SpottingWindowDataset, max_weight: float) -> torch.Tensor:
    """Per-class weight for positive examples in the loss.

    Why: events are rare. If ~0.1% of windows are "Goal", a model that always says
    "no goal" is 99.9% accurate and learns nothing. ``pos_weight = negatives / positives``
    makes each missed goal cost as much as all the correctly-ignored non-goals together.
    It's capped at ``max_weight`` so ultra-rare classes (red cards) don't make training unstable.
    """
    p = ds.positive_fraction()
    w = np.where(p > 0, (1 - p) / np.maximum(p, 1e-8), max_weight)
    return torch.tensor(np.clip(w, 1.0, max_weight), dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_steps: int | None = None,
) -> tuple[float, int]:
    """One pass over ``loader``. Trains if ``optimizer`` is given, else evaluates.

    Returns (mean loss, number of batches processed).
    """
    training = optimizer is not None
    model.train(training)  # turns dropout on for training, off for evaluation
    total, steps = 0.0, 0
    with torch.set_grad_enabled(training):
        for windows, targets in loader:
            windows, targets = windows.to(device), targets.to(device)
            loss = loss_fn(model(windows), targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
    return total / max(steps, 1), steps


def validation_map(
    model: nn.Module,
    cfg: dict[str, Any],
    val_halves: list[HalfMatch],
    device: torch.device,
    synthetic: bool,
) -> float:
    """Average-mAP on the validation halves, using the official SoccerNet scorer."""
    pp, metric = cfg["postprocess"], cfg["eval"]["val_metric"]
    preds = predict_halves(
        model, val_halves, cfg["features"]["fps"], cfg["model"]["window_seconds"],
        pp["nms_window_seconds"], pp["eval_threshold"], device, cfg["train"]["batch_size"],
        pp.get("smooth_seconds", 0.0),
    )
    labels_root = None if synthetic else cfg["paths"]["soccernet_dir"]
    results = official_average_map(val_halves, preds, (metric,), labels_root,
                                   cfg["features"]["fps"])
    return results[metric]["a_mAP"]


def train(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Full training loop. Returns a summary dict (also written to history.json)."""
    tcfg = cfg["train"]
    set_seed(tcfg["seed"])
    device = pick_device(args.device)

    train_ds, val_ds, val_halves = build_datasets(cfg, args.synthetic, args.max_games)
    workers = 0 if args.synthetic else tcfg["num_workers"]
    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=workers
    )
    val_loader = DataLoader(val_ds, batch_size=tcfg["batch_size"], num_workers=workers)
    print(f"device={device} train_windows={len(train_ds)} val_windows={len(val_ds)}")

    model = build_model(cfg, NUM_CLASSES).to(device)
    pos_weight = compute_pos_weight(train_ds, tcfg["max_pos_weight"]).to(device)
    # BCEWithLogits = sigmoid + binary cross-entropy in one numerically stable step,
    # applied independently to each of the 17 classes (multi-label).
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0)
    )

    # Learning-rate decay, as in the official baseline: when val mAP stops improving for
    # `lr_patience` evaluations, multiply the LR by `lr_factor`. Example: lr 1e-3 for the
    # big early gains, then 1e-4 to settle into a good minimum without overshooting it.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=tcfg.get("lr_factor", 0.1),
        patience=tcfg.get("lr_patience", 5),
    )
    early_stop = tcfg.get("early_stop_patience")  # evaluations without improvement
    min_lr = float(tcfg.get("min_lr", 0.0))

    out_dir = Path(args.checkpoint_dir or cfg["paths"]["checkpoint_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs, every = tcfg["epochs"], cfg["eval"]["every_n_epochs"]
    metric = cfg["eval"]["val_metric"]
    # Higher mAP is better. -inf means "nothing saved yet", so the first epoch always saves.
    best_map, best_epoch, history, steps_done = float("-inf"), 0, [], 0
    evals_since_best = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        remaining = None if args.max_steps is None else args.max_steps - steps_done
        train_loss, n = run_epoch(model, train_loader, loss_fn, device, optimizer, remaining)
        steps_done += n
        val_loss, _ = run_epoch(model, val_loader, loss_fn, device)
        stop = args.max_steps is not None and steps_done >= args.max_steps
        # Always evaluate on the final epoch so a checkpoint is guaranteed to exist.
        do_map = epoch % every == 0 or stop or epoch == epochs
        val_map = validation_map(model, cfg, val_halves, device, args.synthetic) if do_map else None
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        f"val_{metric}_avg_mAP": val_map, "lr": lr})
        map_str = f" val_{metric}_mAP={100 * val_map:.2f}" if val_map is not None else ""
        print(
            f"epoch {epoch}/{epochs} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}{map_str} lr={lr:.0e} ({time.time() - t0:.1f}s)"
        )
        if val_map is not None:
            scheduler.step(val_map)
            evals_since_best = 0 if val_map > best_map else evals_since_best + 1
        if val_map is not None and val_map > best_map:
            best_map, best_epoch = val_map, epoch
            torch.save(
                {"model_state": model.state_dict(), "config": cfg, "epoch": epoch,
                 "val_loss": val_loss, f"val_{metric}_avg_mAP": val_map},
                out_dir / "best.pt",
            )
        if early_stop is not None and evals_since_best >= early_stop:
            print(f"early stop: no val {metric} mAP gain in {early_stop} evaluations")
            stop = True
        if optimizer.param_groups[0]["lr"] < min_lr:
            print(f"early stop: learning rate fell below {min_lr:g}")
            stop = True
        if stop:
            break

    summary = {f"best_val_{metric}_avg_mAP": best_map, "best_epoch": best_epoch,
               "steps": steps_done, "overrides": list(getattr(args, "set", []) or []),
               "history": history}
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2))
    print(f"best val {metric} average-mAP={100 * best_map:.2f} (epoch {best_epoch}); "
          f"checkpoint at {out_dir / 'best.pt'}")
    return summary


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    return train(apply_overrides(load_config(args.config), args.set), args)


if __name__ == "__main__":
    main()
