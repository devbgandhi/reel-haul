"""Ablation runner + summary: which training change actually improves val average-mAP?

    python -m highlights.experiments run      # trains every variant in ABLATIONS
    python -m highlights.experiments summary  # → results/ablation.md

Why an ablation: every "improvement" here is a hypothesis until measured. Changing one
thing at a time against the same baseline tells you *which* change helped and by how much,
e.g. "Gaussian targets: +1.1 val mAP, transformer: -0.8", and that's the honest story
for an interview.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# name → --set overrides relative to configs/spotting.yaml. "baseline" reproduces the
# original recipe (hard targets, fixed 30 epochs, no LR decay) so every row compares to it.
ABLATIONS: dict[str, list[str]] = {
    "baseline": ["model.target_shape=hard", "train.epochs=30", "train.lr_patience=1000",
                 "train.early_stop_patience=1000"],
    "+lr_decay": ["model.target_shape=hard"],
    "+lr_decay+gaussian": [],  # = the current default config
    "+lr_decay+gaussian+transformer30s": ["model.name=transformer", "model.window_seconds=30"],
}


def run(out_root: Path, config: str, only: list[str] | None, extra: list[str]) -> None:
    """Train each variant into ``out_root/<name>/`` (skips variants already finished)."""
    for name, overrides in ABLATIONS.items():
        if only and name not in only:
            continue
        out = out_root / name
        if (out / "history.json").exists():
            print(f"skip {name}: already done")
            continue
        cmd = [sys.executable, "-m", "highlights.train", "--config", config,
               "--checkpoint-dir", str(out), *extra]
        if overrides:
            cmd += ["--set", *overrides]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def summary_markdown(out_root: Path) -> str:
    """Table of best val average-mAP per variant, with the gain over the baseline."""
    rows = []
    for d in sorted(p for p in out_root.iterdir() if (p / "history.json").exists()):
        h = json.loads((d / "history.json").read_text())
        key = next(k for k in h if k.startswith("best_val_"))
        rows.append((d.name, 100 * h[key], h["best_epoch"], len(h["history"]),
                     " ".join(h.get("overrides", [])) or "(default config)", key))
    if not rows:
        return "No finished runs found.\n"
    base = next((r[1] for r in rows if r[0] == "baseline"), None)
    metric = rows[0][5].removeprefix("best_val_").removesuffix("_avg_mAP")
    lines = [
        "# Ablation: validation average-mAP",
        "",
        f"Metric: {metric} average-mAP on the SoccerNet-v2 validation split (best epoch).",
        "",
        "| Variant | Val avg-mAP | Δ vs baseline | Best epoch | Epochs run | Overrides |",
        "|---|---|---|---|---|---|",
    ]
    for name, val, best, ran, ov, _ in sorted(rows, key=lambda r: -r[1]):
        delta = "n/a" if base is None else f"{val - base:+.2f}"
        lines.append(f"| {name} | {val:.2f} | {delta} | {best} | {ran} | `{ov}` |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["run", "summary"])
    p.add_argument("--config", default="configs/spotting.yaml")
    p.add_argument("--out", default="models/ablation")
    p.add_argument("--only", nargs="*", help="run just these variants")
    p.add_argument("--results", default="results/ablation.md")
    args, extra = p.parse_known_args(argv)  # extra args (e.g. --max-games 2) go to train
    out_root = Path(args.out)
    if args.command == "run":
        run(out_root, args.config, args.only, extra)
    md = summary_markdown(out_root) if out_root.exists() else "No runs yet.\n"
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
