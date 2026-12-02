"""Gradio demo: upload a match video -> highlight reel + event timeline.

    make demo            # local, http://127.0.0.1:7860
    make space           # build a folder ready to push to a Hugging Face Space

Works from the repo (``app/gradio_app.py``) and from the Space layout (``app.py`` at root).
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Find the project root (the folder holding configs/) and make src/ importable, so this
# runs both as app/gradio_app.py in the repo and as app.py at the root of a Space.
_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "configs").exists() else _HERE.parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)  # config paths (models/best.pt, ...) are relative to the root

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from highlights.config import load_config  # noqa: E402
from highlights.evaluate import load_checkpoint  # noqa: E402
from highlights.features.pca import ensure_pca  # noqa: E402
from highlights.pipeline import VideoRejected, run_pipeline  # noqa: E402

SPOT_CFG = load_config("configs/spotting.yaml")
HL_CFG = load_config("configs/highlights.yaml")
MAX_MIN = HL_CFG["app"]["max_upload_minutes"]
COLUMNS = ["Match time", "Event", "Confidence", "Time in reel"]

_MODELS: dict = {}


def _models():
    """Load the checkpoint and PCA once per process, not once per upload."""
    if not _MODELS:
        ckpt = Path(HL_CFG["model"]["checkpoint"])
        if not ckpt.exists():
            raise gr.Error(f"Model checkpoint {ckpt} is missing. Train on Kaggle and copy "
                           "best.pt into models/.")
        _MODELS["model"] = load_checkpoint(ckpt, torch.device("cpu"))
        _MODELS["pca"] = ensure_pca(SPOT_CFG)
    return _MODELS["model"], _MODELS["pca"]


def process(video_path: str | None, progress: gr.Progress = gr.Progress()):  # noqa: B008
    """Gradio handler: returns (reel video, events table, status markdown)."""
    if not video_path:
        raise gr.Error("Please upload a video first.")
    model, pca = _models()
    out_dir = Path(HL_CFG["reel"]["output_dir"]) / "app" / uuid.uuid4().hex[:8]
    try:
        res = run_pipeline(video_path, SPOT_CFG, HL_CFG, out_dir, model=model, pca=pca,
                           max_minutes=MAX_MIN, progress=lambda f, m: progress(f, desc=m))
    except VideoRejected as e:
        raise gr.Error(str(e)) from e

    rows = [[e["time"], e["class"], f"{e['confidence']:.2f}",
             f"{int(e['reel_timestamp']) // 60:02d}:{int(e['reel_timestamp']) % 60:02d}"]
            for e in res.events]
    took = sum(res.timings.values())
    if res.reel_path is None:
        status = (f"No highlights found above the confidence thresholds ({took:.0f} s). "
                  "Try a clip with a goal or shots, or lower thresholds in highlights.yaml.")
    else:
        status = f"Found **{len(rows)}** highlight event(s) in {took:.0f} s."
    if not res.consistency.ok:
        status += ("\n\n⚠️ This footage looks quite different from the broadcast videos the "
                   "model was trained on, so detections may be unreliable.")
    return (str(res.reel_path) if res.reel_path else None), rows, status


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Auto Highlight Reel") as demo:
        gr.Markdown(
            "# ⚽ Auto Highlight Reel\n"
            "Upload a soccer match video. A model trained on SoccerNet spots goals, shots, "
            "penalties and cards, then FFmpeg cuts them into one highlight reel.\n\n"
            f"Runs on a free CPU, so keep clips **≤ {MAX_MIN:g} minutes** "
            "(processing takes a few minutes). MP4, MOV, MKV, AVI, WebM or OGV."
        )
        with gr.Row():
            with gr.Column():
                inp = gr.Video(label="Match video", sources=["upload"])
                btn = gr.Button("Make highlight reel", variant="primary")
            with gr.Column():
                reel = gr.Video(label="Highlight reel")
                status = gr.Markdown()
        table = gr.Dataframe(headers=COLUMNS, label="Event timeline", interactive=False)
        btn.click(process, inputs=inp, outputs=[reel, table, status])
    return demo


if __name__ == "__main__":
    build_ui().queue(max_size=4).launch()
