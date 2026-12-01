# Reel Haul — Auto Highlight Reels for Amateur Soccer

Upload a match video, get back a short highlight reel. A model trained on
[SoccerNet](https://www.soccer-net.org/) spots key moments (goals, shots, cards, penalties)
to the second, and FFmpeg cuts and joins clips around them.

> 🚧 Work in progress — MVP under construction.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
make install   # pip install -e ".[train,video,app,dev]"
make test
```

| Command | What it does |
|---|---|
| `make data` | Download SoccerNet features + Labels-v2 |
| `make smoke` | 20-step CPU training smoke test |
| `make train` | Full training (run on Kaggle/Colab GPU) |
| `make eval` | Official average-mAP on the test split |
| `make demo` | Launch the Gradio app |

## Pipeline

```mermaid
flowchart LR
  A[Match video] --> B[2 fps frames] --> C[ResNet-152 + PCA 512] --> D[Spotting model]
  D --> E[Threshold + temporal NMS] --> F[FFmpeg cut + concat] --> G[Highlight reel]
```
