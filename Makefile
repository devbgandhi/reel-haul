PY ?= python
SPOT_CFG ?= configs/spotting.yaml
HL_CFG ?= configs/highlights.yaml
# Import from src/ directly. Some macOS setups flag the editable-install .pth file as
# hidden, and Python 3.13+ then silently skips it.
export PYTHONPATH := src

.PHONY: install data pca train smoke eval tune ablation extract reel demo space test test-fast lint format

install:
	$(PY) -m pip install -e ".[train,video,app,dev]"

data:
	$(PY) -m highlights.data.download --config $(SPOT_CFG)

pca:  ## download SoccerNet's PCA pickles once, convert to a safe .npz
	$(PY) -m highlights.features.pca --config $(SPOT_CFG)

train:
	$(PY) -m highlights.train --config $(SPOT_CFG)

smoke:  ## CPU smoke test on synthetic data (no download needed)
	$(PY) -m highlights.train --config $(SPOT_CFG) --synthetic --max-steps 20 --checkpoint-dir outputs/smoke

eval:
	$(PY) -m highlights.evaluate --config $(SPOT_CFG)

tune:  ## pick reel thresholds per class on validation (target precision 0.8)
	$(PY) -m highlights.evaluate --config $(SPOT_CFG) --split valid --tune-thresholds

ablation:  ## train each variant in experiments.ABLATIONS → results/ablation.md (GPU, hours)
	$(PY) -m highlights.experiments run

extract:  ## make extract VIDEO=path/to/match.mp4
	$(PY) -m highlights.features.extract $(VIDEO) --config $(SPOT_CFG)

reel:  ## make reel VIDEO=path/to/match.mp4 → outputs/<name>/reel.mp4 + events.json
	$(PY) -m highlights.pipeline $(VIDEO) --config $(SPOT_CFG) --highlights-config $(HL_CFG)

demo:
	$(PY) app/gradio_app.py

space:  ## build/space/: ready to push to a Hugging Face Space (needs models/best.pt)
	bash space/build.sh

test:
	$(PY) -m pytest -q

test-fast:  ## skip tests that run the real ResNet-152
	$(PY) -m pytest -q -m "not slow"

lint:
	ruff check src tests app

format:
	ruff format src tests app
