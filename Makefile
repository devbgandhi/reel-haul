PY ?= python
SPOT_CFG ?= configs/spotting.yaml
HL_CFG ?= configs/highlights.yaml

.PHONY: install data train smoke eval demo test lint format

install:
	$(PY) -m pip install -e ".[train,video,app,dev]"

data:
	$(PY) -m highlights.data.download --config $(SPOT_CFG)

train:
	$(PY) -m highlights.train --config $(SPOT_CFG)

smoke:  ## CPU smoke test on synthetic data (no download needed)
	$(PY) -m highlights.train --config $(SPOT_CFG) --synthetic --max-steps 20 --checkpoint-dir outputs/smoke

eval:
	$(PY) -m highlights.evaluate --config $(SPOT_CFG)

demo:
	$(PY) app/gradio_app.py

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests app

format:
	ruff format src tests app
