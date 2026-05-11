PYTHON ?= python

.PHONY: install install-dev lint format test train-channel train-cavity

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e .[dev]

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

test:
	pytest

train-channel:
	pinn-rheology-train --config configs/channel_demo.yaml

train-cavity:
	pinn-rheology-train --config configs/cavity_demo.yaml
