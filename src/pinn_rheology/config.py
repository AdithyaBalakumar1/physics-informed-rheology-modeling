from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    benchmark: str
    rheology: str
    seed: int
    device: str
    output_dir: str
    epochs: int
    lr: float
    re: float
    body_force_x: float
    body_force_y: float
    rar_every: int
    rar_candidates: int
    rar_select: int
    n_interior: int
    n_boundary: int
    pressure_gauge_weight: float
    bc_weight: float
    pde_weight: float
    hidden_dim: int
    depth: int
    fourier_features: int
    fourier_sigma: float
    domain: dict[str, float]
    rheology_params: dict[str, float]
    baseline: dict[str, Any]


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return ExperimentConfig(**raw)
