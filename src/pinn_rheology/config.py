from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_BENCHMARKS = {"channel", "cavity"}
VALID_RHEOLOGY = {"power_law", "carreau"}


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
    log_every: int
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


def config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return asdict(config)


def validate_config(config: ExperimentConfig) -> None:
    if config.benchmark not in VALID_BENCHMARKS:
        msg = f"benchmark must be one of {sorted(VALID_BENCHMARKS)}"
        raise ValueError(msg)
    if config.rheology not in VALID_RHEOLOGY:
        msg = f"rheology must be one of {sorted(VALID_RHEOLOGY)}"
        raise ValueError(msg)
    if config.domain["xmin"] >= config.domain["xmax"]:
        raise ValueError("domain xmin must be less than xmax")
    if config.domain["ymin"] >= config.domain["ymax"]:
        raise ValueError("domain ymin must be less than ymax")
    if config.n_interior <= 0 or config.n_boundary <= 0:
        raise ValueError("collocation counts must be positive")
    if config.rar_every < 0 or config.rar_candidates < 0 or config.rar_select < 0:
        raise ValueError("RAR settings must be non-negative")
    if config.rar_candidates and config.rar_select > config.rar_candidates:
        raise ValueError("rar_select cannot exceed rar_candidates")
    if config.log_every < 0:
        raise ValueError("log_every must be non-negative")
    if config.pde_weight <= 0 or config.bc_weight <= 0 or config.pressure_gauge_weight < 0:
        raise ValueError("loss weights must be non-negative (pde/bc > 0)")

    required = {"k", "n"} if config.rheology == "power_law" else {"mu0", "mu_inf", "lambda", "n"}
    missing = required - config.rheology_params.keys()
    if missing:
        raise ValueError(f"Missing rheology params: {sorted(missing)}")


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    config = ExperimentConfig(**raw)
    validate_config(config)
    return config
