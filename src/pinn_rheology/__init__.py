"""PINN framework for incompressible non-Newtonian rheology benchmarks."""

from pinn_rheology.config import ExperimentConfig, load_config
from pinn_rheology.trainer import evaluate, train

__all__ = ["ExperimentConfig", "evaluate", "load_config", "train"]
