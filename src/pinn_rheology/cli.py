from __future__ import annotations

import argparse

from pinn_rheology.config import load_config
from pinn_rheology.trainer import evaluate, train


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PINN rheology runner")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config")
    return parser


def train_main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    train(config)


def eval_main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    evaluate(config)
