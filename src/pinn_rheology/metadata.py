from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from pinn_rheology.config import ExperimentConfig


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=Path.cwd(),
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    commit = result.stdout.strip()
    return commit or None


def collect_metadata(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "device": config.device,
        "cuda_available": torch.cuda.is_available(),
        "git_commit": _git_commit(),
    }


def save_run_artifacts(output_dir: Path, config: ExperimentConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "config_resolved.yaml"
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(asdict(config), file, sort_keys=False)

    metadata_path = output_dir / "run_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(collect_metadata(config), file, indent=2)

    versions_path = output_dir / "runtime_versions.txt"
    versions = [
        f"python={platform.python_version()}",
        f"numpy={np.__version__}",
        f"torch={torch.__version__}",
    ]
    versions_path.write_text("\n".join(versions) + "\n", encoding="utf-8")
