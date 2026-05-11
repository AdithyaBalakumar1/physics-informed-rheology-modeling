import json
from pathlib import Path

import yaml
from pinn_rheology.config import ExperimentConfig, load_config, validate_config
from pinn_rheology.metadata import save_run_artifacts


def _sample_config_dict() -> dict:
    return {
        "benchmark": "channel",
        "rheology": "power_law",
        "seed": 1,
        "device": "cpu",
        "output_dir": "outputs/test",
        "epochs": 2,
        "lr": 0.001,
        "re": 10.0,
        "body_force_x": 1.0,
        "body_force_y": 0.0,
        "rar_every": 0,
        "rar_candidates": 0,
        "rar_select": 0,
        "n_interior": 10,
        "n_boundary": 5,
        "log_every": 1,
        "pressure_gauge_weight": 0.1,
        "bc_weight": 1.0,
        "pde_weight": 1.0,
        "hidden_dim": 8,
        "depth": 2,
        "fourier_features": 0,
        "fourier_sigma": 1.0,
        "domain": {"xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0},
        "rheology_params": {"k": 1.0, "n": 1.0, "eps": 1e-6},
        "baseline": {"dummy": 0},
    }


def test_load_config_validates(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    data = _sample_config_dict()
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    config = load_config(config_path)
    assert config.log_every == 1

    data["benchmark"] = "invalid"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        load_config(config_path)
    except ValueError as exc:
        assert "benchmark" in str(exc)
    else:
        raise AssertionError("Expected invalid benchmark to raise")


def test_save_run_artifacts(tmp_path: Path) -> None:
    config = ExperimentConfig(**_sample_config_dict())
    validate_config(config)
    save_run_artifacts(tmp_path, config)

    resolved = tmp_path / "config_resolved.yaml"
    metadata = tmp_path / "run_metadata.json"
    versions = tmp_path / "runtime_versions.txt"

    assert resolved.exists()
    assert metadata.exists()
    assert versions.exists()

    payload = json.loads(metadata.read_text(encoding="utf-8"))
    assert "python_version" in payload
    assert "torch_version" in payload
