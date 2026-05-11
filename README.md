# Physics-Informed Rheology Modeling

Research-grade repository for Physics-Informed Neural Networks (PINNs) on steady incompressible 2D non-Newtonian flow with **power-law** and **Carreau** rheology.

## Features

- Modular `src/` Python package (`src/pinn_rheology`)
- PINN residuals for nondimensional incompressible steady Navier–Stokes
- Rheology models: power-law + Carreau with near-zero-shear safeguards
- Benchmarks:
  - 2D channel Poiseuille (`x in [0,L], y in [0,1]`)
  - 2D lid-driven cavity (`[0,1] x [0,1]`)
- Residual-based adaptive refinement (RAR)
- Lightweight baselines:
  - Channel: analytic power-law + numerical Carreau profile
  - Cavity: finite-difference streamfunction-vorticity pseudo-time baseline
- Reproducible YAML configs + CLI entrypoints
- Artifacts: checkpoints, CSV metrics, resolved configs, run metadata, figures
- CI with Ruff + Pytest

---

## Governing equations (nondimensional, steady, incompressible)

\[
\nabla\cdot\mathbf{u}=0
\]
\[
\mathbf{u}\cdot\nabla\mathbf{u} = -\nabla p + \frac{1}{Re}\nabla\cdot\boldsymbol{\tau} + \mathbf{f}
\]
with
\[
\boldsymbol{\tau}=2\mu_{\mathrm{eff}}\mathbf{D}, \quad \mathbf{D}=\tfrac12(\nabla\mathbf{u}+\nabla\mathbf{u}^T),
\]
\[
\dot\gamma = \sqrt{2\,\mathbf{D}:\mathbf{D}}.
\]

### Rheology

Power-law:
\[
\mu_{\mathrm{eff}}=K(\dot\gamma+\varepsilon)^{n-1}
\]

Carreau:
\[
\mu_{\mathrm{eff}}=\mu_\infty+(\mu_0-\mu_\infty)\left(1+(\lambda\dot\gamma)^2\right)^{\frac{n-1}{2}}
\]

---

## Installation

```bash
python -m pip install --upgrade pip
pip install -e .[dev]
```

## Quick runs (CPU, few minutes)

```bash
# Power-law channel
pinn-rheology-train --config configs/channel_demo.yaml

# Carreau channel
pinn-rheology-train --config configs/channel_carreau_demo.yaml

# Carreau cavity
pinn-rheology-train --config configs/cavity_demo.yaml
```

Evaluate saved checkpoint:

```bash
pinn-rheology-eval --config configs/channel_demo.yaml
```

## CLI

- `pinn-rheology-train --config <yaml>`
- `pinn-rheology-eval --config <yaml>`

## Configuration overview

Each YAML config defines:

- `benchmark`: `channel` or `cavity`
- `rheology`: `power_law` or `carreau`
- `domain`: `xmin, xmax, ymin, ymax`
- `re`, `body_force_x`, `body_force_y`
- `n_interior`, `n_boundary`
- `rar_every`, `rar_candidates`, `rar_select`
- `log_every` (training print interval)
- `hidden_dim`, `depth`, `fourier_features`, `fourier_sigma`
- `rheology_params`: model-specific parameters
- `baseline`: settings for lightweight references

## Outputs

Each run writes into `output_dir` from config:

- `model.pt` (checkpoint)
- `metrics.csv` (training history)
- `eval_metrics.csv` (quantitative benchmark comparison)
- `config_resolved.yaml` (frozen config snapshot)
- `run_metadata.json` (runtime, device, git metadata)
- `runtime_versions.txt` (dependency versions)
- Figures, e.g.
  - `channel_velocity_profile.png`
  - `channel_residual_heatmap.png`
  - `channel_shear_rate_profile.png`
  - `channel_viscosity_profile.png`
  - `cavity_centerline_u.png`
  - `cavity_centerline_v.png`
  - `cavity_streamfunction_baseline.png`
  - `cavity_vorticity_baseline.png`
  - `cavity_speed_pinn.png`

## Boundary conditions

### Channel Poiseuille
- No-slip walls: `u=v=0` at `y=0,1`
- Flow drive through constant body force / pressure-gradient surrogate
- Pressure gauge condition (pointwise)

### Lid-driven cavity
- No-slip all walls
- Top lid: `u=1, v=0`
- Pressure gauge condition (pointwise)

## Project structure

```text
src/pinn_rheology/
  baselines/           # analytical + FD references
  benchmarks/          # BC losses by benchmark
  cli.py
  config.py
  metadata.py          # run metadata capture
  model.py             # MLP + optional Fourier features
  pde.py               # NS residuals
  plotting.py
  rar.py               # residual-adaptive resampling
  rheology.py
  sampling.py
  trainer.py
configs/
docs/report.md
tests/
```

## Quality tooling

```bash
make lint
make test
```

CI (`.github/workflows/ci.yml`) runs:
- `ruff check .`
- `ruff format --check .`
- `pytest`

## Roadmap

- Add transient and 3D variants
- Add optional mixed hard-BC transformations
- Add uncertainty quantification and hyperparameter sweeps
- Add higher-fidelity CFD baselines (optional FEniCS/Firedrake branch)

## Reference configs

Longer runs for paper-grade figures are provided in:

- `configs/channel_reference.yaml`
- `configs/cavity_reference.yaml`
