# Research Report Guide: PINN Modeling of Non-Newtonian Flows

## Objective

Build reproducible PINN experiments for incompressible non-Newtonian fluid mechanics and compare against lightweight references on two canonical benchmarks.

## Methodology

1. Define nondimensional PDE residual loss:
   - momentum x/y residuals
   - continuity residual
2. Add boundary-condition losses:
   - channel no-slip walls
   - cavity no-slip + moving lid
3. Add pressure gauge regularization.
4. Train MLP (optionally Fourier feature encoded input).
5. Use residual-based adaptive refinement (RAR) every fixed number of epochs.
6. Compare with lightweight numerical baselines:
   - channel: analytic power-law + Carreau profile integration
   - cavity: finite-difference streamfunction-vorticity pseudo-time solver

## Suggested experiment tables

- Hyperparameters (`hidden_dim`, `depth`, `RAR frequency`, collocation counts)
- Rheology parameters (`K, n` for power-law; `mu0, mu_inf, lambda, n` for Carreau)
- Metrics:
  - PDE residual norms
  - Profile/field MSE against baseline
  - Runtime on CPU

## Expected figures

- Channel:
  - velocity profile PINN vs reference
  - residual heatmap
- Cavity:
  - vertical and horizontal centerline velocity comparisons
  - streamfunction and vorticity contours (baseline)

## Reproducibility checklist

- Pin dependencies in `pyproject.toml`
- Use committed YAML configs under `configs/`
- Save run artifacts (`metrics.csv`, `eval_metrics.csv`, figures, `model.pt`)
- Seed all random generators

## Limitations and future work

- Current baselines are lightweight and intended for rapid CPU checks.
- Extend with higher-fidelity CFD references, adaptive weighting strategies, and transient flow benchmarks.
