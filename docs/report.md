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

## Loss definition (summary)

Total loss is a weighted sum:

- `L_pde`: momentum + continuity residuals (mean-squared)
- `L_bc`: benchmark boundary losses
- `L_gauge`: pointwise pressure gauge

The training log stores individual components, plus mean shear rate and viscosity to
monitor rheology evolution during optimization.

## RAR (residual-based adaptive refinement)

1. Sample candidate interior points.
2. Evaluate residual norm.
3. Select top-k residual points.
4. Append to interior set for the next epoch batch.

This concentrates collocation density where physics residuals are largest.

## Baseline details

### Channel Poiseuille (power-law)

Analytic profile for planar Poiseuille flow:

\\[
u(y)=\\frac{n}{n+1}\\left(\\frac{|\\partial_x p|}{K}\\right)^{\\frac{1}{n}}
\\left(\\left(\\frac{H}{2}\\right)^{1+\\frac{1}{n}}-|y-H/2|^{1+\\frac{1}{n}}\\right)
\\]

### Channel Poiseuille (Carreau)

Iterative inversion of \\(\\tau=\\mu(\\dot\\gamma)\\dot\\gamma\\) with numerical integration
to recover velocity profile.

### Lid-driven cavity

Streamfunction-vorticity pseudo-time stepping on a coarse grid yields quick reference
centerline velocity comparisons and contour plots.

## Suggested experiment tables

- Hyperparameters (`hidden_dim`, `depth`, `RAR frequency`, collocation counts)
- Rheology parameters (`K, n` for power-law; `mu0, mu_inf, lambda, n` for Carreau)
- Metrics:
  - PDE residual norms
  - Profile/field MSE against baseline
  - Relative L2 profile error
  - Integrated flow rate (channel)
  - Runtime on CPU

## Expected figures

- Channel:
  - velocity profile PINN vs reference
  - residual heatmap
  - shear-rate and viscosity profiles
- Cavity:
  - vertical and horizontal centerline velocity comparisons
  - streamfunction and vorticity contours (baseline)
  - PINN speed contours

## Reproducibility checklist

- Pin dependencies in `pyproject.toml`
- Use committed YAML configs under `configs/`
- Save run artifacts (`metrics.csv`, `eval_metrics.csv`, figures, `model.pt`)
- Seed all random generators

## Limitations and future work

- Current baselines are lightweight and intended for rapid CPU checks.
- Extend with higher-fidelity CFD references, adaptive weighting strategies, and transient flow benchmarks.
