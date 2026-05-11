from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pinn_rheology.baselines.cavity_baseline import solve_cavity_baseline
from pinn_rheology.baselines.channel_baseline import (
    analytic_power_law_profile,
    carreau_profile_numerical,
)
from pinn_rheology.benchmarks.cavity import (
    cavity_bc_loss,
)
from pinn_rheology.benchmarks.cavity import (
    pressure_gauge_loss as cavity_pressure_gauge_loss,
)
from pinn_rheology.benchmarks.channel import (
    channel_bc_loss,
)
from pinn_rheology.benchmarks.channel import (
    pressure_gauge_loss as channel_pressure_gauge_loss,
)
from pinn_rheology.config import ExperimentConfig
from pinn_rheology.metadata import save_run_artifacts
from pinn_rheology.model import PINNMLP
from pinn_rheology.pde import navier_stokes_residuals
from pinn_rheology.plotting import save_cavity_plots, save_channel_plots
from pinn_rheology.rar import rar_resample
from pinn_rheology.sampling import (
    sample_cavity_boundaries,
    sample_channel_boundaries,
    sample_interior,
)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _build_model(config: ExperimentConfig) -> PINNMLP:
    return PINNMLP(
        hidden_dim=config.hidden_dim,
        depth=config.depth,
        fourier_features=config.fourier_features,
        fourier_sigma=config.fourier_sigma,
    )


def train(config: ExperimentConfig) -> Path:
    _set_seed(config.seed)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_run_artifacts(out_dir, config)

    device = torch.device(config.device)
    model = _build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        optimizer.zero_grad()
        interior = sample_interior(config.n_interior, config.domain, config.device)

        if config.benchmark == "channel":
            boundaries = sample_channel_boundaries(config.n_boundary, config.domain, config.device)
            bc_loss = channel_bc_loss(model, boundaries)
            gauge_point = torch.tensor([[0.0, 0.0]], dtype=torch.float32, device=device)
            gauge_loss = channel_pressure_gauge_loss(model, gauge_point)
        elif config.benchmark == "cavity":
            boundaries = sample_cavity_boundaries(config.n_boundary, config.domain, config.device)
            bc_loss = cavity_bc_loss(model, boundaries)
            gauge_point = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
            gauge_loss = cavity_pressure_gauge_loss(model, gauge_point)
        else:
            msg = f"Unknown benchmark: {config.benchmark}"
            raise ValueError(msg)

        residuals = navier_stokes_residuals(
            model,
            interior,
            re=config.re,
            rheology=config.rheology,
            rheology_params=config.rheology_params,
            body_force=(config.body_force_x, config.body_force_y),
        )
        continuity_l2 = residuals["continuity"].square().mean()
        momentum_x_l2 = residuals["momentum_x"].square().mean()
        momentum_y_l2 = residuals["momentum_y"].square().mean()
        pde_loss = continuity_l2 + momentum_x_l2 + momentum_y_l2
        gamma_mean = residuals["gamma_dot"].mean()
        mu_mean = residuals["mu"].mean()

        loss = (
            config.pde_weight * pde_loss
            + config.bc_weight * bc_loss
            + config.pressure_gauge_weight * gauge_loss
        )
        loss.backward()
        optimizer.step()

        if config.rar_every > 0 and epoch % config.rar_every == 0:
            rar_points = rar_resample(
                model=model,
                domain=config.domain,
                re=config.re,
                rheology=config.rheology,
                rheology_params=config.rheology_params,
                body_force=(config.body_force_x, config.body_force_y),
                candidates=config.rar_candidates,
                select=config.rar_select,
                device=config.device,
            )
            interior = torch.cat([interior, rar_points], dim=0)

        history.append(
            {
                "epoch": epoch,
                "loss": float(loss.item()),
                "pde_loss": float(pde_loss.item()),
                "bc_loss": float(bc_loss.item()),
                "gauge_loss": float(gauge_loss.item()),
                "continuity_l2": float(continuity_l2.item()),
                "momentum_x_l2": float(momentum_x_l2.item()),
                "momentum_y_l2": float(momentum_y_l2.item()),
                "gamma_mean": float(gamma_mean.item()),
                "mu_mean": float(mu_mean.item()),
            }
        )

        if config.log_every and (
            epoch == 1 or epoch == config.epochs or epoch % config.log_every == 0
        ):
            metrics = [
                f"epoch={epoch}",
                f"loss={loss.item():.4e}",
                f"pde={pde_loss.item():.4e}",
                f"bc={bc_loss.item():.4e}",
                f"gauge={gauge_loss.item():.4e}",
                f"mu_mean={mu_mean.item():.3f}",
                f"gamma_mean={gamma_mean.item():.3f}",
            ]
            print(" | ".join(metrics))

    pd.DataFrame(history).to_csv(out_dir / "metrics.csv", index=False)
    torch.save(model.state_dict(), out_dir / "model.pt")
    evaluate(config, model)
    return out_dir


def _evaluate_channel(config: ExperimentConfig, model: PINNMLP) -> None:
    out_dir = Path(config.output_dir)
    y = np.linspace(config.domain["ymin"], config.domain["ymax"], 200)
    x = np.full_like(y, (config.domain["xmax"] + config.domain["xmin"]) * 0.5)

    xy = torch.tensor(np.column_stack([x, y]), dtype=torch.float32, device=config.device)
    with torch.no_grad():
        pred = model(xy).cpu().numpy()

    u_pred = pred[:, 0]
    if config.rheology == "power_law":
        u_ref = analytic_power_law_profile(
            y,
            pressure_gradient=config.body_force_x,
            k=config.rheology_params["k"],
            n=config.rheology_params["n"],
            channel_height=config.domain["ymax"] - config.domain["ymin"],
        )
    else:
        u_ref = carreau_profile_numerical(
            y,
            pressure_gradient=config.body_force_x,
            mu0=config.rheology_params["mu0"],
            mu_inf=config.rheology_params["mu_inf"],
            lambda_=config.rheology_params["lambda"],
            n=config.rheology_params["n"],
        )

    mse = float(np.mean((u_pred - u_ref) ** 2.0))
    rel_l2 = float(np.linalg.norm(u_pred - u_ref) / (np.linalg.norm(u_ref) + 1e-12))
    flow_rate_pinn = float(np.trapz(u_pred, y))
    flow_rate_ref = float(np.trapz(u_ref, y))
    pd.DataFrame(
        [
            {
                "channel_profile_mse": mse,
                "channel_profile_rel_l2": rel_l2,
                "channel_flow_rate_pinn": flow_rate_pinn,
                "channel_flow_rate_ref": flow_rate_ref,
            }
        ]
    ).to_csv(out_dir / "eval_metrics.csv", index=False)
    save_channel_plots(out_dir, y, u_pred, u_ref, model, config)


def _evaluate_cavity(config: ExperimentConfig, model: PINNMLP) -> None:
    out_dir = Path(config.output_dir)
    baseline = solve_cavity_baseline(
        nx=int(config.baseline.get("nx", 33)),
        ny=int(config.baseline.get("ny", 33)),
        re=float(config.re),
        steps=int(config.baseline.get("steps", 300)),
        dt=float(config.baseline.get("dt", 5e-4)),
    )

    xx, yy = np.meshgrid(baseline["x"], baseline["y"])
    pts = torch.tensor(
        np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.float32, device=config.device
    )
    with torch.no_grad():
        pred = model(pts).cpu().numpy()

    u = pred[:, 0].reshape(xx.shape)
    v = pred[:, 1].reshape(xx.shape)

    u_mse = float(np.mean((u - baseline["u"]) ** 2.0))
    v_mse = float(np.mean((v - baseline["v"]) ** 2.0))
    x_mid = int(np.argmin(np.abs(baseline["x"] - 0.5)))
    y_mid = int(np.argmin(np.abs(baseline["y"] - 0.5)))
    center_u_mse = float(np.mean((u[:, x_mid] - baseline["u"][:, x_mid]) ** 2.0))
    center_v_mse = float(np.mean((v[y_mid, :] - baseline["v"][y_mid, :]) ** 2.0))
    pd.DataFrame(
        [
            {
                "cavity_u_mse": u_mse,
                "cavity_v_mse": v_mse,
                "cavity_centerline_u_mse": center_u_mse,
                "cavity_centerline_v_mse": center_v_mse,
            }
        ]
    ).to_csv(out_dir / "eval_metrics.csv", index=False)
    save_cavity_plots(out_dir, baseline["x"], baseline["y"], u, v, baseline)


def evaluate(config: ExperimentConfig, model: PINNMLP | None = None) -> None:
    device = torch.device(config.device)
    model_to_use = model if model is not None else _build_model(config).to(device)
    if model is None:
        state_dict = torch.load(Path(config.output_dir) / "model.pt", map_location=device)
        model_to_use.load_state_dict(state_dict)
    model_to_use.eval()

    if config.benchmark == "channel":
        _evaluate_channel(config, model_to_use)
    elif config.benchmark == "cavity":
        _evaluate_cavity(config, model_to_use)
    else:
        msg = f"Unknown benchmark: {config.benchmark}"
        raise ValueError(msg)
