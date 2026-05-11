from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pinn_rheology.config import ExperimentConfig
from pinn_rheology.pde import navier_stokes_residuals


def save_channel_plots(
    output_dir: Path,
    y: np.ndarray,
    u_pred: np.ndarray,
    u_ref: np.ndarray,
    model: torch.nn.Module,
    config: ExperimentConfig,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(u_pred, y, label="PINN", lw=2)
    ax.plot(u_ref, y, "--", label="Reference", lw=2)
    ax.set_xlabel("u")
    ax.set_ylabel("y")
    ax.set_title("Channel velocity profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "channel_velocity_profile.png", dpi=150)
    plt.close(fig)

    device = next(model.parameters()).device
    x_mid = 0.5 * (config.domain["xmin"] + config.domain["xmax"])
    line_pts = np.column_stack([np.full_like(y, x_mid), y])
    tensor_line = torch.tensor(line_pts, dtype=torch.float32, device=device)
    with torch.enable_grad():
        line_res = navier_stokes_residuals(
            model,
            tensor_line,
            config.re,
            config.rheology,
            config.rheology_params,
            (config.body_force_x, config.body_force_y),
        )
    gamma = line_res["gamma_dot"].detach().cpu().numpy().squeeze()
    mu = line_res["mu"].detach().cpu().numpy().squeeze()

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(gamma, y, lw=2)
    ax.set_xlabel("shear rate")
    ax.set_ylabel("y")
    ax.set_title("Channel shear-rate profile")
    fig.tight_layout()
    fig.savefig(output_dir / "channel_shear_rate_profile.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(mu, y, lw=2)
    ax.set_xlabel("effective viscosity")
    ax.set_ylabel("y")
    ax.set_title("Channel viscosity profile")
    fig.tight_layout()
    fig.savefig(output_dir / "channel_viscosity_profile.png", dpi=150)
    plt.close(fig)

    gx = np.linspace(config.domain["xmin"], config.domain["xmax"], 60)
    gy = np.linspace(config.domain["ymin"], config.domain["ymax"], 60)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    tensor_pts = torch.tensor(pts, dtype=torch.float32, device=device)
    with torch.enable_grad():
        res = navier_stokes_residuals(
            model,
            tensor_pts,
            config.re,
            config.rheology,
            config.rheology_params,
            (config.body_force_x, config.body_force_y),
        )
    r = (
        torch.sqrt(
            res["continuity"].square() + res["momentum_x"].square() + res["momentum_y"].square()
        )
        .detach()
        .cpu()
        .numpy()
    )

    fig, ax = plt.subplots(figsize=(5, 4))
    pcm = ax.pcolormesh(xx, yy, r.reshape(xx.shape), shading="auto")
    fig.colorbar(pcm, ax=ax, label="Residual norm")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("PDE residual heatmap")
    fig.tight_layout()
    fig.savefig(output_dir / "channel_residual_heatmap.png", dpi=150)
    plt.close(fig)


def save_cavity_plots(
    output_dir: Path,
    x: np.ndarray,
    y: np.ndarray,
    u_pinn: np.ndarray,
    v_pinn: np.ndarray,
    baseline: dict[str, np.ndarray],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    x_mid = np.argmin(np.abs(x - 0.5))
    y_mid = np.argmin(np.abs(y - 0.5))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(u_pinn[:, x_mid], y, label="PINN u(x=0.5,y)")
    ax.plot(baseline["u"][:, x_mid], y, "--", label="Baseline u")
    ax.set_xlabel("u")
    ax.set_ylabel("y")
    ax.set_title("Cavity vertical centerline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "cavity_centerline_u.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x, v_pinn[y_mid, :], label="PINN v(x,y=0.5)")
    ax.plot(x, baseline["v"][y_mid, :], "--", label="Baseline v")
    ax.set_xlabel("x")
    ax.set_ylabel("v")
    ax.set_title("Cavity horizontal centerline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "cavity_centerline_v.png", dpi=150)
    plt.close(fig)

    xx, yy = np.meshgrid(x, y)
    fig, ax = plt.subplots(figsize=(5, 4))
    cs = ax.contour(xx, yy, baseline["psi"], levels=15)
    ax.clabel(cs, inline=True, fontsize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Baseline streamfunction contours")
    fig.tight_layout()
    fig.savefig(output_dir / "cavity_streamfunction_baseline.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    cs = ax.contourf(xx, yy, baseline["omega"], levels=20)
    fig.colorbar(cs, ax=ax, label="vorticity")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Baseline vorticity contours")
    fig.tight_layout()
    fig.savefig(output_dir / "cavity_vorticity_baseline.png", dpi=150)
    plt.close(fig)

    speed = np.sqrt(u_pinn**2 + v_pinn**2)
    fig, ax = plt.subplots(figsize=(5, 4))
    cs = ax.contourf(xx, yy, speed, levels=20)
    fig.colorbar(cs, ax=ax, label="speed")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("PINN speed contours")
    fig.tight_layout()
    fig.savefig(output_dir / "cavity_speed_pinn.png", dpi=150)
    plt.close(fig)
