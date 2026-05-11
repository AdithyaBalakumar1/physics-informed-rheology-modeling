from __future__ import annotations

from collections.abc import Callable

import torch

from pinn_rheology.rheology import carreau_viscosity, power_law_viscosity, shear_rate

Tensor = torch.Tensor


def _grad(y: Tensor, x: Tensor) -> Tensor:
    if not y.requires_grad:
        return torch.zeros_like(x)
    grad = torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros_like(x)
    return grad


def navier_stokes_residuals(
    model: Callable[[Tensor], Tensor],
    xy: Tensor,
    re: float,
    rheology: str,
    rheology_params: dict[str, float],
    body_force: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Tensor]:
    xy = xy.requires_grad_(True)
    pred = model(xy)

    u = pred[:, 0:1]
    v = pred[:, 1:2]
    p = pred[:, 2:3]

    grad_u = _grad(u, xy)
    grad_v = _grad(v, xy)
    grad_p = _grad(p, xy)

    u_x, u_y = grad_u[:, 0:1], grad_u[:, 1:2]
    v_x, v_y = grad_v[:, 0:1], grad_v[:, 1:2]
    p_x, p_y = grad_p[:, 0:1], grad_p[:, 1:2]

    gamma_dot = shear_rate(u_x, u_y, v_x, v_y, eps=rheology_params.get("eps", 1e-8))
    if rheology == "power_law":
        mu = power_law_viscosity(
            gamma_dot,
            k=rheology_params["k"],
            n=rheology_params["n"],
            eps=rheology_params.get("eps", 1e-8),
        )
    elif rheology == "carreau":
        mu = carreau_viscosity(
            gamma_dot,
            mu0=rheology_params["mu0"],
            mu_inf=rheology_params["mu_inf"],
            lambda_=rheology_params["lambda"],
            n=rheology_params["n"],
        )
    else:
        raise ValueError(f"Unknown rheology model: {rheology}")

    tau_xx = 2.0 * mu * u_x
    tau_xy = mu * (u_y + v_x)
    tau_yy = 2.0 * mu * v_y

    div_tau_x = _grad(tau_xx, xy)[:, 0:1] + _grad(tau_xy, xy)[:, 1:2]
    div_tau_y = _grad(tau_xy, xy)[:, 0:1] + _grad(tau_yy, xy)[:, 1:2]

    f_x, f_y = body_force
    conv_u = u * u_x + v * u_y
    conv_v = u * v_x + v * v_y

    continuity = u_x + v_y
    mom_x = conv_u + p_x - (1.0 / re) * div_tau_x - f_x
    mom_y = conv_v + p_y - (1.0 / re) * div_tau_y - f_y

    return {
        "u": u,
        "v": v,
        "p": p,
        "continuity": continuity,
        "momentum_x": mom_x,
        "momentum_y": mom_y,
        "gamma_dot": gamma_dot,
        "mu": mu,
    }
