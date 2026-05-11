from __future__ import annotations

import torch

Tensor = torch.Tensor


def shear_rate(u_x: Tensor, u_y: Tensor, v_x: Tensor, v_y: Tensor, eps: float = 1e-8) -> Tensor:
    d_xx = u_x
    d_yy = v_y
    d_xy = 0.5 * (u_y + v_x)
    dd = d_xx.square() + d_yy.square() + 2.0 * d_xy.square()
    return torch.sqrt(torch.clamp(2.0 * dd, min=eps**2))


def power_law_viscosity(gamma_dot: Tensor, k: float, n: float, eps: float = 1e-8) -> Tensor:
    return k * (gamma_dot + eps).pow(n - 1.0)


def carreau_viscosity(
    gamma_dot: Tensor,
    mu0: float,
    mu_inf: float,
    lambda_: float,
    n: float,
) -> Tensor:
    return mu_inf + (mu0 - mu_inf) * (1.0 + (lambda_ * gamma_dot).square()).pow((n - 1.0) / 2.0)
