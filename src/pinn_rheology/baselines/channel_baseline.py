from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid


def analytic_power_law_profile(
    y: np.ndarray,
    pressure_gradient: float,
    k: float,
    n: float,
    channel_height: float = 1.0,
) -> np.ndarray:
    g = max(float(abs(pressure_gradient)), 1e-12)
    half = channel_height / 2.0
    prefactor = n / (n + 1.0) * (g / k) ** (1.0 / n)
    return prefactor * (half ** (1.0 + 1.0 / n) - np.abs(y - half) ** (1.0 + 1.0 / n))


def carreau_profile_numerical(
    y: np.ndarray,
    pressure_gradient: float,
    mu0: float,
    mu_inf: float,
    lambda_: float,
    n: float,
) -> np.ndarray:
    g = float(abs(pressure_gradient))
    y_centered = y - 0.5
    tau = g * np.abs(y_centered)

    gamma = np.maximum(tau / max(mu0, 1e-12), 1e-8)
    for _ in range(40):
        mu = mu_inf + (mu0 - mu_inf) * (1.0 + (lambda_ * gamma) ** 2.0) ** ((n - 1.0) / 2.0)
        gamma = np.maximum(tau / np.maximum(mu, 1e-12), 1e-10)

    du_dy = -np.sign(y_centered) * gamma
    u = cumulative_trapezoid(du_dy, y, initial=0.0)
    u = u - u.min()
    return u
