from __future__ import annotations

import numpy as np


def solve_cavity_baseline(
    nx: int = 33,
    ny: int = 33,
    re: float = 100.0,
    steps: int = 500,
    dt: float = 5e-4,
) -> dict[str, np.ndarray]:
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    psi = np.zeros((ny, nx), dtype=float)
    omega = np.zeros((ny, nx), dtype=float)

    for _ in range(steps):
        for _ in range(50):
            psi[1:-1, 1:-1] = 0.25 * (
                psi[1:-1, 2:]
                + psi[1:-1, :-2]
                + psi[2:, 1:-1]
                + psi[:-2, 1:-1]
                + dx * dy * omega[1:-1, 1:-1]
            )

        u = np.zeros_like(psi)
        v = np.zeros_like(psi)
        u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dy)
        v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dx)
        u[-1, :] = 1.0

        omega[0, 1:-1] = -2.0 * psi[1, 1:-1] / (dy**2)
        omega[-1, 1:-1] = -2.0 * psi[-2, 1:-1] / (dy**2) - 2.0 / dy
        omega[1:-1, 0] = -2.0 * psi[1:-1, 1] / (dx**2)
        omega[1:-1, -1] = -2.0 * psi[1:-1, -2] / (dx**2)

        lap_omega = (omega[1:-1, 2:] - 2.0 * omega[1:-1, 1:-1] + omega[1:-1, :-2]) / (dx**2) + (
            omega[2:, 1:-1] - 2.0 * omega[1:-1, 1:-1] + omega[:-2, 1:-1]
        ) / (dy**2)
        adv = u[1:-1, 1:-1] * (omega[1:-1, 2:] - omega[1:-1, :-2]) / (2.0 * dx) + v[1:-1, 1:-1] * (
            omega[2:, 1:-1] - omega[:-2, 1:-1]
        ) / (2.0 * dy)
        omega[1:-1, 1:-1] += dt * ((1.0 / re) * lap_omega - adv)

    u = np.zeros_like(psi)
    v = np.zeros_like(psi)
    u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dy)
    v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dx)
    u[-1, :] = 1.0

    return {"x": x, "y": y, "u": u, "v": v, "psi": psi, "omega": omega}
