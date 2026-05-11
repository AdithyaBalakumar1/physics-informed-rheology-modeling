from __future__ import annotations

import torch

from pinn_rheology.pde import navier_stokes_residuals
from pinn_rheology.sampling import sample_interior


@torch.no_grad()
def residual_norm(
    model: torch.nn.Module,
    points: torch.Tensor,
    re: float,
    rheology: str,
    rheology_params: dict[str, float],
    body_force: tuple[float, float],
) -> torch.Tensor:
    with torch.enable_grad():
        out = navier_stokes_residuals(model, points, re, rheology, rheology_params, body_force)
        return (
            out["continuity"].square() + out["momentum_x"].square() + out["momentum_y"].square()
        ).squeeze(-1)


def rar_resample(
    model: torch.nn.Module,
    domain: dict[str, float],
    re: float,
    rheology: str,
    rheology_params: dict[str, float],
    body_force: tuple[float, float],
    candidates: int,
    select: int,
    device: str,
) -> torch.Tensor:
    candidate_points = sample_interior(candidates, domain, device=device)
    scores = residual_norm(model, candidate_points, re, rheology, rheology_params, body_force)
    top_idx = torch.topk(scores, k=min(select, candidate_points.shape[0]), largest=True).indices
    return candidate_points[top_idx]
