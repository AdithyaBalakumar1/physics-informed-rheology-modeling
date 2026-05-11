from __future__ import annotations

import torch


def cavity_bc_loss(model: torch.nn.Module, boundaries: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros(1, device=next(model.parameters()).device)

    for name, pts in boundaries.items():
        pred = model(pts)
        u = pred[:, 0:1]
        v = pred[:, 1:2]

        target_u = torch.ones_like(u) if name == "top" else torch.zeros_like(u)
        target_v = torch.zeros_like(v)
        loss = loss + (u - target_u).square().mean() + (v - target_v).square().mean()

    return loss.squeeze()


def pressure_gauge_loss(model: torch.nn.Module, point: torch.Tensor) -> torch.Tensor:
    p = model(point)[:, 2:3]
    return p.square().mean()
