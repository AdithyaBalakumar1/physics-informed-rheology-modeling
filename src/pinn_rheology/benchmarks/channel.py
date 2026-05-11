from __future__ import annotations

import torch


def channel_bc_loss(model: torch.nn.Module, boundaries: dict[str, torch.Tensor]) -> torch.Tensor:
    loss = torch.zeros(1, device=next(model.parameters()).device)
    for pts in boundaries.values():
        pred = model(pts)
        u = pred[:, 0:1]
        v = pred[:, 1:2]
        loss = loss + u.square().mean() + v.square().mean()
    return loss.squeeze()


def pressure_gauge_loss(model: torch.nn.Module, point: torch.Tensor) -> torch.Tensor:
    p = model(point)[:, 2:3]
    return p.square().mean()
