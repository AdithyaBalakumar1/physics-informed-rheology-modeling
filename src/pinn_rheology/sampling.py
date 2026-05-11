from __future__ import annotations

import torch

Tensor = torch.Tensor


def sample_interior(n: int, domain: dict[str, float], device: str) -> Tensor:
    x = torch.rand(n, 1, device=device) * (domain["xmax"] - domain["xmin"]) + domain["xmin"]
    y = torch.rand(n, 1, device=device) * (domain["ymax"] - domain["ymin"]) + domain["ymin"]
    return torch.cat([x, y], dim=1)


def sample_channel_boundaries(n: int, domain: dict[str, float], device: str) -> dict[str, Tensor]:
    x = torch.rand(n, 1, device=device) * (domain["xmax"] - domain["xmin"]) + domain["xmin"]
    bottom = torch.cat([x, torch.full_like(x, domain["ymin"])], dim=1)
    top = torch.cat([x, torch.full_like(x, domain["ymax"])], dim=1)
    return {"bottom": bottom, "top": top}


def sample_cavity_boundaries(n: int, domain: dict[str, float], device: str) -> dict[str, Tensor]:
    s = torch.rand(n, 1, device=device)
    xmin, xmax = domain["xmin"], domain["xmax"]
    ymin, ymax = domain["ymin"], domain["ymax"]

    left = torch.cat([torch.full_like(s, xmin), ymin + (ymax - ymin) * s], dim=1)
    right = torch.cat([torch.full_like(s, xmax), ymin + (ymax - ymin) * s], dim=1)
    bottom = torch.cat([xmin + (xmax - xmin) * s, torch.full_like(s, ymin)], dim=1)
    top = torch.cat([xmin + (xmax - xmin) * s, torch.full_like(s, ymax)], dim=1)
    return {"left": left, "right": right, "bottom": bottom, "top": top}
