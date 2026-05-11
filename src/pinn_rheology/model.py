from __future__ import annotations

import torch
from torch import nn


class FourierFeatureMap(nn.Module):
    def __init__(self, in_dim: int, n_features: int, sigma: float = 1.0) -> None:
        super().__init__()
        b = torch.randn(in_dim, n_features) * sigma
        self.register_buffer("b", b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * torch.pi * x @ self.b
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class PINNMLP(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        depth: int = 4,
        fourier_features: int = 0,
        fourier_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        self.ffm = (
            FourierFeatureMap(in_dim=2, n_features=fourier_features, sigma=fourier_sigma)
            if fourier_features > 0
            else None
        )
        in_dim = 2 * fourier_features if self.ffm is not None else 2

        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.ffm(x) if self.ffm is not None else x
        return self.net(features)
