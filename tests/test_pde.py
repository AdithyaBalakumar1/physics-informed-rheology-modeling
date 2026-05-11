import torch
from pinn_rheology.pde import navier_stokes_residuals


class ZeroModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], 3), dtype=x.dtype, device=x.device)


def test_zero_solution_gives_zero_residual_without_forcing() -> None:
    model = ZeroModel()
    pts = torch.rand(10, 2)
    out = navier_stokes_residuals(
        model,
        pts,
        re=100.0,
        rheology="power_law",
        rheology_params={"k": 1.0, "n": 1.0, "eps": 1e-8},
        body_force=(0.0, 0.0),
    )
    assert torch.allclose(out["continuity"], torch.zeros_like(out["continuity"]), atol=1e-7)
    assert torch.allclose(out["momentum_x"], torch.zeros_like(out["momentum_x"]), atol=1e-7)
    assert torch.allclose(out["momentum_y"], torch.zeros_like(out["momentum_y"]), atol=1e-7)
