import torch
from pinn_rheology.rheology import carreau_viscosity, power_law_viscosity, shear_rate


def test_power_law_viscosity_matches_formula() -> None:
    gamma = torch.tensor([1.0, 4.0])
    mu = power_law_viscosity(gamma, k=2.0, n=0.5, eps=0.0)
    expected = torch.tensor([2.0, 1.0])
    assert torch.allclose(mu, expected, atol=1e-8)


def test_carreau_viscosity_limits() -> None:
    gamma = torch.tensor([0.0, 1e6])
    mu = carreau_viscosity(gamma, mu0=5.0, mu_inf=1.0, lambda_=1.0, n=0.5)
    assert torch.isclose(mu[0], torch.tensor(5.0), atol=1e-6)
    assert mu[1] < 1.01


def test_shear_rate_is_regularized_positive() -> None:
    zeros = torch.zeros(4, 1)
    gamma = shear_rate(zeros, zeros, zeros, zeros, eps=1e-4)
    assert torch.all(gamma >= 1e-4)
