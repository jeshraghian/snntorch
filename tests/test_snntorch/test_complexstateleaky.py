import math

import pytest
import torch

import snntorch as snn


def test_zero_omega_matches_stateleaky():
    beta = torch.tensor([0.9, 0.8, 0.7])
    x = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3) / 20
    expected_spk, expected_mem = snn.StateLeaky(beta, channels=3)(x)
    spk, mem = snn.ComplexStateLeaky(beta, channels=3, omega=0)(x)

    torch.testing.assert_close(spk, expected_spk)
    torch.testing.assert_close(mem, expected_mem)


def test_default_omega_is_shared_and_fixed():
    neuron = snn.ComplexStateLeaky(beta=0.9, channels=3)
    assert neuron.omega.ndim == 0
    assert neuron.omega.item() == pytest.approx(math.pi / 8)
    assert "omega" in dict(neuron.named_buffers())

    x = torch.ones(8, 2, 3)
    spk, mem = neuron(x)
    assert spk.shape == mem.shape == x.shape


@pytest.mark.parametrize(
    "beta, omega",
    [
        (0.8, torch.tensor([0.0, math.pi / 8, math.pi / 3])),
        (torch.tensor([0.9, 0.8, 0.7]), math.pi / 8),
    ],
)
@pytest.mark.parametrize("truncation", [None, 4])
def test_impulse_response_matches_kernel(beta, omega, truncation):
    neuron = snn.ComplexStateLeaky(
        beta,
        channels=3,
        omega=omega,
        output=False,
        kernel_truncation_steps=truncation,
    )
    # A unit impulse makes the membrane trace equal to the kernel.
    x = torch.zeros(10, 1, 3)
    x[0] = 1
    mem = neuron(x)

    t = torch.arange(10).view(-1, 1, 1)
    tau = 1 / (1 - beta)
    expected = torch.exp(-t / tau) * torch.cos(omega * t)
    if truncation is not None:
        expected[truncation:] = 0

    assert mem.shape == x.shape
    torch.testing.assert_close(mem, expected)


@pytest.mark.parametrize("omega", [0.4, torch.tensor([0.2, 0.6])])
def test_learnable_omega_gets_gradient(omega):
    neuron = snn.ComplexStateLeaky(
        beta=0.9, channels=2, omega=omega, learn_omega=True, output=False
    )
    assert isinstance(neuron.omega, torch.nn.Parameter)
    mem = neuron(torch.ones(2, 1, 2))
    mem[-1].sum().backward()

    assert neuron.omega.grad is not None
    assert torch.isfinite(neuron.omega.grad).all()
    assert (neuron.omega.grad != 0).all()


def test_learnable_omega_is_independent_of_other_neurons_and_input():
    omega = torch.tensor([0.2, 0.6])
    original = omega.clone()
    first = snn.ComplexStateLeaky(0.9, 2, omega=omega, learn_omega=True)
    second = snn.ComplexStateLeaky(0.9, 2, omega=omega, learn_omega=True)

    with torch.no_grad():
        first.omega.add_(1)

    torch.testing.assert_close(first.omega, original + 1)
    torch.testing.assert_close(second.omega, original)
    torch.testing.assert_close(omega, original)


def test_rejects_wrong_number_of_frequencies():
    with pytest.raises(ValueError, match="omega"):
        snn.ComplexStateLeaky(beta=0.9, channels=3, omega=torch.ones(2))
