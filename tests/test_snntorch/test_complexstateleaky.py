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
    assert neuron.init_hidden is False
    assert neuron.output is False
    assert neuron.reset_mechanism == "none"
    assert neuron.reset_mechanism_val.item() == 2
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
    _, mem = neuron(x)

    t = torch.arange(10).view(-1, 1, 1)
    tau = 1 / (1 - beta)
    expected = torch.exp(-t / tau) * torch.cos(omega * t)
    if truncation is not None:
        expected[truncation:] = 0

    assert mem.shape == x.shape
    torch.testing.assert_close(mem, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eigenvalue_powers_match_damped_cosine_and_gradients(dtype):
    neuron = snn.ComplexStateLeaky(
        beta=torch.tensor([0.97, 0.99], dtype=dtype),
        channels=2,
        omega=torch.tensor([0.3, 1.1], dtype=dtype),
        learn_beta=True,
        learn_omega=True,
    )
    k = torch.arange(128).view(1, 1, -1)
    kernel = neuron._build_kernel(k, channels=2)
    tau = neuron.tau.view(-1, 1, 1)
    omega = neuron.omega.view(-1, 1, 1)
    expected = torch.exp(-k / tau) * torch.cos(omega * k)
    torch.testing.assert_close(kernel, expected)

    params = (neuron.tau, neuron.omega)
    gradients = torch.autograd.grad(kernel.square().mean(), params)
    reference = torch.autograd.grad(expected.square().mean(), params)
    torch.testing.assert_close(gradients, reference)


@pytest.mark.parametrize("omega", [0.4, torch.tensor([0.2, 0.6])])
def test_learnable_omega_gets_gradient(omega):
    neuron = snn.ComplexStateLeaky(
        beta=0.9, channels=2, omega=omega, learn_omega=True, output=False
    )
    assert isinstance(neuron.omega, torch.nn.Parameter)
    _, mem = neuron(torch.ones(2, 1, 2))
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


def test_convolution_matches_complex_recurrence_without_resets():
    beta = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float64)
    omega = torch.tensor([0.2, 0.6, 1.1], dtype=torch.float64)
    neuron = snn.ComplexStateLeaky(
        beta, 3, omega, threshold=0.25, init_hidden=True, output=True
    )
    x = torch.linspace(-0.7, 1.1, 60, dtype=beta.dtype).view(10, 2, 3)
    spk, mem = neuron(x)

    tau = 1 / (1 - beta)
    transition = torch.exp(-1 / tau + 1j * omega)
    state = torch.zeros_like(x[0], dtype=transition.dtype)
    trace = []
    for current in x:
        state = transition * state + current
        trace.append(state.real)
    expected = torch.stack(trace)
    torch.testing.assert_close(mem, expected)
    torch.testing.assert_close(spk, (expected > 0.25).to(spk))

    # Even with init_hidden=True, the next sequence starts from zero.
    _, next_mem = neuron(torch.zeros_like(x))
    torch.testing.assert_close(next_mem, torch.zeros_like(mem))


@pytest.mark.parametrize("init_hidden", [False, True])
@pytest.mark.parametrize("output", [False, True])
def test_leaky_return_modes(init_hidden, output):
    neuron = snn.ComplexStateLeaky(
        0.9, 2, init_hidden=init_hidden, output=output
    )
    x = torch.tensor([[[0.0, 2.0]], [[1.5, 0.0]]])
    expected_spk, expected_mem = snn.ComplexStateLeaky(0.9, 2)(x)
    result = neuron(x)
    if init_hidden and not output:
        torch.testing.assert_close(result, expected_spk)
    else:
        assert isinstance(result, tuple)
        torch.testing.assert_close(result, (expected_spk, expected_mem))


def test_sequential_linear_receives_spikes():
    neuron = snn.ComplexStateLeaky(0.9, 3, init_hidden=True, learn_omega=True)
    linear = torch.nn.Linear(3, 2)
    net = torch.nn.Sequential(neuron, linear)
    x = torch.ones(5, 4, 3)
    spk, _ = snn.ComplexStateLeaky(0.9, 3)(x)
    result = net(x)
    assert result.shape == (5, 4, 2)
    torch.testing.assert_close(result, linear(spk))
    result.sum().backward()
    assert neuron.omega.grad is not None


def test_graded_spikes_are_scaled_once():
    neuron = snn.ComplexStateLeaky(
        0.9, 2, graded_spikes_factor=2.5, learn_graded_spikes_factor=True
    )
    spk, _ = neuron(torch.tensor([[[2.0, 0.0]]]))
    torch.testing.assert_close(spk, torch.tensor([[[2.5, 0.0]]]))
    spk.sum().backward()
    assert neuron.graded_spikes_factor.grad.item() == 1.0


def test_learn_beta_only_trains_tau():
    neuron = snn.ComplexStateLeaky(0.9, 2, learn_beta=True)
    assert set(dict(neuron.named_parameters())) == {"tau"}
    _, mem = neuron(torch.ones(2, 1, 2))
    mem.sum().backward()
    assert neuron.tau.grad.abs().item() > 0


@pytest.mark.parametrize("shape", [(4, 2), (4, 2, 1), (4, 2, 3)])
def test_input_must_match_declared_channels(shape):
    neuron = snn.ComplexStateLeaky(0.9, channels=2)
    with pytest.raises(ValueError, match="channels=2"):
        neuron(torch.zeros(shape))


@pytest.mark.parametrize("reset", ["subtract", "zero", "invalid"])
def test_rejects_spike_dependent_or_unknown_resets(reset):
    with pytest.raises(ValueError, match="reset_mechanism='none'"):
        snn.ComplexStateLeaky(0.9, 2, reset_mechanism=reset)
    neuron = snn.ComplexStateLeaky(0.9, 2, reset_mechanism="none")
    with pytest.raises(ValueError, match="reset_mechanism='none'"):
        neuron.reset_mechanism = reset
