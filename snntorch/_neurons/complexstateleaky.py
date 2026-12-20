import math

import torch
from torch import nn

from .stateleaky import StateLeaky


class ComplexStateLeaky(StateLeaky):
    r"""A leaky neuron with a complex state and a real membrane potential.

    .. math::

        s_{-1} = 0, \quad s_t = \lambda s_{t-1} + x_t, \quad
        \lambda = e^{-1/\tau + i\omega}, \quad u_t = \Re(s_t).

    For real inputs, convolving with
    :math:`\Re(\lambda^t) = e^{-t/\tau}\cos(\omega t)` gives the same
    membrane trace. Each call starts a new sequence of shape
    ``(time, batch, channels)``. Spikes never reset the membrane.

    ``omega`` is the angular frequency in radians per step. Supply a scalar
    (default ``math.pi / 8``) or a tensor of shape ``(channels,)``.
    Set ``learn_omega=True`` to learn it. Start away from 0 and :math:`\pi`
    because the gradient with respect to ``omega`` is zero at both values.

    Returns ``(spk, mem)`` unless ``init_hidden=True`` and ``output=False``,
    which returns only spikes for use inside ``nn.Sequential``.
    """

    def __init__(
        self,
        beta,
        channels,
        omega=math.pi / 8,
        learn_omega=False,
        *,
        threshold=1.0,
        spike_grad=None,
        surrogate_disable=False,
        init_hidden=False,
        learn_beta=False,
        learn_threshold=False,
        reset_mechanism="none",
        state_quant=False,
        output=False,
        graded_spikes_factor=1.0,
        learn_graded_spikes_factor=False,
        kernel_truncation_steps=None,
    ):
        # StateLeaky uses output=False to disable spiking altogether.
        super().__init__(
            beta=beta,
            channels=channels,
            threshold=threshold,
            spike_grad=spike_grad,
            surrogate_disable=surrogate_disable,
            learn_beta=learn_beta,
            learn_threshold=learn_threshold,
            state_quant=state_quant,
            output=True,
            graded_spikes_factor=graded_spikes_factor,
            learn_graded_spikes_factor=learn_graded_spikes_factor,
            kernel_truncation_steps=kernel_truncation_steps,
        )
        self.channels = channels
        self.init_hidden = init_hidden
        self.output = output
        self.reset_mechanism = reset_mechanism

        omega = torch.as_tensor(
            omega, dtype=self.tau.dtype, device=self.tau.device
        )
        omega = omega.detach().clone()
        if omega.shape not in ((), (1,), (channels,)):
            raise ValueError(
                f"omega must be a scalar or have shape (1,) or ({channels},)"
            )
        if learn_omega:
            self.omega = nn.Parameter(omega)
        else:
            self.register_buffer("omega", omega)

    @StateLeaky.reset_mechanism.setter
    def reset_mechanism(self, value):
        if value != "none":
            raise ValueError(
                "ComplexStateLeaky requires reset_mechanism='none'. "
                "Spike-dependent resets require sequential updates."
            )
        StateLeaky.reset_mechanism.fset(self, value)

    def _beta_buffer(self, beta, learn_beta):
        # StateLeaky already makes tau trainable when learn_beta=True.
        super()._beta_buffer(torch.as_tensor(beta).detach(), learn_beta=False)

    def _build_kernel(self, time_steps, channels):
        # Powers magnify rounding in the eigenvalue at long lags.
        # Use double precision for the kernel where available.
        dtype = (
            torch.float32 if time_steps.device.type == "mps" else torch.float64
        )
        tau = self.tau.to(device=time_steps.device, dtype=dtype)
        omega = self.omega.to(tau)
        eigenvalue = torch.exp(-1 / tau + 1j * omega)
        kernel = eigenvalue.view(-1, 1, 1).pow(time_steps).real
        return kernel.to(self.tau.dtype).expand(channels, 1, -1)

    def forward(self, input_):
        if input_.ndim != 3 or input_.size(-1) != self.channels:
            raise ValueError(
                f"Expected (time, batch, channels={self.channels}), "
                f"got {tuple(input_.shape)}"
            )

        mem = self._base_state_function(input_)
        if self.state_quant:
            mem = self.state_quant(mem)
        self.spk = self.fire(mem)
        if self.init_hidden and not self.output:
            return self.spk
        return self.spk, mem
