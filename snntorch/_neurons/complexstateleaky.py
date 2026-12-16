import math

import torch
from torch import nn

from .stateleaky import StateLeaky


class ComplexStateLeaky(StateLeaky):
    r"""A :class:`StateLeaky` neuron with kernel
    :math:`h[t] = e^{-t/\tau}\cos(\omega t)`.

    ``omega`` is the angular frequency in radians per step. Supply a scalar
    (default ``math.pi / 8``) or a tensor of shape ``(channels,)``.
    Set ``learn_omega=True`` to learn it. Start away from 0 and :math:`\pi`
    because the gradient with respect to ``omega`` is zero at both values.
    """

    def __init__(
        self, beta, channels, omega=math.pi / 8, learn_omega=False, **kwargs
    ):
        super().__init__(beta=beta, channels=channels, **kwargs)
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

    def _build_kernel(self, time_steps, channels):
        decay = super()._build_kernel(time_steps, channels)
        omega = self.omega.to(decay).view(-1, 1, 1)
        return decay * torch.cos(omega * time_steps)
