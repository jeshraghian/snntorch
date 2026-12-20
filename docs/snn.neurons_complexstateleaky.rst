snn.ComplexStateLeaky
=====================

.. autoclass:: snntorch.ComplexStateLeaky
   :show-inheritance:

From the state update to the kernel
------------------------------------

**1. Update one channel.** Start with :math:`s_{-1}=0`. Each step rotates
the previous state by :math:`\omega` radians, scales its magnitude by
:math:`e^{-1/\tau}` and adds the real input.

.. math::

    \lambda = \exp(-1/\tau + i\omega), \qquad
    s_t = \lambda s_{t-1} + x_t.

**2. Expand the recurrence.** Every extra step multiplies the contribution
of an earlier input by another factor of :math:`\lambda`.

.. math::

    \begin{aligned}
    s_0 &= x_0, \\
    s_1 &= x_1 + \lambda x_0, \\
    s_2 &= x_2 + \lambda x_1 + \lambda^2 x_0, \\
    s_t &= \sum_{k=0}^{t} \lambda^k x_{t-k}.
    \end{aligned}

**3. Read the membrane.** Since each input is real, taking the real part
of the state gives a causal convolution with one weight per lag.

.. math::

    u_t = \operatorname{Re}(s_t)
        = \sum_{k=0}^{t} \underbrace{\operatorname{Re}(\lambda^k)}_{h[k]}
          x_{t-k}.

**4. Apply Euler's formula.** The sine term is imaginary, leaving a
cosine whose amplitude decays with time.

.. math::

    \begin{aligned}
    \lambda^k &= e^{-k/\tau}e^{i\omega k} \\
              &= e^{-k/\tau}\bigl(\cos(\omega k) + i\sin(\omega k)\bigr), \\
    h[k] &= \operatorname{Re}(\lambda^k) = e^{-k/\tau}\cos(\omega k).
    \end{aligned}

Example
-------

Pass the entire sequence in one call. With the default frequency, pulses
16 steps apart reinforce each other and the second pulse produces a spike.

.. code-block:: python

    import torch
    from torch import nn
    import snntorch as snn

    x = torch.zeros(32, 2, 3)  # time, batch, channels
    x[::16] = 1.0
    neuron = snn.ComplexStateLeaky(beta=0.97, channels=3, threshold=1.5)
    spk, mem = neuron(x)
    assert spk.shape == mem.shape == x.shape
    assert spk[16].all()

    net = nn.Sequential(
        snn.ComplexStateLeaky(
            beta=0.97, channels=3, init_hidden=True, learn_omega=True
        ),
        nn.Linear(3, 2),
    )
    scores = net(x)
    assert scores.shape == (32, 2, 2)

Inputs and outputs
------------------

The last dimension of the real input must match ``channels``. Spikes and
membrane potentials have the same shape as the input. The return convention
matches :class:`snntorch.Leaky`.

.. list-table::
   :header-rows: 1

   * - ``init_hidden``
     - ``output``
     - Return value
   * - ``False`` (default)
     - ``False`` (default)
     - ``(spk, mem)``
   * - ``False``
     - ``True``
     - ``(spk, mem)``
   * - ``True``
     - ``False``
     - ``spk``
   * - ``True``
     - ``True``
     - ``(spk, mem)``

To read the membrane alone, use ``_, mem = neuron(x)`` with the defaults.
Inside ``nn.Sequential``, use ``init_hidden=True`` to pass just the spikes
to the next layer. Each call starts from zero, including when
``init_hidden=True``. Passing successive chunks starts independent sequences.

Parallel dynamics
-----------------

* ``beta`` sets the decay time :math:`\tau = 1/(1-\beta)`. It can be
  shared or have one value per channel. With ``learn_beta=True``, the
  optimizer updates ``tau``. Read ``neuron.beta`` after an optimizer
  step to get :math:`1 - 1/\tau`. The saved ``beta`` buffer holds the
  initial value, and the current decay comes from ``tau``.
* ``omega`` sets the phase advance per time step. For independent learnable
  frequencies, pass a tensor of shape ``(channels,)`` and set
  ``learn_omega=True``. A scalar gives one frequency shared by all channels.
* ``kernel_truncation_steps=K`` keeps the most recent K inputs. The full
  recurrence applies when the kernel covers the entire sequence.
* The layer computes every membrane potential before checking the threshold.
  A spike leaves the membrane unchanged. Only ``reset_mechanism="none"``
  is supported. Use ``snn.Leaky`` for stepwise resets or state carried
  between calls.

The complex recurrence is related to the rotation in
`HGRN, Section 3.2 <https://arxiv.org/abs/2311.04823>`_.
HGRN uses an input-dependent forget gate. Here the decay and phase are
constant across time within each channel, so one causal convolution
computes the real membrane trace for the full sequence.
