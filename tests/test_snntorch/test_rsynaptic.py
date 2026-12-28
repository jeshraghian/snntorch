#!/usr/bin/env python

"""Tests for RSynaptic neuron."""

import pytest
import snntorch as snn
import torch
import torch._dynamo as dynamo

RESET_MECHANISMS = ["subtract", "zero", "none"]


@pytest.fixture(scope="module")
def input_():
    return torch.Tensor([0.25, 0]).unsqueeze(-1)


@pytest.fixture(scope="module")
def large_input_():
    return torch.Tensor([3.2, 0, 0]).unsqueeze(-1)


@pytest.fixture(scope="module")
def rsynaptic_instance():
    return snn.RSynaptic(
        alpha=0.5,
        beta=0.5,
        V=0.5,
        all_to_all=False,
    )


@pytest.fixture(scope="module")
def rsynaptic_instance_surrogate():
    return snn.RSynaptic(
        alpha=0.5, beta=0.5, V=0.5, all_to_all=False, surrogate_disable=True
    )


@pytest.fixture(scope="module")
def rsynaptic_hidden_instance():
    return snn.RSynaptic(
        alpha=0.5, beta=0.5, V=0.5, all_to_all=False, init_hidden=True
    )


class TestRSynaptic:
    def test_rsynaptic(self, rsynaptic_instance, input_):
        spk, syn, mem = rsynaptic_instance.init_rsynaptic()

        syn_rec = []
        mem_rec = []
        spk_rec = []

        for i in range(2):
            spk, syn, mem = rsynaptic_instance(input_[i], spk, syn, mem)
            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(spk)

        assert syn_rec[0] == 2 * syn_rec[1]
        assert mem_rec[1] == mem_rec[0] * 0.5 + syn_rec[1] + spk_rec[0]
        assert spk_rec[0] == spk_rec[1]

    @pytest.mark.parametrize(
        ("mechanism", "reset_delay", "expected_spk", "expected_mem"),
        [
            ("subtract", True, [1, 1, 1], [3.2, 1.92, 1.042]),
            ("zero", True, [1, 1, 0], [3.2, 1.7, 0.95]),
            ("none", True, [1, 1, 1], [3.2, 2.02, 1.152]),
            ("subtract", False, [1, 1, 1], [2.2, 0.92, 0.042]),
            ("zero", False, [1, 1, 0], [0.0, 0.0, 0.95]),
            ("none", False, [1, 1, 1], [3.2, 2.02, 1.152]),
        ],
    )
    def test_rsynaptic_reset(
        self, mechanism, reset_delay, expected_spk, expected_mem, large_input_
    ):
        neuron = snn.RSynaptic(
            alpha=0.5,
            beta=0.1,
            V=0.1,
            all_to_all=False,
            reset_mechanism=mechanism,
            reset_delay=reset_delay,
        )
        spk = torch.zeros(1)
        syn = torch.zeros(1)
        mem = torch.zeros(1)

        for i, (expected_spk_, expected_mem_) in enumerate(
            zip(expected_spk, expected_mem)
        ):
            spk, syn, mem = neuron(large_input_[i], spk, syn, mem)

            assert spk.item() == pytest.approx(expected_spk_)
            assert mem.item() == pytest.approx(expected_mem_, abs=1e-6)

    def test_rsynaptic_reset_setter(self, rsynaptic_instance):
        for val, mechanism in enumerate(RESET_MECHANISMS):
            rsynaptic_instance.reset_mechanism = mechanism
            assert rsynaptic_instance.reset_mechanism_val == val

    @pytest.mark.parametrize(
        ("mechanism", "expected_last_spk"),
        [("subtract", 1), ("zero", 0), ("none", 1)],
    )
    def test_rsynaptic_init_hidden(
        self, mechanism, expected_last_spk, large_input_
    ):
        hidden_instance = snn.RSynaptic(
            alpha=0.5,
            beta=0.1,
            V=0.1,
            all_to_all=False,
            init_hidden=True,
            reset_mechanism=mechanism,
        )
        spk_rec = []

        for i in range(3):
            spk_rec.append(hidden_instance(large_input_[i]))

        assert spk_rec[0].item() == pytest.approx(1)
        assert spk_rec[-1].item() == pytest.approx(expected_last_spk)

    def test_rsynaptic_cases(self, rsynaptic_hidden_instance, input_):
        with pytest.raises(TypeError):
            rsynaptic_hidden_instance(input_, input_)

    def test_rsynaptic_compile_fullgraph(
        self, rsynaptic_instance_surrogate, input_
    ):
        explanation = dynamo.explain(rsynaptic_instance_surrogate)(input_[0])

        assert explanation.graph_break_count == 0


class TestRSynapticHiddenState:
    """Regression tests for issue #323.

    RSynaptic.detach_hidden / reset_hidden must treat ``spk`` the same
    way RLeaky does (PR #108): detach it from the graph and zero it on
    reset. ``spk`` is registered hidden state via ``register_buffer``.
    """

    def setup_method(self):
        snn.SpikingNeuron.init()

    def teardown_method(self):
        snn.SpikingNeuron.init()

    @staticmethod
    def _make_layer():
        return snn.RSynaptic(
            alpha=0.5,
            beta=0.5,
            V=0.5,
            all_to_all=False,
            init_hidden=True,
        )

    def test_reset_hidden_clears_spk_syn_mem(self):
        lif = self._make_layer()
        _ = lif(torch.ones(1, 4) * 5.0)
        lif.spk = torch.ones_like(lif.spk)
        assert bool(lif.spk.any())

        snn.RSynaptic.reset_hidden()

        assert not bool(lif.spk.any())
        assert not bool(lif.syn.any())
        assert not bool(lif.mem.any())

    def test_detach_hidden_detaches_spk_syn_mem(self):
        lif = self._make_layer()
        _ = lif(torch.ones(1, 4) * 5.0)
        assert lif.spk.grad_fn is not None
        assert lif.syn.grad_fn is not None
        assert lif.mem.grad_fn is not None

        snn.RSynaptic.detach_hidden()

        assert lif.spk.grad_fn is None
        assert lif.syn.grad_fn is None
        assert lif.mem.grad_fn is None

    def test_hidden_reset_and_detach_before_first_forward(self):
        lif = self._make_layer()
        snn.RSynaptic.reset_hidden()
        snn.RSynaptic.detach_hidden()
        assert not bool(lif.spk.any())
        assert not bool(lif.syn.any())
        assert not bool(lif.mem.any())
