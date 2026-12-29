#!/usr/bin/env python

"""Tests for SLSTM neuron."""

import pytest
import snntorch as snn
import torch
import torch._dynamo as dynamo

# TO-DO: add avg/max-pooling tests


@pytest.fixture(scope="module")
def input_():
    # 2 steps, 1 batch
    return torch.rand(2, 1, 1)


@pytest.fixture(scope="module")
def slstm_instance():
    return snn.SLSTM(1, 2)


@pytest.fixture(scope="module")
def slstm_instance_surrogate():
    return snn.SLSTM(1, 2, surrogate_disable=True)


@pytest.fixture(scope="module")
def slstm_reset_zero_instance():
    return snn.SLSTM(1, 2, reset_mechanism="zero")


@pytest.fixture(scope="module")
def slstm_reset_subtract_instance():
    return snn.SLSTM(1, 2, reset_mechanism="subtract")


@pytest.fixture(scope="module")
def slstm_hidden_instance():
    return snn.SLSTM(1, 2, init_hidden=True)


@pytest.fixture(scope="module")
def slstm_hidden_reset_zero_instance():
    return snn.SLSTM(1, 2, init_hidden=True, reset_mechanism="zero")


@pytest.fixture(scope="module")
def slstm_hidden_reset_subtract_instance():
    return snn.SLSTM(1, 2, init_hidden=True, reset_mechanism="subtract")


class TestSLSTM:
    def test_slstm(self, slstm_instance, input_):
        c, h = slstm_instance.init_slstm()

        h_rec = []
        c_rec = []
        spk_rec = []

        for i in range(2):
            spk, c, h = slstm_instance(input_[i], c, h)

            c_rec.append(c)
            h_rec.append(h)
            spk_rec.append(spk)

        assert c.size() == (1, 2)
        assert h.size() == (1, 2)
        assert spk.size() == (1, 2)

    def test_slstm_reset(
        self,
        slstm_instance,
        slstm_reset_zero_instance,
        slstm_reset_subtract_instance,
    ):

        lif1 = slstm_reset_subtract_instance
        lif2 = slstm_reset_zero_instance
        lif3 = slstm_instance

        assert lif1.reset_mechanism_val == 0
        assert lif2.reset_mechanism_val == 1
        assert lif3.reset_mechanism_val == 2

        lif1.reset_mechanism = "none"
        lif2.reset_mechanism = "zero"
        lif3.reset_mechanism = "subtract"

        assert lif1.reset_mechanism_val == 2
        assert lif2.reset_mechanism_val == 1
        assert lif3.reset_mechanism_val == 0

    def test_slstm_init_hidden(self, slstm_hidden_instance, input_):

        spk_rec = []

        for i in range(2):
            spk = slstm_hidden_instance(input_[i])
            spk_rec.append(spk)

        assert spk_rec[0].size() == (1, 2)

    def test_slstm_init_hidden_reset_zero(
        self, slstm_hidden_reset_zero_instance, input_
    ):

        spk_rec = []

        for i in range(2):
            spk = slstm_hidden_reset_zero_instance(input_[i])
            spk_rec.append(spk)

        assert spk_rec[0].size() == (1, 2)

    def test_slstm_init_hidden_reset_subtract(
        self, slstm_hidden_reset_subtract_instance, input_
    ):

        spk_rec = []

        for i in range(2):
            spk = slstm_hidden_reset_subtract_instance(input_[i])
            spk_rec.append(spk)

        assert spk_rec[0].size() == (1, 2)

    def test_slstm_compile_fullgraph(self, slstm_instance_surrogate, input_):
        explanation = dynamo.explain(slstm_instance_surrogate)(input_[0])

        assert explanation.graph_break_count == 0

    @pytest.mark.parametrize("input_size, hidden_size", [(1, 2), (3, 3)])
    @pytest.mark.parametrize("batch_shape", [(4,), ()])
    def test_slstm_keeps_states(self, input_size, hidden_size, batch_shape):
        slstm = snn.SLSTM(input_size, hidden_size)
        x = torch.rand(*batch_shape, input_size)
        syn = torch.rand(*batch_shape, hidden_size)
        mem = torch.rand(*batch_shape, hidden_size)

        mem_ref, syn_ref = slstm.lstm_cell(x, (mem, syn))
        _, syn_out, mem_out = slstm(x, syn, mem)

        assert torch.equal(syn_out, syn_ref)
        assert torch.equal(mem_out, mem_ref)

    @pytest.mark.parametrize("reset_mechanism", ["none", "subtract", "zero"])
    def test_slstm_gradient_through_time(self, reset_mechanism):
        slstm = snn.SLSTM(
            1, 2, init_hidden=True, reset_mechanism=reset_mechanism
        )
        first = torch.rand(4, 1, requires_grad=True)

        slstm(first)
        slstm(torch.rand(4, 1))
        slstm.mem.sum().backward()

        assert first.grad.abs().sum() > 0

    def test_slstm_new_batch_size(self):
        slstm = snn.SLSTM(1, 2, init_hidden=True)

        slstm(torch.rand(4, 1))
        spk = slstm(torch.rand(3, 1))

        assert spk.shape == (3, 2)

    @pytest.mark.parametrize("reset_mechanism", ["subtract", "zero"])
    def test_slstm_reset_with_unequal_state_and_input_sizes(
        self, reset_mechanism
    ):
        slstm = snn.SLSTM(1, 2, reset_mechanism=reset_mechanism)
        with torch.no_grad():
            for param in slstm.lstm_cell.parameters():
                param.zero_()
        x = torch.zeros(1, 1)
        syn = torch.tensor([[2.0, 2.0]])
        mem = torch.tensor([[2.0, 0.0]])

        _, syn_out, mem_out = slstm(x, syn, mem)

        # zero weights: every gate is 1/2, so syn halves and h = tanh(1) / 2
        h = 0.3807970779778824
        first = h - 1.0 if reset_mechanism == "subtract" else 0.0
        torch.testing.assert_close(syn_out, torch.tensor([[1.0, 1.0]]))
        torch.testing.assert_close(mem_out, torch.tensor([[first, h]]))
