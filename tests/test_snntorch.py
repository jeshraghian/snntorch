#!/usr/bin/env python

"""Tests for `snntorch` package."""

import pytest
import snntorch as snn
import torch


def test_fire():
    synaptic = snn.Synaptic(alpha=0.5, beta=0.5)
    input_large = torch.Tensor([synaptic.threshold * 10])
    assert synaptic.fire(input_large)[0] == 1


def test_instances():
    snn.SpikingNeuron.instances = []
    snn.Synaptic(alpha=0.5, beta=0.5)
    snn.Alpha(alpha=0.5, beta=0.4)
    assert len(snn.SpikingNeuron.instances) == 2


def test_save_load(tmp_path):
    source = snn.Leaky(
        beta=0.5, 
        reset_mechanism='zero',
        threshold=.5
    )
    path = tmp_path / "state.pt"
    torch.save(source.state_dict(), path)

    target = snn.Leaky(
        beta=0.8,
        reset_mechanism="none",
    )
    target.load_state_dict(torch.load(path))

    assert target.reset_mechanism == source.reset_mechanism
    _, mem_source = source(torch.tensor([.5]), torch.tensor([0.6]))
    _, mem_target = target(torch.tensor([.5]), torch.tensor([0.6]))
    assert mem_target.item() == pytest.approx(mem_source.item())
