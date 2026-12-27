#!/usr/bin/env python

"""Tests for probe."""

import snntorch as snn
from snntorch.functional import probe
import torch


def test_attribute_monitor_default_instance():
    lif = snn.Leaky(beta=0.5, init_hidden=True)
    monitor = probe.AttributeMonitor("mem", False, lif)

    lif(torch.rand(1, 4))

    assert len(monitor.records) > 0


def test_grad_monitors_default_instance():
    for monitor_cls in (
        probe.GradInputMonitor,
        probe.GradOutputMonitor,
    ):
        lif = snn.Leaky(beta=0.5, init_hidden=True)
        monitor = monitor_cls(lif)

        spk = lif(torch.rand(1, 4, requires_grad=True))
        spk.sum().backward()

        assert len(monitor.records) > 0
