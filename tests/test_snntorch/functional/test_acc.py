#!/usr/bin/env python

"""Tests for accuracy metrics."""

import torch

from snntorch.functional import acc

torch.manual_seed(42)


class TestAcc:
    def test_accuracy_rate(self):
        spk_out = torch.zeros((5, 2, 4))
        spk_out[:, 0, 0] = 1
        spk_out[:, 1, 3] = 1
        targets = torch.tensor([0, 3])

        assert acc.accuracy_rate(spk_out, targets) == 1.0

    def test_accuracy_rate_population_code(self):
        spk_out = torch.zeros((5, 2, 4))
        spk_out[:, 0, 0:2] = 1
        spk_out[:, 1, 2:4] = 1
        targets = torch.tensor([0, 1])

        accuracy = acc.accuracy_rate(
            spk_out, targets, population_code=True, num_classes=2
        )

        assert accuracy == 1.0

    def test_accuracy_rate_population_code_dtype(self):
        # float64 inputs should not be downcast, which would lose
        # the ordering of close scores
        spk_out = torch.tensor(
            [[[1.00000002, 1.00000005]]], dtype=torch.float64
        )
        targets = torch.tensor([1])

        pop_code = acc._population_code(spk_out, num_classes=2, num_outputs=2)
        accuracy = acc.accuracy_rate(
            spk_out, targets, population_code=True, num_classes=2
        )

        assert pop_code.dtype == torch.float64
        assert accuracy == 1.0

    def test_population_counts_preserve_binary_spikes(self):
        # Narrow counts collapse to True or wrap around.
        for dtype, steps in [
            (torch.bool, 3),
            (torch.uint8, 256),
            (torch.int8, 128),
        ]:
            spikes = torch.zeros((steps, 2, 4), dtype=dtype)
            spikes[0, 0, 0] = 1
            spikes[:, 0, 2] = 1
            spikes[0, 1, 3] = 1
            spikes[:, 1, 1] = 1

            counts = acc._population_code(spikes, num_classes=2, num_outputs=4)
            expected = torch.tensor([[1, steps], [steps, 1]])
            torch.testing.assert_close(counts, expected)
            assert (
                acc.accuracy_rate(
                    spikes,
                    torch.tensor([1, 0]),
                    population_code=True,
                    num_classes=2,
                )
                == 1.0
            )
