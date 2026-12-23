r"""Tests for Shaggy dataloader tools: fixed samples, infinite dataloader and training dataloaders."""

import torch

from torch.utils.data import DataLoader, TensorDataset

from shaggy.dataloader import get_dataloaders, get_fixed_indices, infinite_dataloader


def test_get_fixed_indices_typical() -> None:
    r"""Determines if the samples are always the same, spread evenly and shuffled."""

    indices = get_fixed_indices(730, 512)

    assert indices == get_fixed_indices(730, 512)
    assert len(set(indices)) == 512
    assert min(indices) == 0 and max(indices) == 729
    assert indices != sorted(indices)
    assert max(b - a for a, b in zip(sorted(indices), sorted(indices)[1:], strict=False)) <= 2


def test_get_fixed_indices_all() -> None:
    r"""Determines if asking for every sample keeps each of them once."""

    assert sorted(get_fixed_indices(16, 16)) == list(range(16))


def test_infinite_dataloader_cycles() -> None:
    r"""Determines if it cycles past the end of the dataloader and stops after the requested batches."""

    dataloader = DataLoader(torch.arange(6), batch_size=2)
    batches = [batch.tolist() for batch in infinite_dataloader(dataloader, batches=5)]

    assert batches == [[0, 1], [2, 3], [4, 5], [0, 1], [2, 3]]


def test_get_dataloaders_typical() -> None:
    r"""Determines if the training yields its number of batches and the validation the same samples each time."""

    datasets = [TensorDataset(torch.arange(10.0)), TensorDataset(torch.arange(100.0))]
    training, validation = get_dataloaders(datasets, batch_size=4, batches=7, samples_validation=8)
    values = [x for (x,) in validation]

    assert len(list(training)) == 7
    assert len(values) == 2
    assert all(torch.equal(a, b) for a, b in zip(values, [x for (x,) in validation], strict=True))


def test_get_dataloaders_small_validation() -> None:
    r"""Determines if a validation smaller than asked keeps every sample, the last partial batch dropped."""

    datasets = [TensorDataset(torch.arange(10.0)), TensorDataset(torch.arange(6.0))]
    _, validation = get_dataloaders(datasets, batch_size=4, batches=1, samples_validation=8)

    assert len(validation.dataset) == 6 and len(validation) == 1
