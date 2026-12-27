r"""Tools to iterate over and sample from a dataloader."""

__all__ = [
    "get_dataloaders",
    "get_fixed_indices",
    "infinite_dataloader",
]

import numpy as np
import torch
import torch.distributed as dist

from collections.abc import Iterator, Sequence
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from typing import Optional


def infinite_dataloader(
    dataloader: DataLoader,
    batches: int,
    is_distributed: bool = False,
) -> Iterator:
    r"""Make a basic PyTorch dataloader 'infinite' by cycling over it.

    Arguments:
        dataloader     : Dataloader to iterate over.
        batches        : Maximum number of batches to yield before stopping.
        is_distributed : Whether running in distributed mode (updates the sampler epoch each cycle).

    Returns:
        batch : Successive batches, cycling past the end of the dataloader as many times as needed.
    """

    epoch = 0
    batches_remaining = batches

    while batches_remaining > 0:
        if is_distributed and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        for batch in dataloader:
            yield batch
            batches_remaining -= 1
            if batches_remaining <= 0:
                return

        epoch += 1


def get_fixed_indices(length: int, samples: int, seed: int = 0) -> list[int]:
    r"""Choose samples spread evenly over a dataset, in a shuffled order.

    Arguments:
        length  : Number of samples of the dataset.
        samples : Number of samples to keep.
        seed    : Seed of the order of the samples.

    Returns:
        indices : Indices of the samples, always the same for a given length, number of samples and seed.
    """

    # Security
    assert 0 < samples <= length, f"ERROR - samples must be in [1, {length}], got {samples}."

    indices = np.linspace(0, length - 1, samples).round().astype(int)
    return np.random.default_rng(seed).permutation(indices).tolist()


def get_dataloaders(
    datasets: Sequence[Dataset],
    batch_size: int,
    batches: int,
    samples_validation: Optional[int] = None,
    num_workers: int = 0,
    prefetch_factor: Optional[int] = None,
    seed: int = 0,
) -> tuple[Iterator, DataLoader]:
    r"""Build the training and validation dataloaders, each process reading its own share of the samples.

    Arguments:
        datasets           : Training and validation datasets.
        batch_size         : Number of samples per batch, on each process.
        batches            : Number of training batches to yield, cycling over the training dataset.
        samples_validation : Number of fixed validation samples over all the processes, every sample if None.
        num_workers        : Number of worker processes of each dataloader.
        prefetch_factor    : Number of batches prefetched by each worker.
        seed               : Seed of the shuffling, changed when a training resumes to draw other samples.

    Returns:
        training   : Iterator over the training batches.
        validation : Dataloader over the validation batches, the same at every validation.
    """

    # Security
    assert len(datasets) == 2, f"ERROR - Expected 2 datasets, got {len(datasets)}."

    dataset_training, dataset_validation = datasets
    is_distributed = dist.is_available() and dist.is_initialized()

    # Comparing two models on the same samples halves the noise of the comparison
    if samples_validation is not None:
        samples = min(samples_validation, len(dataset_validation))
        indices = get_fixed_indices(len(dataset_validation), samples)
        dataset_validation = Subset(dataset_validation, indices)

    dataloaders = []
    for dataset, shuffle in ((dataset_training, True), (dataset_validation, False)):
        sampler = (
            DistributedSampler(dataset, shuffle=shuffle, seed=seed, drop_last=True)
            if is_distributed
            else None
        )

        # Workers are spawned, since the connections to remote stores (s3fs) hang in forked processes
        dataloaders.append(
            DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                shuffle=shuffle and sampler is None,
                generator=torch.Generator().manual_seed(seed),
                num_workers=num_workers,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=num_workers > 0,
                drop_last=True,
                multiprocessing_context="spawn" if num_workers > 0 else None,
            )
        )

    return infinite_dataloader(dataloaders[0], batches, is_distributed), dataloaders[1]
