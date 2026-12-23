r"""Tests for Shaggy distributed tools."""

import pytest
import torch

from shaggy.distributed import gather_weights, setup_distributed, wrap_model


def test_setup_distributed_single_process(monkeypatch: pytest.MonkeyPatch) -> None:
    r"""Determines if it falls back to a single process outside of torchrun."""

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    rank, local_rank, world_size, _, is_distributed = setup_distributed()

    assert (rank, local_rank, world_size, is_distributed) == (0, 0, 1, False)


def test_wrap_model_single_process() -> None:
    r"""Determines if a model is left as it is outside of a distributed training."""

    model = torch.nn.Linear(4, 2)

    assert wrap_model(model) is model
    assert wrap_model(model, sharding=True) is model


def test_gather_weights_compiled() -> None:
    r"""Determines if the weights of a compiled model load back in the same model, not compiled."""

    model = torch.nn.Linear(4, 2)
    weights = gather_weights(torch.compile(model))

    assert set(weights) == {"weight", "bias"}
    torch.nn.Linear(4, 2).load_state_dict(weights)
