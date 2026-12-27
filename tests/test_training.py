r"""Tests for Shaggy training tools: stopping, saved states, averaged weights and training loop."""

import csv
import os
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pathlib import Path
from torch.utils.data import TensorDataset
from typing import Any

from shaggy.distributed import gather_weights
from shaggy.optimizers.soap import SOAP
from shaggy.schedulers import warmup_cosine_decay
from shaggy.training import (
    averaged_weights,
    has_converged,
    has_stagnated,
    load_state,
    save_state,
    train,
)

# fmt: off
#
# ----- Training of a linear regression
#
CONFIG = {
    "batch_size_per_gpu"  : 8,
    "batch_size_per_step" : 8,
    "steps_update"        : 30,
    "steps_logging"       : 5,
    "steps_validation"    : 10,
    "steps_checkpoint"    : 10,
    "samples_validation"  : 8,
    "num_workers"         : 0,
    "prefetch_factor"     : None,
    "ema_decay"           : 0.9,
}
# fmt: on


def regression() -> tuple[torch.nn.Module, list[TensorDataset]]:
    r"""Build a linear model and the datasets of a linear regression, always the same.

    Returns:
        model    : Linear model, with fixed initial weights.
        datasets : Training and validation datasets.
    """

    torch.manual_seed(0)
    x, weights = torch.randn(16, 4), torch.randn(4, 2)

    return torch.nn.Linear(4, 2), [
        TensorDataset(x[:8], x[:8] @ weights),
        TensorDataset(x[8:], x[8:] @ weights),
    ]


def loss_training(model: torch.nn.Module, batch: tuple, update: int) -> torch.Tensor:
    r"""Compute the mean squared error of a batch.

    Arguments:
        model  : Model.
        batch  : Inputs and targets.
        update : Current update.

    Returns:
        loss : Mean squared error.
    """

    x, y = batch

    return (model(x) - y).square().mean()


def validation(model: torch.nn.Module, batch: tuple) -> dict[str, float]:
    r"""Compute the validation loss of a batch.

    Arguments:
        model : Model.
        batch : Inputs and targets.

    Returns:
        metrics : Validation loss.
    """

    return {"Loss": loss_training(model, batch, 0).item()}


def run(path: Path, config: dict[str, Any] = CONFIG, loss: Any = loss_training) -> None:
    r"""Train the linear regression in a run folder.

    Arguments:
        path   : Folder of the run.
        config : Training configuration.
        loss   : Training loss.
    """

    model, datasets = regression()
    train(
        model=model,
        datasets=datasets,
        loss_training=loss,
        validation=validation,
        optimizer=lambda parameters: torch.optim.AdamW(parameters, lr=1e-2),
        scheduler=lambda optimizer: warmup_cosine_decay(optimizer, 1e-3, 1e-2, 1e-4, 5, 30),
        config=config,
        path=path,
        config_model={"in_features": 4, "out_features": 2},
        log=lambda metrics, update: None,
    )


def worker(rank: int, path: Path, sharding: bool, port: int) -> None:
    r"""Train the linear regression on one of two CPU processes, each with half of every batch.

    Arguments:
        rank     : Rank of the process.
        path     : Folder of the run.
        sharding : Whether the weights are split between the processes.
        port     : Port of the first process.
    """

    os.environ |= {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        config = CONFIG | {"batch_size_per_gpu": 2, "batch_size_per_step": 8, "sharding": sharding}
        run(path, config)
    finally:
        dist.destroy_process_group()


def test_has_stagnated_flat() -> None:
    r"""Determines if it stops on a flat loss."""

    history = [1.0, 0.5, 0.25] + [0.1, 0.1001, 0.0999, 0.1] * 3

    assert has_stagnated(history, window=10, threshold=0.01)


def test_has_stagnated_falling() -> None:
    r"""Determines if it continues while the loss falls."""

    history = [0.9**i for i in range(30)]

    assert not has_stagnated(history, window=10, threshold=0.01)


def test_has_stagnated_rising() -> None:
    r"""Determines if it stops on a rising loss, whose spread stays large."""

    history = [0.1 * 1.1**i for i in range(20)]

    assert has_stagnated(history, window=10, threshold=0.01)


def test_has_stagnated_too_short() -> None:
    r"""Determines if it waits for a full window, without a previous best to compare with."""

    assert not has_stagnated([1.0, 2.0, 3.0], window=10, threshold=0.01)
    assert not has_stagnated([1.0 + i for i in range(10)], window=10, threshold=0.01)


def test_state_resumes_exactly(tmp_path: Path) -> None:
    r"""Determines if a training resumed from a saved state follows the same path as if never stopped."""

    def build() -> tuple:
        torch.manual_seed(0)
        model = torch.nn.Linear(8, 4)
        optimizer = SOAP(model.parameters(), lr=1e-2, max_precond_size=1024)
        scheduler = warmup_cosine_decay(optimizer, 1e-3, 1e-2, 1e-4, 2, 40)
        return model, optimizer, scheduler

    def step(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        i: int,
    ) -> None:
        torch.manual_seed(i)
        model(torch.randn(16, 8)).square().mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

    model, optimizer, scheduler = build()
    for i in range(20):
        step(model, optimizer, scheduler, i)

    path = tmp_path / "last" / "state.pt"
    save_state(path, {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()})
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    for i in range(20, 30):
        step(model, optimizer, scheduler, i)

    resumed, optimizer_resumed, scheduler_resumed = build()
    state = load_state(path, torch.device("cpu"))
    resumed.load_state_dict(weights)
    optimizer_resumed.load_state_dict(state["optimizer"])
    scheduler_resumed.load_state_dict(state["scheduler"])

    for i in range(20, 30):
        step(resumed, optimizer_resumed, scheduler_resumed, i)

    assert path.exists() and not path.with_suffix(".tmp").exists()
    assert scheduler_resumed.get_last_lr() == scheduler.get_last_lr()
    for key, value in model.state_dict().items():
        assert torch.allclose(value, resumed.state_dict()[key], atol=1e-5)


def test_has_converged_typical() -> None:
    r"""Determines if it continues while the loss falls, and stops once it is flat or rising."""

    assert not has_converged([0.9**i for i in range(30)], window=10, threshold=0.005)
    assert has_converged([1.0, 0.5] + [0.1, 0.1001] * 5, window=10, threshold=0.005)
    assert has_converged(
        [1.0, 0.5, 0.1] + [0.2 + 0.01 * i for i in range(10)], window=10, threshold=0.005
    )


def test_has_converged_too_short() -> None:
    r"""Determines if it waits for a full window."""

    assert not has_converged([0.1] * 9, window=10, threshold=0.005)


def test_averaged_weights_typical() -> None:
    r"""Determines if the model holds the averaged weights inside the block, and its own weights after it."""

    model = torch.nn.Linear(4, 2)
    parameters = list(model.parameters())
    own = [p.detach().clone() for p in parameters]
    average = [torch.zeros_like(p) for p in parameters]

    with averaged_weights(parameters, average):
        assert all(torch.equal(p, a) for p, a in zip(parameters, average, strict=True))
    assert all(torch.equal(p, o) for p, o in zip(parameters, own, strict=True))

    with averaged_weights(parameters, None):
        assert all(torch.equal(p, o) for p, o in zip(parameters, own, strict=True))


def test_train_typical(tmp_path: Path) -> None:
    r"""Determines if a training lowers its validation loss, saves its run and does nothing once finished."""

    run(tmp_path)

    with open(tmp_path / "monitor" / "losses.csv", newline="") as file:
        losses = [float(row["Loss"]) for row in csv.DictReader(file)]
    state = load_state(tmp_path / "last" / "state.pt", torch.device("cpu"))
    modified = (tmp_path / "last" / "state.pt").stat().st_mtime_ns

    assert len(losses) == 3 and losses[-1] < losses[0]
    assert state["finished"] and state["optimizer_step"] == 30
    assert (tmp_path / "best-validation" / "config.yml").exists()
    assert (tmp_path / "last" / "ema.pth").exists()

    run(tmp_path)

    assert (tmp_path / "last" / "state.pt").stat().st_mtime_ns == modified


def test_train_resumes_exactly(tmp_path: Path) -> None:
    r"""Determines if a training stopped by a crash resumes from its last state, as if never stopped."""

    run(tmp_path / "whole")

    def crashing(model: torch.nn.Module, batch: tuple, update: int) -> torch.Tensor:
        if update == 25:
            raise RuntimeError("Crash")
        return loss_training(model, batch, update)

    with pytest.raises(RuntimeError, match="Crash"):
        run(tmp_path / "resumed", loss=crashing)
    run(tmp_path / "resumed")

    for name in ("model.pth", "ema.pth"):
        whole = torch.load(tmp_path / "whole" / "last" / name, weights_only=True)
        resumed = torch.load(tmp_path / "resumed" / "last" / name, weights_only=True)
        assert all(torch.allclose(whole[k], resumed[k], atol=1e-6) for k in whole)

    with open(tmp_path / "resumed" / "monitor" / "losses.csv", newline="") as file:
        assert [int(row["update"]) for row in csv.DictReader(file)] == [10, 20, 30]


def test_train_resumes_after_interrupted_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r"""Determines if a training stopped while it writes its state resumes from the previous state, as if never stopped."""

    run(tmp_path / "whole")
    write = torch.save

    def interrupted(content: Any, path: Path) -> None:
        # The second state, of update 20, stops in the middle of the file of the averaged weights
        if path.parent.name == "last" and path.stem == "ema" and path.with_suffix(".pth").exists():
            path.write_bytes(b"partial")
            raise KeyboardInterrupt
        write(content, path)

    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        patch.setattr(torch, "save", interrupted)
        run(tmp_path / "resumed")
    state = load_state(tmp_path / "resumed" / "last" / "state.pt", torch.device("cpu"))
    assert state["optimizer_step"] == 10

    run(tmp_path / "resumed")

    for name in ("model.pth", "ema.pth"):
        whole = torch.load(tmp_path / "whole" / "last" / name, weights_only=True)
        resumed = torch.load(tmp_path / "resumed" / "last" / name, weights_only=True)
        assert all(torch.allclose(whole[k], resumed[k], atol=1e-6) for k in whole)


@pytest.mark.parametrize("sharding", [False, True])
def test_train_distributed(tmp_path: Path, sharding: bool) -> None:
    r"""Determines if two processes, copying (DDP) or splitting (FSDP) the weights, train as a single one."""

    run(tmp_path / "single")
    mp.spawn(worker, args=(tmp_path / "distributed", sharding, 29500 + sharding), nprocs=2)

    single = torch.load(tmp_path / "single" / "last" / "model.pth", weights_only=True)
    distributed = torch.load(tmp_path / "distributed" / "last" / "model.pth", weights_only=True)
    assert all(torch.allclose(single[k], distributed[k], atol=1e-5) for k in single)
    assert set(single) == set(gather_weights(torch.nn.Linear(4, 2)))
