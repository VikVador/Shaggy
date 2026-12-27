r"""Training loop on one or many GPUs, and tools to stop and resume a training."""

__all__ = [
    "averaged_weights",
    "has_converged",
    "has_stagnated",
    "load_state",
    "save_state",
    "train",
]

import csv
import math
import numpy as np
import time
import torch
import torch.distributed as dist
import torch.nn as nn

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from omegaconf import OmegaConf
from pathlib import Path
from torch import Tensor
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from typing import Any, Optional

from .dataloader import get_dataloaders
from .distributed import gather_weights, reduce_mean, wrap_model
from .optimizers.gradients import safe_gradient_step


def has_stagnated(history: Sequence[float], window: int, threshold: float) -> bool:
    r"""Determine if a loss stopped improving, flat over its last values or above its best value.

    Arguments:
        history   : Losses, from the oldest to the newest.
        window    : Number of last losses considered.
        threshold : Relative standard deviation under which the last losses are flat.

    Returns:
        stagnated : Whether the training can stop.
    """

    # Security
    assert window > 1, f"ERROR - window must be > 1, got {window}."
    assert threshold > 0, f"ERROR - threshold must be > 0, got {threshold}."

    if len(history) < window:
        return False

    last = np.asarray(history[-window:])

    # A rising loss has a large spread, the second test stops it when no recent loss beats the older ones
    is_flat = bool(last.std() / last.mean() < threshold)
    no_progress = len(history) > window and bool(last.min() >= min(history[:-window]))

    return is_flat or no_progress


def has_converged(history: Sequence[float], window: int, threshold: float) -> bool:
    r"""Determine if a validation loss stopped improving: no new minimum, or last values within a fraction of their mean.

    Arguments:
        history   : Validation losses, from the oldest to the newest.
        window    : Number of last losses considered.
        threshold : Largest relative variation (max - min) / mean of losses that stopped moving, e.g. 0.005.

    Returns:
        converged : Whether the training can stop.
    """

    # Security
    assert window > 1, f"ERROR - window must be > 1, got {window}."
    assert threshold > 0, f"ERROR - threshold must be > 0, got {threshold}."

    if len(history) < window:
        return False

    last = np.asarray(history[-window:])

    # A loss without a new minimum over the window got worse, e.g. by overfitting, the best weights being kept
    if min(history) < last.min():
        return True

    return bool((last.max() - last.min()) / abs(last.mean()) < threshold)


@contextmanager
def averaged_weights(
    parameters: Sequence[Tensor], average: Optional[Sequence[Tensor]]
) -> Iterator[None]:
    r"""Give a model its averaged weights (EMA) for the time of a block, then its own weights back.

    Arguments:
        parameters : Trained parameters of the model.
        average    : Averages of these parameters, or None to keep the weights of the model.
    """

    if average is None:
        yield
        return

    backup = [p.detach().clone() for p in parameters]
    with torch.no_grad():
        for p, a in zip(parameters, average, strict=True):
            p.copy_(a)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, b in zip(parameters, backup, strict=True):
                p.copy_(b)


def write_files(files: dict[Path, Any]) -> None:
    r"""Write objects next to their target files, which stay untouched until rename_files.

    Arguments:
        files : Object to save in each target file.
    """

    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(content, path.with_suffix(".tmp"))


def rename_files(paths: Iterable[Path]) -> None:
    r"""Put the files written by write_files in place of their target files.

    Arguments:
        paths : Target files.
    """

    for path in paths:
        path.with_suffix(".tmp").rename(path)


def save_state(path: Path, state: dict[str, Any]) -> None:
    r"""Save the state of a training, without ever leaving a partial file if the job stops meanwhile.

    Arguments:
        path  : Target file.
        state : State of the training.
    """

    write_files({path: state})
    rename_files([path])


def load_state(path: Path, device: torch.device) -> dict[str, Any]:
    r"""Load the state of a training.

    Arguments:
        path   : File of the state.
        device : Target device of the tensors.

    Returns:
        state : State of the training.
    """

    return torch.load(path, map_location=device, weights_only=False)


def save_weights(weights: dict[str, Tensor], config: Optional[dict[str, Any]], path: Path) -> None:
    r"""Save the weights of a model and its configuration in a folder, without ever leaving a partial file.

    Arguments:
        weights : State of the model.
        config  : Configuration of the model, or None.
        path    : Target folder.
    """

    path.mkdir(parents=True, exist_ok=True)
    if config is not None:
        OmegaConf.save(config, path / "config.yml")
    save_state(path / "model.pth", weights)


def write_row(path: Path, row: dict[str, float]) -> None:
    r"""Append a row to a CSV file, with its header when the file is new.

    Arguments:
        path : Target CSV file.
        row  : Values of the row, by column.
    """

    new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def train(
    model: nn.Module,
    datasets: Sequence[Dataset],
    loss_training: Callable[[nn.Module, Any, int], Tensor],
    validation: Callable[[nn.Module, Any], dict[str, float]],
    optimizer: Callable[[list[Tensor]], torch.optim.Optimizer],
    scheduler: Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler],
    config: dict[str, Any],
    path: Optional[Path] = None,
    config_model: Optional[dict[str, Any]] = None,
    log: Optional[Callable[[dict[str, float], int], None]] = None,
    snapshot: Optional[Callable[[nn.Module], dict[str, np.ndarray]]] = None,
    modules: Optional[dict[str, nn.Module]] = None,
    resume: Optional[Path] = None,
) -> None:
    r"""Train a model until its last update, its time budget or the convergence of its validation, on one or many GPUs.

    Arguments:
        model         : Model on the device of the current process, with its initial weights.
        datasets      : Training and validation datasets.
        loss_training : Computes the loss of a training batch from the model, the batch and the update.
        validation    : Computes the metrics of a validation batch, 'Loss' being the validation loss.
        optimizer     : Builds the optimizer of the trained parameters (after their sharding).
        scheduler     : Builds the learning rate scheduler of the optimizer, stepped once per update.
        config        : Training configuration, with the keys
                        batch_size_per_gpu  : Number of samples per batch, on each GPU.
                        batch_size_per_step : Number of samples per update, reached by accumulating gradients.
                        steps_update        : Number of updates of the training.
                        steps_logging       : Number of updates between two logs of the training loss.
                        steps_validation    : Number of updates between two validations.
                        steps_checkpoint    : Number of updates between two saved states.
                        samples_validation  : Number of fixed validation samples, a multiple of the samples per batch
                                              over all the GPUs.
                        num_workers         : Number of workers of each dataloader.
                        prefetch_factor     : Number of batches prefetched by each worker.
                        and optionally
                        grad_clip           : Largest gradient norm (1.0).
                        sharding            : Whether the weights are split between the GPUs, FSDP (False).
                        unused_parameters   : Whether some parameters get no gradient at some updates (False).
                        ema_decay           : Decay of the averaged weights (EMA), validated and saved as the best
                                              ones, or None (None).
                        stopping_window     : Number of validations considered to stop, or None (None).
                        stopping_threshold  : Relative variation under which a validation metric stopped moving.
                        stopping_metrics    : Validation metrics that must all stop moving (['Loss']).
                        time_budget         : Training time summed over the jobs, or None [h] (None).
        path          : Folder of the run, holding last/, best-validation/ and monitor/, or None to save nothing.
        config_model  : Configuration of the model, saved with its weights.
        log           : Receives the metrics to log and the update on the first process (e.g. wandb.log), or None
                        to print them.
        snapshot      : Computes small arrays to follow the training, saved in monitor/ at each validation.
        modules       : Other modules whose state is saved and resumed with the training (e.g. a dynamic loss).
        resume        : Folder of a saved state of another run whose optimizer and scheduler are resumed.
    """

    t, modules = config, modules or {}
    is_distributed = dist.is_available() and dist.is_initialized()
    rank, world_size = (dist.get_rank(), dist.get_world_size()) if is_distributed else (0, 1)
    device = next(model.parameters()).device
    sharding = is_distributed and t.get("sharding", False)

    # Security
    # Each GPU reads its share of the fixed validation, whole batches only: any other number would drop samples
    samples_per_step = t["batch_size_per_gpu"] * world_size
    assert t["samples_validation"] % samples_per_step == 0, (
        f"ERROR - samples_validation must be a multiple of {samples_per_step}, got {t['samples_validation']}."
    )
    assert len(datasets) == 2, f"ERROR - Expected 2 datasets, got {len(datasets)}."

    # A job restarted after a crash or a time limit resumes exactly where its run stopped
    folder = None if path is None else path / "last"
    state, folder_resumed = None, None
    if folder is not None and (folder / "state.pt").exists():
        state, folder_resumed = load_state(folder / "state.pt", device), folder
        if state["finished"]:
            return
        # The weights are read on the CPU, so that no copy of them stays on the GPU during the training
        weights = torch.load(folder / "model.pth", map_location="cpu", weights_only=True)
        getattr(model, "_orig_mod", model).load_state_dict(weights)
        del weights
    elif resume is not None:
        state, folder_resumed = load_state(resume / "state.pt", device), resume
        state = {"optimizer": state["optimizer"], "scheduler": state["scheduler"]}
    is_continued = state is not None and "optimizer_step" in state
    model.train()

    steps_accumulation = max(1, math.ceil(t["batch_size_per_step"] / samples_per_step))
    optimizer_step = state["optimizer_step"] if is_continued else 0

    dataloader_training, dataloader_validation = get_dataloaders(
        datasets=datasets,
        batch_size=t["batch_size_per_gpu"],
        batches=(t["steps_update"] - optimizer_step) * steps_accumulation,
        samples_validation=t["samples_validation"],
        num_workers=t["num_workers"],
        prefetch_factor=t["prefetch_factor"],
        seed=optimizer_step,
    )

    model = wrap_model(model, sharding, t.get("unused_parameters", False))
    raw_model = model.module if isinstance(model, DDP) else model

    # Frozen parameters are neither updated nor averaged
    names = [
        k.removeprefix("_orig_mod.") for k, p in raw_model.named_parameters() if p.requires_grad
    ]
    parameters = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = optimizer(parameters)
    scheduler = scheduler(optimizer)

    # The exponential moving average of the weights, validated and saved as the best weights of the run
    decay = t.get("ema_decay")
    average = None if decay is None else [p.detach().clone() for p in parameters]
    if average is not None and is_continued:
        saved = torch.load(folder / "ema.pth", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, a in zip(names, average, strict=True):
                full = saved[name].to(a.device, a.dtype)
                a.copy_(
                    distribute_tensor(full, a.device_mesh, a.placements)
                    if isinstance(a, DTensor)
                    else full
                )
        del saved, full

    # The learning rate schedule, the moments of the optimizer and the other states come back with a state
    if state is not None:
        optimizer.load_state_dict(
            load_state(folder_resumed / f"optimizer-{rank}.pt", device)
            if sharding
            else state["optimizer"]
        )
        scheduler.load_state_dict(state["scheduler"])
    if is_continued:
        for key, module in modules.items():
            module.load_state_dict(state[key])

    metrics_stopping = t.get("stopping_metrics") or ["Loss"]
    history = state["history"] if is_continued else {k: [] for k in metrics_stopping}
    loss_validation_best = state["loss_validation_best"] if is_continued else float("inf")
    loss_accumulator, loss_logging, loss_window, updates_window = 0.0, 0.0, 0.0, 0

    # The validations of the updates redone after a resume are written again: their first rows are removed
    losses = None if path is None else path / "monitor" / "losses.csv"
    if rank == 0 and losses is not None and losses.exists():
        with open(losses, newline="") as file:
            rows = [row for row in csv.DictReader(file) if int(row["update"]) <= optimizer_step]
        losses.unlink()
        for row in rows:
            write_row(losses, row)

    # The training time is summed over the jobs of a run, the training stopping once it reaches its budget
    time_previous = state["training_time"] if is_continued else 0.0

    def report(metrics: dict[str, float]) -> None:
        r"""Log metrics on the first process, or print them without logger.

        Arguments:
            metrics : Metrics to log.
        """

        if rank != 0:
            return
        if log is None:
            print(f"Update {optimizer_step:7d} |", {k: round(v, 5) for k, v in metrics.items()})
        else:
            log(metrics, optimizer_step)

    if is_distributed:
        dist.barrier()

    time_start = time.time()
    for step, batch in enumerate(dataloader_training):
        loss = loss_training(model, batch, optimizer_step) / steps_accumulation
        loss_accumulator += loss.item()

        # The gradients are only synchronized at the last step of the accumulation
        is_last_accumulation = (step + 1) % steps_accumulation == 0
        if sharding:
            model.set_requires_gradient_sync(is_last_accumulation)
        if isinstance(model, DDP) and not is_last_accumulation:
            with model.no_sync():
                loss.backward()
        else:
            loss.backward()
        del batch, loss

        if not is_last_accumulation:
            continue

        gradient_norm = safe_gradient_step(optimizer=optimizer, grad_clip=t.get("grad_clip", 1.0))
        if isinstance(gradient_norm, DTensor):
            gradient_norm = gradient_norm.full_tensor()
        loss_logging += loss_accumulator
        loss_window += loss_accumulator
        updates_window += 1
        loss_accumulator = 0.0
        optimizer_step += 1
        scheduler.step()

        # The average follows the weights closely during the first updates, then at its decay
        if average is not None:
            rate = min(decay, (1 + optimizer_step) / (10 + optimizer_step))
            with torch.no_grad():
                for a, p in zip(average, parameters, strict=True):
                    a.lerp_(p, 1 - rate)

        if optimizer_step % t["steps_logging"] == 0:
            loss_mean = loss_logging / t["steps_logging"]
            loss_logging = 0.0
            if is_distributed:
                loss_mean = reduce_mean(loss_mean, device)
            report({
                "Training/Loss": loss_mean,
                "Informations/Gradient Norm": gradient_norm.item(),
                "Informations/Learning Rate": scheduler.get_last_lr()[0],
            })

        # Validation, on the same samples each time
        stop = False
        if optimizer_step % t["steps_validation"] == 0:
            model.eval()
            metrics = {}
            with torch.no_grad(), averaged_weights(parameters, average):
                for batch in dataloader_validation:
                    for key, value in validation(model, batch).items():
                        metrics[key] = metrics.get(key, 0.0) + float(value) / len(
                            dataloader_validation
                        )
                arrays = None if snapshot is None else snapshot(model)
            model.train()

            # The training loss of one batch is noisy, its mean since the last validation is what gets compared
            metrics["Loss training"] = loss_window / updates_window
            loss_window, updates_window = 0.0, 0

            # Every process reads the same reduced values, so that they all take the same decisions
            time_training = time_previous + time.time() - time_start
            if is_distributed:
                metrics = {k: reduce_mean(v, device) for k, v in metrics.items()}
                time_training = reduce_mean(time_training, device)

            for key in metrics_stopping:
                history[key].append(metrics[key])
            is_best = metrics["Loss"] < loss_validation_best
            loss_validation_best = min(loss_validation_best, metrics["Loss"])

            # The best weights of a run are its averaged ones, written while the model holds them
            if path is not None and is_best:
                with averaged_weights(parameters, average):
                    weights = gather_weights(raw_model)
                if rank == 0:
                    save_weights(weights, config_model, path / "best-validation")

            report({
                **{f"Validation/{k}": v for k, v in metrics.items()},
                "Informations/Training Time [h]": time_training / 3600,
            })

            # The losses and the snapshots are also kept on disk, for the live monitoring of the training
            if rank == 0 and path is not None:
                losses.parent.mkdir(parents=True, exist_ok=True)
                write_row(
                    losses, {"update": optimizer_step, "hours": time_training / 3600, **metrics}
                )
                if arrays is not None:
                    np.savez(path / "monitor" / f"{optimizer_step:08d}.npz", **arrays)

            # The training stops once its validation stopped moving, or at the end of its time budget
            stop = t.get("stopping_window") is not None and all(
                has_converged(values, t["stopping_window"], t["stopping_threshold"])
                for values in history.values()
            )
            stop = stop or (
                t.get("time_budget") is not None and time_training >= t["time_budget"] * 3600
            )

        # Everything needed to resume from this exact update, also written at the very end
        is_last = stop or optimizer_step == t["steps_update"]
        if path is not None and (optimizer_step % t["steps_checkpoint"] == 0 or is_last):
            weights = gather_weights(raw_model)
            if average is not None:
                with averaged_weights(parameters, average):
                    weights_average = gather_weights(raw_model)
            files = {}
            if sharding:
                files[folder / f"optimizer-{rank}.pt"] = optimizer.state_dict()
            if rank == 0:
                files[folder / "model.pth"] = weights
                if average is not None:
                    files[folder / "ema.pth"] = weights_average
                files[folder / "state.pt"] = {
                    "optimizer_step": optimizer_step,
                    "optimizer": None if sharding else optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "history": history,
                    "loss_validation_best": loss_validation_best,
                    "training_time": time_previous + time.time() - time_start,
                    "finished": is_last,
                    **{key: module.state_dict() for key, module in modules.items()},
                }

            # Every file is complete before any is renamed: a job stopped meanwhile resumes from its previous state
            write_files(files)
            if is_distributed:
                dist.barrier()
            rename_files(files)
            if rank == 0 and config_model is not None:
                OmegaConf.save(config_model, folder / "config.yml")

            # No process starts the next updates before the state of this one is complete
            if is_distributed:
                dist.barrier()

        if is_last:
            report({"Informations/Stopped Early": float(stop)})
            break
