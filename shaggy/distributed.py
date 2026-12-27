r"""Distributed training utilities."""

__all__ = [
    "gather_weights",
    "reduce_mean",
    "setup_distributed",
    "wrap_model",
]

import os
import torch
import torch.distributed as dist
import torch.nn as nn

from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel as DDP

# PyTorch before 2.6 only has FSDP2 under its former name
try:
    from torch.distributed.fsdp import fully_shard
except ImportError:
    from torch.distributed._composable.fsdp import fully_shard


def reduce_mean(
    value: float,
    device: torch.device,
) -> float:
    r"""Reduce a scalar value across distributed processes by averaging.

    Arguments:
        value  : Scalar value local to the current process.
        device : Device on which the all-reduce is performed.

    Returns:
        value : Value averaged over every process.
    """

    # A sum rather than an average, which the backend of the CPUs (gloo) does not offer
    t = torch.tensor(value, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)

    return t.item() / dist.get_world_size()


def setup_distributed() -> tuple[int, int, int, torch.device, bool]:
    r"""Initialize distributed training and return the process configuration.

    Returns:
        rank           : Global rank of the current process.
        local_rank     : Local rank, i.e. GPU index on this node.
        world_size     : Total number of processes across all nodes.
        device         : Torch device assigned to this process.
        is_distributed : True when running under torchrun, False otherwise.
    """

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Running under torchrun
        if "LOCAL_RANK" not in os.environ:
            raise KeyError(
                "ERROR - LOCAL_RANK not found. Ensure training is launched with torchrun."
            )

        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        use_cuda = torch.cuda.is_available()

        # Initialize process group (torchrun sets up env variables)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", init_method="env://")

        # Set device for this process
        if use_cuda:
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(local_rank)
            torch.set_float32_matmul_precision("high")
        else:
            device = torch.device("cpu")

        return rank, local_rank, world_size, device, True

    else:
        # Single-GPU or CPU fallback
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return rank, local_rank, world_size, device, False


def wrap_model(
    model: nn.Module,
    sharding: bool = False,
    unused_parameters: bool = False,
) -> nn.Module:
    r"""Spread a model over the processes: a copy on each GPU (DDP), or its weights split between them (FSDP).

    Arguments:
        model             : Model on the device of the current process.
        sharding          : Whether to split the weights, gradients and optimizer states between the GPUs.
        unused_parameters : Whether some parameters get no gradient at some updates (DDP only).

    Returns:
        model : Wrapped model, or the same model on a single process.
    """

    if not (dist.is_available() and dist.is_initialized()):
        return model

    # The submodules already sharded by the caller (e.g. each block) are gathered one at a time
    if sharding:
        return fully_shard(model)

    device = next(model.parameters()).device
    kwargs = {"device_ids": [device.index], "output_device": device.index}

    return DDP(
        model,
        broadcast_buffers=False,
        find_unused_parameters=unused_parameters,
        **(kwargs if device.type == "cuda" else {}),
    )


def gather_weights(model: nn.Module) -> dict[str, Tensor]:
    r"""Gather the weights of a model, whole on every process even when they are split between the GPUs.

    Arguments:
        model : Model, possibly wrapped by DDP, sharded by FSDP or compiled.

    Returns:
        weights : State of the model, loadable in the same model neither wrapped nor compiled.
    """

    model = model.module if isinstance(model, DDP) else model
    state = {
        k: v.full_tensor() if isinstance(v, DTensor) else v for k, v in model.state_dict().items()
    }

    return {k.removeprefix("_orig_mod."): v for k, v in state.items()}
