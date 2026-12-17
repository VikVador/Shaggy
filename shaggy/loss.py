r"""A collection of losses for Autoencoder training."""

__all__ = [
    "DynamicLoss",
    "loss_reconstruction",
    "loss_geometry_embedding",
    "loss_continuous_ranked_probability_score",
]

import torch
import torch.distributed as dist
import torch.nn as nn

from albus.metrics import continuous_ranked_probability_score
from torch import Tensor
from typing import Optional


def loss_reconstruction(
    input: Tensor,
    target: Tensor,
    weights: Optional[Tensor] = None,
) -> Tensor:
    r"""Computes the (optionally weighted) mean squared error between input and target.

    Arguments:
        input   : Input tensor (B, C, L_1, ..., L_N).
        target  : Target tensor (B, C, L_1, ..., L_N).
        weights : Broadcastable Weight tensor.

    Returns:
        loss : Scalar mean squared error.
    """

    # Security
    assert input.shape == target.shape, "ERROR - Input and target must have the same shape."

    loss = (input - target).square()
    loss = loss * weights if weights is not None else loss

    return loss.mean()


def loss_geometry_embedding(x: Tensor, z: Tensor) -> Tensor:
    r"""Computes the Gromov-Monge Embedding (GME) loss between ambient data and latent codes.

    References:
        | Geometry-preserving encoder/decoder in latent generative models (Lee, 2026)
        | https://arxiv.org/abs/2501.09876

    Arguments:
        x : Ambient data (B, C, L_1, ..., L_N).
        z : Latent codes (B, C*, L_1*, ..., L_N*).

    Returns:
        loss : Scalar GME cost.
    """

    # Security
    batch = len(x)
    assert batch > 1, f"ERROR - Expected at least 2 samples to pair, got {batch}."

    # Distances are computed between flattened samples
    if z.dim() > 2:
        z = z.flatten(1)
    if x.dim() > 2:
        x = x.flatten(1)

    # Exact pairwise squared distances, since cdist switches to an imprecise matrix product above 25 samples
    dx2 = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist").square()
    dz2 = torch.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist").square()

    # Compute Gromov-Monge cost, log1p stays accurate for small distances
    cost = (torch.log1p(dz2) - torch.log1p(dx2)).square()

    # Self-distances cost exactly zero, hence the sum over the batch * (batch - 1) pairs
    return cost.sum() / (batch * (batch - 1))


def loss_continuous_ranked_probability_score(
    input: Tensor,
    target: Tensor,
    weights: Optional[Tensor] = None,
) -> Tensor:
    r"""Computes the (optionally weighted) fair CRPS between an ensemble and a target.

    References:
        | Fair scores for ensemble forecasts (Ferro, 2014)
        | https://doi.org/10.1002/qj.2270

    Arguments:
        input   : Ensemble tensor (B, E, C, L_1, ..., L_N).
        target  : Target tensor (B, C, L_1, ..., L_N).
        weights : Broadcastable Weight tensor.

    Returns:
        loss : Scalar fair CRPS.
    """

    # Security
    assert input.shape[:1] + input.shape[2:] == target.shape, (
        "ERROR - Input must be (B, E, *target.shape[1:])"
    )

    dims = " ".join(["B", "E", "C", *(f"L_{i}" for i in range(1, input.dim() - 2))])
    loss = continuous_ranked_probability_score(target, input, dims=dims, ensemble="E", reduce="")
    loss = loss * weights if weights is not None else loss

    return loss.mean()


class DynamicLoss(nn.Module):
    r"""Creates the dynamic loss of Samudra 2, a mean squared error per channel weighted by its inverse.

    References:
        | Samudra 2: Scaling Ocean Emulators across Resolutions (Yuan et al., 2026), Section 3.4
        | https://arxiv.org/abs/2606.02610

    Arguments:
        shape   : Shape of the channels weighted on their own, e.g. (C,) or (C, Z) for variables and levels.
        window  : Window W of the moving average of the inverse errors, in training forwards.
        cap     : Largest ratio L between two weights.
        factors : Fixed factor of each channel on top of its dynamic weight, broadcastable to shape.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        window: int = 256,
        cap: float = 20.0,
        factors: Optional[Tensor] = None,
    ) -> None:
        super().__init__()

        # Security
        assert window >= 1, f"ERROR - window must be at least 1, got {window}."
        assert cap >= 1, f"ERROR - cap must be at least 1, got {cap}."

        self.window, self.cap = window, cap
        self.register_buffer("weights", torch.ones(shape))
        self.register_buffer(
            "factors", torch.ones(shape) if factors is None else torch.as_tensor(factors).float()
        )

    def forward(self, input: Tensor, target: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        r"""Computes the weighted mean squared error, and updates the weights after each forward with gradients.

        Arguments:
            input  : Input tensor (B, *shape, L_1, ..., L_N).
            target : Target tensor (B, *shape, L_1, ..., L_N).
            mask   : Broadcastable mask, 1 on the valid points and 0 elsewhere, None for every point.

        Returns:
            loss : Scalar mean squared error of each channel, averaged with the weights (their mean being 1).
        """

        # Security
        assert input.shape == target.shape, "ERROR - Input and target must have the same shape."

        mask = (
            torch.ones_like(input[:1])
            if mask is None
            else mask.expand_as(input[:1]).to(input.dtype)
        )
        dims = tuple(range(1 + self.weights.dim(), input.dim()))
        count = mask.sum(dim=dims)[0]
        error = ((input - target).square() * mask).sum(dim=dims).mean(dim=0) / count.clamp(min=1)

        # A channel without any valid point is left out, instead of counting as a perfect channel
        valid = count > 0
        weights = self.weights / self.weights[valid].mean() * self.factors
        loss = (weights * error)[valid].mean()

        if torch.is_grad_enabled():
            self.update(error.detach().clone(), valid)

        return loss

    @torch.no_grad()
    def update(self, error: Tensor, valid: Tensor) -> None:
        r"""Moves the weights towards the inverse of the errors, Eq. (6) of Samudra 2, then caps their ratio.

        Arguments:
            error : Mean squared error of each channel (*shape).
            valid : Whether each channel has valid points (*shape).
        """

        # Every GPU keeps the same weights, from the errors of all of them
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(error, op=dist.ReduceOp.AVG)

        inverse = torch.where(valid, 1 / error.clamp(min=1e-12), self.weights)
        self.weights.mul_(self.window - 1).add_(inverse).div_(self.window)

        # The paper caps the largest ratio at L, so that a channel with little signal is not over-amplified
        self.weights.clamp_(min=self.weights[valid].max() / self.cap)
