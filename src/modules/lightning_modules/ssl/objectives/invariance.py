"""Multi-view invariance: every view is pulled toward the per-sample mean over views.

``L_inv = mean_{v, b, d} (z[v, b, d] - mean_v z[:, b, d])^2`` for ``z`` shaped
``[views, batch, dim]`` -- the LeJEPA prediction term (Balestriero & LeCun, 2025). LeJEPA
uses it as its core term; predictive JEPA can add it as an auxiliary on extra online views.
"""

from __future__ import annotations

import torch


def multiview_invariance(projected: torch.Tensor, *, reference_view_indices: tuple[int, ...] | None = None) -> torch.Tensor:
    if projected.ndim != 3:
        raise ValueError(f"multiview_invariance expects [views, batch, dim], got {tuple(projected.shape)}.")
    if projected.shape[0] < 2:
        raise ValueError("multiview_invariance needs at least two views.")
    reference = projected
    if reference_view_indices is not None:
        indices = tuple(reference_view_indices)
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < projected.shape[0] for i in indices)
        ):
            raise ValueError("invariance reference indices must be nonempty, unique and valid")
        reference = projected[list(indices)]
    # The centre is differentiable: the reference views learn through both roles.
    return (projected - reference.mean(dim=0, keepdim=True)).square().mean()


def projection_diagnostics(projected: torch.Tensor, *, dead_std: float = 0.01) -> dict[str, torch.Tensor]:
    """Collapse watchdogs on ``[views, batch, dim]`` projections (population statistics).

    ``proj_std`` falling toward 0 and ``dead_dims`` rising toward 1 are the collapse signature.
    Population (``unbiased=False``) statistics keep a ``batch=1`` smoke test finite.
    """
    sample_std = projected.detach().std(dim=1, unbiased=False)
    return {
        "proj_std": sample_std.mean(),
        "dead_dims": (sample_std < float(dead_std)).float().mean(),
        "view_variance": projected.detach().var(dim=1, unbiased=False).mean(),
    }
