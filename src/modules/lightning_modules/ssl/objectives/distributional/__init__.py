"""Sketched isotropic Gaussian regularization across views."""

import torch
from modules.lightning_modules.ssl.objectives.distributional.sigreg import (
    DIRECTION_DTYPES,
    DIRECTIONS,
    QUADRATURES,
    STATISTICS,
    sigreg_half_domain_loss,
    sigreg_loss,
)

KINDS = ("sigreg",)


def _sigreg_on_views(
    views: torch.Tensor,
    *,
    min_global_batch: int = 16,
    num_slices: int = 256,
    global_step: int = 0,
    statistic: str = "gathered",
    directions: str = "seeded_shared",
    quadrature: str = "symmetric",
    domain_max: float = 3.0,
    knots: int = 17,
    direction_dtype: str = "input",
    **_,
):
    """SIGReg over views, independent scans and embedding coordinates."""
    if views.ndim != 3:
        raise ValueError(
            f"SIGReg expects [views, independent_scans, embedding_dim], got {tuple(views.shape)}; "
            "do not treat spatial tokens as independent samples."
        )
    if quadrature not in QUADRATURES:
        raise ValueError(f"SIGReg quadrature must be one of {QUADRATURES}, got {quadrature!r}.")
    if statistic not in STATISTICS or directions not in DIRECTIONS:
        raise ValueError(f"SIGReg statistic/directions must be in {STATISTICS} / {DIRECTIONS}.")
    if quadrature == "symmetric" and (statistic != "gathered" or directions != "seeded_shared"):
        raise ValueError(
            "SIGReg quadrature='symmetric' is the framework kernel and only supports statistic='gathered' with "
            "directions='seeded_shared'; use quadrature='half_domain' for the local / fresh-direction modes."
        )
    if direction_dtype not in DIRECTION_DTYPES or (quadrature == "symmetric" and direction_dtype != "input"):
        raise ValueError(
            f"SIGReg direction_dtype must be one of {DIRECTION_DTYPES}, and only the half_domain kernel takes "
            f"'float32' (the symmetric kernel already projects float32 embeddings); got {direction_dtype!r}."
        )
    local_n = int(views.shape[1])
    n = local_n
    if statistic == "gathered" and torch.distributed.is_available() and torch.distributed.is_initialized():
        total = views.new_tensor(float(local_n))
        torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        n = int(total.item())
    if n < int(min_global_batch):
        raise ValueError(
            f"SIGReg {statistic} batch N={n} is below min_global_batch={int(min_global_batch)} independent scans; "
            "gradient accumulation and spatial tokens do not increase N."
        )
    if quadrature == "symmetric":
        per_view = torch.stack([sigreg_loss(view, global_step=global_step, num_slices=num_slices) for view in views])
        total_loss = per_view.mean()
    else:
        total_loss = sigreg_half_domain_loss(
            views,
            num_slices=num_slices,
            domain_max=domain_max,
            knots=knots,
            statistic=statistic,
            directions=directions,
            global_step=global_step,
            direction_dtype=direction_dtype,
        )
    return total_loss, {
        "sigreg": total_loss.detach(),
        "sigreg_global_batch": total_loss.new_tensor(float(n)),
        "sigreg_local_batch": total_loss.new_tensor(float(local_n)),
        "sigreg_num_slices": total_loss.new_tensor(float(num_slices)),
    }


def regularizer_loss(kind: str, views: torch.Tensor, **kwargs) -> tuple[torch.Tensor, dict]:
    if kind != "sigreg":
        raise ValueError(f"unknown regularizer {kind!r}")
    return _sigreg_on_views(views, **kwargs)
