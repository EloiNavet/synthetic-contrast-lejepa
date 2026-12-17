"""Segmentation DSC and normalized surface Dice."""

from __future__ import annotations

import torch
from monai.metrics import compute_dice, compute_surface_dice


def _onehot(mask: torch.Tensor, n_classes: int) -> torch.Tensor:
    """mask [B, *spatial] int -> one-hot [B, C, *spatial] float."""
    return torch.movedim(torch.nn.functional.one_hot(mask.long(), n_classes), -1, 1).float()


def dsc_nsd(
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    n_classes: int,
    spacing: tuple[float, ...] | None = None,
    nsd_tolerance_mm: float = 1.0,
) -> dict[int, dict[str, float]]:
    """Per-foreground-class DSC and NSD.

    pred_mask / gt_mask: [B, *spatial] integer label maps (B is typically 1).
    Returns {class_index: {"dsc": float, "nsd": float}} for classes 1..n_classes-1.
    """
    pred_oh = _onehot(pred_mask, n_classes)
    gt_oh = _onehot(gt_mask, n_classes)

    # Only foreground is reported. Avoid computing a full-volume background
    # distance transform that is then discarded; each retained class is unchanged.
    dsc = compute_dice(pred_oh, gt_oh, include_background=False)  # [B, C-1]
    thresholds = [nsd_tolerance_mm] * (n_classes - 1)
    spacing_arg = tuple(spacing) if spacing is not None else None
    nsd = compute_surface_dice(
        pred_oh,
        gt_oh,
        class_thresholds=thresholds,
        include_background=False,
        spacing=spacing_arg,
    )  # [B, C-1]

    out: dict[int, dict[str, float]] = {}
    for c in range(1, n_classes):
        out[c] = {
            "dsc": float(torch.nanmean(dsc[:, c - 1]).item()),
            "nsd": float(torch.nanmean(nsd[:, c - 1]).item()),
        }
    return out
