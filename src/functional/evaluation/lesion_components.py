"""Per-case counts behind the segmentation metrics that must treat empty masks explicitly.

``dsc`` (``seg_reduction``) drops a case whose reference is empty, which is right for a leaderboard Dice
and silent about false positives on such cases. The counts here let ``metric_specs`` declare metrics
that see them: an empty-aware Dice, the absolute volume difference, a pooled lesion-wise detection F1
and HD95. Foreground is the union of every non-zero class; components are 26-connected; a component is
matched when it overlaps the other mask by at least one voxel.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

_STRUCTURE = np.ones((3, 3, 3), dtype=bool)


def _matched(labels: np.ndarray, other: np.ndarray) -> int:
    overlapping = np.unique(labels[other])
    return int((overlapping != 0).sum())


def _hd95_mm(prediction: np.ndarray, reference: np.ndarray, spacing) -> float | None:
    if not prediction.any() or not reference.any():
        return None
    import torch
    from monai.metrics import compute_hausdorff_distance

    def onehot(mask):
        tensor = torch.as_tensor(mask.astype(np.int64))[None]
        return torch.movedim(torch.nn.functional.one_hot(tensor, 2), -1, 1).float()

    value = compute_hausdorff_distance(
        onehot(prediction), onehot(reference), include_background=False, percentile=95, spacing=tuple(spacing)
    )
    value = float(value.reshape(-1)[0])
    return value if np.isfinite(value) else None


def case_components(prediction: np.ndarray, reference: np.ndarray, spacing) -> dict:
    """Voxel counts, component counts and HD95 of one case's foreground union, on the scoring grid."""
    prediction, reference = np.asarray(prediction) > 0, np.asarray(reference) > 0
    if prediction.shape != reference.shape:
        raise ValueError(f"prediction {prediction.shape} and reference {reference.shape} are not on one grid")
    reference_labels, reference_count = ndimage.label(reference, structure=_STRUCTURE)
    prediction_labels, prediction_count = ndimage.label(prediction, structure=_STRUCTURE)
    return {
        "gt_voxels": int(reference.sum()),
        "pred_voxels": int(prediction.sum()),
        "intersection": int(np.logical_and(prediction, reference).sum()),
        "voxel_ml": float(np.prod([float(value) for value in spacing])) / 1000.0,
        "gt_lesions": int(reference_count),
        "gt_lesions_detected": _matched(reference_labels, prediction),
        "pred_lesions": int(prediction_count),
        "pred_lesions_matched": _matched(prediction_labels, reference),
        "hd95_mm": _hd95_mm(prediction, reference, spacing),
    }
