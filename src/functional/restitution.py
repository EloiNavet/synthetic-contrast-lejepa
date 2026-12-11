"""Carry a segmentation's class probabilities onto the grid its ground truth lives on, before any decision.

A model that predicts on a template grid (the MNI grid of the in-house MS and stroke inputs) can be scored
against a ground truth drawn elsewhere (MSSEG16's native FLAIR) only after the prediction is returned
there. The order matters: probabilities are interpolated, *then* the class is decided on the evaluation
grid. Deciding first and resampling the decision moves every boundary by up to half a template voxel
(``preprocessing.inventory.qc.round_trip`` measures both orders on the ground truth itself).

A case declares where it is scored with an ``evaluation_grid`` block (written by
``pipeline.data_prep.inhouse_convert``): the label file and its SHA-256, the 4×4 map from evaluation-grid
points to prediction-grid points (RAS, the inverse of the composition the QC pilot qualified), the
prediction grid's affine, and the interpolation. Points of the evaluation grid outside the prediction's
field of view receive probability zero for every class, so the decision there is background.
"""

from __future__ import annotations

import numpy as np
from functional.evaluation.experiment_contract import require
from functional.itk_affine import resample_to_grid


def restore_to_evaluation_grid(probabilities: np.ndarray, grid: dict) -> np.ndarray:
    """``probabilities`` (C, X, Y, Z) on the prediction grid -> (C, X', Y', Z') on the evaluation grid."""
    import nibabel as nib

    require(probabilities.ndim == 4, f"expected class probabilities (C, X, Y, Z), got {probabilities.shape}")
    require(grid.get("interpolation") == "linear", "probabilities are restored by linear interpolation only")
    label = nib.load(str(grid["label"]))
    shape, affine = tuple(int(size) for size in label.shape[:3]), np.asarray(label.affine, dtype=np.float64)
    to_prediction = np.asarray(grid["to_prediction_grid"], dtype=np.float64)
    prediction_affine = np.asarray(grid["prediction_grid_affine"], dtype=np.float64)
    require(to_prediction.shape == (4, 4) and prediction_affine.shape == (4, 4), "evaluation grid maps must be 4x4")
    channels = [
        resample_to_grid(np.asarray(channel, dtype=np.float32), prediction_affine, shape, affine, to_prediction, order=1)
        for channel in probabilities
    ]
    return np.stack(channels).astype(np.float32)
