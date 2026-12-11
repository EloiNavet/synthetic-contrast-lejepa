"""Class weights for a cross-entropy loss, computed from the labels a run trains on.

``inverse_frequency_weights`` is the rule ``w_c = N / (K * n_c)`` over the run's own training labels: balanced classes
give every weight 1, and ``sum_c n_c * w_c = N`` always holds, so the mean weight per training case stays 1. A class
with no training case has no defined weight, and that is refused rather than guessed: a run cannot be told how much a
class it never sees should count.
"""

from __future__ import annotations

import numpy as np

CLASS_WEIGHTING_RULES = ("inverse_frequency",)
#: How a class-weighted cross-entropy reduces a batch, when a run declares it (``training.class_weight_reduction``).
#: Undeclared, the loss is PyTorch's weighted mean ``sum_i w_{y_i} l_i / sum_i w_{y_i}`` -- the historical behaviour, in
#: which a batch of one case gives ``l_1`` whatever its weight, so class weights do nothing at batch size 1.
#: ``sample_mean`` is ``mean_i w_{y_i} l_i``: each case's loss, and its gradient, is scaled by its class weight at every
#: batch size.
CLASS_WEIGHT_REDUCTIONS = ("sample_mean",)


def integer_labels(labels, num_classes: int) -> np.ndarray:
    """The labels as integer class indices in ``[0, num_classes)``; anything else is refused."""
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError(f"class weights need at least two classes, got {num_classes!r}")
    values = np.asarray(labels, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("class weights need at least one training label")
    if not np.isfinite(values).all():
        raise ValueError("training labels must be finite")
    if not np.array_equal(values, np.round(values)):
        raise ValueError("training labels must be integer class indices")
    classes = values.astype(np.int64)
    out_of_range = sorted({int(c) for c in classes if c < 0 or c >= num_classes})
    if out_of_range:
        raise ValueError(f"training labels {out_of_range} lie outside the {num_classes} declared classes")
    return classes


def class_counts(labels, num_classes: int) -> list[int]:
    return [int(n) for n in np.bincount(integer_labels(labels, num_classes), minlength=num_classes)]


def inverse_frequency_weights(labels, num_classes: int) -> list[float]:
    """``w_c = N / (K * n_c)``, refusing a class absent from the training labels."""
    counts = class_counts(labels, num_classes)
    absent = [c for c, n in enumerate(counts) if n == 0]
    if absent:
        raise ValueError(f"classes {absent} have no training case: their inverse-frequency weight is undefined")
    total = sum(counts)
    return [float(total / (num_classes * n)) for n in counts]
