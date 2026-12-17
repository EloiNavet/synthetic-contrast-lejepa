"""Projector heads shared by the JEPA-family objectives."""

from __future__ import annotations

import torch.nn as nn


def build_projector_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """``in -> hidden -> hidden -> out`` with BatchNorm1d + ReLU after each hidden layer.

    The final linear layer is followed by no normalisation or activation, so the projector
    output distribution is exactly what a distribution regularizer sees. This is the LeJEPA
    projector (``MLP(..., norm_layer=BatchNorm1d)`` in the reference code) and the one used by
    the reference LeJEPA projector. Callers flatten ``[views, batch, dim]`` to
    ``[views * batch, dim]`` before the projector so BatchNorm sees every view.
    """
    if int(in_dim) <= 0 or int(hidden_dim) <= 0 or int(out_dim) <= 0:
        raise ValueError("projector dimensions must be positive.")
    return nn.Sequential(
        nn.Linear(int(in_dim), int(hidden_dim)),
        nn.BatchNorm1d(int(hidden_dim)),
        nn.ReLU(inplace=True),
        nn.Linear(int(hidden_dim), int(hidden_dim)),
        nn.BatchNorm1d(int(hidden_dim)),
        nn.ReLU(inplace=True),
        nn.Linear(int(hidden_dim), int(out_dim)),
    )
