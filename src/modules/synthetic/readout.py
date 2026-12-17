"""The one authority for the encoder representation a synthetic-contrast run feeds its heads and its probes.

* ``h_multi`` -- the spatial means of the encoder's stage outputs, concatenated shallow to deep
  (``functional.representations.build_h_global`` on the stage outputs). For ResEnc-B:
  32 + 64 + 128 + 256 + 320 + 320 = 1120 dimensions. The model's own ``h_global_norm`` is *not* applied (it is
  the identity in every synthetic configuration; :func:`check_model` refuses anything else).
* ``h_last`` -- the spatial mean of the last stage, i.e. the last block of ``h_multi`` (320 for ResEnc-B). It is
  numerically the representation the historical LeJEPA path pools from the bottleneck grid.
* ``h_in`` -- the selected readout: ``"last"`` gives ``h_last``, ``"multiscale"`` gives ``h_multi``. It is the
  input of the LeJEPA projector ``p`` *and* of the morphometric head ``q``, and what the primary probes read.

Every stage output is pooled during training and kept differentiable (no detach); only the pooled vectors leave
the encoder call, so activation checkpointing around :func:`encode_multiscale` keeps no large 3-D map. In the
``"last"`` readout the earlier pooled blocks are computed and unused: those stages still receive gradients through
the deeper stages, never through their pooled block.

This is not the mean of the four global *projections* (the LeJEPA centre); it is one vector per view.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from functional.representations import build_h_global

READOUTS = ("last", "multiscale")


def stage_channels(model: nn.Module) -> tuple[int, ...]:
    channels = getattr(model, "encoder_feature_channels", None)
    if not channels:
        raise ValueError(f"{type(model).__name__} does not expose encoder_feature_channels")
    return tuple(int(c) for c in channels)


def check_model(model: nn.Module) -> None:
    """The readout reads the plain encoder stages: no modality conditioning, no normalization of h_global."""
    if bool(getattr(model, "modality_conditioning", False)):
        raise ValueError("the synthetic readout requires modality_conditioning=false (one unconditioned encoder)")
    if not callable(getattr(model, "_encode_skips", None)):
        raise ValueError(f"{type(model).__name__} does not expose _encode_skips (the stage outputs)")
    norm = getattr(model, "h_global_norm", None)
    if norm is not None and not isinstance(norm, nn.Identity):
        raise ValueError("the synthetic readout is defined without h_global normalization; got " + type(norm).__name__)


def readout_dim(model: nn.Module, readout: str) -> int:
    channels = stage_channels(model)
    if readout == "last":
        return channels[-1]
    if readout == "multiscale":
        return sum(channels)
    raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")


def block_slices(channels: tuple[int, ...]) -> list[slice]:
    """Column slices of ``h_multi``, one per stage, shallow to deep."""
    slices, start = [], 0
    for width in channels:
        slices.append(slice(start, start + width))
        start += width
    return slices


def encode_multiscale(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``x`` [N, 1, D, H, W] -> ``h_multi`` [N, sum(stage channels)], differentiable through every stage."""
    skips = model._encode_skips(x)
    h_multi = build_h_global(skips)
    if h_multi.shape[1] != sum(stage_channels(model)):
        raise RuntimeError(f"h_multi has {h_multi.shape[1]} columns, the encoder declares {stage_channels(model)}")
    return h_multi


def last_block(h_multi: torch.Tensor, channels: tuple[int, ...]) -> torch.Tensor:
    return h_multi[..., h_multi.shape[-1] - channels[-1] :]


def select(h_multi: torch.Tensor, readout: str, channels: tuple[int, ...]) -> torch.Tensor:
    """``h_in`` from ``h_multi`` ([..., sum(channels)]) for the declared readout."""
    if h_multi.shape[-1] != sum(channels):
        raise ValueError(f"h_multi has {h_multi.shape[-1]} columns, expected {sum(channels)}")
    if readout == "last":
        return last_block(h_multi, channels)
    if readout == "multiscale":
        return h_multi
    raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")


def input_blocks(readout: str, channels: tuple[int, ...]) -> list[tuple[str, slice]]:
    """Named column blocks of ``h_in``: the six stages for ``multiscale``, the last stage for ``last``."""
    if readout == "last":
        return [(f"stage{len(channels) - 1}", slice(0, channels[-1]))]
    return [(f"stage{index}", block) for index, block in enumerate(block_slices(channels))]
