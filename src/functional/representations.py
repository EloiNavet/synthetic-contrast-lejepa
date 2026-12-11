"""Shared helpers for encoder representations used by SSL heads and probes."""

import re
import torch
import torch.nn.functional as F
from collections.abc import Mapping

_TRAILING_INT_RE = re.compile(r"(\d+)$")


def _feature_order_index(key) -> int:
    if isinstance(key, int):
        return key
    if isinstance(key, str):
        match = _TRAILING_INT_RE.search(key)
        if match is not None:
            return int(match.group(1))
    raise ValueError(
        "Feature dictionaries must use integer keys or string keys ending in an integer (for example h1, stage2, encoder_3)."
    )


def ordered_feature_sequence(features) -> tuple[torch.Tensor, ...]:
    """Return encoder features in stable shallow-to-deep order.

    Lists and tuples are already ordered and are returned unchanged as tuples. Dicts are sorted by
    integer key or by the trailing integer in string keys, so h1/stage2/encoder_3 style names are
    deterministic. A single tensor is treated as a one-feature sequence for legacy callers.
    """
    if features is None:
        raise ValueError("Expected encoder features, got None.")
    if torch.is_tensor(features):
        return (features,)
    if isinstance(features, (list, tuple)):
        if len(features) == 0:
            raise ValueError("Expected at least one encoder feature, got an empty sequence.")
        return tuple(features)
    if isinstance(features, Mapping):
        if not features:
            raise ValueError("Expected at least one encoder feature, got an empty dict.")
        indexed = []
        seen_indices = set()
        for key, value in features.items():
            index = _feature_order_index(key)
            if index in seen_indices:
                raise ValueError(f"Feature dictionary has duplicate shallow-to-deep index {index}.")
            seen_indices.add(index)
            indexed.append((index, value))
        return tuple(value for _, value in sorted(indexed, key=lambda item: item[0]))
    raise TypeError(f"Expected tensor, list, tuple, or dict of encoder features, got {type(features).__name__}.")


def build_h_global(features) -> torch.Tensor:
    """Concatenate global-average-pooled 3D encoder feature maps.

    The operation preserves gradients, dtype and device. It intentionally does not detach, cast or
    move tensors. Every feature must be a 5D tensor [B, C, D, H, W] and all batch sizes must match.
    """
    ordered = ordered_feature_sequence(features)
    pooled = []
    batch_size = None
    for idx, feat in enumerate(ordered):
        if not torch.is_tensor(feat):
            raise TypeError(f"Encoder feature {idx} is {type(feat).__name__}, expected torch.Tensor.")
        if feat.ndim != 5:
            raise ValueError(f"Encoder feature {idx} must be 5D [B, C, D, H, W], got shape {tuple(feat.shape)}.")
        if batch_size is None:
            batch_size = int(feat.shape[0])
        elif int(feat.shape[0]) != batch_size:
            raise ValueError(
                f"All encoder features must share batch size {batch_size}; feature {idx} has batch size {feat.shape[0]}."
            )
        pooled.append(F.adaptive_avg_pool3d(feat, output_size=1).flatten(1))
    return torch.cat(pooled, dim=1)


def build_transfer_representations(features, dense_level: int = -2) -> dict[str, torch.Tensor | tuple]:
    """Build the task-facing representation contract from encoder feature grids.

    ``h_dense`` is the requested dense stage, ``h_coarse`` is the bottleneck grid,
    and ``h_global`` is the exact global-average-pooled bottleneck consumed by the
    ResEnc classification/regression head before dropout and its final linear layer.
    The complete shallow-to-deep feature tuple is retained as ``encoder_features``
    because segmentation decoders consume every grid.
    """
    ordered = ordered_feature_sequence(features)
    level = int(dense_level)
    index = level if level >= 0 else len(ordered) + level
    if not 0 <= index < len(ordered):
        raise ValueError(f"dense_level={level} is out of range for {len(ordered)} encoder features.")
    for feature_index, feature in enumerate(ordered):
        if not torch.is_tensor(feature) or feature.ndim != 5:
            shape = tuple(feature.shape) if torch.is_tensor(feature) else type(feature).__name__
            raise ValueError(f"Transfer feature {feature_index} must be a 5D tensor [B,C,D,H,W], got {shape}.")
    h_coarse = ordered[-1]
    h_global = F.adaptive_avg_pool3d(h_coarse, output_size=1).flatten(1)
    return {
        "encoder_features": ordered,
        "h_dense": ordered[index],
        "h_coarse": h_coarse,
        "h_global": h_global,
    }


def encode_transfer_representations(
    model,
    x: torch.Tensor,
    *,
    modality_id=None,
    dense_level: int = -2,
) -> dict[str, torch.Tensor | tuple]:
    """Execute the transferable encoder path and apply the shared task contract.

    The dispatch mirrors the real model families without invoking reconstruction
    decoders or SSL heads: SSL/EMA wrappers use ``_encode_skips``, classification
    wrappers use ``_encode``, and bare segmentation models use ``encoder``.
    """
    encode_skips = getattr(model, "_encode_skips", None)
    if callable(encode_skips):
        features = encode_skips(x, modality_id=modality_id)
    else:
        encode = getattr(model, "_encode", None)
        if callable(encode):
            features = encode(x)
        else:
            encoder = getattr(model, "encoder", None)
            if not callable(encoder):
                raise ValueError(
                    f"{type(model).__name__} has no transferable encoder path "
                    "(`_encode_skips`, `_encode`, or callable `encoder`)."
                )
            features = encoder(x)
    return build_transfer_representations(features, dense_level=dense_level)
