"""Morphometric targets: the composition of a view's intracranial mask over the protocol's regions.

For a view with region map ``S`` and intracranial mask ``M`` (both at source resolution, after the
view's geometry and crop), region ``r`` gets ``count(S == label[r] and M) / count(M)``. The regions
partition the mask (``functional.protocols.synthetic_an``), so the fractions sum to 1. Nothing is
renormalized to make that true: a mask voxel whose label is not a region, a labelled voxel outside
the mask, or an empty mask is refused.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import Sequence


class IncompleteCoverage(ValueError):
    """The regions do not partition the view's mask."""


@dataclass(frozen=True)
class Composition:
    counts: torch.Tensor  # [R] int64, voxels of each region inside the mask
    mask_voxels: int

    @property
    def fractions(self) -> torch.Tensor:
        return (self.counts.double() / self.mask_voxels).float()

    @property
    def regions_present(self) -> int:
        return int((self.counts > 0).sum())


class RegionCounter:
    """Counts the voxels of each region of an ordered LUT inside a mask."""

    def __init__(self, label_ids: Sequence[int]):
        ids = [int(label) for label in label_ids]
        if not ids or min(ids) < 1 or max(ids) > 254 or len(set(ids)) != len(ids):
            raise ValueError("region label ids must be unique and inside [1, 254]")
        lookup = torch.full((256,), -1, dtype=torch.long)
        lookup[torch.tensor(ids)] = torch.arange(len(ids))
        self._lookup = lookup
        self.n_regions = len(ids)

    def composition(self, regions: torch.Tensor, mask: torch.Tensor) -> Composition:
        if regions.shape != mask.shape:
            raise ValueError(f"region map {tuple(regions.shape)} and mask {tuple(mask.shape)} differ")
        labels = regions.long()
        if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) > 255):
            raise ValueError("region labels must lie in [0, 255]")
        mask = mask.bool()
        mask_voxels = int(mask.sum())
        if mask_voxels == 0:
            raise IncompleteCoverage("the view's intracranial mask is empty")
        index = self._lookup[labels]
        uncovered = int((mask & (index < 0)).sum())
        outside = int((~mask & (labels != 0)).sum())
        if uncovered or outside:
            raise IncompleteCoverage(
                f"regions do not partition the mask: {uncovered} mask voxel(s) without a region, "
                f"{outside} labelled voxel(s) outside the mask"
            )
        counts = torch.bincount(index[mask], minlength=self.n_regions)
        return Composition(counts=counts, mask_voxels=mask_voxels)
