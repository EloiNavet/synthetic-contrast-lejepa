"""Spatial transforms, crop sampling, and regional targets for multi-contrast views."""

from __future__ import annotations

import hashlib
import math
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from modules.synthetic.anatomy import Anatomy, parent_images
from modules.synthetic.geometry import spatial_transform, warp_contrast
from modules.synthetic.spec import MultiContrastViewSpec
from modules.synthetic.targets import RegionCounter


class CropInfeasible(RuntimeError):
    pass


def derive_seed(*parts) -> int:
    """A 31-bit seed that is a pure function of its parts."""
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "little") & 0x7FFF_FFFF


@dataclass(frozen=True)
class Box:
    start: tuple[int, int, int]
    side: int

    @property
    def stop(self) -> tuple[int, int, int]:
        return tuple(s + self.side for s in self.start)

    def overlap_fraction(self, other: "Box") -> float:
        inter = 1
        for a, b in zip(self.start, other.start):
            inter *= max(0, min(a + self.side, b + other.side) - max(a, b))
        return inter / float(self.side**3)


def mask_bounds(mask: torch.Tensor) -> tuple[list[int], list[int]]:
    low, high = [], []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        present = mask.any(dim=other).nonzero().flatten()
        if present.numel() == 0:
            raise CropInfeasible("the transformed mask is empty")
        low.append(int(present[0]))
        high.append(int(present[-1]) + 1)
    return low, high


def global_box(mask: torch.Tensor, margin: float) -> Box:
    low, high = mask_bounds(mask)
    side = math.ceil(max(hi - lo for lo, hi in zip(low, high)) * (1.0 + 2.0 * margin))
    start = tuple(int(math.floor((lo + hi) / 2.0 - side / 2.0)) for lo, hi in zip(low, high))
    return Box(start=start, side=side)


def extract_box(volume: torch.Tensor, box: Box, fill=0) -> torch.Tensor:
    """The ``box`` region of ``volume`` ([X, Y, Z]), padded with ``fill`` where it leaves the array."""
    out = torch.full((box.side,) * 3, fill, dtype=volume.dtype)
    src, dst = [], []
    for axis, start in enumerate(box.start):
        lo, hi = max(start, 0), min(start + box.side, volume.shape[axis])
        if hi <= lo:
            return out
        src.append(slice(lo, hi))
        dst.append(slice(lo - start, hi - start))
    out[tuple(dst)] = volume[tuple(src)]
    return out


def foreground_fraction_map(mask: torch.Tensor, side: int) -> torch.Tensor:
    """Fraction of mask voxels in the cube of ``side`` starting at every valid position ([X-side+1, ...])."""
    if side > min(mask.shape):
        raise CropInfeasible(f"crop side {side} exceeds the canvas {tuple(mask.shape)}")
    integral = F.pad(mask.to(torch.int32), (1, 0, 1, 0, 1, 0))
    for axis in range(3):
        integral = integral.cumsum(axis, dtype=torch.int32)
    s = side
    total = (
        integral[s:, s:, s:]
        - integral[:-s, s:, s:]
        - integral[s:, :-s, s:]
        - integral[s:, s:, :-s]
        + integral[:-s, :-s, s:]
        + integral[:-s, s:, :-s]
        + integral[s:, :-s, :-s]
        - integral[:-s, :-s, :-s]
    )
    return total.float() / float(side**3)


def sample_local_boxes(
    mask: torch.Tensor, parent: Box, spec: MultiContrastViewSpec, generator: torch.Generator
) -> tuple[list[Box], dict]:
    side = spec.local_crop_voxels
    fractions = foreground_fraction_map(mask, side)
    low = [max(start, 0) for start in parent.start]
    high = [min(stop - side, size - side) for stop, size in zip(parent.stop, mask.shape)]
    if any(hi < lo for lo, hi in zip(low, high)):
        raise CropInfeasible(f"no {side}-voxel crop fits inside the parent global cube {parent}")
    region = fractions[low[0] : high[0] + 1, low[1] : high[1] + 1, low[2] : high[2] + 1]
    allowed = (region >= spec.min_foreground_fraction).nonzero()
    record = {
        "candidate_positions": int(region.numel()),
        "feasible_positions": int(allowed.shape[0]),
        "feasible_fraction": float(allowed.shape[0]) / float(region.numel()),
    }
    if allowed.shape[0] == 0:
        raise CropInfeasible(
            f"no {side}-voxel crop reaches {spec.min_foreground_fraction:.2f} foreground (best {float(region.max()):.3f})"
        )
    offset = torch.tensor(low)
    boxes: list[Box] = []
    attempts = 0
    while len(boxes) < spec.locals_per_contrast:
        attempts += 1
        if attempts > spec.diversity_attempts:
            raise CropInfeasible(
                f"{len(boxes)} of {spec.locals_per_contrast} crops placed within {spec.diversity_attempts} draws "
                f"at overlap <= {spec.max_pairwise_overlap}"
            )
        pick = allowed[int(torch.randint(allowed.shape[0], (1,), generator=generator))] + offset
        box = Box(start=tuple(int(v) for v in pick), side=side)
        if all(box.overlap_fraction(other) <= spec.max_pairwise_overlap for other in boxes):
            boxes.append(box)
    record["draws"] = attempts
    return boxes, record


def sample_banded_boxes(
    mask: torch.Tensor,
    parent: Box,
    side: int,
    bands: list[tuple[float, float]],
    max_overlap: float,
    attempts: int,
    generator: torch.Generator,
) -> tuple[list[Box], dict]:
    """One crop per foreground band ``[low, high)`` (``high`` > 1 admits full crops), drawn uniformly among the
    positions inside ``parent`` whose foreground fraction lies in its band, every pair overlapping at most
    ``max_overlap``. Bands ``[(0.8, 1.01)] * 3`` reproduce ``sample_local_boxes``'s criterion; a mixture such as
    ``[(0.8, 1.01), (0.8, 1.01), (0.6, 0.8)]`` adds a peripheral crop. Not used by any training recipe yet: a
    candidate sampler, compared on CPU (``pipeline.synthetic.crop_sampler_qc``)."""
    fractions = foreground_fraction_map(mask, side)
    low = [max(start, 0) for start in parent.start]
    high = [min(stop - side, size - side) for stop, size in zip(parent.stop, mask.shape)]
    if any(hi < lo for lo, hi in zip(low, high)):
        raise CropInfeasible(f"no {side}-voxel crop fits inside the parent global cube {parent}")
    region = fractions[low[0] : high[0] + 1, low[1] : high[1] + 1, low[2] : high[2] + 1]
    offset = torch.tensor(low)
    allowed = [((region >= lo) & (region < hi)).nonzero() for lo, hi in bands]
    record = {"candidate_positions": int(region.numel()), "feasible_per_band": [int(a.shape[0]) for a in allowed]}
    empty = [i for i, a in enumerate(allowed) if a.shape[0] == 0]
    if empty:
        raise CropInfeasible(f"no {side}-voxel crop in foreground band(s) {[bands[i] for i in empty]}")
    boxes: list[Box] = []
    draws = 0
    for band, positions in zip(bands, allowed):
        while True:
            draws += 1
            if draws > attempts:
                raise CropInfeasible(f"{len(boxes)} of {len(bands)} banded crops placed within {attempts} draws")
            pick = positions[int(torch.randint(positions.shape[0], (1,), generator=generator))] + offset
            box = Box(start=tuple(int(v) for v in pick), side=side)
            if all(box.overlap_fraction(other) <= max_overlap for other in boxes):
                boxes.append(box)
                break
    record["draws"] = draws
    return boxes, record


def resize_view(view: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    if tuple(view.shape) == tuple(size):
        return view
    return F.interpolate(view[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]


def resize_labels(labels: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    if tuple(labels.shape) == tuple(size):
        return labels
    return F.interpolate(labels[None, None].float(), size=size, mode="nearest-exact")[0, 0].to(labels.dtype)


class SubjectViewBuilder:
    def __init__(self, spec: MultiContrastViewSpec, appearance, counter: RegionCounter, generator=None):
        self.spec = spec
        self.appearance = appearance
        self.counter = counter
        self.generator = generator
        self._transform = spatial_transform(spec.geometry)

    def build(self, subject: str, seed: int, anatomy: Anatomy) -> dict:
        spec = self.spec
        # The namespace is part of the original deterministic generator seed.
        source_seed = derive_seed("paint", subject, seed) % 2_000_000_000
        contrasts = parent_images(anatomy, spec.n_contrasts, self.generator, source_seed)
        global_views = torch.empty((spec.n_contrasts, 1, *spec.global_size), dtype=torch.float32)
        local_views = torch.empty((spec.n_contrasts * spec.locals_per_contrast, 1, *spec.local_size), dtype=torch.float32)
        counts = torch.empty((spec.num_views, self.counter.n_regions), dtype=torch.int64)
        mask_voxels = torch.empty((spec.num_views,), dtype=torch.int64)
        for c in range(spec.n_contrasts):
            for attempt in range(spec.geometry.attempts):
                warped = warp_contrast(
                    contrasts[c],
                    anatomy.regions,
                    anatomy.mask,
                    spec.geometry,
                    derive_seed("geometry", subject, seed, c, attempt),
                    transform=self._transform,
                )
                parent = global_box(warped.mask, spec.global_margin)
                generator = torch.Generator().manual_seed(derive_seed("crops", subject, seed, c, attempt))
                try:
                    boxes, _ = sample_local_boxes(warped.mask, parent, spec, generator)
                    break
                except CropInfeasible:
                    if attempt + 1 == spec.geometry.attempts:
                        raise
            pieces = [(True, c, parent)] + [
                (False, spec.n_contrasts + c * spec.locals_per_contrast + j, box) for j, box in enumerate(boxes)
            ]
            for is_global, view_index, box in pieces:
                image = extract_box(warped.image, box)
                regions = extract_box(warped.regions, box)
                mask = extract_box(warped.mask, box, fill=False)
                composition = self.counter.composition(regions, mask)
                if is_global and composition.mask_voxels != int(warped.mask.sum()):
                    raise RuntimeError("the global cube does not contain the whole transformed brain")
                view = self.appearance(image, mask, derive_seed("appearance", subject, seed, view_index))
                if is_global:
                    global_views[c, 0] = resize_view(view, spec.global_size)
                else:
                    local_views[view_index - spec.n_contrasts, 0] = resize_view(view, spec.local_size)
                counts[view_index] = composition.counts
                mask_voxels[view_index] = composition.mask_voxels
        return {
            "global_views": global_views,
            "local_views": local_views,
            "targets": (counts.double() / mask_voxels[:, None].double()).float(),
            "counts": counts,
            "mask_voxels": mask_voxels,
        }
