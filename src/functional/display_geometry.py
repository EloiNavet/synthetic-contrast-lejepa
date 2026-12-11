"""How a slice of a volume is drawn in a training medium: which plane, which way up, at what proportions.

The historical media sliced the first spatial axis and drew one pixel per voxel. On a RAS grid that is a sagittal
reformat, and on a thick-slice grid (0.43 x 0.43 x 5.6 mm) it is a strip squeezed thirteen-fold along the slice axis:
the image looks flattened although the tensor is not. Here a view is built once from what the case's own sidecar says
and applied, unchanged, to every layer drawn from that slice -- image, reference, prediction, TP/FP/FN map:

- the plane is axial, the axis the sidecar's orientation (``new_direction``) codes S or I; without an orientation, the
  coarsest axis when the spacing is anisotropic (the acquisition plane), else the last axis;
- with a known orientation, anterior is up and the patient's right on the left (radiological convention); without
  one, the array's own order;
- with a known spacing, every pixel covers the same millimetres along both directions (nearest-neighbour index maps,
  so a mask stays a mask); without one, one pixel per voxel and the caption says ``géométrie physique inconnue``.

Pure NumPy plus a sidecar read; nothing here draws a random number or touches a tensor's device.
"""

from __future__ import annotations

import json
import numpy as np
import pickle
from dataclasses import dataclass
from pathlib import Path

UNKNOWN = "géométrie physique inconnue"
#: Longest side of a drawn view, in pixels.
MAX_PIXELS = 512
#: Above this coarsest / finest spacing ratio, the coarse axis is the acquisition axis.
ANISOTROPY = 3.0
#: (up, left) direction codes of each plane, radiological convention.
CONVENTION = {"axial": ("A", "R"), "coronal": ("S", "R"), "sagittal": ("S", "A")}
_OPPOSITE = {"R": "L", "L": "R", "A": "P", "P": "A", "S": "I", "I": "S"}
_PLANE_OF_NORMAL = {"S": "axial", "I": "axial", "A": "coronal", "P": "coronal", "R": "sagittal", "L": "sagittal"}


@dataclass(frozen=True)
class Geometry:
    """What is known of a stored grid: spacing (mm), axis codes, shape, channel names; ``note`` says what is missing."""

    spacing: tuple | None = None
    orientation: str | None = None
    shape: tuple | None = None
    modalities: tuple | None = None
    note: str | None = None

    def without_spacing(self, reason: str) -> Geometry:
        return Geometry(None, self.orientation, self.shape, self.modalities, reason)


def read_geometry(tensor_path) -> Geometry:
    """The sidecar (``<case>.pkl``) and ``dataset.json`` of a stored case; anything unreadable is left unknown."""
    if not tensor_path:
        return Geometry(note="no case path")
    path = Path(str(tensor_path))
    try:
        properties = pickle.loads(path.with_suffix(".pkl").read_bytes())
    except Exception:  # noqa: BLE001 -- an absent or unreadable sidecar is an unknown geometry, never a failure
        properties = None
    modalities = None
    for parent in path.parents[:4]:
        try:
            config = json.loads((parent / "dataset.json").read_text()).get("dataset_config") or {}
            modalities = tuple(str(m) for m in config.get("modalities") or ()) or None
            break
        except Exception:  # noqa: BLE001
            continue
    if not isinstance(properties, dict):
        return Geometry(modalities=modalities, note="no sidecar")
    spacing = properties.get("new_spacing")
    orientation = properties.get("new_direction")
    shape = properties.get("new_size")
    try:
        spacing = tuple(float(v) for v in spacing) if spacing is not None else None
        if spacing is not None and (len(spacing) != 3 or not all(np.isfinite(spacing)) or min(spacing) <= 0):
            spacing = None
    except (TypeError, ValueError):
        spacing = None
    orientation = str(orientation).upper() if isinstance(orientation, str) and len(orientation) == 3 else None
    if orientation is not None and sorted(_PLANE_OF_NORMAL[c] for c in orientation if c in _PLANE_OF_NORMAL) != [
        "axial",
        "coronal",
        "sagittal",
    ]:
        orientation = None
    shape = tuple(int(v) for v in shape) if shape is not None else None
    note = None if spacing is not None else "no spacing in the sidecar"
    return Geometry(spacing, orientation, shape, modalities, note)


def axial_axis(geometry: Geometry) -> tuple[int, str]:
    """The axis to slice and how it was chosen: ``orientation``, ``acquisition`` (coarse axis) or ``last``."""
    if geometry.orientation is not None:
        for index, code in enumerate(geometry.orientation):
            if code in ("S", "I"):
                return index, "orientation"
    if geometry.spacing is not None:
        spacing = np.asarray(geometry.spacing)
        if spacing.max() / spacing.min() > ANISOTROPY:
            return int(np.argmax(spacing)), "acquisition"
    return 2, "last"


@dataclass(frozen=True)
class View:
    """One slice of a 3-D grid and the index maps that draw it; ``apply`` gives every layer the same transform."""

    axis: int
    index: int
    row_axis: int
    col_axis: int
    rows: np.ndarray
    cols: np.ndarray
    plane: str
    convention: str
    mm_per_pixel: float | None

    def apply(self, array) -> np.ndarray:
        """A 3-D array of the grid, or a 2-D slice already taken along ``axis``, drawn as (rows, columns)."""
        array = np.asarray(array)
        if array.ndim == 3:
            array = np.take(array, self.index, axis=self.axis)
        if array.ndim != 2:
            raise ValueError(f"a view draws a 3-D grid or one of its slices, got shape {array.shape}")
        if self.row_axis > self.col_axis:
            array = array.T
        return array[np.ix_(self.rows, self.cols)]


def _index_map(n: int, spacing: float | None, mm_per_pixel: float | None, reverse: bool) -> np.ndarray:
    if spacing is None or mm_per_pixel is None:
        index = np.arange(n)
    else:
        pixels = max(1, int(round(n * spacing / mm_per_pixel)))
        index = np.minimum(((np.arange(pixels) + 0.5) * mm_per_pixel / spacing).astype(int), n - 1)
    return index[::-1].copy() if reverse else index


def make_view(shape, axis: int, index: int, geometry: Geometry, *, max_pixels: int = MAX_PIXELS) -> View:
    """The drawing of slice ``index`` along ``axis`` of a grid of ``shape`` voxels."""
    shape = [int(s) for s in shape]
    in_plane = [a for a in range(3) if a != axis]
    orientation = geometry.orientation
    if orientation is not None:
        plane = _PLANE_OF_NORMAL[orientation[axis]]
        up, left = CONVENTION[plane]
        row_axis = next(a for a in in_plane if orientation[a] in (up, _OPPOSITE[up]))
        col_axis = next(a for a in in_plane if a != row_axis)
        flip_rows, flip_cols = orientation[row_axis] == up, orientation[col_axis] == left
        convention = f"{plane}, {up} en haut, {left} à gauche"
    else:
        row_axis, col_axis = in_plane
        flip_rows = flip_cols = False
        plane, convention = f"axe {axis}", "orientation inconnue, ordre du tableau"
    spacing = geometry.spacing
    mm = None
    if spacing is not None:
        extent = [shape[row_axis] * spacing[row_axis], shape[col_axis] * spacing[col_axis]]
        mm = max(min(spacing[row_axis], spacing[col_axis]), max(extent) / max_pixels)
    rows = _index_map(shape[row_axis], None if spacing is None else spacing[row_axis], mm, flip_rows)
    cols = _index_map(shape[col_axis], None if spacing is None else spacing[col_axis], mm, flip_cols)
    return View(axis, int(index), row_axis, col_axis, rows, cols, plane, convention, mm)


def describe(
    view: View, geometry: Geometry, shape, *, channel: int | None = None, stage: str | None = None, whole: bool = False
) -> str:
    """The caption of a view: plane and slice, channel, spacing, grid against the stored volume, what is unknown.

    ``whole``: the grid is the whole stored volume padded to an inference window, not a patch of it."""
    parts = [f"{view.plane} {view.index}/{int(shape[view.axis])} ({view.convention})"]
    if channel is not None:
        names = geometry.modalities or ()
        parts.append(f"canal {names[channel]}" if channel < len(names) else f"canal {channel}")
    if geometry.spacing is not None:
        parts.append("espacement " + " x ".join(f"{s:.2f}" for s in geometry.spacing) + " mm")
        parts.append(f"{view.mm_per_pixel:.2f} mm/pixel")
    else:
        parts.append(UNKNOWN + (f" ({geometry.note})" if geometry.note else ""))
    grid = " x ".join(str(int(s)) for s in shape)
    if geometry.shape is not None and tuple(int(s) for s in shape) == tuple(geometry.shape):
        parts.append(f"volume entier {grid}")
    elif geometry.shape is not None:
        stored = " x ".join(str(int(s)) for s in geometry.shape)
        parts.append(f"volume entier {stored} rembourré à {grid}" if whole else f"patch {grid} du volume {stored}")
    else:
        parts.append(f"grille {grid}")
    if stage:
        parts.append(stage)
    return " | ".join(parts)


def outcome_map(reference, prediction) -> np.ndarray:
    """0 background agreement, 1 TP, 2 FP, 3 FN, on foreground (any class above 0) of one grid."""
    reference, prediction = np.asarray(reference) > 0, np.asarray(prediction) > 0
    if reference.shape != prediction.shape:
        raise ValueError(f"reference {reference.shape} and prediction {prediction.shape} are not on one grid")
    out = np.zeros(reference.shape, dtype=np.uint8)
    out[prediction & reference] = 1
    out[prediction & ~reference] = 2
    out[~prediction & reference] = 3
    return out


def chain_resamples(compose) -> str | None:
    """Why a CPU transform chain leaves the stored spacing unknown (a resampling stage), or ``None``."""
    for stage in getattr(compose, "transforms", None) or ():
        name = type(stage).__name__
        if name == "Torch_Resize":
            return "grille redimensionnée (Torch_Resize)"
        if name == "Torch_ResampleToSpacing" and getattr(stage, "target_spacing", None) is not None:
            return "grille rééchantillonnée (runtime_target_spacing)"
    return None
