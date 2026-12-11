"""ITK affine transforms as RAS point maps, and grid-to-grid resampling with them.

volBrain, AssemblyNet and DeepLesionBrain store affine registrations as ITK text files
(``MatrixOffsetTransformBase_double_3_3`` or ``AffineTransform_double_3_3``); ANTs writes the same
parameters to a MATLAB file (``AffineTransform_float_3_3`` and ``fixed``). Either way the transform
maps a point of the *fixed* image's physical space to the *moving* image's physical space — the
direction a resampler needs, since every output voxel asks where to read its input — in ITK's LPS
coordinates, as ``y = A (x - c) + c + t`` with ``A`` the 3×3 matrix, ``t`` the translation and ``c``
the fixed parameters (the centre). NIfTI affines map voxel indices to RAS. ``read_itk_affine`` and
``read_ants_affine`` convert the file to a 4×4 matrix acting on RAS points, so it composes directly
with NIfTI affines; ``read_affine_transform`` picks the reader from the suffix.

``resample_to_grid`` pulls a source array onto a target grid through such a map: nearest neighbour
(``order=0``) keeps label values unchanged, linear interpolation (``order=1``) suits probabilities.
Nothing here guesses the direction of a transform: the caller states which grid is fixed and which
is moving, and inverts with ``numpy.linalg.inv`` when it needs the other way.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy import ndimage

#: LPS <-> RAS: flipping the first two axes is its own inverse.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
SUPPORTED_TRANSFORMS = ("MatrixOffsetTransformBase_double_3_3", "AffineTransform_double_3_3")
#: The parameter arrays an ANTs MATLAB transform file may carry; exactly one must be present, beside ``fixed``.
SUPPORTED_MATLAB_TRANSFORMS = (
    "AffineTransform_float_3_3",
    "AffineTransform_double_3_3",
    "MatrixOffsetTransformBase_double_3_3",
    "MatrixOffsetTransformBase_float_3_3",
)


class ItkTransformError(ValueError):
    """The file is not a single 3-D ITK affine transform this module can read."""


def _numbers(line: str, field: str) -> np.ndarray:
    try:
        return np.array([float(value) for value in line.split(":", 1)[1].split()], dtype=np.float64)
    except ValueError as exc:
        raise ItkTransformError(f"unreadable {field}: {line!r}") from exc


def read_itk_affine(path) -> np.ndarray:
    """The 4×4 matrix mapping fixed-space RAS points to moving-space RAS points."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = [line.split(":", 1)[1].strip() for line in lines if line.startswith("Transform:")]
    if len(kinds) != 1 or kinds[0] not in SUPPORTED_TRANSFORMS:
        raise ItkTransformError(f"{path}: expected one of {SUPPORTED_TRANSFORMS}, found {kinds}")
    parameters = [_numbers(line, "Parameters") for line in lines if line.startswith("Parameters:")]
    centre = [_numbers(line, "FixedParameters") for line in lines if line.startswith("FixedParameters:")]
    if len(parameters) != 1 or parameters[0].size != 12 or len(centre) != 1 or centre[0].size != 3:
        raise ItkTransformError(f"{path}: expected 12 parameters and a 3-value centre")
    return _ras_point_map(parameters[0], centre[0])


def read_ants_affine(path) -> np.ndarray:
    """The 4×4 fixed-RAS -> moving-RAS matrix of an ANTs ``.mat`` affine (ITK's MATLAB transform format)."""
    from scipy.io import loadmat

    try:
        content = loadmat(str(path))
    except (OSError, ValueError) as exc:
        raise ItkTransformError(f"{path}: unreadable MATLAB transform: {exc}") from exc
    kinds = [key for key in content if not key.startswith("__") and key != "fixed"]
    if len(kinds) != 1 or kinds[0] not in SUPPORTED_MATLAB_TRANSFORMS or "fixed" not in content:
        raise ItkTransformError(f"{path}: expected 'fixed' and one of {SUPPORTED_MATLAB_TRANSFORMS}, found {sorted(content)}")
    parameters = np.asarray(content[kinds[0]], dtype=np.float64).ravel()
    centre = np.asarray(content["fixed"], dtype=np.float64).ravel()
    if parameters.size != 12 or centre.size != 3:
        raise ItkTransformError(f"{path}: expected 12 parameters and a 3-value centre")
    return _ras_point_map(parameters, centre)


def read_affine_transform(path) -> np.ndarray:
    """The RAS point map of an ITK text (``.txt``, ``.tfm``) or ANTs MATLAB (``.mat``) affine file."""
    return read_ants_affine(path) if str(path).endswith(".mat") else read_itk_affine(path)


def write_itk_affine(path, ras_map: np.ndarray) -> None:
    """Write a fixed-RAS -> moving-RAS 4×4 map as an ITK text affine (centre 0) that ``read_itk_affine`` reads back."""
    ras_map = np.asarray(ras_map, dtype=np.float64)
    if ras_map.shape != (4, 4) or not np.allclose(ras_map[3], [0.0, 0.0, 0.0, 1.0]):
        raise ItkTransformError("expected a 4x4 affine point map")
    lps = LPS_TO_RAS @ ras_map @ LPS_TO_RAS
    parameters = " ".join(f"{value:.12g}" for value in [*lps[:3, :3].ravel(), *lps[:3, 3]])
    Path(path).write_text(
        "#Insight Transform File V1.0\n#Transform 0\nTransform: MatrixOffsetTransformBase_double_3_3\n"
        f"Parameters: {parameters}\nFixedParameters: 0 0 0\n",
        encoding="utf-8",
    )


def _ras_point_map(parameters: np.ndarray, centre: np.ndarray) -> np.ndarray:
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    lps = np.eye(4)
    lps[:3, :3] = matrix
    lps[:3, 3] = centre + translation - matrix @ centre
    return LPS_TO_RAS @ lps @ LPS_TO_RAS


def resample_to_grid(
    source: np.ndarray,
    source_affine: np.ndarray,
    target_shape,
    target_affine: np.ndarray,
    target_to_source: np.ndarray | None = None,
    order: int = 0,
    cval: float = 0.0,
) -> np.ndarray:
    """Pull ``source`` onto the target grid. ``target_to_source`` maps target RAS points to source RAS points."""
    if source.ndim != 3:
        raise ValueError(f"expected a 3-D array, got shape {source.shape}")
    point_map = np.eye(4) if target_to_source is None else np.asarray(target_to_source, dtype=np.float64)
    voxel_map = (
        np.linalg.inv(np.asarray(source_affine, dtype=np.float64)) @ point_map @ np.asarray(target_affine, dtype=np.float64)
    )
    return ndimage.affine_transform(
        np.asarray(source),
        voxel_map[:3, :3],
        offset=voxel_map[:3, 3],
        output_shape=tuple(int(size) for size in target_shape),
        order=order,
        mode="constant",
        cval=cval,
    )
