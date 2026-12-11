"""Verify a segmentation validation cohort BEFORE the run spends any GPU time on it.

The scientific segmentation metric is computed full-volume in *source* space, against the
un-preprocessed label that ``SegTestDataset`` loads from ``ASPARAGUS_RAW_LABELS``. That directory is
a separate tree from the preprocessed corpus, and nothing in the training path touches it -- so a
node with the corpus mounted but not the raw labels trains perfectly well for hours and then fails
inside the first scientific validation.

Discovering that at epoch N is the expensive failure. This module makes it a startup failure, and
reports every affected case at once rather than the first one.

It is read-only: it opens headers, never writes, and never repairs anything it finds wrong.
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from gardening_tools.functional.nibabel_utils import reorient_nib_image
from gardening_tools.functional.paths.read import load_pickle, read_file_to_nifti_or_np
from modules.datasets.TrainDataset import source_label_path
from pathlib import Path


class SegValidationPreflightError(RuntimeError):
    """A validation cohort that cannot support a full-volume source-space metric."""


@dataclass
class CaseProblem:
    case: str
    attempted_path: str
    problem: str


@dataclass
class PreflightReport:
    n_cases: int = 0
    subject_ids: list[str] = field(default_factory=list)
    problems: list[CaseProblem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def raise_if_failed(self) -> None:
        if self.ok:
            return
        lines = [
            f"full-volume segmentation validation cannot run: {len(self.problems)} of "
            f"{self.n_cases} validation case(s) are unusable."
        ]
        for problem in self.problems:
            lines.append(f"  {problem.case}: {problem.problem} (tried {problem.attempted_path})")
        raise SegValidationPreflightError("\n".join(lines))


def subject_id_for(case: str) -> str:
    """Stable per-case identifier, matching the ``id`` ``SegTestDataset`` itself builds."""
    return "_".join(Path(case).parts[-3:]).replace(".pt", "")


def source_spacing_and_volume(affine) -> tuple[tuple[float, float, float], float]:
    """Voxel spacing (mm) and voxel volume (mm^3) from a source affine.

    The voxel volume is ``abs(det(affine[:3, :3]))`` rather than a product of a spacing field picked
    from the properties dict: the properties carry several spacing-like keys (``spacing``,
    ``original_spacing``, ``spacing_after_resampling``) whose meanings differ, and choosing the first
    one that happens to be present silently mixes pre- and post-resample geometry.
    """
    matrix = np.asarray(affine, dtype=float)[:3, :3]
    spacing = tuple(float(value) for value in np.linalg.norm(matrix, axis=0))
    return spacing, float(abs(np.linalg.det(matrix)))


def reoriented_source_geometry(case: str, properties: dict) -> tuple[tuple[float, float, float], float]:
    """Source spacing and voxel volume in the SAME axis order the metric tensors use.

    ``SegTestDataset`` reorients the source label from ``original_orientation`` to ``new_direction``
    before returning it, and ``reverse_preprocessing`` puts the prediction on that same grid. NSD is
    spacing-aware, so handing it the *pre*-reorientation spacing silently permutes the axes and
    measures a surface distance in the wrong geometry. Taking the spacing off the reoriented affine
    is what keeps the two in the same frame.
    """
    nii = read_file_to_nifti_or_np(source_label_path(case))
    nii = reorient_nib_image(
        nii,
        original_orientation=properties["original_orientation"],
        target_orientation=properties["new_direction"],
    )
    return source_spacing_and_volume(nii.affine)


def check_case(case: str, declared_classes: set[int]) -> tuple[CaseProblem | None, str]:
    """Validate one case's source label. Returns (problem or None, attempted source path)."""
    attempted = source_label_path(case)
    try:
        if not Path(attempted).is_file():
            return CaseProblem(case, attempted, "source label is missing"), attempted
        nii = read_file_to_nifti_or_np(attempted)
        affine = getattr(nii, "affine", None)
        if affine is None:
            return CaseProblem(case, attempted, "source label carries no affine"), attempted
        spacing, voxel_volume = source_spacing_and_volume(affine)
        if not all(math.isfinite(value) and value > 0 for value in spacing):
            return CaseProblem(case, attempted, f"source spacing is not finite and positive: {spacing}"), attempted
        if not math.isfinite(voxel_volume) or voxel_volume <= 0:
            return CaseProblem(case, attempted, f"source voxel volume is degenerate: {voxel_volume}"), attempted

        properties_path = str(case).replace(".pt", ".pkl")
        if not Path(properties_path).is_file():
            return CaseProblem(case, properties_path, "preprocessing properties are missing"), properties_path
        properties = load_pickle(properties_path)
        original_size = properties.get("original_size")
        label_shape = tuple(int(value) for value in np.asarray(nii.dataobj).shape[:3])
        if original_size is not None and tuple(int(v) for v in original_size) != label_shape:
            return (
                CaseProblem(
                    case,
                    attempted,
                    f"source label shape {label_shape} does not match the recorded original_size "
                    f"{tuple(int(v) for v in original_size)}; reverse_preprocessing would land the "
                    "prediction on a different grid from the reference",
                ),
                attempted,
            )

        present = {int(value) for value in np.unique(np.asarray(nii.dataobj))}
        unexpected = sorted(present - declared_classes)
        if unexpected:
            return (
                CaseProblem(
                    case,
                    attempted,
                    f"source label carries undeclared class value(s) {unexpected}; declared classes are "
                    f"{sorted(declared_classes)}",
                ),
                attempted,
            )
    except SegValidationPreflightError:
        raise
    except Exception as exc:  # a header we cannot read is a problem to report, not a crash
        return CaseProblem(case, attempted, f"{type(exc).__name__}: {exc}"), attempted
    return None, attempted


def preflight_validation_cohort(val_files, n_classes: int) -> PreflightReport:
    """Check every validation case, collecting problems rather than stopping at the first."""
    declared_classes = set(range(int(n_classes)))
    report = PreflightReport(n_cases=len(val_files))
    seen: dict[str, str] = {}
    for case in val_files:
        subject = subject_id_for(case)
        if subject in seen:
            report.problems.append(
                CaseProblem(
                    case,
                    str(case),
                    f"subject id {subject!r} is not unique in this cohort (also produced by {seen[subject]})",
                )
            )
        else:
            seen[subject] = str(case)
        report.subject_ids.append(subject)
        problem, _ = check_case(case, declared_classes)
        if problem is not None:
            report.problems.append(problem)
    return report
