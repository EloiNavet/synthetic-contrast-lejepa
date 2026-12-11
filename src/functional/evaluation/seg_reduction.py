"""The one segmentation reduction: how per-case, per-class DSC/NSD become a cohort number.

Extracted from ``prediction_metrics.segmentation_record``, which is the repository's metric
authority, so the in-training scientific monitor and the offline evaluator cannot drift apart. A
monitor that reduced differently from the evaluator would select checkpoints against a metric nobody
ever reports.

The pinned definition, read off that authority rather than invented here:

* **Order**: mean over the case's FOREGROUND classes first, then mean over cases. Both levels are
  unweighted (macro), so a case carrying one foreground class counts exactly as much as a case
  carrying three.
* **Classes**: every declared foreground class -- every key that is not ``0``. Background is never
  included.
* **Non-finite values are dropped, never zero-filled.** MONAI returns NaN for a class that is absent
  from both prediction and reference, and a zero-fill would score that absence as a total miss. A
  reduction over no finite value at all is NaN, not 0.0.

Bumping any of the above is a metric change and must bump ``METRIC_DEFINITION_VERSION``, which is
recorded in the checkpoint marker and in every record this reduction produces.
"""

from __future__ import annotations

import math
from statistics import fmean

METRIC_DEFINITION_VERSION = "fomo26-seg-reduction-v1"

#: The background class index.
BACKGROUND_CLASS = 0


def mean_finite(values) -> float:
    """Unweighted mean over the finite values only; NaN when none are finite."""
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return float(fmean(finite)) if finite else math.nan


def foreground_class_keys(per_class) -> list:
    """The foreground keys of a per-class mapping, in ascending class order."""
    return sorted((key for key in per_class if int(key) != BACKGROUND_CLASS), key=int)


def case_foreground_means(per_class) -> dict[str, float]:
    """Reduce one case's per-class metrics to a single foreground DSC and NSD.

    ``per_class`` maps class index -> ``{"dsc": float, "nsd": float}`` (``"dice"`` is accepted as a
    historical alias for ``"dsc"``, which is what older prediction payloads wrote).
    """
    keys = foreground_class_keys(per_class)
    return {
        "dsc": mean_finite(float(per_class[key].get("dsc", per_class[key].get("dice", math.nan))) for key in keys),
        "nsd": mean_finite(float(per_class[key].get("nsd", math.nan)) for key in keys),
    }


def cohort_means(cases) -> dict:
    """Reduce a list of per-case ``{class -> {dsc, nsd}}`` mappings to the cohort metrics.

    Returns ``{"dsc", "nsd", "per_class", "n_cases", "metric_definition_version"}``. ``per_class``
    carries each foreground class's own cohort mean plus how many cases contributed a finite value,
    which is what tells a reader whether a class was simply absent from most of the cohort.
    """
    cases = list(cases)
    case_means = [case_foreground_means(per_class) for per_class in cases]

    class_values: dict[str, dict[str, list[float]]] = {}
    for per_class in cases:
        for key in foreground_class_keys(per_class):
            bucket = class_values.setdefault(str(int(key)), {"dsc": [], "nsd": []})
            bucket["dsc"].append(float(per_class[key].get("dsc", per_class[key].get("dice", math.nan))))
            bucket["nsd"].append(float(per_class[key].get("nsd", math.nan)))

    per_class_summary = {}
    for key, bucket in class_values.items():
        per_class_summary[key] = {
            "dsc": mean_finite(bucket["dsc"]),
            "nsd": mean_finite(bucket["nsd"]),
            "n": sum(math.isfinite(value) for value in bucket["dsc"]),
            "n_total": len(bucket["dsc"]),
        }

    return {
        "dsc": mean_finite(case["dsc"] for case in case_means),
        "nsd": mean_finite(case["nsd"] for case in case_means),
        "per_class": per_class_summary,
        "n_cases": len(cases),
        "metric_definition_version": METRIC_DEFINITION_VERSION,
    }
