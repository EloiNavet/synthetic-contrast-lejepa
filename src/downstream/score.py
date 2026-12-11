"""Score pooled patient predictions and compute shared paired bootstrap intervals."""

import argparse
import json
import nibabel as nib
import numpy as np
import torch
from dataclasses import dataclass
from downstream.bootstrap import BootstrapEvaluator, align_paired_records, classification_strata
from downstream.prediction_metrics import research_statistic
from functional.digest import sha256_file
from functional.evaluation.lesion_components import case_components
from functional.evaluation.metrics import dsc_nsd
from pathlib import Path

METRICS = {
    "classification": (("auroc_macro", "max"), ("balanced_accuracy", "max")),
    "regression": (("mae", "min"), ("correlation", "max")),
    "segmentation": (("dsc", "max"), ("lesion_f1", "max")),
}


@dataclass(frozen=True)
class ScoreTask:
    kind: str
    output: dict
    metric_name: str


def score_maps(prediction, reference, classes):
    pred, label = nib.load(prediction), nib.load(reference)
    if pred.shape != label.shape or not np.allclose(pred.affine, label.affine):
        raise ValueError("prediction and reference must share the declared evaluation grid")
    mask, truth = np.asanyarray(pred.dataobj), np.asanyarray(label.dataobj)
    if not (set(np.unique(mask)) | set(np.unique(truth))) <= set(range(classes)):
        raise ValueError("mask and label values must match the class vocabulary")
    spacing = nib.affines.voxel_sizes(label.affine).tolist()
    per_class = dsc_nsd(torch.as_tensor(mask)[None], torch.as_tensor(truth)[None], classes, spacing=spacing)
    return {
        "label": {"sha256": sha256_file(reference), "spacing": spacing},
        "per_class": {
            str(k): {metric: float(v) if np.isfinite(v) else None for metric, v in values.items()}
            for k, values in per_class.items()
        },
        "components": case_components(mask, truth, spacing),
    }


def read_predictions(path, cohort, kind, classes):
    doc = json.loads(path.read_text())
    rows = doc[cohort] if isinstance(doc, dict) else doc
    if kind == "segmentation":
        for row in rows:
            if "prediction_map" in row:
                row.update(score_maps(path.parent / row["prediction_map"], path.parent / row["label_map"], classes))
    return sorted(rows, key=lambda row: row["case_id"])


def bootstrap(rows, kind, classes, *, other=None, resamples=10000, seed=0):
    if not rows or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("supply one prediction per case")
    if other is not None:
        rows, other = align_paired_records(rows, other)
    subjects = [row["subject_id"] for row in rows]
    strata = None
    if kind == "classification":
        strata = classification_strata(subjects, [int(row["label"]) for row in rows])
    output = {"classes": classes, "representation": "multiclass_logits"}
    evaluator = BootstrapEvaluator(resamples=resamples, seed=seed, n_jobs=1)
    statistics = {name: research_statistic(rows, ScoreTask(kind, output, name)) for name, _ in METRICS[kind]}
    if other is None:
        return evaluator.evaluate_many(subjects, statistics, strata=strata)
    pairs = {
        name: (statistics[name], research_statistic(other, ScoreTask(kind, output, name)), mode)
        for name, mode in METRICS[kind]
    }
    return evaluator.paired_many(subjects, pairs, strata=strata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--kind", choices=METRICS, required=True)
    parser.add_argument("--classes", type=int, default=2)
    parser.add_argument("--cohort", default="in_domain")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = read_predictions(args.predictions, args.cohort, args.kind, args.classes)
    other = read_predictions(args.compare, args.cohort, args.kind, args.classes) if args.compare else None
    result, execution = bootstrap(rows, args.kind, args.classes, other=other, resamples=args.resamples, seed=args.seed)
    with args.output.open("x") as handle:
        json.dump({"metrics": result, "execution": execution}, handle, indent=2)
    print(f"Scored {len(rows)} cases with {args.resamples} shared patient draws")


if __name__ == "__main__":
    main()
