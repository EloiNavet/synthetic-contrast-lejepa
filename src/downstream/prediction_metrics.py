"""Metrics and patient-level bootstrap kernels for pooled predictions."""

from __future__ import annotations

import math
import numpy as np
from dataclasses import replace
from downstream.bootstrap import BootstrapStatistic
from functional.evaluation.experiment_contract import ExperimentRefused, require
from functional.evaluation.metric_specs import spec_for
from functional.evaluation.seg_reduction import case_foreground_means, mean_finite

#: Agreement a kernel promises with the canonical implementation when the canonical backend is float64.
KERNEL_TOLERANCE = 1e-12
#: ... and when the canonical backend computes in float32 internally (TorchMetrics multiclass ECE).
FLOAT32_BACKEND_TOLERANCE = 1e-6


def research_metric(rows, task):
    """The task metric over explicitly aligned case rows, including bootstrap duplicates.

    What the metric means is ``metric_specs.spec_for(task.kind, task.metric_name)``; this function is its
    offline implementation, dispatched on the declared name so an undeclared metric cannot be computed.
    """
    require(bool(rows), "metric needs case rows")
    spec = spec_for(task.kind, task.metric_name)
    require(spec.name in _OFFLINE_METRICS, f"metric {spec.name} has no offline implementation")
    return _OFFLINE_METRICS[spec.name](rows, task)


def _case_foreground(row, name):
    per_class = {
        key: {metric: math.nan if value is None else value for metric, value in components.items()}
        for key, components in row["per_class"].items()
    }
    return case_foreground_means(per_class)[name]


def _segmentation_metric(rows, task):
    return mean_finite(_case_foreground(row, task.metric_name) for row in rows)


def _finite_inputs(rows):
    labels = np.asarray([row["label"] for row in rows])
    predictions = np.asarray([row["prediction"] for row in rows])
    require(np.isfinite(labels).all() and np.isfinite(predictions).all(), "metric inputs must be finite")
    return labels, predictions


def _mae(rows, task):
    from sklearn.metrics import mean_absolute_error

    labels, predictions = _finite_inputs(rows)
    return float(mean_absolute_error(labels.reshape(-1), predictions.reshape(-1)))


def _correlation(rows, task):
    labels, predictions = _finite_inputs(rows)
    x, y = labels.reshape(-1), predictions.reshape(-1)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def classification_inputs(rows, task):
    """Validated ``(labels, probabilities, representation, classes)`` for a classification metric."""
    labels, predictions = _finite_inputs(rows)
    representation = task.output["representation"]
    classes = 2 if representation == "single_logit" else int(task.output.get("classes", 2))
    require(labels.ndim == 1 and set(labels) <= set(range(classes)), "classification labels violate class contract")
    require(
        predictions.shape == (len(rows), 1 if representation == "single_logit" else classes),
        "classification probabilities violate output shape",
    )
    require(((predictions >= 0) & (predictions <= 1)).all(), "classification needs probabilities")
    if representation != "single_logit":
        require(np.allclose(predictions.sum(axis=1), 1, atol=1e-6), "class probabilities must sum to one")
    else:
        require(
            int(task.output.get("positive_class", 1)) == 1,
            "a single logit is read as class one, so its declared positive class must be 1",
        )
    return labels, predictions, representation, classes


def _auroc(rows, task):
    from sklearn.metrics import roc_auc_score

    labels, predictions, representation, classes = classification_inputs(rows, task)
    if set(labels.astype(int)) != set(range(classes)):
        return float("nan")
    if representation == "single_logit":
        scores = predictions.reshape(-1)
    elif classes == 2:
        scores = predictions[:, int(task.output.get("positive_class", 1))]
    else:
        require(task.metric_name == "auroc_macro", "multiclass AUROC must explicitly declare macro reduction")
        return float(roc_auc_score(labels, predictions, labels=list(range(classes)), multi_class="ovr", average="macro"))
    positive = int(task.output.get("positive_class", 1))
    return float(roc_auc_score(labels == positive, scores))


def _decisions(predictions, representation):
    return (predictions.reshape(-1) > 0.5).astype(int) if representation == "single_logit" else predictions.argmax(axis=1)


def _f1(rows, task):
    from sklearn.metrics import f1_score

    labels, predictions, representation, classes = classification_inputs(rows, task)
    decisions = _decisions(predictions, representation)
    return float(f1_score(labels, decisions, labels=list(range(classes)), average="macro", zero_division=0))


# --------------------------------------------------------------------------- calibration metrics


def final_logits(rows, task, probabilities=None):
    """Validated final pre-activation logits (float64); a single logit becomes the two-logit ``[0, z]``.

    A row's ``logits`` are the vector whose activation IS its prediction. NLL is defined on them rather than on
    probabilities, so a confident prediction keeps its exact log-likelihood instead of whatever survives float32
    activation and clipping. When ``probabilities`` are given, the two representations must agree.
    """
    require(all("logits" in row for row in rows), "NLL is defined on final logits, and these rows carry none")
    representation = task.output["representation"]
    width = 1 if representation == "single_logit" else int(task.output.get("classes", 2))
    logits = np.asarray([row["logits"] for row in rows], dtype=np.float64)
    require(logits.shape == (len(rows), width) and np.isfinite(logits).all(), "final logits violate the output contract")
    if representation == "single_logit":
        logits = np.concatenate([np.zeros((len(rows), 1)), logits], axis=1)
    if probabilities is not None:
        from scipy.special import softmax

        observed = np.asarray(probabilities, dtype=np.float64)
        if representation == "single_logit":
            observed = np.concatenate([1.0 - observed, observed], axis=1)
        require(np.allclose(softmax(logits, axis=1), observed, rtol=0, atol=1e-5), "row logits and probabilities disagree")
    return logits


def nll_contributions(rows, task):
    """Per-case negative log-likelihood (natural log) from final logits: ``logsumexp(z) - z[label]``."""
    from scipy.special import logsumexp

    labels, probabilities, _, _ = classification_inputs(rows, task)
    logits = final_logits(rows, task, probabilities)
    return logsumexp(logits, axis=1) - logits[np.arange(len(rows)), labels.astype(int)]


def _nll(rows, task):
    return float(np.mean(nll_contributions(rows, task)))


def _calibration_view(labels, probabilities, representation, classes, task):
    """``(convention, positive class, confidence, outcome)`` that Brier/ECE and the reliability table read.

    Binary tasks are calibrated on the probability of the positive class; multiclass tasks on the top label.
    """
    if representation == "single_logit" or classes == 2:
        positive = 1 if representation == "single_logit" else int(task.output.get("positive_class", 1))
        scores = probabilities.reshape(-1) if representation == "single_logit" else probabilities[:, positive]
        return "binary_positive_class", positive, scores, (labels == positive).astype(np.float64)
    confidence = probabilities.max(axis=1)
    return "multiclass_top_label", None, confidence, (probabilities.argmax(axis=1) == labels).astype(np.float64)


def brier_contributions(rows, task):
    labels, probabilities, representation, classes = classification_inputs(rows, task)
    convention, _, scores, outcome = _calibration_view(labels, probabilities, representation, classes, task)
    if convention == "binary_positive_class":
        return (scores - outcome) ** 2
    return ((probabilities - np.eye(classes)[labels.astype(int)]) ** 2).sum(axis=1)


def _brier(rows, task):
    from sklearn.metrics import brier_score_loss

    labels, probabilities, representation, classes = classification_inputs(rows, task)
    convention, positive, scores, _ = _calibration_view(labels, probabilities, representation, classes, task)
    if convention == "binary_positive_class":
        return float(brier_score_loss(labels.astype(int), scores, pos_label=positive, labels=[0, 1]))
    return float(brier_score_loss(labels.astype(int), probabilities, labels=list(range(classes))))


def _calibration_bins(confidence, n_bins, dtype):
    """Bin index per case exactly as TorchMetrics assigns it: ``bucketize(right=True) - 1`` on torch edges.

    The edges come from ``torch.linspace`` in the backend's own dtype because they are not bit-identical to
    NumPy's, and a confidence lying on an edge would otherwise change bins between the point and the bootstrap.
    """
    import torch

    edges = torch.linspace(0, 1, n_bins + 1, dtype=dtype)
    bins = torch.bucketize(torch.as_tensor(confidence, dtype=dtype), edges, right=True) - 1
    return bins.numpy(), edges.numpy()


def _ece_inputs(rows, task):
    """``(convention, positive, confidence, outcome, backend dtype)``; multiclass TorchMetrics works in float32."""
    import torch

    labels, probabilities, representation, classes = classification_inputs(rows, task)
    convention, positive, confidence, outcome = _calibration_view(labels, probabilities, representation, classes, task)
    if convention == "binary_positive_class":
        return convention, positive, confidence.astype(np.float64), outcome, torch.float64, labels, probabilities, classes
    return convention, positive, confidence.astype(np.float32), outcome, torch.float32, labels, probabilities, classes


def _ece(rows, task):
    import torch
    from torchmetrics.functional.classification import binary_calibration_error, multiclass_calibration_error

    spec = spec_for("classification", "ece")
    convention, _, confidence, outcome, _, labels, probabilities, classes = _ece_inputs(rows, task)
    n_bins, norm = spec.parameter("n_bins"), spec.parameter("norm")
    if convention == "binary_positive_class":
        value = binary_calibration_error(
            torch.as_tensor(confidence, dtype=torch.float64), torch.as_tensor(outcome).long(), n_bins=n_bins, norm=norm
        )
    else:
        value = multiclass_calibration_error(
            torch.as_tensor(probabilities, dtype=torch.float64),
            torch.as_tensor(labels.astype(int)),
            num_classes=classes,
            n_bins=n_bins,
            norm=norm,
        )
    return float(value)


def reliability_table(rows, task):
    """Per-bin reliability statistics under the ECE convention; ``sum(gap * count) / cases`` is the ECE."""
    spec = spec_for("classification", "ece")
    n_bins = spec.parameter("n_bins")
    convention, positive, confidence, outcome, dtype, _, _, _ = _ece_inputs(rows, task)
    bins, edges = _calibration_bins(confidence, n_bins, dtype)
    confidence = confidence.astype(np.float64)
    table = []
    for index in range(n_bins + 1):
        members = bins == index
        count = int(members.sum())
        if index == n_bins and count == 0:
            continue  # the terminal bucket holds confidence exactly 1.0 and exists only when that occurs
        mean_confidence = float(confidence[members].mean()) if count else None
        observed = float(outcome[members].mean()) if count else None
        table.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[min(index + 1, n_bins)]),
                "count": count,
                "mean_confidence": mean_confidence,
                "observed_frequency": observed,
                "absolute_gap": abs(observed - mean_confidence) if count else None,
            }
        )
    return {
        "convention": convention,
        "positive_class": positive,
        "n_bins": n_bins,
        "binning": spec.parameter("binning"),
        "definition": spec.identity,
        "cases": len(rows),
        "bins": table,
        "ece": float(sum(entry["absolute_gap"] * entry["count"] for entry in table if entry["count"]) / len(rows)),
    }


# --------------------------------------------------------------------------- declared secondary metrics
#
# Each is defined in ``metric_specs`` with how it treats an absent class or an empty mask. They are
# reported only when a task declares them (``output.secondary_metrics``); none selects a checkpoint.


def _present(labels) -> list[int]:
    return sorted({int(value) for value in np.asarray(labels).reshape(-1)})


def _class_scores(predictions, representation):
    if representation == "single_logit":
        positive = predictions.reshape(-1, 1)
        return np.concatenate([1.0 - positive, positive], axis=1)
    return predictions


def _auroc_macro_present(rows, task):
    from sklearn.metrics import roc_auc_score

    labels, predictions, representation, _ = classification_inputs(rows, task)
    labels = labels.astype(int)
    present = _present(labels)
    if len(present) < 2:
        return float("nan")
    scores = _class_scores(predictions, representation)
    return float(np.mean([roc_auc_score(labels == value, scores[:, value]) for value in present]))


def _balanced_accuracy(rows, task):
    from sklearn.metrics import balanced_accuracy_score

    labels, predictions, representation, _ = classification_inputs(rows, task)
    return float(balanced_accuracy_score(labels.astype(int), _decisions(predictions, representation)))


def _f1_macro_present(rows, task):
    from sklearn.metrics import f1_score

    labels, predictions, representation, _ = classification_inputs(rows, task)
    labels = labels.astype(int)
    decisions = _decisions(predictions, representation)
    return float(f1_score(labels, decisions, labels=_present(labels), average="macro", zero_division=0))


def _mcc(rows, task):
    from sklearn.metrics import matthews_corrcoef

    labels, predictions, representation, _ = classification_inputs(rows, task)
    labels = labels.astype(int)
    if len(_present(labels)) < 2:
        return float("nan")
    return float(matthews_corrcoef(labels, _decisions(predictions, representation)))


def _rmse(rows, task):
    labels, predictions = _finite_inputs(rows)
    return float(np.sqrt(np.mean((predictions.reshape(-1) - labels.reshape(-1)) ** 2)))


def _bias(rows, task):
    labels, predictions = _finite_inputs(rows)
    return float(np.mean(predictions.reshape(-1) - labels.reshape(-1)))


def _case_components(row):
    require("components" in row, "this metric needs per-case components: declare output.segmentation_components")
    return row["components"]


def _dsc_empty_aware(rows, task):
    values = []
    for row in rows:
        c = _case_components(row)
        if c["gt_voxels"] == 0 and c["pred_voxels"] == 0:
            values.append(1.0)
        elif c["gt_voxels"] == 0 or c["pred_voxels"] == 0:
            values.append(0.0)
        else:
            values.append(2.0 * c["intersection"] / (c["gt_voxels"] + c["pred_voxels"]))
    return float(np.mean(values))


def _abs_volume_difference_ml(rows, task):
    return float(np.mean([abs(c["pred_voxels"] - c["gt_voxels"]) * c["voxel_ml"] for c in map(_case_components, rows)]))


def _rel_volume_difference(rows, task):
    values = [
        abs(c["pred_voxels"] - c["gt_voxels"]) / c["gt_voxels"] for c in map(_case_components, rows) if c["gt_voxels"] > 0
    ]
    return float(np.mean(values)) if values else float("nan")


def _lesion_f1(rows, task):
    components = [_case_components(row) for row in rows]
    reference = sum(c["gt_lesions"] for c in components)
    predicted = sum(c["pred_lesions"] for c in components)
    if reference == 0 and predicted == 0:
        return float("nan")
    recall = sum(c["gt_lesions_detected"] for c in components) / reference if reference else 0.0
    precision = sum(c["pred_lesions_matched"] for c in components) / predicted if predicted else 0.0
    return 0.0 if precision + recall == 0 else float(2.0 * precision * recall / (precision + recall))


def _hd95(rows, task):
    return mean_finite(math.nan if c.get("hd95_mm") is None else float(c["hd95_mm"]) for c in map(_case_components, rows))


def _average_precision(positives, scores) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(positives, scores))


def _auprc(rows, task):
    labels, predictions, representation, classes = classification_inputs(rows, task)
    require(classes == 2, "auprc is the binary positive-class AUPRC; a multiclass task declares auprc_macro")
    labels = labels.astype(int)
    positive = int(task.output.get("positive_class", 1))
    if len(_present(labels)) < 2:
        return float("nan")
    scores = predictions.reshape(-1) if representation == "single_logit" else predictions[:, positive]
    return _average_precision(labels == positive, scores)


def _auprc_macro(rows, task):
    labels, predictions, representation, classes = classification_inputs(rows, task)
    labels = labels.astype(int)
    if _present(labels) != list(range(classes)):
        return float("nan")
    scores = _class_scores(predictions, representation)
    return float(np.mean([_average_precision(labels == value, scores[:, value]) for value in range(classes)]))


def _auprc_macro_present(rows, task):
    labels, predictions, representation, _ = classification_inputs(rows, task)
    labels = labels.astype(int)
    present = _present(labels)
    if len(present) < 2:
        return float("nan")
    scores = _class_scores(predictions, representation)
    return float(np.mean([_average_precision(labels == value, scores[:, value]) for value in present]))


def _f1_class(rows, task):
    labels, predictions, representation, classes = classification_inputs(rows, task)
    k = int(task.metric_name.partition(":")[2])
    require(0 <= k < classes, f"f1_class:{k} names no declared class of a {classes}-class task")
    labels, decisions = labels.astype(int), _decisions(predictions, representation)
    tp = int(np.sum((decisions == k) & (labels == k)))
    fp = int(np.sum((decisions == k) & (labels != k)))
    fn = int(np.sum((decisions != k) & (labels == k)))
    return float("nan") if 2 * tp + fp + fn == 0 else 2.0 * tp / (2 * tp + fp + fn)


def _auroc_pooled_vs_class(rows, task):
    from sklearn.metrics import roc_auc_score

    labels, predictions, representation, classes = classification_inputs(rows, task)
    k = int(task.metric_name.partition(":")[2])
    require(0 <= k < classes, f"auroc_pooled_vs_class:{k} names no declared class of a {classes}-class task")
    labels = labels.astype(int)
    others = labels != k
    if others.all() or not others.any():
        return float("nan")
    return float(roc_auc_score(others, 1.0 - _class_scores(predictions, representation)[:, k]))


def _residual_slope(rows, task):
    labels, predictions = _finite_inputs(rows)
    target = labels.reshape(-1).astype(np.float64)
    residual = predictions.reshape(-1).astype(np.float64) - target
    if np.unique(target).size < 2:
        return float("nan")
    centred = target - target.mean()
    return float((centred * (residual - residual.mean())).sum() / (centred**2).sum())


def confusion_matrix(rows, task) -> dict:
    """Pooled counts, reference class by decided class, over the declared classes (``report_spec`` defines it)."""
    from functional.evaluation.metric_specs import report_spec

    labels, predictions, representation, classes = classification_inputs(rows, task)
    decisions = _decisions(predictions, representation)
    counts = np.zeros((classes, classes), dtype=np.int64)
    for reference, decided in zip(labels.astype(int), decisions, strict=True):
        counts[reference, decided] += 1
    return {"spec": report_spec(task.kind, "confusion_matrix"), "classes": list(range(classes)), "counts": counts.tolist()}


def task_reports(rows, task) -> dict | None:
    """The reports a task declares (``output.reports``), or ``None`` when it declares none."""
    names = task.output.get("reports") or ()
    if not names:
        return None
    builders = {"confusion_matrix": confusion_matrix}
    out = {}
    for name in names:
        require(name in builders, f"report {name!r} has no implementation")
        out[name] = builders[name](rows, task)
    return out


_OFFLINE_METRICS = {
    "auprc": _auprc,
    "auprc_macro": _auprc_macro,
    "auprc_macro_present": _auprc_macro_present,
    "f1_class": _f1_class,
    "auroc_pooled_vs_class": _auroc_pooled_vs_class,
    "residual_slope": _residual_slope,
    "auroc_macro_present": _auroc_macro_present,
    "balanced_accuracy": _balanced_accuracy,
    "f1_macro_present": _f1_macro_present,
    "mcc": _mcc,
    "rmse": _rmse,
    "bias": _bias,
    "dsc_empty_aware": _dsc_empty_aware,
    "abs_volume_difference_ml": _abs_volume_difference_ml,
    "rel_volume_difference": _rel_volume_difference,
    "lesion_f1": _lesion_f1,
    "hd95": _hd95,
    "auroc": _auroc,
    "auroc_macro": _auroc,
    "f1": _f1,
    "nll": _nll,
    "brier": _brier,
    "ece": _ece,
    "mae": _mae,
    "correlation": _correlation,
    "dsc": _segmentation_metric,
    "nsd": _segmentation_metric,
}


# --------------------------------------------------------------------------- bootstrap statistics
#
# Every kernel below recomputes one declared metric for a block of bootstrap draws from a
# ``(draws, cases)`` matrix of case multiplicities. Duplicated cases are integer weights, which is exactly
# what resampling with replacement means, so a kernel is the metric evaluated with those weights. The
# kernels use elementwise NumPy, ``add.reduce``, ``reduceat``, ``cumsum`` and ``argsort`` only -- no BLAS --
# so their results do not depend on block size or threads. Each is parity-tested against the canonical
# implementation above (see tests/test_bootstrap_backends.py).


class RowsMetric:
    """Picklable canonical per-draw metric: ``research_metric`` on the selected rows."""

    def __init__(self, rows, task):
        self.rows, self.task = list(rows), task

    def __call__(self, ids):
        return research_metric([self.rows[int(i)] for i in ids], self.task)


class WeightedMeanKernel:
    def __init__(self, contributions):
        self.contributions = np.asarray(contributions, dtype=np.float64)

    def __call__(self, multiplicities):
        return (multiplicities * self.contributions).sum(axis=1) / multiplicities.sum(axis=1)


class FiniteMeanKernel:
    """Mean over the finite per-case values present in a draw; undefined when none is finite."""

    def __init__(self, values):
        values = np.asarray(values, dtype=np.float64)
        self.finite = np.isfinite(values).astype(np.float64)
        self.values = np.where(self.finite > 0, values, 0.0)

    def __call__(self, multiplicities):
        count = (multiplicities * self.finite).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = (multiplicities * self.values).sum(axis=1) / count
        mean[count == 0] = np.nan
        return mean


class MannWhitneyAurocKernel:
    """AUROC as the Mann-Whitney statistic, ties counted one half, from case multiplicities."""

    def __init__(self, scores, positive):
        scores = np.asarray(scores, dtype=np.float64)
        self.order = np.argsort(scores, kind="stable")
        ordered = scores[self.order]
        self.starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        self.positive = np.asarray(positive, dtype=bool)[self.order].astype(np.float64)
        self.negative = 1.0 - self.positive

    def __call__(self, multiplicities):
        ordered = multiplicities[:, self.order]
        positives = np.add.reduceat(ordered * self.positive, self.starts, axis=1)
        negatives = np.add.reduceat(ordered * self.negative, self.starts, axis=1)
        below = np.cumsum(negatives, axis=1) - negatives
        statistic = (positives * (below + 0.5 * negatives)).sum(axis=1)
        n_positive, n_negative = positives.sum(axis=1), negatives.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            auroc = statistic / (n_positive * n_negative)
        auroc[(n_positive == 0) | (n_negative == 0)] = np.nan
        return auroc


class MacroOvrAurocKernel:
    """Macro one-vs-rest AUROC; undefined when any declared class is absent from the draw."""

    def __init__(self, labels, probabilities, classes):
        self.per_class = [MannWhitneyAurocKernel(probabilities[:, c], labels == c) for c in range(classes)]

    def __call__(self, multiplicities):
        values = np.stack([kernel(multiplicities) for kernel in self.per_class])
        return values.mean(axis=0)


class MacroF1Kernel:
    """Macro F1 over every declared class from weighted confusion counts; an empty class scores 0."""

    def __init__(self, labels, decisions, classes):
        self.masks = [
            (
                ((labels == c) & (decisions == c)).astype(np.float64),
                ((labels != c) & (decisions == c)).astype(np.float64),
                ((labels == c) & (decisions != c)).astype(np.float64),
            )
            for c in range(classes)
        ]

    def __call__(self, multiplicities):
        total = np.zeros(multiplicities.shape[0], dtype=np.float64)
        for true_positive, false_positive, false_negative in self.masks:
            tp = (multiplicities * true_positive).sum(axis=1)
            fp = (multiplicities * false_positive).sum(axis=1)
            fn = (multiplicities * false_negative).sum(axis=1)
            denominator = 2.0 * tp + fp + fn
            total += np.where(denominator > 0, 2.0 * tp / np.where(denominator > 0, denominator, 1.0), 0.0)
        return total / len(self.masks)


class PearsonKernel:
    """Pearson r with multiplicities; undefined for fewer than two rows or a constant variable."""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def __call__(self, multiplicities):
        weight = multiplicities.sum(axis=1)
        mean_x = (multiplicities * self.x).sum(axis=1) / weight
        mean_y = (multiplicities * self.y).sum(axis=1) / weight
        dx, dy = self.x - mean_x[:, None], self.y - mean_y[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = (multiplicities * dx * dy).sum(axis=1) / np.sqrt(
                (multiplicities * dx * dx).sum(axis=1) * (multiplicities * dy * dy).sum(axis=1)
            )
        r = np.clip(r, -1.0, 1.0)
        present = multiplicities > 0
        constant = np.zeros(len(r), dtype=bool)
        for values in (self.x, self.y):
            constant |= np.where(present, values, -np.inf).max(axis=1) == np.where(present, values, np.inf).min(axis=1)
        r[constant | (weight < 2)] = np.nan
        return r


def _auroc_kernel(rows, task):
    labels, predictions, representation, classes = classification_inputs(rows, task)
    if representation == "single_logit":
        return MannWhitneyAurocKernel(predictions.reshape(-1), labels == 1)
    if classes == 2:
        positive = int(task.output.get("positive_class", 1))
        return MannWhitneyAurocKernel(predictions[:, positive], labels == positive)
    require(task.metric_name == "auroc_macro", "multiclass AUROC must explicitly declare macro reduction")
    return MacroOvrAurocKernel(labels, predictions, classes)


def _f1_kernel(rows, task):
    labels, predictions, representation, classes = classification_inputs(rows, task)
    return MacroF1Kernel(labels.astype(int), _decisions(predictions, representation), classes)


def _mae_kernel(rows, task):
    labels, predictions = _finite_inputs(rows)
    return WeightedMeanKernel(np.abs(predictions.reshape(-1) - labels.reshape(-1)))


def _correlation_kernel(rows, task):
    labels, predictions = _finite_inputs(rows)
    return PearsonKernel(labels.reshape(-1), predictions.reshape(-1))


def _segmentation_kernel(rows, task):
    return FiniteMeanKernel([_case_foreground(row, task.metric_name) for row in rows])


class BinnedGapKernel:
    """ECE with multiplicities: ``sum over bins |sum (outcome - confidence)| / cases``, the TorchMetrics l1 ECE."""

    def __init__(self, confidence, outcome, bins):
        gap = np.asarray(outcome, dtype=np.float64) - np.asarray(confidence, dtype=np.float64)
        self.groups = [(np.flatnonzero(bins == index), gap[bins == index]) for index in np.unique(bins)]

    def __call__(self, multiplicities):
        total = np.zeros(multiplicities.shape[0], dtype=np.float64)
        for members, gap in self.groups:
            total += np.abs((multiplicities[:, members] * gap).sum(axis=1))
        return total / multiplicities.sum(axis=1)


def _ece_kernel(rows, task):
    n_bins = spec_for("classification", "ece").parameter("n_bins")
    convention, _, confidence, outcome, dtype, _, _, _ = _ece_inputs(rows, task)
    bins, _ = _calibration_bins(confidence, n_bins, dtype)
    tolerance = KERNEL_TOLERANCE if convention == "binary_positive_class" else FLOAT32_BACKEND_TOLERANCE
    return BinnedGapKernel(confidence.astype(np.float64), outcome, bins), tolerance


def _exact(builder):
    return lambda rows, task: (builder(rows, task), KERNEL_TOLERANCE)


#: metric name -> builder returning ``(kernel, tolerance against the canonical implementation)``
_KERNELS = {
    "auroc": _exact(_auroc_kernel),
    "auroc_macro": _exact(_auroc_kernel),
    "f1": _exact(_f1_kernel),
    "nll": _exact(lambda rows, task: WeightedMeanKernel(nll_contributions(rows, task))),
    "brier": _exact(lambda rows, task: WeightedMeanKernel(brier_contributions(rows, task))),
    "ece": _ece_kernel,
    "mae": _exact(_mae_kernel),
    "correlation": _exact(_correlation_kernel),
    "dsc": _exact(_segmentation_kernel),
    "nsd": _exact(_segmentation_kernel),
}


def research_statistic(rows, task, name=None):
    """One declared research metric as a bootstrap statistic: canonical point path plus vectorised kernel.

    ``name`` selects a secondary metric of the same task; by default the task's own metric. When the rows
    violate the metric's input contract no kernel is built, and the canonical path raises the contract's own
    error as soon as the evaluator computes the point estimate.
    """
    metric_task = task if name is None else replace(task, metric_name=name)
    spec = spec_for(metric_task.kind, metric_task.metric_name)
    rows = list(rows)
    kernel, tolerance = None, None
    if spec.name in _KERNELS:
        try:
            kernel, tolerance = _KERNELS[spec.name](rows, metric_task)
        except ExperimentRefused:
            kernel, tolerance = None, None
    return BootstrapStatistic(
        point=RowsMetric(rows, metric_task),
        kernel=kernel,
        kernel_id=spec.kernel if kernel is not None else None,
        kernel_tolerance=tolerance,
    )
