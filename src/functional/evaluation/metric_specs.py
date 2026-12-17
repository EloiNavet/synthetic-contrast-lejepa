"""What each research metric MEANS, declared once.

A metric is two different facts that used to live tangled together in whichever evaluator computed it:

* its **semantics** -- what it reads, how classes are averaged, how cases are reduced, when it is
  undefined, which training monitor selects checkpoints on it;
* its **implementation** -- which library call produces the number.

This module owns the first. ``downstream.prediction_metrics`` owns the offline implementation,
``functional.evaluation.metrics`` the per-case segmentation computation (MONAI),
``functional.evaluation.seg_reduction`` the segmentation reduction, and TorchMetrics in ``modules/``
the training producers. A backend change that parity tests prove equivalent does not change a spec;
a change to anything declared here is a new ``definition_version``.

Why a table and not a registry framework: there are ten metrics. A frozen dataclass per metric makes
"what does Task 1 AUROC mean" answerable by reading one entry, and gives every record a ``spec.identity``
to cite, which is all the authority needs to do.

Layer 0: imported by ``pipeline.run.validation_policy`` (which binds the research contract to the
training monitor) and by ``downstream.prediction_metrics``; it imports nothing first-party but the
digest helpers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functional.evaluation.experiment_contract import digest, require

SCHEMA_VERSION = "fomo26-metric-spec-v1"

#: The pinned selection-metric definitions checkpoint markers already carry. Unchanged by this module.
CLSREG_SELECTION_DEFINITION = "fomo26-clsreg-torchmetrics-v1"
SEG_SELECTION_DEFINITION = "fomo26-seg-reduction-v1"

#: Declared constants, not configuration. Changing one is a new metric definition.
ECE_BINS = 10
ECE_NORM = "l1"

#: The calibration metrics reported for every classification evaluation, calibrated or not.
CALIBRATION_METRICS = ("nll", "brier", "ece")

#: Metrics reported beside a task's own metric, each bootstrapped over the same sampling plan.
SECONDARY_METRICS = {
    "classification": ("f1", *CALIBRATION_METRICS),
    "regression": ("mae", "correlation"),
    "segmentation": ("dsc", "nsd"),
}

KINDS = ("classification", "regression", "segmentation")


@dataclass(frozen=True)
class MetricSpec:
    """The semantic definition of one research metric. See the module docstring."""

    name: str
    kind: str
    direction: str
    definition_version: str
    input: str
    averaging: str | None
    reduction: str
    undefined_when: str
    offline_backend: str
    parameters: tuple[tuple[str, object], ...] = ()
    kernel: str | None = None
    training_monitor: str | None = None
    selection_definition: str | None = None

    def __post_init__(self):
        require(self.kind in KINDS, f"unknown metric kind {self.kind!r}")
        require(self.direction in ("min", "max"), f"metric {self.name} needs a min/max direction")
        require(
            (self.training_monitor is None) == (self.selection_definition is None),
            f"metric {self.name} binds a training monitor and its selection definition together or not at all",
        )

    @property
    def identity(self) -> str:
        return digest({"schema_version": SCHEMA_VERSION, **asdict(self)})

    def parameter(self, key):
        values = dict(self.parameters)
        require(key in values, f"metric {self.name} declares no parameter {key!r}")
        return values[key]


def _spec(**fields) -> MetricSpec:
    return MetricSpec(**fields)


METRIC_SPECS: dict[tuple[str, str], MetricSpec] = {
    ("classification", "auroc"): _spec(
        name="auroc",
        kind="classification",
        direction="max",
        definition_version="fomo26-metric-auroc-binary-v1",
        input="positive_class_probability",
        averaging="binary_positive_class",
        reduction="pooled_cases_with_duplicates",
        undefined_when="any_declared_class_absent",
        offline_backend="sklearn.metrics.roc_auc_score",
        kernel="multiplicity_mann_whitney_v1",
        training_monitor="val/auroc_1",
        selection_definition=CLSREG_SELECTION_DEFINITION,
    ),
    ("classification", "auroc_macro"): _spec(
        name="auroc_macro",
        kind="classification",
        direction="max",
        definition_version="fomo26-metric-auroc-macro-ovr-v1",
        input="class_probabilities",
        averaging="macro_one_vs_rest_all_declared_classes",
        reduction="pooled_cases_with_duplicates",
        undefined_when="any_declared_class_absent",
        offline_backend="sklearn.metrics.roc_auc_score(multi_class='ovr', average='macro')",
        kernel="multiplicity_mann_whitney_macro_ovr_v1",
        training_monitor="val/auroc_macro",
        selection_definition=CLSREG_SELECTION_DEFINITION,
    ),
    ("classification", "f1"): _spec(
        name="f1",
        kind="classification",
        direction="max",
        definition_version="fomo26-metric-f1-macro-declared-classes-v1",
        input="decisions_argmax_or_single_logit_above_half",
        averaging="macro_all_declared_classes_absent_counts_zero",
        reduction="pooled_cases_with_duplicates",
        undefined_when="never",
        offline_backend="sklearn.metrics.f1_score(average='macro', zero_division=0)",
        kernel="multiplicity_weighted_confusion_f1_v1",
        training_monitor="val/f1_macro",
        selection_definition=CLSREG_SELECTION_DEFINITION,
    ),
    ("classification", "nll"): _spec(
        name="nll",
        kind="classification",
        direction="min",
        definition_version="fomo26-metric-nll-logits-v1",
        input="final_logits",
        averaging=None,
        reduction="mean_over_cases",
        undefined_when="never",
        offline_backend="scipy.special.logsumexp",
        parameters=(
            ("log", "natural"),
            ("dtype", "float64"),
            ("single_logit", "canonical_two_logit_zero_first"),
            ("clip", None),
        ),
        kernel="multiplicity_weighted_mean_v1",
    ),
    ("classification", "brier"): _spec(
        name="brier",
        kind="classification",
        direction="min",
        definition_version="fomo26-metric-brier-v1",
        input="class_probabilities",
        averaging="binary_positive_class_or_multiclass_sum",
        reduction="mean_over_cases",
        undefined_when="never",
        offline_backend="sklearn.metrics.brier_score_loss(scale_by_half='auto')",
        parameters=(("binary_range", "[0, 1]"), ("multiclass_range", "[0, 2]")),
        kernel="multiplicity_weighted_mean_v1",
    ),
    ("classification", "ece"): _spec(
        name="ece",
        kind="classification",
        direction="min",
        definition_version="fomo26-metric-ece-v1",
        input="class_probabilities",
        averaging="binary_positive_class_reliability_or_multiclass_top_label",
        reduction="binned_absolute_gap_weighted_by_bin_mass",
        undefined_when="never",
        offline_backend="torchmetrics.functional.classification.binary_calibration_error|multiclass_calibration_error",
        parameters=(("n_bins", ECE_BINS), ("binning", "uniform_left_closed_terminal_bucket_at_one"), ("norm", ECE_NORM)),
        kernel="multiplicity_binned_gap_v1",
    ),
    ("regression", "mae"): _spec(
        name="mae",
        kind="regression",
        direction="min",
        definition_version="fomo26-metric-mae-v1",
        input="scalar_prediction",
        averaging=None,
        reduction="mean_over_cases",
        undefined_when="never",
        offline_backend="sklearn.metrics.mean_absolute_error",
        kernel="multiplicity_weighted_mean_v1",
        training_monitor="val/MAE",
        selection_definition=CLSREG_SELECTION_DEFINITION,
    ),
    ("regression", "correlation"): _spec(
        name="correlation",
        kind="regression",
        direction="max",
        definition_version="fomo26-metric-pearson-v1",
        input="scalar_prediction",
        averaging=None,
        reduction="pooled_cases_with_duplicates",
        undefined_when="fewer_than_two_cases_or_constant_labels_or_predictions",
        offline_backend="numpy.corrcoef",
        kernel="multiplicity_weighted_pearson_v1",
        training_monitor="val/corr",
        selection_definition=CLSREG_SELECTION_DEFINITION,
    ),
    ("segmentation", "dsc"): _spec(
        name="dsc",
        kind="segmentation",
        direction="max",
        definition_version="fomo26-metric-dsc-foreground-v1",
        input="case_components",
        averaging="macro_foreground_classes_per_case",
        reduction="finite_case_foreground_mean_then_finite_case_mean",
        undefined_when="no_finite_case",
        offline_backend="monai.metrics.compute_dice+functional.evaluation.seg_reduction",
        kernel="multiplicity_finite_weighted_mean_v1",
        training_monitor="val/full_volume_dsc_fg_mean",
        selection_definition=SEG_SELECTION_DEFINITION,
    ),
    ("segmentation", "nsd"): _spec(
        name="nsd",
        kind="segmentation",
        direction="max",
        definition_version="fomo26-metric-nsd-foreground-v1",
        input="case_components",
        averaging="macro_foreground_classes_per_case",
        reduction="finite_case_foreground_mean_then_finite_case_mean",
        undefined_when="no_finite_case",
        offline_backend="monai.metrics.compute_surface_dice+functional.evaluation.seg_reduction",
        kernel="multiplicity_finite_weighted_mean_v1",
        training_monitor="val/full_volume_nsd_fg_mean",
        selection_definition=SEG_SELECTION_DEFINITION,
    ),
    # ----------------------------------------------------------------------------------------------- #
    # Secondary metrics a task may declare (``output.secondary_metrics``). None selects a checkpoint, so
    # none has a training monitor: the selection contract above is unchanged by them. They exist for
    # cohorts the declared-class metrics cannot describe -- an external cohort that lacks some classes,
    # a segmentation case whose reference is empty -- and each says how it treats that case.
    ("classification", "auroc_macro_present"): _spec(
        name="auroc_macro_present",
        kind="classification",
        direction="max",
        definition_version="research-metric-auroc-macro-present-classes-v1",
        input="class_probabilities",
        averaging="macro_one_vs_rest_over_classes_present_in_labels",
        reduction="pooled_cases_with_duplicates",
        undefined_when="fewer_than_two_classes_present",
        offline_backend="sklearn.metrics.roc_auc_score per present class (positives: that class, negatives: every other case)",
        parameters=(("score", "the class's own probability column"),),
    ),
    ("classification", "balanced_accuracy"): _spec(
        name="balanced_accuracy",
        kind="classification",
        direction="max",
        definition_version="research-metric-balanced-accuracy-present-classes-v1",
        input="decisions_argmax_or_single_logit_above_half",
        averaging="macro_recall_over_classes_present_in_labels",
        reduction="pooled_cases_with_duplicates",
        undefined_when="never",
        offline_backend="sklearn.metrics.balanced_accuracy_score",
    ),
    ("classification", "f1_macro_present"): _spec(
        name="f1_macro_present",
        kind="classification",
        direction="max",
        definition_version="research-metric-f1-macro-present-classes-v1",
        input="decisions_argmax_or_single_logit_above_half",
        averaging="macro_over_classes_present_in_labels",
        reduction="pooled_cases_with_duplicates",
        undefined_when="never",
        offline_backend="sklearn.metrics.f1_score(labels=present classes, average='macro', zero_division=0)",
    ),
    ("classification", "mcc"): _spec(
        name="mcc",
        kind="classification",
        direction="max",
        definition_version="research-metric-mcc-v1",
        input="decisions_argmax_or_single_logit_above_half",
        averaging="multiclass_rk_over_all_declared_classes",
        reduction="pooled_cases_with_duplicates",
        undefined_when="labels_hold_one_class_only",
        offline_backend="sklearn.metrics.matthews_corrcoef",
    ),
    ("regression", "rmse"): _spec(
        name="rmse",
        kind="regression",
        direction="min",
        definition_version="research-metric-rmse-v1",
        input="scalar_prediction",
        averaging=None,
        reduction="root_mean_squared_over_cases",
        undefined_when="never",
        offline_backend="numpy",
    ),
    ("regression", "bias"): _spec(
        name="bias",
        kind="regression",
        direction="min",
        definition_version="research-metric-signed-bias-v1",
        input="scalar_prediction",
        averaging=None,
        reduction="mean_over_cases_of_prediction_minus_label",
        undefined_when="never",
        offline_backend="numpy",
        parameters=(("direction_note", "reported signed; its absolute value is what 'min' ranks"),),
    ),
    ("segmentation", "dsc_empty_aware"): _spec(
        name="dsc_empty_aware",
        kind="segmentation",
        direction="max",
        definition_version="research-metric-dsc-empty-aware-v1",
        input="case_voxel_counts",
        averaging="foreground_union_per_case",
        reduction="mean_over_cases",
        undefined_when="never",
        offline_backend="numpy on case voxel counts",
        parameters=(("both_empty", 1.0), ("one_empty", 0.0)),
    ),
    ("segmentation", "abs_volume_difference_ml"): _spec(
        name="abs_volume_difference_ml",
        kind="segmentation",
        direction="min",
        definition_version="research-metric-absolute-volume-difference-v1",
        input="case_voxel_counts",
        averaging="foreground_union_per_case",
        reduction="mean_over_cases",
        undefined_when="never",
        offline_backend="numpy on case voxel counts and the evaluation grid's voxel volume",
    ),
    ("segmentation", "rel_volume_difference"): _spec(
        name="rel_volume_difference",
        kind="segmentation",
        direction="min",
        definition_version="research-metric-relative-volume-difference-v1",
        input="case_voxel_counts",
        averaging="foreground_union_per_case",
        reduction="mean_over_cases_with_a_nonempty_reference",
        undefined_when="no_case_with_a_nonempty_reference",
        offline_backend="numpy: |predicted - reference| / reference voxels",
        parameters=(("empty_reference", "left out: a relative difference to an empty reference has no value"),),
    ),
    ("segmentation", "lesion_f1"): _spec(
        name="lesion_f1",
        kind="segmentation",
        direction="max",
        definition_version="research-metric-lesion-f1-pooled-v1",
        input="case_component_counts",
        averaging="foreground_union_26_connected_components",
        reduction="pooled_counts_over_cases",
        undefined_when="no_reference_or_predicted_component_in_any_case",
        offline_backend="scipy.ndimage.label (26-connectivity); a component is matched when it overlaps the other mask",
    ),
    ("segmentation", "hd95"): _spec(
        name="hd95",
        kind="segmentation",
        direction="min",
        definition_version="research-metric-hd95-foreground-union-v1",
        input="case_distances",
        averaging="foreground_union_per_case",
        reduction="finite_case_mean",
        undefined_when="no_case_with_both_masks_nonempty",
        offline_backend="monai.metrics.compute_hausdorff_distance(percentile=95) in millimetres",
    ),
    ("classification", "auprc"): _spec(
        name="auprc",
        kind="classification",
        direction="max",
        definition_version="research-metric-auprc-binary-v1",
        input="positive_class_probability",
        averaging="binary_positive_class",
        reduction="pooled_cases_with_duplicates",
        undefined_when="positive_or_negative_class_absent",
        offline_backend="sklearn.metrics.average_precision_score",
        parameters=(
            ("positives", "the task's declared positive class; negatives: every other case"),
            ("curve", "step-wise sum of (R_n - R_n-1) * P_n over decreasing thresholds, no interpolation"),
            ("ties", "cases with equal scores form one threshold"),
        ),
    ),
    ("classification", "auprc_macro"): _spec(
        name="auprc_macro",
        kind="classification",
        direction="max",
        definition_version="research-metric-auprc-macro-declared-classes-v1",
        input="class_probabilities",
        averaging="macro_one_vs_rest_all_declared_classes",
        reduction="pooled_cases_with_duplicates",
        undefined_when="any_declared_class_absent",
        offline_backend="sklearn.metrics.average_precision_score per class (positives: the class, negatives: the rest)",
        parameters=(("score", "the class's own probability column"), ("curve", "as auprc")),
    ),
    ("classification", "auprc_macro_present"): _spec(
        name="auprc_macro_present",
        kind="classification",
        direction="max",
        definition_version="research-metric-auprc-macro-present-classes-v1",
        input="class_probabilities",
        averaging="macro_one_vs_rest_over_classes_present_in_labels",
        reduction="pooled_cases_with_duplicates",
        undefined_when="fewer_than_two_classes_present",
        offline_backend="sklearn.metrics.average_precision_score per present class",
        parameters=(("score", "the class's own probability column"), ("curve", "as auprc")),
    ),
    ("classification", "f1_class"): _spec(
        name="f1_class",
        kind="classification",
        direction="max",
        definition_version="research-metric-f1-one-class-v1",
        input="decisions_argmax_or_single_logit_above_half",
        averaging="one_declared_class_against_every_other_case",
        reduction="pooled_counts_with_duplicates",
        undefined_when="class_absent_from_labels_and_never_decided",
        offline_backend="numpy counts: 2TP / (2TP + FP + FN)",
        parameters=(
            ("argument", "the class index k, 0-based in the task's declared classes: name the metric f1_class:<k>"),
            ("absent_but_decided", "defined, 0: every decision of the class is a false positive"),
        ),
    ),
    ("classification", "auroc_pooled_vs_class"): _spec(
        name="auroc_pooled_vs_class",
        kind="classification",
        direction="max",
        definition_version="research-metric-auroc-pooled-vs-one-class-v1",
        input="class_probabilities",
        averaging="every_other_declared_class_pooled_positive_against_the_named_class",
        reduction="pooled_cases_with_duplicates",
        undefined_when="named_class_absent_or_no_other_class_present",
        offline_backend="sklearn.metrics.roc_auc_score(label != k, 1 - p_k)",
        parameters=(
            ("argument", "the class index k, 0-based in the task's declared classes: auroc_pooled_vs_class:<k>"),
            ("score", "the summed probability of every other class, 1 - p_k"),
            ("use", "a binary reading of a multiclass probe, e.g. FTD (any variant) against CN"),
        ),
    ),
    ("regression", "residual_slope"): _spec(
        name="residual_slope",
        kind="regression",
        direction="min",
        definition_version="research-metric-residual-slope-ols-v1",
        input="scalar_prediction",
        averaging=None,
        reduction="ols_slope_of_prediction_minus_label_on_label",
        undefined_when="fewer_than_two_distinct_labels",
        offline_backend="numpy: cov(label, residual) / var(label), population moments",
        parameters=(
            ("residual", "prediction minus label"),
            ("direction_note", "reported signed (per unit of the target); its absolute value is what 'min' ranks"),
        ),
    ),
}

#: Metrics whose name carries an argument, ``<base>:<argument>``, and what the argument is.
PARAMETERIZED_METRICS = {
    ("classification", "f1_class"): "class_index",
    ("classification", "auroc_pooled_vs_class"): "class_index",
}

#: Non-scalar reports a task may declare (``output.reports``). Not bootstrapped; computed on the rows a task's
#: statistics describe. Changing one is a new definition_version, as for a metric.
REPORT_SPECS = {
    ("classification", "confusion_matrix"): {
        "definition_version": "research-report-confusion-matrix-v1",
        "rows": "reference class index, 0-based in the declared classes",
        "columns": "decided class index: argmax of the class probabilities, or a single logit above one half",
        "cells": "pooled case counts, duplicates counted",
        "undefined_when": "never",
    },
}


def spec_for(kind: str, name: str) -> MetricSpec:
    """The one definition of ``name`` for a task of ``kind``. Anything undeclared is refused.

    A parameterized metric is named ``<base>:<argument>`` (``f1_class:3``); its definition is the base's.
    """
    base, separator, argument = str(name).partition(":")
    spec = METRIC_SPECS.get((kind, base))
    require(spec is not None, f"there is no metric {name!r} declared for {kind} tasks")
    if (kind, base) in PARAMETERIZED_METRICS:
        require(bool(separator) and argument.isdigit(), f"metric {base} is named {base}:<class index>, got {name!r}")
    else:
        require(not separator, f"metric {base} takes no argument, got {name!r}")
    return spec


def report_spec(kind: str, name: str) -> dict:
    """The definition of a declared non-scalar report, with its identity. Anything undeclared is refused."""
    spec = REPORT_SPECS.get((kind, name))
    require(spec is not None, f"there is no report {name!r} declared for {kind} tasks")
    return {"name": name, **spec, "identity": digest({"schema_version": SCHEMA_VERSION, "report": name, **spec})}


def research_selection_contract() -> dict[tuple[str, str], tuple[str, str, str]]:
    """``(kind, evaluation name) -> (training monitor, direction, selection definition)``.

    Only metrics a checkpoint can be selected on appear; calibration metrics have no training monitor.
    """
    return {
        key: (spec.training_monitor, spec.direction, spec.selection_definition)
        for key, spec in METRIC_SPECS.items()
        if spec.training_monitor is not None
    }
