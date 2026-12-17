"""How several members become one prediction. One implementation, local and container alike.

Fold ensembling was already implemented, but the *combination rule* was inlined in two places --
``seg_ensemble`` and ``clsreg_ensemble`` -- with no shared definition and no way for a comparison to
name which rule it measured. Two rules that differ only in where the nonlinearity sits produce
different numbers, so "the ensemble" is not a thing until the rule is written down.

The rules, and what makes them different
----------------------------------------
* ``prob_mean`` averages after the softmax. Every member contributes a bounded vote, so a single
  wildly confident member cannot dominate.
* ``logit_mean`` averages before it. Confident members weigh more, which is what you want if
  confidence is calibrated and what you do not want if it is not.

These are not variants of one estimator; they are two estimators, and which is better is an
empirical question this module deliberately does not answer.

For regression, ``arithmetic_mean`` is the baseline. ``median`` and ``trimmed_mean`` are separate
candidate policies with their own identity, not robustness tweaks silently applied to the baseline:
a trimmed mean over five members discards 40% of the evidence, which is a decision, not a detail.

Cohorts
-------
``fold5_last`` and ``fold5_scientific_best`` are the two reference cohorts: folds 0-4, one checkpoint
each, equal weights, deterministic order. Naming them is what stops "the five-fold ensemble" from
meaning two different objects in two reports.

**Neither can be given a scientific verdict from standard OOF.** A subject in fold k's validation set
was trained on by the other four members, so a five-fold ensemble scored there is contaminated for
four members out of five. See ``oof_admissibility``; that guard refuses exactly this.
"""

from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from functional.evaluation.experiment_contract import require

SCHEMA_VERSION = "fomo26-aggregation-v1"


class EnsembleReducer:
    """Research reducer over raw C-first tensors; legacy functions below keep their semantics."""

    def __init__(self, kind, method=None, *, representation=None):
        self.kind = kind
        self.method = method or ("mean" if kind == "regression" else "logit_mean")
        self.representation = representation
        allowed = ("mean", "median") if kind == "regression" else ("logit_mean", "prob_mean")
        require(kind in ("classification", "regression", "segmentation"), "unsupported prediction kind")
        require(self.method in allowed, "reducer does not match task kind")

    def activate(self, raw):
        if self.kind == "regression":
            return raw
        if self.representation == "single_logit":
            require(raw.shape[0] == 1, "single-logit output must have exactly one channel")
            return torch.sigmoid(raw)
        require(raw.shape[0] >= 2, "softmax requires complete class logits")
        # Keep the class vector contiguous for every voxel. The kernel's reduction axis then
        # stays identical for full-volume inputs and differently sized cache chunks.
        rows = raw.reshape(raw.shape[0], -1).T.contiguous()
        return torch.softmax(rows, dim=-1).T.reshape(raw.shape)

    def reduce(self, outputs, weights=None, *, activate=True):
        outputs = iter(outputs)
        values = [] if self.method == "median" else None
        total, count, weight_sum, shape = None, 0, 0.0, None
        for index, output in enumerate(outputs):
            value = torch.as_tensor(output)
            require(value.is_floating_point() and bool(torch.isfinite(value).all()), "raw predictions must be finite floats")
            require(value.ndim > 0, "raw output needs a channel dimension")
            if shape is None:
                shape = value.shape
            require(value.shape == shape, "ensemble output shape mismatch")
            require(weights is None or index < len(weights), "member/weight count mismatch")
            weight = 1.0 if weights is None else float(weights[index])
            require(math.isfinite(weight) and weight >= 0, "invalid member weight")
            if self.method == "median":
                require(weights is None or all(w == weights[0] for w in weights), "median requires uniform weights")
                values.append(value)
            else:
                if self.method == "prob_mean":
                    value = self.activate(value)
                total = value * weight if total is None else total + value * weight
            count += 1
            weight_sum += weight
        require(count > 0 and weight_sum > 0, "empty or zero-weight ensemble")
        require(weights is None or len(weights) == count, "member/weight count mismatch")
        if values is not None:
            ordered = torch.stack(values).sort(dim=0).values
            return (ordered[(count - 1) // 2] + ordered[count // 2]) / 2
        result = total / weight_sum
        return self.activate(result) if activate and self.method == "logit_mean" else result


PROB_MEAN = "prob_mean"
LOGIT_MEAN = "logit_mean"
ARITHMETIC_MEAN = "arithmetic_mean"
MEDIAN = "median"
TRIMMED_MEAN = "trimmed_mean"

CLASSIFICATION_METHODS = (PROB_MEAN, LOGIT_MEAN)
SEGMENTATION_METHODS = (PROB_MEAN, LOGIT_MEAN)
REGRESSION_METHODS = (ARITHMETIC_MEAN, MEDIAN, TRIMMED_MEAN)

#: A trimmed mean drops the extreme member at each end, so it needs enough members left to mean
#: anything. Below this it is just "the middle three", and says so rather than silently degrading.
TRIMMED_MEAN_MIN_MEMBERS = 5

#: The two reference fold cohorts. Both are five folds, one checkpoint each, equal weights.
FOLD5_LAST = "fold5_last"
FOLD5_SCIENTIFIC_BEST = "fold5_scientific_best"
REFERENCE_COHORTS = {
    FOLD5_LAST: {"folds": (0, 1, 2, 3, 4), "checkpoint_role": "last", "weights": "equal"},
    FOLD5_SCIENTIFIC_BEST: {"folds": (0, 1, 2, 3, 4), "checkpoint_role": "scientific_best", "weights": "equal"},
}


class AggregationError(ValueError):
    """A combination that is not defined for these members."""


@dataclass(frozen=True)
class AggregationSpec:
    """What a record must carry so its aggregate can be reproduced exactly."""

    method: str
    n_members: int
    member_roles: tuple
    member_folds: tuple
    weights: tuple

    def as_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "method": self.method,
            "n_members": self.n_members,
            "member_roles": list(self.member_roles),
            "member_folds": list(self.member_folds),
            "weights": list(self.weights),
        }


def _stack(members) -> torch.Tensor:
    """[M, ...] from a sequence of member outputs, in the order given. Order is never sorted away."""
    tensors = [torch.as_tensor(member).float() for member in members]
    if not tensors:
        raise AggregationError("an aggregate over zero members is not defined")
    shapes = {tuple(tensor.shape) for tensor in tensors}
    if len(shapes) > 1:
        raise AggregationError(f"members disagree on shape: {sorted(shapes)}")
    return torch.stack(tensors, dim=0)


def _weights(n_members: int, weights=None) -> torch.Tensor:
    if weights is None:
        return torch.full((n_members,), 1.0 / n_members)
    tensor = torch.as_tensor(weights).float().reshape(-1)
    if tensor.numel() != n_members:
        raise AggregationError(f"{tensor.numel()} weight(s) for {n_members} member(s)")
    if bool((tensor < 0).any()) or float(tensor.sum()) <= 0:
        raise AggregationError("weights must be non-negative with a positive sum")
    return tensor / tensor.sum()


def prob_mean(member_logits, *, weights=None, dim=1) -> torch.Tensor:
    """Weighted mean of each member's softmax. Returns a probability simplex."""
    stacked = _stack(member_logits)
    probs = torch.softmax(stacked, dim=dim + 1)
    w = _weights(stacked.shape[0], weights).reshape(-1, *([1] * (probs.ndim - 1)))
    return (probs * w).sum(dim=0)


def logit_mean(member_logits, *, weights=None, dim=1) -> torch.Tensor:
    """Softmax of the weighted mean of the logits. Not the same estimator as ``prob_mean``."""
    stacked = _stack(member_logits)
    w = _weights(stacked.shape[0], weights).reshape(-1, *([1] * (stacked.ndim - 1)))
    return torch.softmax((stacked * w).sum(dim=0), dim=dim)


def arithmetic_mean(member_values, *, weights=None) -> torch.Tensor:
    stacked = _stack(member_values)
    w = _weights(stacked.shape[0], weights).reshape(-1, *([1] * (stacked.ndim - 1)))
    return (stacked * w).sum(dim=0)


def median(member_values) -> torch.Tensor:
    """Unweighted median. Weighting a median is a different estimator and is not offered here."""
    return _stack(member_values).median(dim=0).values


def trimmed_mean(member_values, *, trim: int = 1) -> torch.Tensor:
    """Drop ``trim`` members at each end, then average the rest. Unweighted, like the median."""
    stacked = _stack(member_values)
    n_members = stacked.shape[0]
    if n_members < TRIMMED_MEAN_MIN_MEMBERS:
        raise AggregationError(
            f"a trimmed mean needs at least {TRIMMED_MEAN_MIN_MEMBERS} members; got {n_members}. "
            "Below that it discards most of the evidence and is not the estimator its name suggests."
        )
    if 2 * trim >= n_members:
        raise AggregationError(f"trim={trim} would discard all {n_members} members")
    ordered, _ = stacked.sort(dim=0)
    return ordered[trim : n_members - trim].mean(dim=0)


CLASSIFICATION_FUNCTIONS = {PROB_MEAN: prob_mean, LOGIT_MEAN: logit_mean}
SEGMENTATION_FUNCTIONS = {PROB_MEAN: prob_mean, LOGIT_MEAN: logit_mean}
REGRESSION_FUNCTIONS = {ARITHMETIC_MEAN: arithmetic_mean, MEDIAN: median, TRIMMED_MEAN: trimmed_mean}


def aggregate(kind: str, method: str, members, *, weights=None, **kwargs) -> torch.Tensor:
    """One entry point, so the container and the local evaluator cannot use two different rules."""
    table = {"cls": CLASSIFICATION_FUNCTIONS, "seg": SEGMENTATION_FUNCTIONS, "reg": REGRESSION_FUNCTIONS}.get(kind)
    if table is None:
        raise AggregationError(f"unknown task kind {kind!r}")
    function = table.get(method)
    if function is None:
        if method == ENTROPY:
            if kind == "reg":
                raise AggregationError(
                    "entropy weighting does not apply to regression: entropy is a property of a "
                    "distribution over classes, and a scalar prediction has none. Weighting one this "
                    "way needs a predictive-distribution model this stack does not have."
                )
            raise AggregationError(
                "entropy weighting returns its own provenance and is called through "
                "aggregation.entropy_weighted_mean, not through aggregate(); it is an opt-in "
                "candidate policy and never the default."
            )
        raise AggregationError(f"{kind!r} has no aggregation method {method!r}; expected one of {sorted(table)}")
    if method in (MEDIAN, TRIMMED_MEAN):
        if weights is not None:
            raise AggregationError(f"{method!r} is unweighted; supplying weights would misdescribe the estimator")
        return function(members, **kwargs)
    return function(members, weights=weights, **kwargs)


#: Opt-in confidence weighting. A performance_candidate_v2 policy: available, never the default.
#:
#: ``w_i`` is proportional to ``1 - H_norm(p_i) + floor``, where ``H_norm`` is Shannon entropy over
#: the class axis divided by ``log(C)`` so it lands in [0, 1] regardless of class count. Equal
#: entropy therefore gives exactly equal weights, which is the property that makes this a
#: generalisation of the default rather than a different estimator wearing its name.
#:
#: What this does NOT claim: that a lower-entropy member is better calibrated, or more accurate. A
#: confidently wrong member has low entropy too. This is a weighting rule with a defined shape and
#: no evidence behind it; promoting it needs paired subject-level evidence like anything else.
#:
#: Never regression. Entropy is a property of a distribution over classes, and a scalar age
#: prediction has none -- weighting it this way would require a predictive-distribution model this
#: stack does not have, so ``reg`` refuses rather than inventing one.
ENTROPY = "entropy"
ENTROPY_SCHEMA_VERSION = "fomo26-entropy-weighting-v1"

#: Keeps the weights strictly positive, so a cohort of maximally uncertain members still sums to
#: something. Without it, C-way-uniform members would all weigh exactly zero and the total would be
#: zero -- a division that fails, rather than degrading to the equal weighting it should.
ENTROPY_WEIGHT_FLOOR = 1e-6


def normalized_entropy(probs: torch.Tensor, *, dim: int = 1) -> torch.Tensor:
    """Shannon entropy over ``dim``, divided by ``log(C)``. In [0, 1]; 0 is a one-hot member."""
    if probs.shape[dim] < 2:
        raise AggregationError("normalized entropy needs at least two classes")
    probs = probs.clamp_min(0)
    total = probs.sum(dim=dim, keepdim=True)
    probs = torch.where(total > 0, probs / total.clamp_min(torch.finfo(probs.dtype).tiny), probs)
    # clamp_min before log, never log(p + eps): the latter shifts every probability, so a one-hot
    # member would not read as exactly zero entropy.
    safe = probs.clamp_min(torch.finfo(probs.dtype).tiny)
    entropy = -(probs * safe.log()).sum(dim=dim)
    return entropy / math.log(probs.shape[dim])


def entropy_weights(member_logits, *, dim: int = 1, floor: float = ENTROPY_WEIGHT_FLOOR) -> torch.Tensor:
    """Deterministic per-member weights from confidence. Falls back to equal on any non-finite input.

    Takes LOGITS, like ``prob_mean``, so a caller cannot weight one representation and average
    another. ``dim`` is the class axis of a single member; ``_stack`` prepends the member axis, so
    inside the stacked tensor that axis is ``dim + 1``.

    The fallback is equal weighting, which is the identity of this policy rather than an arbitrary
    rescue: a cohort it cannot rank is a cohort it has nothing to say about.
    """
    stacked = _stack(member_logits)
    probs = torch.softmax(stacked, dim=dim + 1)
    per_element = normalized_entropy(probs, dim=dim + 1)
    entropies = per_element.reshape(per_element.shape[0], -1).mean(dim=1)
    equal = torch.full((stacked.shape[0],), 1.0 / stacked.shape[0], dtype=torch.float32)
    if not torch.isfinite(entropies).all():
        return equal
    raw = (1.0 - entropies).clamp_min(0.0) + float(floor)
    total = raw.sum()
    if not torch.isfinite(total) or total <= 0:
        return equal
    return (raw / total).to(torch.float32)


def entropy_weighted_mean(member_logits, *, dim: int = 1, floor: float = ENTROPY_WEIGHT_FLOOR):
    """``prob_mean`` under entropy weights, plus the provenance describing how they were made."""
    weights = entropy_weights(member_logits, dim=dim, floor=floor)
    value = prob_mean(member_logits, weights=weights, dim=dim)
    return value, {
        "weighting": ENTROPY,
        "weighting_schema_version": ENTROPY_SCHEMA_VERSION,
        "floor": float(floor),
        "class_dim": int(dim),
        "weights": [float(w) for w in weights],
        "promoted": False,
    }


def describe_cohort(name: str, members) -> AggregationSpec:
    """Bind a cohort name to the members it actually holds, refusing a silent mismatch."""
    cohort = REFERENCE_COHORTS.get(name)
    if cohort is None:
        raise AggregationError(f"unknown reference cohort {name!r}; expected one of {sorted(REFERENCE_COHORTS)}")
    folds = tuple(member.fold for member in members)
    roles = tuple(member.checkpoint_role for member in members)
    if tuple(sorted(int(fold) for fold in folds)) != cohort["folds"]:
        raise AggregationError(f"cohort {name!r} is folds {cohort['folds']}, but these members are folds {folds}")
    if set(roles) != {cohort["checkpoint_role"]}:
        raise AggregationError(
            f"cohort {name!r} is defined on checkpoint role {cohort['checkpoint_role']!r}, but these "
            f"members carry {sorted(set(roles))}. A mixture of roles is a different object."
        )
    return AggregationSpec(
        method="",
        n_members=len(members),
        member_roles=roles,
        member_folds=folds,
        weights=tuple(1.0 / len(members) for _ in members),
    )
