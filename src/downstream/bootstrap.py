"""Paired subject bootstrap. Every metric is recomputed on the same sampled groups.

What is statistical here is fixed and does not depend on how the draws are executed: subjects (all
their cases together) are resampled with replacement, optionally within strata, from one PCG64 plan
generated up front; exactly ``resamples`` draws are made; a draw whose metric is undefined is kept and
marked invalid; paired A/B comparisons read the same draws and report B - A.

How the draws are EXECUTED is a separate, recorded choice (``backend``):

* ``serial`` walks the plan draw by draw through the metric's canonical implementation. It is the
  historical path and reproduces its distributions bit for bit.
* ``vectorized`` recomputes a metric for a block of draws at once from case *multiplicities* -- how
  many times each case appears in each draw -- through a kernel declared next to the metric. Grouped
  sessions need no special case: a case's multiplicity is its subject's. Kernels must agree with the
  canonical implementation within ``TOLERANCE_CONTRACT`` and be undefined in exactly the same draws.
* ``parallel`` runs the canonical implementation in worker processes over contiguous slices of the
  precomputed plan, so its values are the serial ones, in the serial order.
* ``auto`` uses ``vectorized`` whenever a kernel exists, and otherwise ``serial`` -- or ``parallel``
  when a short serial pilot projects a long run and more than one CPU is allocated.

Worker count is resolved from what this process is allocated, never from the node: an explicit
explicitly configured, then inferred from CPU affinity or CPU count. Pools
are reached through scikit-learn's public ``sklearn.utils.parallel`` interface. Kernels are BLAS-free
NumPy, so thread fan-out cannot oversubscribe a BLAS pool, and process workers keep joblib's documented
inner-thread cap.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from functional.evaluation.experiment_contract import require
from functools import cached_property

BACKENDS = ("auto", "serial", "vectorized", "parallel")

#: What a kernel promises relative to the canonical per-draw implementation. Each kernel records its own
#: numeric tolerance; the validity mask must match exactly.
TOLERANCE_CONTRACT = "vectorized kernels are undefined in exactly the serial draws and agree within their declared tolerance"

#: Temporaries a kernel may hold per block, used to size blocks from ``chunk_mib``.
KERNEL_TEMPORARIES = 6

#: Thread fan-out over kernel blocks only pays above this many (draw x case x statistic) cells.
THREAD_FANOUT_MIN_CELLS = 50_000_000

#: A process pool pays seconds of cold start (workers import the stack), so ``auto`` only uses one when
#: a serial pilot projects at least this long a run.
PARALLEL_MIN_PROJECTED_SECONDS = 20.0
PILOT_DRAWS = 64

PROCESS_INNER_THREADS = "joblib loky default: max(cpu_count // n_jobs, 1) threads per worker"

#: Draws serialised per SHA-256 update when streaming the plan digest.
DIGEST_BLOCK_DRAWS = 512


@dataclass(frozen=True)
class BootstrapPlan:
    subjects: tuple[str, ...]
    sampled_groups: np.ndarray
    seed: int
    stratified: bool

    @cached_property
    def identity(self):
        """The plan digest: ``experiment_contract.digest`` of subjects, indices, seed, RNG and stratification.

        Byte for byte the canonical JSON that ``digest`` hashes, but fed to SHA-256 in blocks of draws instead of
        being materialised. The index matrix is the largest thing an evaluation serialises -- 4.94 million
        integers for 494 subjects and 10,000 draws -- and building it as one Python list and one string was
        what dominated both the time and the peak memory of a vectorised bootstrap. Memoised per plan.
        """
        framing = json.dumps(
            {
                "value": {
                    "indices": None,
                    "rng": "PCG64",
                    "seed": self.seed,
                    "stratified": self.stratified,
                    "subjects": list(self.subjects),
                }
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        # "indices" is the first key in sorted order, and a quote inside a subject id would be escaped, so the first
        # occurrence is the placeholder.
        before, after = framing.split('"indices":null', 1)
        hasher = hashlib.sha256((before + '"indices":[').encode())
        for start in range(0, len(self.sampled_groups), DIGEST_BLOCK_DRAWS):
            block = self.sampled_groups[start : start + DIGEST_BLOCK_DRAWS].tolist()
            text = json.dumps(block, separators=(",", ":"))[1:-1]
            hasher.update(("," + text if start else text).encode())
        hasher.update(("]" + after).encode())
        return hasher.hexdigest()

    def rows(self, subject_ids, iteration, *, groups=None):
        if groups is None:
            values = np.asarray(subject_ids)
            groups = tuple(np.flatnonzero(values == subject) for subject in self.subjects)
        return np.concatenate([groups[int(index)] for index in self.sampled_groups[iteration]])


def make_plan(subject_ids, *, resamples=5000, seed=0, strata=None):
    require(type(resamples) is int and resamples > 0, "resamples must be a positive integer")
    require(type(seed) is int and seed >= 0, "bootstrap seed must be a nonnegative integer")
    require(len(subject_ids) > 0 and all(isinstance(s, str) and s for s in subject_ids), "subject IDs are required")
    subjects = tuple(sorted(set(subject_ids)))
    if strata is None:
        pools = [np.arange(len(subjects))]
    else:
        require(set(strata) == set(subjects), "strata must name every subject exactly once")
        labels = sorted(set(strata.values()), key=str)
        pools = [np.array([i for i, s in enumerate(subjects) if strata[s] == label]) for label in labels]
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = np.concatenate([rng.choice(pool, size=(resamples, len(pool)), replace=True) for pool in pools], axis=1)
    indices.setflags(write=False)
    return BootstrapPlan(subjects, indices, seed, strata is not None)


def classification_strata(subject_ids, labels):
    require(len(subject_ids) == len(labels), "labels do not align with subjects")
    result = {}
    for subject, label in zip(subject_ids, labels, strict=True):
        label = int(label)
        require(
            subject not in result or result[subject] == label,
            "mixed labels within a subject require explicit strata or unstratified bootstrap",
        )
        result[subject] = label
    return result


@dataclass(frozen=True)
class BootstrapStatistic:
    """A metric the evaluator can recompute on resampled cases.

    ``point`` is the canonical implementation over row indices. The point estimate always comes from it,
    and it is the only thing the serial and parallel backends call. ``kernel`` recomputes the metric for
    a block of draws from a ``(draws, cases)`` multiplicity matrix. It is optional; when present it must be
    undefined in exactly the draws where ``point`` is, and agree with it within ``kernel_tolerance``.
    """

    point: Callable
    kernel: Callable | None = None
    kernel_id: str | None = None
    kernel_tolerance: float | None = None

    def __post_init__(self):
        require(callable(self.point), "a bootstrap statistic needs a callable point implementation")
        require(
            self.kernel is None or (callable(self.kernel) and self.kernel_id and self.kernel_tolerance is not None),
            "a bootstrap kernel must be callable and declare its identity and tolerance",
        )


def as_statistic(metric) -> BootstrapStatistic:
    return metric if isinstance(metric, BootstrapStatistic) else BootstrapStatistic(point=metric)


def resolve_workers(requested="auto", *, affinity=None, cpu_count=None) -> dict:
    """How many CPUs this process may use, from what it is allocated rather than what the node has."""
    if affinity is None and hasattr(os, "sched_getaffinity"):
        affinity = len(os.sched_getaffinity(0))
    cpu_count = os.cpu_count() if cpu_count is None else cpu_count
    allowed = affinity or cpu_count or 1
    if requested == "auto":
        resolved, source = allowed, "sched_getaffinity" if affinity else ("os.cpu_count" if cpu_count else "default")
    else:
        require(type(requested) is int and requested >= 1, "bootstrap n_jobs must be 'auto' or a positive integer")
        require(
            requested <= allowed,
            f"bootstrap n_jobs={requested} exceeds the {allowed} CPU(s) allocated to this process; refusing to oversubscribe",
        )
        resolved, source = requested, "explicit"
    return {
        "requested": requested,
        "resolved": int(resolved),
        "source": source,
        "allowed": int(allowed),
        "sched_getaffinity": affinity,
        "os_cpu_count": cpu_count,
    }


def _case_subjects(plan, subject_ids):
    position = {subject: index for index, subject in enumerate(plan.subjects)}
    return np.fromiter((position[subject] for subject in subject_ids), dtype=np.int64, count=len(subject_ids))


def case_multiplicities(plan, case_subjects, start, stop):
    """``(stop - start, cases)`` float64: how often each case appears in each draw (its subject's count)."""
    draws = plan.sampled_groups[start:stop]
    width = len(plan.subjects)
    offsets = (np.arange(draws.shape[0], dtype=np.int64) * width)[:, None]
    counts = np.bincount((draws + offsets).ravel(), minlength=draws.shape[0] * width).reshape(draws.shape[0], width)
    return counts[:, case_subjects].astype(np.float64)


def _serial_values(metric, subject_ids, plan, start=0, stop=None):
    stop = len(plan.sampled_groups) if stop is None else stop
    subjects = np.asarray(subject_ids)
    groups = tuple(np.flatnonzero(subjects == subject) for subject in plan.subjects)
    values = np.empty(stop - start, dtype=np.float64)
    for offset, b in enumerate(range(start, stop)):
        values[offset] = float(metric(plan.rows(subject_ids, b, groups=groups)))
    return values


def _serial_slice(metric, subject_ids, subjects, sampled_groups):
    """Worker entry point: the serial loop over one contiguous slice of an already generated plan."""
    plan = BootstrapPlan(tuple(subjects), sampled_groups, 0, False)
    return _serial_values(metric, subject_ids, plan)


class BootstrapEvaluator:
    def __init__(
        self,
        *,
        resamples=5000,
        seed=0,
        confidence=0.95,
        invalid_policy="report_unavailable",
        backend="auto",
        n_jobs="auto",
        chunk_mib=64,
    ):
        require(0 < confidence < 1, "confidence must be in (0,1)")
        require(invalid_policy in ("report_unavailable", "exclude_undefined"), "unknown invalid bootstrap policy")
        require(backend in BACKENDS, f"unknown bootstrap backend {backend!r}; expected one of {BACKENDS}")
        require(
            n_jobs == "auto" or (type(n_jobs) is int and n_jobs >= 1), "bootstrap n_jobs must be 'auto' or a positive integer"
        )
        require(type(chunk_mib) in (int, float) and chunk_mib > 0, "bootstrap chunk_mib must be a positive number")
        self.resamples, self.seed, self.confidence, self.invalid_policy = resamples, seed, confidence, invalid_policy
        self.backend, self.n_jobs, self.chunk_mib = backend, n_jobs, chunk_mib

    def _summary(self, values, valid):
        count = int(valid.sum())
        available = count > 0 and (count == len(values) or self.invalid_policy == "exclude_undefined")
        ci = None
        if available:
            tail = (1 - self.confidence) / 2
            ci = np.quantile(values[valid], [tail, 1 - tail], method="linear").tolist()
        return {
            "requested": len(values),
            "valid": count,
            "invalid": len(values) - count,
            "ci": ci,
            "ci_status": "available" if available else "unavailable",
            "conditional_on_defined": available and count < len(values),
        }

    def _plan(self, subject_ids, strata, plan):
        plan = plan or make_plan(subject_ids, resamples=self.resamples, seed=self.seed, strata=strata)
        require(plan.subjects == tuple(sorted(set(subject_ids))), "bootstrap plan subject mismatch")
        require(len(plan.sampled_groups) == self.resamples and plan.seed == self.seed, "bootstrap plan RNG settings mismatch")
        return plan

    def _result(self, point, values, plan):
        valid = np.isfinite(values)
        return {
            # A secondary metric may be undefined on the full cohort; artifacts carry that as null, never NaN.
            "point": point if np.isfinite(point) else None,
            **self._summary(values, valid),
            "distribution": [float(v) if ok else None for v, ok in zip(values, valid, strict=True)],
            "validity": valid.tolist(),
            "invalid_reasons": {"undefined_metric": int((~valid).sum())},
            "sampling_plan_digest": plan.identity,
            "seed": plan.seed,
            "rng": "PCG64",
            "stratified": plan.stratified,
            "confidence": self.confidence,
            "invalid_policy": self.invalid_policy,
        }

    def _draw(self, subject_ids, plan, statistics):
        """Distribution values for every statistic over the whole plan, plus how they were executed."""
        workers = resolve_workers(self.n_jobs)
        total = len(plan.sampled_groups)
        values: list = [None] * len(statistics)
        decisions: list = [None] * len(statistics)
        execution = {
            "requested_backend": self.backend,
            "workers": workers,
            "tolerance_contract": None,
            "chunk_draws": None,
            "thread_fanout": False,
            "parallel_api": None,
            "process_inner_threads": None,
            "pilot": [],
        }
        vectorized = [
            index
            for index, statistic in enumerate(statistics)
            if self.backend in ("auto", "vectorized") and statistic.kernel is not None
        ]
        require(
            self.backend != "vectorized" or len(vectorized) == len(statistics),
            "backend=vectorized requires every statistic to declare a kernel",
        )
        require(
            self.backend != "parallel" or workers["resolved"] > 1,
            "backend=parallel needs more than one allocated CPU; use serial explicitly",
        )
        if vectorized:
            kernel_values = self._vectorized(subject_ids, plan, [statistics[i] for i in vectorized], workers, execution)
            for index, array in zip(vectorized, kernel_values, strict=True):
                decisions[index] = {
                    "backend": "vectorized",
                    "kernel": statistics[index].kernel_id,
                    "kernel_tolerance": statistics[index].kernel_tolerance,
                }
                values[index] = array
        for index, statistic in enumerate(statistics):
            if values[index] is not None:
                continue
            backend = self.backend
            prefix = np.empty(0, dtype=np.float64)
            if backend == "auto":
                pilot = min(PILOT_DRAWS, total)
                started = time.perf_counter()
                prefix = _serial_values(statistic.point, subject_ids, plan, 0, pilot)
                projected = (time.perf_counter() - started) / pilot * total
                backend = "parallel" if workers["resolved"] > 1 and projected >= PARALLEL_MIN_PROJECTED_SECONDS else "serial"
                execution["pilot"].append({"statistic": index, "draws": pilot, "projected_serial_seconds": projected})
            start = len(prefix)
            if backend == "parallel" and start < total:
                rest = self._parallel(statistic, subject_ids, plan, start, workers["resolved"], execution)
            else:
                rest = _serial_values(statistic.point, subject_ids, plan, start, total)
            values[index] = np.concatenate([prefix, rest])
            decisions[index] = {"backend": backend, "kernel": None, "kernel_tolerance": None}
        execution["statistics"] = decisions
        return values, execution

    def _vectorized(self, subject_ids, plan, statistics, workers, execution):
        total, cases = len(plan.sampled_groups), len(subject_ids)
        block = max(1, int(self.chunk_mib * 2**20 // (8 * cases * KERNEL_TEMPORARIES)))
        bounds = [(start, min(start + block, total)) for start in range(0, total, block)]
        case_subjects = _case_subjects(plan, subject_ids)

        def run(bound):
            multiplicities = case_multiplicities(plan, case_subjects, *bound)
            return [np.asarray(statistic.kernel(multiplicities), dtype=np.float64) for statistic in statistics]

        fanout = workers["resolved"] > 1 and len(bounds) > 1 and total * cases * len(statistics) >= THREAD_FANOUT_MIN_CELLS
        if fanout:
            from sklearn.utils.parallel import Parallel, delayed

            blocks = Parallel(n_jobs=min(workers["resolved"], len(bounds)), prefer="threads")(delayed(run)(b) for b in bounds)
            execution["parallel_api"] = "sklearn.utils.parallel.Parallel(prefer='threads')"
        else:
            blocks = [run(bound) for bound in bounds]
        execution.update(tolerance_contract=TOLERANCE_CONTRACT, chunk_draws=block, thread_fanout=fanout)
        return [np.concatenate([block_values[i] for block_values in blocks]) for i in range(len(statistics))]

    def _parallel(self, statistic, subject_ids, plan, start, n_jobs, execution):
        from sklearn.utils.parallel import Parallel, delayed

        slices = [s for s in np.array_split(np.arange(start, len(plan.sampled_groups)), n_jobs * 4) if len(s)]
        parts = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_serial_slice)(statistic.point, subject_ids, plan.subjects, plan.sampled_groups[s[0] : s[-1] + 1])
            for s in slices
        )
        execution["parallel_api"] = "sklearn.utils.parallel.Parallel(backend='loky')"
        execution["process_inner_threads"] = PROCESS_INNER_THREADS
        return np.concatenate(parts)

    def evaluate(self, subject_ids, metric, *, strata=None, plan=None):
        plan = self._plan(subject_ids, strata, plan)
        statistic = as_statistic(metric)
        point = float(statistic.point(np.arange(len(subject_ids))))
        require(np.isfinite(point), "primary point metric is undefined")
        (values,), execution = self._draw(subject_ids, plan, [statistic])
        return {**self._result(point, values, plan), "execution": execution}

    def evaluate_many(self, subject_ids, metrics, *, strata=None, plan=None, require_defined=()):
        """Several metrics over ONE plan and one traversal. Undefined points are allowed unless named."""
        plan = self._plan(subject_ids, strata, plan)
        names = list(metrics)
        statistics = [as_statistic(metrics[name]) for name in names]
        points = [float(statistic.point(np.arange(len(subject_ids)))) for statistic in statistics]
        for name, point in zip(names, points, strict=True):
            require(name not in require_defined or np.isfinite(point), f"point metric {name} is undefined")
        values, execution = self._draw(subject_ids, plan, statistics)
        results = {name: self._result(point, array, plan) for name, point, array in zip(names, points, values, strict=True)}
        return results, execution

    def _delta(self, a, b, mode, plan):
        av = np.array([np.nan if v is None else v for v in a["distribution"]])
        bv = np.array([np.nan if v is None else v for v in b["distribution"]])
        delta = bv - av
        valid = np.isfinite(delta)
        values = delta[valid]
        return {
            "a": a,
            "b": b,
            "observed_delta": None if a["point"] is None or b["point"] is None else b["point"] - a["point"],
            "delta_convention": "B-A",
            "delta": {
                **self._summary(delta, valid),
                "mean": float(values.mean()) if len(values) else None,
                "median": float(np.median(values)) if len(values) else None,
                "fraction_positive": float(np.mean(values > 0)) if len(values) else None,
                "fraction_improved": float(np.mean(values > 0 if mode == "max" else values < 0)) if len(values) else None,
                "distribution": [float(v) if ok else None for v, ok in zip(delta, valid, strict=True)],
                "validity": valid.tolist(),
            },
            "sampling_plan_digest": plan.identity,
            "metric_mode": mode,
        }

    def paired(self, subject_ids, metric_a, metric_b, *, mode, strata=None, plan=None):
        require(mode in ("min", "max"), "metric direction is required")
        plan = self._plan(subject_ids, strata, plan)
        statistic_a, statistic_b = as_statistic(metric_a), as_statistic(metric_b)
        point_a = float(statistic_a.point(np.arange(len(subject_ids))))
        require(np.isfinite(point_a), "primary point metric is undefined")
        point_b = float(statistic_b.point(np.arange(len(subject_ids))))
        require(np.isfinite(point_b), "primary point metric is undefined")
        (values_a, values_b), execution = self._draw(subject_ids, plan, [statistic_a, statistic_b])
        result = self._delta(self._result(point_a, values_a, plan), self._result(point_b, values_b, plan), mode, plan)
        return {**result, "execution": execution}

    def paired_many(self, subject_ids, pairs, *, strata=None, plan=None, require_defined=()):
        """``{name: (metric_a, metric_b, mode)}`` over ONE plan; every A and B shares the same draws."""
        plan = self._plan(subject_ids, strata, plan)
        names = list(pairs)
        for name in names:
            require(pairs[name][2] in ("min", "max"), f"metric direction is required for {name}")
        statistics = [as_statistic(pairs[name][side]) for name in names for side in (0, 1)]
        points = [float(statistic.point(np.arange(len(subject_ids)))) for statistic in statistics]
        for offset, name in enumerate(names):
            if name in require_defined:
                require(
                    np.isfinite(points[2 * offset]) and np.isfinite(points[2 * offset + 1]),
                    f"point metric {name} is undefined",
                )
        values, execution = self._draw(subject_ids, plan, statistics)
        results = {}
        for offset, name in enumerate(names):
            a = self._result(points[2 * offset], values[2 * offset], plan)
            b = self._result(points[2 * offset + 1], values[2 * offset + 1], plan)
            results[name] = self._delta(a, b, pairs[name][2], plan)
        return results, execution


def align_paired_records(a, b):
    """No implicit intersection; label and subject identity must match case by case."""

    def index(rows):
        result = {row["case_id"]: row for row in rows}
        require(len(result) == len(rows), "duplicate evaluation case")
        return result

    ai, bi = index(a), index(b)
    require(set(ai) == set(bi) and bool(ai), "paired evaluation case sets differ")
    ids = sorted(ai)
    for key in ids:
        for field in ("subject_id", "label"):
            require(ai[key].get(field) == bi[key].get(field), f"paired {field} mismatch for {key}")
    return [ai[k] for k in ids], [bi[k] for k in ids]
