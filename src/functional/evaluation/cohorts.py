"""Explicit subject grouping and train-only capabilities for research fitting.

Everything here is structural: which roles a fold entry carries, that training, selection and graded
cohorts are subject-disjoint, that an ID out-of-fold rotation covers the registered cohort exactly
once. Which split a protocol admits, how many folds it has and how large its cohort must be are a
protocol's business, declared by a split authority (``functional.protocols``) and checked by it
after the structure has been validated. The generic ``declared`` authority judges nothing about names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functional.digest import sha256_file
from functional.evaluation.experiment_contract import digest, require
from pathlib import Path

_TRAIN_AUTHORITY = object()
_SELECTION_AUTHORITY = object()
PROTOCOLS = ("id_oof_concat", "ood_ensemble", "heldout_ensemble")

#: The generic case registry schema. The prior schema name is read as a legacy alias so existing
#: authorities need not be rewritten for a name; new registries carry the generic one.
CASE_REGISTRY_SCHEMA = "research-case-registry-v1"
LEGACY_CASE_REGISTRY_SCHEMAS = ("fomo26-case-registry-v1",)
CASE_REGISTRY_SCHEMAS = (CASE_REGISTRY_SCHEMA, *LEGACY_CASE_REGISTRY_SCHEMAS)

#: The fewest outer runs a rotation can have: one evaluates, one selects, at least one trains.
MIN_ROTATION_FOLDS = 3


OOD_COHORT_PREFIX = "ood:"


def is_ood_cohort(cohort) -> bool:
    return cohort == "ood" or str(cohort).startswith(OOD_COHORT_PREFIX)


def evaluation_protocol(config, *, cohort="development", protocol=None):
    selected = protocol or ("ood_ensemble" if is_ood_cohort(cohort) else config.get("protocol", "heldout_ensemble"))
    require(selected in PROTOCOLS, "unknown evaluation protocol")
    return selected


def declared_ood_cohorts(config) -> dict:
    """The task's external cohorts, ``{name: authority path}``. Absent or empty means none are declared."""
    declared = config.get("ood") or {}
    require(isinstance(declared, dict), "cohorts.ood is a mapping of cohort name to authority file, one entry per cohort")
    result = {}
    for name in sorted(declared):
        require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(name))), f"unsafe OOD cohort name {name!r}")
        require(bool(declared[name]), f"OOD cohort {name!r} names no authority file")
        result[str(name)] = str(declared[name])
    return result


def evaluation_roles(config) -> list:
    """Every evaluation one trained trajectory serves: the task's own protocol, then each declared OOD cohort.

    The same fitted models score all of them; nothing here trains or selects on an external case.
    """
    roles = [{"cohort": "development", "protocol": evaluation_protocol(config)}]
    for name in declared_ood_cohorts(config):
        roles.append({"cohort": f"{OOD_COHORT_PREFIX}{name}", "protocol": "ood_ensemble"})
    return roles


def reading_roles(config, task_id) -> list:
    """The evaluation roles of ``task_id`` at the reading ``config`` names, under ``checkpoints.ood_readings``.

    Absent, every reading serves every role, as ever. ``final``: the external cohorts are predicted and scored at the
    task's last declared reading only, the one its protocol reads them at. ``none``: they stay closed at every reading
    of the study. Which roles a reading computes, never how a role is scored: the key sits outside the protocol identity.
    """
    task = config["tasks"][task_id]
    roles = evaluation_roles(task["cohorts"])
    policy = (config.get("checkpoints") or {}).get("ood_readings")
    if policy is None:
        return roles
    require(policy in ("final", "none"), f"checkpoints.ood_readings is final or none, not {policy!r}")
    readings = task.get("milestone_readings")
    require(bool(readings), "checkpoints.ood_readings needs the task's declared milestone_readings")
    reading = config["checkpoints"].get("milestone_presentations")
    if policy == "final" and (reading is None or reading == readings[-1]):
        return roles
    return [role for role in roles if not is_ood_cohort(role["cohort"])]


def resolve_ood_cohort(config, cohort):
    """The (name, authority path) an OOD evaluation names. One declared cohort may be named implicitly."""
    declared = declared_ood_cohorts(config)
    require(declared, "ood_ensemble requires at least one declared cohorts.ood entry")
    if str(cohort).startswith(OOD_COHORT_PREFIX):
        name = str(cohort)[len(OOD_COHORT_PREFIX) :]
        require(name in declared, f"OOD cohort {name!r} is not declared under cohorts.ood ({sorted(declared)})")
        return name, declared[name]
    require(
        len(declared) == 1, f"several OOD cohorts are declared ({sorted(declared)}); name one as evaluation.cohort=ood:<name>"
    )
    return next(iter(declared.items()))


class DeclaredSplitAuthority:
    """The generic split authority: the configuration names the fold file, and the name is not judged."""

    name = "declared"

    def folds_path(self, config) -> Path:
        path = config.get("folds")
        require(bool(path), "cohorts.folds must name the fold file under the declared split authority")
        return Path(path).resolve()

    def check(self, authority) -> None:
        return None


def validate_rotation(folds, in_domain) -> dict:
    """The ID out-of-fold rotation, for any number of outer runs K >= MIN_ROTATION_FOLDS.

    Run k grades fold k, selects on fold (k+1) mod K and trains on the remaining K-2 folds; across
    the K runs every registered in-domain case is graded exactly once and a subject never spans two
    evaluation folds. Returns ``{case_id: evaluation fold}``. No split name enters here.
    """
    K = len(folds)
    require(K >= MIN_ROTATION_FOLDS, f"a rotation needs at least {MIN_ROTATION_FOLDS} outer runs, got {K}")
    expected = {c.case_id for c in in_domain}
    evaluated = [c.case_id for f in folds for c in f["outer_eval"]]
    require(len(evaluated) == len(set(evaluated)), "duplicate evaluation case across outer folds")
    require(set(evaluated) == expected, "the rotation must grade every registered in-domain case exactly once")
    case_folds = {c.case_id: k for k, f in enumerate(folds) for c in f["outer_eval"]}
    subjects = {}
    for c in in_domain:
        require(
            c.subject_id not in subjects or subjects[c.subject_id] == case_folds[c.case_id],
            "subject sessions span evaluation folds",
        )
        subjects[c.subject_id] = case_folds[c.case_id]
    for k, fold in enumerate(folds):
        selection = {c.case_id for c in folds[(k + 1) % K]["outer_eval"]}
        require({c.case_id for c in fold["val"]} == selection, f"selection must use outer fold (k+1) mod {K}")
        training = expected - selection - {c.case_id for c in fold["outer_eval"]}
        require({c.case_id for c in fold["train"]} == training, f"training must use the remaining {K - 2} folds")
    return case_folds


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    subject_id: str
    path: str
    payload: dict


class TrainingCohort:
    """Created only by a validated authority, or as a subset of its training subjects."""

    def __init__(self, cases, authority_digest, fold, *, _seal=None):
        require(_seal is _TRAIN_AUTHORITY, "training cohorts must come from a validated split authority")
        self.cases = tuple(cases)
        self.authority_digest = authority_digest
        self.fold = fold

    @property
    def case_ids(self):
        return tuple(case.case_id for case in self.cases)

    @property
    def receipt(self):
        return {
            "authority_digest": self.authority_digest,
            "fold": self.fold,
            "case_ids": list(self.case_ids),
            "subject_ids": sorted({c.subject_id for c in self.cases}),
        }

    def validate_rows(self, case_ids):
        require(tuple(case_ids) == self.case_ids, "fit rows do not match the authorized ordered training cohort")

    def subset(self, subject_ids):
        subjects = set(subject_ids)
        require(subjects and subjects <= {c.subject_id for c in self.cases}, "inner fit contains nontraining subjects")
        return TrainingCohort(
            [c for c in self.cases if c.subject_id in subjects], self.authority_digest, self.fold, _seal=_TRAIN_AUTHORITY
        )


class SelectionCohort:
    """Outer run k's selection fold -- the cohort that ranks its checkpoints -- sealed by the authority.

    It is the only cohort a post-hoc calibration for run k may be fitted on: every other run either
    trained on run k's graded fold or selects on it, so a fit anywhere else lets the graded labels reach
    the calibration parameter through model weights. A fit function that takes this type, and only this
    type, cannot be handed the graded fold by mistake.
    """

    def __init__(self, cases, authority_digest, fold, *, _seal=None):
        require(_seal is _SELECTION_AUTHORITY, "selection cohorts must come from a validated split authority")
        self.cases = tuple(cases)
        self.authority_digest = authority_digest
        self.fold = fold

    @property
    def case_ids(self):
        return tuple(case.case_id for case in self.cases)

    @property
    def receipt(self):
        return {
            "authority_digest": self.authority_digest,
            "fold": self.fold,
            "role": "val",
            "case_ids": list(self.case_ids),
            "subject_ids": sorted({c.subject_id for c in self.cases}),
        }

    def validate_rows(self, case_ids):
        require(tuple(case_ids) == self.case_ids, "fit rows do not match the authorized ordered selection cohort")


class CohortAuthority:
    """Subject exposure and case routing for canonical OOF or genuinely held-out ensembles."""

    def __init__(
        self,
        registry: dict,
        folds: list,
        evaluation: dict,
        *,
        base_dir=Path("."),
        protocol=None,
        split_id=None,
        split_authority=None,
    ):
        require(registry.get("schema_version") in CASE_REGISTRY_SCHEMAS, "unknown case registry schema")
        require(bool(registry.get("dataset_id")), "registry needs a dataset scope")
        require(isinstance(folds, list) and len(folds) > 0, "fold authority must be a nonempty list")
        self.dataset_id = str(registry["dataset_id"])
        self.registry_schema = str(registry["schema_version"])
        self.declared_folds = folds
        self.declared_evaluation = evaluation
        self.cases = {}
        paths = {}
        for row in registry["cases"]:
            case_id, subject_id = str(row["case_id"]), str(row["subject_id"])
            require(bool(case_id and subject_id), "explicit case and subject IDs are required")
            path = Path(row["path"])
            path = (Path(base_dir) / path).resolve() if not path.is_absolute() else path.resolve()
            require(case_id not in self.cases and str(path) not in paths, "duplicate case ID or case path")
            case = CaseSpec(case_id, f"{self.dataset_id}:{subject_id}", str(path), dict(row))
            self.cases[case_id] = case
            paths[str(path)] = case_id
        require(self.cases, "empty case registry")
        self._paths = paths
        self._base_dir = Path(base_dir)
        self.protocol = evaluation_protocol({}, cohort=evaluation.get("role"), protocol=protocol)
        # A ROTATION fold file carries the graded role in every entry. The ID out-of-fold protocol
        # requires one; an external (OOD) evaluation of the same trained runs reads the same file,
        # so rotation-ness is a property of the folds, not of the protocol. Which split it is, and
        # how many runs, is the split authority's judgement, made below.
        self.rotation = all(isinstance(fold, dict) and "outer_eval" in fold for fold in folds)
        require(
            self.protocol != "id_oof_concat" or self.rotation, "id_oof_concat needs a rotation: every entry carries outer_eval"
        )
        require(not self.rotation or bool(split_id), "a rotation authority must name its split")
        self.split_id = split_id
        self.folds = []
        for index, fold in enumerate(folds):
            roles = {"train", "val", "outer_eval"} if self.rotation else {"train", "val"}
            require(set(fold) == roles, f"fold {index} must declare exactly {sorted(roles)}")
            train, val = self.resolve_cases(fold["train"]), self.resolve_cases(fold["val"])
            self._disjoint(train, val, f"fold {index} training/selection")
            self.folds.append({"train": train, "val": val})
            if self.rotation:
                outer = self.resolve_cases(fold["outer_eval"])
                self._disjoint(train, outer, f"fold {index} training/evaluation")
                self._disjoint(val, outer, f"fold {index} selection/evaluation")
                self.folds[-1]["outer_eval"] = outer
        if self.rotation:
            self.in_domain = self.resolve_cases(registry.get("in_domain_case_ids", list(self.cases)))
            self.case_folds = validate_rotation(self.folds, self.in_domain)
        expected_role = {"id_oof_concat": "in_domain", "ood_ensemble": "ood", "heldout_ensemble": "development"}[self.protocol]
        require(evaluation.get("role") == expected_role, f"{self.protocol} requires {expected_role} evaluation authority")
        self.evaluation_role = evaluation["role"]
        self.cohort_name = None
        self.evaluation = self.resolve_cases(evaluation["case_ids"])
        if self.protocol == "id_oof_concat":
            require(self.evaluation == self.in_domain, "ID evaluation must include the complete in-domain cohort")
        forbidden_subjects = {f"{self.dataset_id}:{s}" for s in registry.get("protected_subject_ids", [])}
        for index, fold in enumerate(self.folds):
            for role in ("train", "val"):
                self._disjoint(fold[role], self.evaluation_for(index), f"{role}/evaluation exposure")
                require(not forbidden_subjects.intersection(c.subject_id for c in fold[role]), "protected fit subject")
        require(not forbidden_subjects.intersection(c.subject_id for c in self.evaluation), "protected evaluation subject")
        self.registry_digest = digest(registry)
        # Scoring labels are independently bound by evaluations, not network-forward identity.
        self.identity = digest(
            {
                "dataset": self.dataset_id,
                "cases": [(c.case_id, c.subject_id, c.path) for c in self.cases.values()],
                "folds": folds,
                "evaluation": evaluation,
            }
        )
        if self.rotation:
            # The same trained trajectories serve ID and external evaluation. Evaluation-only
            # registry rows/labels must not rename a training run or its checkpoint authority.
            self.identity = digest(
                {
                    "dataset": self.dataset_id,
                    "split_id": self.split_id,
                    "cases": [(c.case_id, c.subject_id, c.path) for c in self.in_domain],
                    "folds": [
                        {role: [c.case_id for c in f[role]] for role in ("train", "val", "outer_eval")} for f in self.folds
                    ],
                }
            )
        self.evaluation_identity = digest(
            {
                "authority": self.identity,
                "protocol": self.protocol,
                "cases": [(c.case_id, c.subject_id, c.path) for c in self.evaluation],
                "evaluation": evaluation,
            }
        )
        # The protocol's own invariants come last, over a structurally valid authority: the declared
        # in-domain authority requires its canonical split, five runs and the complete cohort.
        if split_authority is not None:
            split_authority.check(self)

    @property
    def canonical(self) -> bool:
        """Compatibility alias: an ID out-of-fold rotation authority."""
        return self.rotation

    def evaluation_for(self, fold):
        require(type(fold) is int and 0 <= fold < len(self.folds), "unknown evaluation fold")
        return self.folds[fold]["outer_eval"] if self.protocol == "id_oof_concat" else self.evaluation

    def assert_case_evaluable(self, fold, case):
        require(
            case.case_id in {c.case_id for c in self.evaluation_for(fold)},
            "cross-fold ID prediction or unknown evaluation case",
        )
        for role in ("train", "val"):
            self._disjoint(self.folds[fold][role], [case], f"case {case.case_id}/{role}")

    def validate_pool(self, rows):
        expected = [(c.case_id, c.subject_id) for c in self.evaluation]
        actual = [(r["case_id"], r["subject_id"]) for r in rows]
        require(len(actual) == len(set(c for c, _ in actual)), "duplicate evaluation case")
        require(actual == expected, "pooled evaluation case coverage/order mismatch")
        if self.protocol == "id_oof_concat":
            for row in rows:
                require(row.get("outer_fold") == self.case_folds[row["case_id"]], "cross-fold ID prediction")

    @staticmethod
    def _disjoint(a, b, where):
        shared = {c.subject_id for c in a} & {c.subject_id for c in b}
        require(not shared, f"subject leakage in {where}: {sorted(shared)}")

    def resolve_cases(self, values):
        require(isinstance(values, list) and len(values) > 0, "a cohort must contain cases")
        result = []
        for value in values:
            key = str(value)
            if key not in self.cases:
                path = Path(key)
                key = self._paths.get(str((self._base_dir / path).resolve()), "")
            require(key in self.cases, f"unknown case in split: {value}")
            result.append(self.cases[key])
        require(len(result) == len({c.case_id for c in result}), "duplicate case within split")
        return tuple(sorted(result, key=lambda c: c.case_id))

    def training(self, fold: int) -> TrainingCohort:
        require(type(fold) is int and 0 <= fold < len(self.folds), "unknown training fold")
        return TrainingCohort(self.folds[fold]["train"], self.identity, fold, _seal=_TRAIN_AUTHORITY)

    def selection(self, fold: int) -> SelectionCohort:
        """Run ``fold``'s selection cases (``val``): disjoint by construction from its training and graded cohorts."""
        require(type(fold) is int and 0 <= fold < len(self.folds), "unknown selection fold")
        cases = self.folds[fold]["val"]
        for case in cases:
            self.assert_case_selectable(fold, case)
        return SelectionCohort(cases, self.identity, fold, _seal=_SELECTION_AUTHORITY)

    def assert_case_selectable(self, fold, case):
        """A case run ``fold`` may fit a post-hoc transform on: in its ``val`` role, outside its train and graded roles."""
        require(case.case_id in {c.case_id for c in self.folds[fold]["val"]}, "case is not in the run's selection cohort")
        self._disjoint(self.folds[fold]["train"], [case], f"case {case.case_id}/train")
        self._disjoint(self.evaluation_for(fold), [case], f"case {case.case_id}/evaluation")

    def fit_identity(self, fold):
        """Training/selection input and label content, excluding development labels entirely."""

        def sidecars(case):
            paths = list(case.payload.get("input_sidecars", []))
            properties = Path(case.payload.get("properties_path", str(Path(case.path).with_suffix(".pkl"))))
            if "properties_path" in case.payload or properties.exists():
                paths.append(str(properties))
            return {str(Path(path).resolve()): sha256_file(path) for path in sorted(set(paths))}

        return digest(
            {
                role: [
                    {
                        "case_id": c.case_id,
                        "subject_id": c.subject_id,
                        "payload": c.payload,
                        "input_sha256": sha256_file(c.path),
                        "sidecar_sha256": sidecars(c),
                    }
                    for c in self.folds[fold][role]
                ]
                for role in ("train", "val")
            }
        )

    def exposure(self, fold: int) -> dict:
        return {
            "authority_digest": self.identity,
            "fold": fold,
            "training_subjects": sorted({c.subject_id for c in self.folds[fold]["train"]}),
            "selection_subjects": sorted({c.subject_id for c in self.folds[fold]["val"]}),
            "evaluation_subjects": sorted(
                {c.subject_id for c in (self.folds[fold]["outer_eval"] if self.rotation else self.evaluation)}
            ),
        }

    def assert_evaluable(self, exposure: dict) -> None:
        require(exposure.get("authority_digest") == self.identity, "member belongs to another cohort authority")
        fold = exposure.get("fold")
        evaluated = {c.subject_id for c in self.evaluation_for(fold)}
        for key in ("training_subjects", "selection_subjects"):
            require(key in exposure and not evaluated.intersection(exposure[key]), f"evaluation leakage through {key}")
            require(exposure[key] == self.exposure(fold)[key], f"member {key} differs from declared rotation")
