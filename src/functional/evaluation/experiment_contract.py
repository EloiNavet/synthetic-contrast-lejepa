"""Strict research identities. An initialization belongs to an arm, never an axis.

A *study* compares arms through one downstream protocol. An *arm* is one initialization of the
downstream network -- from scratch, or from one pretrained checkpoint read through one source --
and every training run of the arm binds that initialization into its identity. Nothing below
lets two initializations share an arm, and nothing lets a scratch arm carry a fake checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from functional.digest import canonical_sha256, sha256_file
from pathlib import Path
from typing import Any

SCHEMA = "fomo26-downstream-experiment-v2"

INITIALIZATION_MODES = ("scratch", "pretrained")
PRETRAINED_SOURCES = ("online", "ema")


class ExperimentRefused(ValueError):
    """An incomplete or contradictory scientific contract."""


def digest(value: Any) -> str:
    # Reject NaN/Infinity before using the repository's canonical digest implementation.
    json.dumps(value, allow_nan=False)
    return canonical_sha256({"value": value}, digest_field="sha256")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ExperimentRefused(message)


def identifier(value: str) -> str:
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(value))), f"unsafe identifier: {value!r}")
    require(len(str(value)) <= 100, "identifier exceeds filesystem-safe length")
    return str(value)


def atomic_write_bytes(path: str | Path, data: bytes, *, replace: bool = False) -> None:
    """Durable publication: the name holds either nothing or the complete bytes, never a torn file.

    Without ``replace`` the name is claimed exclusively (``os.link``), so an immutable artifact is
    never overwritten and a competing writer gets ``FileExistsError``. With it, the name is replaced
    atomically. The file and its directory entry are both fsynced.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)  # atomic exclusive publication, including competing writers
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: str | Path, value: Any, *, replace: bool = False) -> None:
    """Durable JSON. New immutable artifacts never replace an existing name."""
    body = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    atomic_write_bytes(path, body.encode(), replace=replace)


def read_json(path: str | Path) -> Any:
    with Path(path).open() as handle:
        return json.load(handle)


@dataclass(frozen=True)
class Initialization:
    """How an arm's downstream network starts: from scratch, or from one pretrained checkpoint.

    ``scratch`` carries no checkpoint, no SHA and no source, and refuses any that are declared: a
    from-scratch baseline is a first-class arm, not a pretrained arm with a placeholder. ``pretrained``
    binds the checkpoint bytes (SHA256), the encoder source read from it and, for an externally
    published checkpoint, the weight-format mapper that renames its keys. The checkpoint's location
    is provenance, not identity: the same bytes staged elsewhere are the same initialization.
    """

    mode: str
    checkpoint_path: str | None = None
    checkpoint_sha256: str | None = None
    source: str | None = None
    weight_format: str | None = None

    def __post_init__(self):
        require(self.mode in INITIALIZATION_MODES, f"initialization mode must be one of {INITIALIZATION_MODES}")
        if self.mode == "scratch":
            require(
                self.checkpoint_path is None
                and self.checkpoint_sha256 is None
                and self.source is None
                and self.weight_format is None,
                "a scratch initialization declares no checkpoint, SHA256, source or weight format",
            )
            return
        require(bool(self.checkpoint_path), "a pretrained initialization names its checkpoint")
        require(
            bool(re.fullmatch(r"[0-9a-f]{64}", str(self.checkpoint_sha256))), "a pretrained initialization needs a full SHA256"
        )
        require(self.source in PRETRAINED_SOURCES, "pretrained source must be explicitly online or ema")
        require(
            self.weight_format is None or bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", str(self.weight_format))),
            "weight_format must be a dotted import path or null",
        )

    @classmethod
    def resolve(cls, config: dict) -> Initialization:
        """Bind a declaration. A pretrained checkpoint is hashed now, and an expected SHA must match."""
        mode = str(config["mode"])
        require(mode in INITIALIZATION_MODES, f"initialization mode must be one of {INITIALIZATION_MODES}")
        checkpoint, expected = config.get("checkpoint"), config.get("expected_sha256")
        source, weight_format = config.get("source"), config.get("weight_format")
        if mode == "scratch":
            require(
                checkpoint is None and expected is None and source is None and weight_format is None,
                "initialization.mode=scratch contradicts a declared checkpoint, SHA256, source or weight format",
            )
            return cls("scratch")
        require(bool(checkpoint), "initialization.mode=pretrained requires initialization.checkpoint")
        path = Path(checkpoint).resolve(strict=True)
        actual = sha256_file(path)
        require(expected in (None, actual), "pretrained checkpoint SHA256 mismatch")
        return cls("pretrained", str(path), actual, None if source is None else str(source), weight_format)

    @classmethod
    def from_identity(cls, identity: dict, *, checkpoint_path: str | None = None) -> Initialization:
        """Rebuild from a recorded identity; the (non-identifying) checkpoint location is supplied separately."""
        return cls(
            str(identity["mode"]),
            checkpoint_path if identity["mode"] == "pretrained" else None,
            identity.get("checkpoint_sha256"),
            identity.get("source"),
            identity.get("weight_format"),
        )

    @property
    def is_pretrained(self) -> bool:
        return self.mode == "pretrained"

    @property
    def identity(self) -> dict:
        return {
            "mode": self.mode,
            "checkpoint_sha256": self.checkpoint_sha256,
            "source": self.source,
            "weight_format": self.weight_format,
        }

    @property
    def digest(self) -> str:
        return digest(self.identity)


@dataclass(frozen=True)
class ArmSpec:
    """One arm of a study: an identifier and the initialization every run of the arm starts from."""

    study_id: str
    arm_id: str
    initialization: Initialization

    def __post_init__(self):
        identifier(self.study_id)
        identifier(self.arm_id)

    @classmethod
    def resolve(cls, config: dict) -> ArmSpec:
        return cls(str(config["study"]["id"]), str(config["arm"]["id"]), Initialization.resolve(config["initialization"]))

    @property
    def identity(self) -> dict:
        return {"study_id": self.study_id, "arm_id": self.arm_id, "initialization": self.initialization.identity}


@dataclass(frozen=True)
class TaskContract:
    task_id: str
    kind: str
    config_name: str
    selection_name: str
    metric_name: str
    mode: str
    metric_definition: str
    output: dict

    def __post_init__(self):
        identifier(self.task_id)
        require(self.kind in ("classification", "regression", "segmentation"), f"unsupported task kind {self.kind}")
        require(self.mode in ("min", "max"), "metric mode must be min or max")
        require(bool(self.selection_name and self.metric_name and self.metric_definition), "metric contract is incomplete")
        require(bool(self.config_name), "task requires a Hydra config")
        representation, classes = self.output.get("representation"), self.output.get("classes")
        require(type(classes) is int and classes > 0, "task output needs a positive channel count")
        allowed = {
            "classification": {"single_logit", "two_logits", "multiclass_logits"},
            "segmentation": {"multiclass_logits"},
            "regression": {"scalar"},
        }
        require(representation in allowed[self.kind], "output representation does not match task kind")
        if representation in ("single_logit", "scalar"):
            require(classes == 1, "scalar/single-logit heads require exactly one output channel")
        elif representation == "two_logits":
            require(classes == 2, "binary two-logit heads require exactly two output channels")
        else:
            require(classes >= 2, "categorical outputs require at least two classes")

    @classmethod
    def from_config(cls, task_id: str, value: dict) -> TaskContract:
        metric = value["metric"]
        return cls(
            task_id,
            value["kind"],
            value["config_name"],
            metric["selection_name"],
            metric["evaluation_name"],
            metric["mode"],
            metric["definition"],
            dict(value["output"]),
        )

    @property
    def identity(self) -> str:
        """What the task IS. The Hydra config NAME is excluded: renaming a profile whose resolved
        configuration is unchanged must not make a run a different scientific object. What that
        configuration resolves to is bound by the run's own training digest."""
        fields = {key: value for key, value in asdict(self).items() if key != "config_name"}
        return digest(fields)


@dataclass(frozen=True)
class TrainingRunSpec:
    task_id: str
    fold: int
    seed: int
    initialization_digest: str
    task_digest: str
    split_digest: str
    config_digest: str
    arm_id: str
    study_id: str

    def __post_init__(self):
        identifier(self.task_id)
        identifier(self.arm_id)
        identifier(self.study_id)
        require(type(self.fold) is int and self.fold >= 0, "fold must be a nonnegative integer")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "seed must be an explicit uint32")

    @property
    def identity(self) -> str:
        return digest(asdict(self))

    @property
    def run_id(self) -> str:
        return f"{self.task_id}__fold-{self.fold}__seed-{self.seed}__run-{self.identity[:16]}"


@dataclass(frozen=True)
class MemberSpec:
    run: TrainingRunSpec
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_role: str
    rank: int
    view: dict

    @property
    def identity(self) -> str:
        return digest({"run": self.run.identity, "checkpoint": self.checkpoint_sha256, "view": self.view})

    def metadata(self) -> dict:
        return {**asdict(self), "member_id": self.identity, "run_id": self.run.run_id}


@dataclass(frozen=True)
class EmbeddingViewSpec:
    initialization: dict
    view: dict

    @property
    def identity(self) -> str:
        return digest(asdict(self))


def resolve_axis(values, *, available=None, name: str) -> tuple[int, ...]:
    if values == "all":
        require(available is not None, f"{name}=all needs an explicit inventory")
        values = list(available)
    require(isinstance(values, (list, tuple)) and bool(values), f"{name} must be a nonempty list")
    require(all(type(v) is int and v >= 0 for v in values), f"{name} must contain nonnegative integers")
    require(len(set(values)) == len(values), f"duplicate {name} identity")
    if available is not None:
        require(set(values) <= set(available), f"unknown {name}: {sorted(set(values) - set(available))}")
    return tuple(sorted(values))


def member_weights(members, configured="uniform") -> list[float]:
    ids = [m.identity if hasattr(m, "identity") else str(m) for m in members]
    require(len(ids) > 0 and len(ids) == len(set(ids)), "empty or duplicate ensemble members")
    if configured == "uniform":
        return [1.0 / len(ids)] * len(ids)
    require(isinstance(configured, dict) and set(configured) == set(ids), "weights must name every exact member")
    weights = [float(configured[key]) for key in ids]
    require(all(math.isfinite(w) and w >= 0 for w in weights) and sum(weights) > 0, "invalid ensemble weights")
    return [w / sum(weights) for w in weights]
