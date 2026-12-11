"""Checkpoint selection driven by a *freshly computed* scientific metric.

Why this is not a ``ModelCheckpoint``
-------------------------------------
The scientific metric for a downstream run is expensive: for segmentation it is a full-volume
sliding-window pass in source space over the whole validation cohort. It therefore runs on a cadence
of its own, while the cheap patch diagnostics run every validation epoch.

On the pinned ``lightning==2.4.0``, ``ModelCheckpoint`` **raises** when its monitored key is missing
from ``callback_metrics`` after the validation loop has run -- an absent metric is not silently
skipped. And if the producer instead re-logged its last value on the epochs it did not run, the
checkpoint callback would happily mint a new "best" from a stale number computed several epochs and
several thousand optimizer steps ago.

So the contract is inverted. The producer publishes a marker that carries **when** the value was
computed, and this callback refuses to act on any marker that is not from the current epoch. A
skipped scientific epoch produces no save at all, which is the only correct outcome.

The marker is common to all five tasks: segmentation publishes it from the full-volume validation,
classification and regression from their deterministic full-cohort pass.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from dataclasses import asdict, dataclass
from functional import checkpoint_roles
from functional.digest import sha256_file
from functional.evaluation.experiment_contract import atomic_json, read_json, require
from lightning.pytorch.callbacks import Callback
from pathlib import Path
from pipeline.run.distributed_counters import counters_for

#: Where the producing callback parks its marker on the trainer. One attribute, one writer per
#: epoch: a second producer in the same run is a configuration error, not a race to resolve here.
MARKER_ATTR = "_fomo26_scientific_metric_marker"

VALID_MODES = ("min", "max")

#: The ranked retention manifest a training run leaves behind, and the file it is written to. The
#: contract itself lives in ``functional.checkpoint_roles``, beside the role vocabulary it serves.
#: The legacy writer (``ScientificMetricCheckpoint``) stamps v1; ``ScientificMetricCheckpointV2`` stamps v2.
RETENTION_SCHEMA_VERSION = checkpoint_roles.RETENTION_SCHEMA_VERSION
RETENTION_SCHEMA_V2 = checkpoint_roles.RETENTION_SCHEMA_V2
RETENTION_FILENAME = checkpoint_roles.RETENTION_FILENAME

#: Written into the manifest so a reader does not have to trust that the ordering was principled.
TIE_BREAK_RULE = "score (by mode), then earlier epoch, then earlier global_step, then lexicographic path"


class ScientificMetricError(RuntimeError):
    """A scientific metric that must not be allowed to select a checkpoint."""


@dataclass(frozen=True)
class ScientificMetricMarker:
    """One scientific metric value, bound to the exact moment it was measured.

    ``epoch`` and ``global_step`` are what make staleness detectable; ``cohort_digest`` is what makes
    two runs' numbers comparable, since a metric computed over a different cohort is a different
    metric wearing the same name.
    """

    value: float
    metric_name: str
    mode: str
    epoch: int
    global_step: int
    execution_id: str
    cohort_digest: str
    metric_definition_version: str

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ScientificMetricError(f"mode must be one of {list(VALID_MODES)}, got {self.mode!r}")
        if not math.isfinite(float(self.value)):
            # A NaN loses every comparison, so a non-finite value would silently mean "never save"
            # under max mode and "always save" under some comparison orders. Refuse it outright.
            raise ScientificMetricError(
                f"scientific metric {self.metric_name!r} is {self.value!r} at epoch {self.epoch}; a "
                "non-finite value cannot select a checkpoint. Fix the metric or the cohort."
            )
        if not self.cohort_digest:
            raise ScientificMetricError("a scientific metric marker must name the cohort it was measured on")


def publish_scientific_metric(trainer, marker: ScientificMetricMarker) -> None:
    """Hand a freshly computed marker to whichever ScientificMetricCheckpoint is attached."""
    setattr(trainer, MARKER_ATTR, marker)


def read_scientific_metric(trainer) -> ScientificMetricMarker | None:
    return getattr(trainer, MARKER_ATTR, None)


def cohort_digest(identifiers) -> str:
    """A stable digest of an ordered cohort of subject identifiers."""
    blob = "\n".join(str(identifier) for identifier in identifiers).encode()
    return hashlib.sha256(blob).hexdigest()


class ScientificMetricCheckpoint(Callback):
    """Keep the top-k checkpoints by a freshly published scientific metric.

    Deliberately independent of the ``last`` callback: ``checkpoint_selection._last_checkpoint_path``
    reads ``last``'s ``best_model_path`` precisely because that callback is unmonitored, and giving
    it a monitor would turn "the most recent checkpoint" into "the best by metric" without changing
    the name anything downstream reads.
    """

    #: Filename template. ``auto_insert_metric_name`` has no analogue here on purpose: the monitored
    #: names contain ``/`` and must never reach a path component. Epoch and step keep the k files
    #: distinct, which ``filename="best"`` with ``enable_version_counter=False`` cannot do.
    FILENAME_TEMPLATE = "scientific-epoch{epoch:03d}-step{step}-score{score:.6f}.ckpt"

    def __init__(
        self,
        dirpath,
        monitor: str,
        mode: str,
        save_top_k: int = 3,
        *,
        run_dir=None,
        context: dict | None = None,
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ScientificMetricError(f"mode must be one of {list(VALID_MODES)}, got {mode!r}")
        if int(save_top_k) < 1:
            raise ScientificMetricError(f"save_top_k must be >= 1, got {save_top_k!r}")
        self.dirpath = str(dirpath)
        self.monitor = str(monitor)
        self.mode = str(mode)
        self.save_top_k = int(save_top_k)
        #: path -> score, for every checkpoint currently retained. Shape deliberately unchanged: a
        #: state written before ranked provenance existed still loads into it.
        self.best_k_models: dict[str, float] = {}
        #: path -> the identity of that retained checkpoint. Parallel to ``best_k_models`` rather
        #: than a replacement for it, so the legacy state remains readable and a resume from one is
        #: detectable instead of silently indistinguishable.
        self.retained_metadata: dict[str, dict] = {}
        self.best_model_path: str = ""
        self.best_model_score: float | None = None
        self.best_model_sha256: str | None = None
        self.best_model_marker: dict | None = None
        #: Epochs whose marker was refused, and why. Kept so a run can be audited for silent skips.
        self.refusals: list[dict] = []
        #: Where the ranked manifest is written, and what run identity it records. Optional: the
        #: canary and the unit tests construct this callback with neither, and must keep working.
        self.run_dir = str(run_dir) if run_dir is not None else None
        self.context = dict(context or {})

    # ------------------------------------------------------------------ selection

    def _is_better(self, candidate: float, incumbent: float) -> bool:
        return candidate > incumbent if self.mode == "max" else candidate < incumbent

    def _worst_retained(self) -> tuple[str, float] | None:
        if not self.best_k_models:
            return None
        # The worst is the one every other retained score beats.
        return min(self.best_k_models.items(), key=lambda item: item[1] if self.mode == "max" else -item[1])

    def _should_save(self, score: float) -> bool:
        if len(self.best_k_models) < self.save_top_k:
            return True
        worst = self._worst_retained()
        return worst is not None and self._is_better(score, worst[1])

    # ------------------------------------------------------------------ hook

    def on_validation_end(self, trainer, pl_module) -> None:
        marker = read_scientific_metric(trainer)
        if marker is None:
            # No scientific metric was computed at this validation. Nothing to select on, and
            # nothing stale to fall back to.
            return
        if marker.metric_name != self.monitor:
            raise ScientificMetricError(
                f"scientific checkpoint monitors {self.monitor!r} but the published marker is for "
                f"{marker.metric_name!r}. These name the same decision and must agree."
            )
        if marker.mode != self.mode:
            raise ScientificMetricError(
                f"scientific checkpoint mode is {self.mode!r} but the marker declares {marker.mode!r}."
            )
        if marker.epoch != int(trainer.current_epoch):
            # The producer did not run this epoch; what is on the trainer is last time's number.
            self.refusals.append({"epoch": int(trainer.current_epoch), "marker_epoch": marker.epoch, "reason": "stale_marker"})
            return

        # Every rank must agree on the decision and the path BEFORE anyone calls save_checkpoint:
        # that call gathers state across ranks, so a rank-0-only invocation deadlocks. Rank 0 owns
        # the decision (it owns the metric); the others follow what it broadcasts.
        decision = None
        if trainer.is_global_zero:
            score = float(marker.value)
            decision = {
                "save": self._should_save(score),
                "path": os.path.join(
                    self.dirpath,
                    self.FILENAME_TEMPLATE.format(epoch=marker.epoch, step=marker.global_step, score=score),
                ),
                "score": score,
            }
        decision = trainer.strategy.broadcast(decision, src=0)
        if not decision or not decision["save"]:
            return

        os.makedirs(self.dirpath, exist_ok=True)
        # Called by EVERY rank: save_checkpoint gathers state across ranks, so a rank-0-only call
        # deadlocks. It writes on rank 0 only, which is why the write is counted there.
        trainer.save_checkpoint(decision["path"])
        if trainer.is_global_zero:
            counters_for(trainer).checkpoint_writes += 1

        # Bookkeeping and eviction are rank-zero work on rank-zero-visible files; the resulting
        # identity is broadcast so every rank reports the same winner.
        identity = None
        if trainer.is_global_zero:
            self._record(decision["path"], decision["score"], marker)
            identity = {
                "best_model_path": self.best_model_path,
                "best_model_score": self.best_model_score,
                "best_model_sha256": self.best_model_sha256,
                "best_model_marker": self.best_model_marker,
                "best_k_models": dict(self.best_k_models),
                # Broadcast with the rest, so every rank's ranked_entries() returns the same order
                # and the same digests. A rank holding scores without metadata would rank its ties
                # differently from rank 0 while reporting the same winner -- a disagreement that
                # only surfaces once somebody reads rank 2.
                "retained_metadata": {path: dict(meta) for path, meta in self.retained_metadata.items()},
            }
        identity = trainer.strategy.broadcast(identity, src=0)
        if identity and not trainer.is_global_zero:
            self.best_model_path = identity["best_model_path"]
            self.best_model_score = identity["best_model_score"]
            self.best_model_sha256 = identity["best_model_sha256"]
            self.best_model_marker = identity["best_model_marker"]
            self.best_k_models = dict(identity["best_k_models"])
            self.retained_metadata = {path: dict(meta) for path, meta in identity["retained_metadata"].items()}

    def _record(self, path: str, score: float, marker: ScientificMetricMarker) -> None:
        self.best_k_models[path] = score
        # Hashed once, here, for the file just written -- not re-hashed for the incumbent on every
        # save. Every retained checkpoint therefore carries a full digest, at strictly lower cost
        # than the previous "digest the winner again each time" behaviour.
        self.retained_metadata[path] = {
            "score": float(score),
            "sha256": sha256_file(path) if os.path.isfile(path) else None,
            "metric_name": marker.metric_name,
            "mode": marker.mode,
            "epoch": int(marker.epoch),
            "global_step": int(marker.global_step),
            "cohort_digest": marker.cohort_digest,
            "metric_definition_version": marker.metric_definition_version,
            "execution_id": marker.execution_id,
            "metadata_incomplete": False,
        }
        while len(self.best_k_models) > self.save_top_k:
            worst = self._worst_retained()
            if worst is None:
                break
            evicted, _ = worst
            self.best_k_models.pop(evicted, None)
            # Pruned in the same operation that evicts the score, so the two structures can never
            # disagree about what is retained and a manifest can never name an evicted checkpoint.
            self.retained_metadata.pop(evicted, None)
            try:
                os.remove(evicted)
            except FileNotFoundError:
                pass
        ranked = self.ranked_entries()
        winner = ranked[0]
        self.best_model_path, self.best_model_score = winner["path"], winner["score"]
        self.best_model_sha256 = winner.get("sha256")
        self.best_model_marker = asdict(marker) if self.best_model_path == path else self.best_model_marker

    # ------------------------------------------------------------------ ranking

    def _rank_key(self, path: str):
        """The total order over retained checkpoints. Ties are broken explicitly, never by chance.

        Score first, in the direction ``mode`` declares. Two checkpoints CAN tie on a score --
        a coarse metric on a small validation cohort produces exact ties routinely -- and a tie
        resolved by dict insertion order would rank differently on a resumed run than on an
        uninterrupted one, from the same checkpoints. So the tie falls to the EARLIER epoch, then
        the earlier global step, then the lexicographic path, which are properties of the
        checkpoints themselves and are identical however the run reached them.

        A legacy entry has no epoch or step. It sorts after everything that does, and it is refused
        as rank-1 authority elsewhere rather than being quietly ranked as if it were complete.
        """
        score = float(self.best_k_models[path])
        meta = self.retained_metadata.get(path) or {}
        epoch = meta.get("epoch")
        step = meta.get("global_step")
        return (
            -score if self.mode == "max" else score,
            math.inf if epoch is None else int(epoch),
            math.inf if step is None else int(step),
            path,
        )

    def ranked_entries(self) -> list[dict]:
        """Every retained checkpoint, rank 1 first. Ranks come from the order, never from a name.

        The filename carries epoch, step and score, and parsing them back out would make the rank
        depend on a formatting template -- which is how a renamed or re-versioned file silently
        becomes a different rank.
        """
        entries = []
        for rank, path in enumerate(sorted(self.best_k_models, key=self._rank_key), start=1):
            meta = dict(self.retained_metadata.get(path) or {"metadata_incomplete": True})
            meta.setdefault("metadata_incomplete", False)
            entries.append(
                {
                    "rank": rank,
                    "path": path,
                    "score": float(self.best_k_models[path]),
                    "sha256": meta.get("sha256"),
                    "metric_name": meta.get("metric_name", self.monitor),
                    "mode": meta.get("mode", self.mode),
                    "epoch": meta.get("epoch"),
                    "global_step": meta.get("global_step"),
                    "cohort_digest": meta.get("cohort_digest"),
                    "metric_definition_version": meta.get("metric_definition_version"),
                    "execution_id": meta.get("execution_id"),
                    "metadata_incomplete": bool(meta.get("metadata_incomplete")),
                }
            )
        return entries

    # ------------------------------------------------------------------ manifest

    def retention_manifest(self) -> dict:
        """The ranked manifest. Refuses to describe a retention it cannot stand behind.

        Two refusals, both hard. A path that is no longer on disk means the manifest would name a
        checkpoint nobody can load; emitting it would turn a lost artefact into a plausible-looking
        record. And rank 1 disagreeing with ``best_model_path``/``best_model_score`` means the two
        answers to "which checkpoint won" have diverged -- reconciling them would pick one silently,
        so the run fails instead.
        """
        entries = self.ranked_entries()
        if not entries:
            raise ScientificMetricError(
                "no scientific checkpoint was retained, so there is no ranked manifest to write and "
                "no rank-1 checkpoint any evaluation could use"
            )
        missing = [entry["path"] for entry in entries if not os.path.isfile(entry["path"])]
        if missing:
            raise ScientificMetricError(
                f"the retention state announces checkpoint(s) that are not on disk: {sorted(missing)}. "
                "A manifest naming a file nobody can load is worse than no manifest."
            )
        top = entries[0]
        if self.best_model_path and top["path"] != self.best_model_path:
            raise ScientificMetricError(
                f"ranked rank-1 is {top['path']!r} but best_model_path is {self.best_model_path!r}; "
                "these are two answers to the same question and must agree"
            )
        if self.best_model_score is not None and float(top["score"]) != float(self.best_model_score):
            raise ScientificMetricError(
                f"ranked rank-1 scores {top['score']!r} but best_model_score is "
                f"{self.best_model_score!r}; these are two answers to the same question and must agree"
            )
        return {
            "schema_version": RETENTION_SCHEMA_VERSION,
            "monitor": self.monitor,
            "mode": self.mode,
            "save_top_k": self.save_top_k,
            "retained_count": len(entries),
            "tie_break": TIE_BREAK_RULE,
            "refusals": list(self.refusals),
            # Supplied by the entrypoint, which is the only place that has the resolved config.
            # Absent keys stay absent rather than being invented here.
            "context": dict(self.context),
            "checkpoints": entries,
        }

    def write_retention_manifest(self, run_dir=None) -> str | None:
        """Write ``scientific_checkpoints.json`` atomically. Rank-zero work; returns the path.

        Atomic because a reader -- the fold-manifest builder -- resolves rank 1 from this file, and
        a half-written JSON is a parse error at best and a truncated ranking at worst.
        """
        target_dir = run_dir if run_dir is not None else self.run_dir
        if target_dir is None:
            return None
        manifest = self.retention_manifest()
        directory = Path(target_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / RETENTION_FILENAME
        temporary = directory / f".{RETENTION_FILENAME}.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
        return str(path)

    def on_fit_end(self, trainer, pl_module) -> None:
        """Persist the ranking once the fit is over, from rank 0 only.

        Every rank already holds the same broadcast state, so writing from all of them would be N
        processes racing to produce identical bytes -- and on a shared filesystem that is how a
        truncated read happens.
        """
        if self.run_dir is None or not trainer.is_global_zero:
            return
        if not self.best_k_models:
            # Nothing was retained. Refusing here would fail a run whose scientific metric never
            # published -- which the checkpoint RESOLVER already refuses, with a better message,
            # at the point where somebody actually asks for the checkpoint.
            return
        self.write_retention_manifest()

    # ------------------------------------------------------------------ resume

    def state_dict(self) -> dict:
        """Persist the selection state so a resume does not restart top-k from empty.

        Without this a resumed run would re-save on its first scientific epoch regardless of how good
        the pre-resume checkpoints were, and could evict a genuinely better one.
        """
        return {
            "monitor": self.monitor,
            "mode": self.mode,
            "save_top_k": self.save_top_k,
            "best_k_models": dict(self.best_k_models),
            "retained_metadata": {path: dict(meta) for path, meta in self.retained_metadata.items()},
            "best_model_path": self.best_model_path,
            "best_model_score": self.best_model_score,
            "best_model_sha256": self.best_model_sha256,
            "best_model_marker": self.best_model_marker,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load a saved selection state, INCLUDING one written before ranked provenance existed.

        A legacy state carries scores and paths but no per-checkpoint identity. Reconstructing that
        identity here would mean inventing a digest, an epoch and a cohort for a checkpoint this
        process never saved -- so each such entry is marked ``metadata_incomplete`` instead, and is
        refused as rank-1 authority by the consumers rather than silently accepted as complete.
        """
        if state_dict.get("monitor") != self.monitor or state_dict.get("mode") != self.mode:
            raise ScientificMetricError(
                f"resuming a scientific checkpoint state monitored on "
                f"{state_dict.get('monitor')!r}/{state_dict.get('mode')!r} into a callback monitoring "
                f"{self.monitor!r}/{self.mode!r} would compare two different metrics as if they were one."
            )
        self.best_k_models = dict(state_dict.get("best_k_models", {}))
        stored = state_dict.get("retained_metadata") or {}
        self.retained_metadata = {}
        for path in self.best_k_models:
            meta = stored.get(path)
            if isinstance(meta, dict) and meta.get("sha256") and meta.get("epoch") is not None:
                self.retained_metadata[path] = {**meta, "metadata_incomplete": bool(meta.get("metadata_incomplete"))}
            else:
                self.retained_metadata[path] = {
                    "score": float(self.best_k_models[path]),
                    "sha256": None,
                    "metric_name": self.monitor,
                    "mode": self.mode,
                    "epoch": None,
                    "global_step": None,
                    "cohort_digest": None,
                    "metric_definition_version": None,
                    "execution_id": None,
                    "metadata_incomplete": True,
                }
        self.best_model_path = state_dict.get("best_model_path", "")
        self.best_model_score = state_dict.get("best_model_score")
        self.best_model_sha256 = state_dict.get("best_model_sha256")
        self.best_model_marker = state_dict.get("best_model_marker")


class ScientificMetricCheckpointV2(ScientificMetricCheckpoint):
    """Opt-in durable retention. Legacy callback and rank-one consumers remain unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation = 0
        self.status = "running"
        self._metric_identity = None

    def _rank_key(self, path):
        key = super()._rank_key(path)
        return (*key[:-1], Path(path).name)

    def _worst_retained(self):
        if not self.best_k_models:
            return None
        path = max(self.best_k_models, key=self._rank_key)
        return path, self.best_k_models[path]

    def retention_manifest(self):
        manifest = super().retention_manifest()
        return {
            **manifest,
            "schema_version": RETENTION_SCHEMA_V2,
            "generation": self.generation,
            "status": self.status,
        }

    def write_retention_manifest(self, run_dir=None):
        directory = run_dir or self.run_dir
        require(directory is not None, "v2 retention needs a run directory")
        path = Path(directory) / RETENTION_FILENAME
        atomic_json(path, self.retention_manifest(), replace=True)
        return str(path)

    def on_validation_end(self, trainer, pl_module):
        marker = read_scientific_metric(trainer)
        if marker is None or getattr(trainer, "sanity_checking", False):
            return
        require(marker.epoch <= int(trainer.current_epoch), "scientific metric comes from a future epoch")
        if marker.epoch != int(trainer.current_epoch):
            return  # a scientific producer deliberately skipped this validation
        require(marker.global_step == int(trainer.global_step), "scientific metric has a stale global step")
        require((marker.metric_name, marker.mode) == (self.monitor, self.mode), "scientific metric monitor mismatch")
        expected = (marker.metric_name, marker.mode, marker.cohort_digest, marker.metric_definition_version)
        require(
            self._metric_identity in (None, expected), "scientific metric or validation cohort changed within a trajectory"
        )
        self._metric_identity = expected
        for record in self.retained_metadata.values():
            if (record["epoch"], record["global_step"]) == (marker.epoch, marker.global_step):
                require(record["score"] == marker.value, "a saved scientific step changed its score")
        path = str(
            Path(self.dirpath) / self.FILENAME_TEMPLATE.format(epoch=marker.epoch, step=marker.global_step, score=marker.value)
        )
        if path in self.best_k_models:
            require(self.best_k_models[path] == marker.value, "a saved scientific step changed its score")
            return
        candidate_key = (
            -marker.value if self.mode == "max" else marker.value,
            marker.epoch,
            marker.global_step,
            Path(path).name,
        )
        worst = self._worst_retained()
        should_save = worst is None or len(self.best_k_models) < self.save_top_k or candidate_key < self._rank_key(worst[0])
        if not should_save:
            return
        temporary = trainer.strategy.broadcast(f"{path}.{uuid.uuid4().hex}.tmp" if trainer.is_global_zero else None, src=0)
        Path(self.dirpath).mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(temporary)
        payload = None
        if trainer.is_global_zero:
            try:
                require(not Path(path).exists(), "refusing to overwrite an existing scientific checkpoint")
                with open(temporary, "rb") as handle:
                    os.fsync(handle.fileno())
                os.link(temporary, path)
                os.unlink(temporary)
                self.best_k_models[path] = float(marker.value)
                self.retained_metadata[path] = {
                    **asdict(marker),
                    "score": float(marker.value),
                    "sha256": sha256_file(path),
                    "metadata_incomplete": False,
                }
                evicted = []
                while len(self.best_k_models) > self.save_top_k:
                    old, _ = self._worst_retained()
                    self.best_k_models.pop(old)
                    self.retained_metadata.pop(old)
                    evicted.append(old)
                winner = self.ranked_entries()[0]
                self.best_model_path, self.best_model_score = winner["path"], winner["score"]
                self.best_model_sha256 = winner["sha256"]
                self.best_model_marker = dict(self.retained_metadata[self.best_model_path])
                self.generation += 1
                self.status = "running"
                self.write_retention_manifest()
                # Only files owned by this callback, after durable removal from the ranking.
                for old in evicted:
                    require(Path(old).parent.resolve() == Path(self.dirpath).resolve(), "foreign eviction path")
                    Path(old).unlink()
                counters_for(trainer).checkpoint_writes += 1
                payload = {"state": self.state_dict()}
            except Exception as exc:
                payload = {"error": f"retention transaction failed: {type(exc).__name__}: {exc}"}
        payload = trainer.strategy.broadcast(payload, src=0)
        require(payload is not None and "error" not in payload, (payload or {}).get("error", "missing retention broadcast"))
        if not trainer.is_global_zero:
            self.load_state_dict(payload["state"])

    def on_fit_end(self, trainer, pl_module):
        progression = self.context.get("training_progression")
        if progression is not None:
            require(
                int(trainer.global_step) * progression["effective_batch"] == progression["horizon_presentations"],
                "Long fit ended before its endpoint; milestone retention is not completed retention",
            )
        require(bool(self.best_k_models), "fit completed without a scientific checkpoint")
        self.status = "completed"
        if trainer.is_global_zero:
            self.write_retention_manifest()

    def state_dict(self):
        return {
            **super().state_dict(),
            "generation": self.generation,
            "status": self.status,
            "metric_identity": self._metric_identity,
            "research_context": self.context,
        }

    def load_state_dict(self, state_dict):
        require(state_dict.get("research_context") == self.context, "resume retention belongs to another run")
        super().load_state_dict(state_dict)
        self.generation = int(state_dict["generation"])
        self.status = str(state_dict["status"])
        self._metric_identity = tuple(state_dict["metric_identity"]) if state_dict.get("metric_identity") else None

    def on_fit_start(self, trainer, pl_module):
        if self.generation == 0:
            require(not (Path(self.run_dir) / RETENTION_FILENAME).exists(), "existing retention requires explicit resume")
            return
        durable = read_json(Path(self.run_dir) / RETENTION_FILENAME)
        require(
            durable.get("generation") == self.generation and durable.get("context") == self.context,
            "resume checkpoint and durable retention disagree; reconcile explicitly",
        )
        for entry in self.ranked_entries():
            require(sha256_file(entry["path"]) == entry["sha256"], "resume retained checkpoint changed")
        self.status = "running"


def rank_one(manifest: dict) -> dict:
    """The rank-1 entry of a retention manifest, or a refusal saying why there is none.

    The single reader of a manifest. Consumers that need the checkpoint Task 6 evaluates call this
    rather than indexing ``checkpoints[0]``, so "rank 1" means the same thing -- and carries the
    same refusals -- in the fold-manifest builder, the matrix and the tests.
    """
    return ranked_entry(manifest, 1)


def ranked_entry(manifest: dict, rank: int = 1) -> dict:
    """The entry at ``rank``, through the one reader in ``functional.checkpoint_roles``.

    Re-raised as ``ScientificMetricError`` so every caller and test that catches this module's error
    type keeps working; the refusals and their wording are the shared ones.
    """
    try:
        return checkpoint_roles.ranked_entry(manifest, rank)
    except checkpoint_roles.CheckpointRoleError as exc:
        raise ScientificMetricError(str(exc)) from exc
