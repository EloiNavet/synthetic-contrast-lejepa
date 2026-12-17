"""One vocabulary for what a checkpoint IS, and two ways of getting one.

The roles
---------
A role is a scientific statement about how a checkpoint was chosen, not a filename:

``last``
    the final state of the fit.
``best``
    top-1 of a callback monitoring ``val/loss`` on a replacement-sampled, truncated validation draw.
    That is what every fold trained to date means by ``best.ckpt`` -- it is NOT a task-metric choice.
``scientific_best``
    top-1 of ``ScientificMetricCheckpoint``: the task's own metric, over a deterministic full cohort,
    from a freshness-marked value. Retained top-k candidates of the same selection are addressed by
    rank (``scientific_best`` is rank 1).
``current``
    the in-memory end-of-fit weights. It has NO persisted file, and must never be turned into one.

The strings are the ones already written into run manifests, prediction filenames, metrics records
and collectors. They do not change; what changes is that code asks for a role instead of inferring
science from a name.

The two contexts
----------------
Resolving a role is a different job depending on when you ask:

* **live training** -- the roles a fit is producing, and which Lightning callback owns each one.
  ``live_role_source`` states that mapping; ``current`` resolves to the in-memory module.
* **persisted artifacts** -- a finished run directory plus a role (and rank) resolves to a file and
  its provenance, through the run's own ranked retention manifest for the scientific roles.
  ``resolve_persisted`` is that lookup, and it refuses rather than falling back.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

LAST = "last"
BEST = "best"
SCIENTIFIC_BEST = "scientific_best"
CURRENT = "current"

#: Every role a configuration or manifest may name. Order is the historical declaration order.
ROLES = (BEST, LAST, CURRENT, SCIENTIFIC_BEST)

#: Roles whose weights exist as a file that can be digested. ``current`` is deliberately absent.
FILE_BACKED_ROLES = (BEST, LAST, SCIENTIFIC_BEST)

#: Roles selected by the task's own metric over a deterministic full cohort, addressed by rank.
RANKED_ROLES = (SCIENTIFIC_BEST,)

#: The ranked retention manifest a scientific fit writes beside its run.
RETENTION_FILENAME = "scientific_checkpoints.json"

#: Two retention contracts share that filename, and a reader must know which one it holds.
#: v1 is written once, at fit end, by ``ScientificMetricCheckpoint``; the Task-7 runs carry it and its
#: entries are read exactly as they always were. v2 is the durable research contract written by
#: ``ScientificMetricCheckpointV2`` after every retained save: it carries ``generation`` and ``status``,
#: and while ``status`` is ``running`` the file describes a fit still in progress -- its rank 1 is the
#: best so far, not the selection -- so only a ``completed`` v2 retention is persisted authority.
RETENTION_SCHEMA_V1 = "fomo26-scientific-retention-v1"
RETENTION_SCHEMA_V2 = "fomo26-scientific-retention-v2"
RETENTION_SCHEMAS = (RETENTION_SCHEMA_V1, RETENTION_SCHEMA_V2)
RETENTION_COMPLETED_STATUS = "completed"

#: The schema the legacy writer stamps. It names ONE contract (v1) and is kept for that writer;
#: readers accept ``RETENTION_SCHEMAS``.
RETENTION_SCHEMA_VERSION = RETENTION_SCHEMA_V1

#: What each role means, in one sentence, for error messages and reports.
ROLE_SEMANTICS = {
    LAST: "the final state of the fit",
    BEST: "top-1 of the val/loss callback on a replacement-sampled, truncated validation draw",
    SCIENTIFIC_BEST: "rank-1 of the task metric over a deterministic full cohort (ranked retention)",
    CURRENT: "the in-memory end-of-fit weights; no persisted file",
}

#: Which producer owns each role during a live fit.
LIVE_ROLE_SOURCE = {
    BEST: "ModelCheckpoint(monitor='val/loss', filename='best')",
    LAST: "ModelCheckpoint(save_last, filename='last')",
    SCIENTIFIC_BEST: "ScientificMetricCheckpoint (ranked retention manifest)",
    CURRENT: "the fitted module in memory",
}


class CheckpointRoleError(ValueError):
    """A role that does not exist, or one that cannot be resolved the way it was asked for."""


def require_role(role: str) -> str:
    """The role, or a refusal naming the vocabulary."""
    if role not in ROLES:
        raise CheckpointRoleError(f"unknown checkpoint role {role!r}; declared roles are {ROLES}")
    return role


def is_file_backed(role: str) -> bool:
    return require_role(role) in FILE_BACKED_ROLES


def live_role_source(role: str) -> str:
    """Which producer owns this role during a fit."""
    return LIVE_ROLE_SOURCE[require_role(role)]


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """A persisted checkpoint and how it was identified."""

    role: str
    path: Path
    rank: int | None = None
    sha256: str | None = None
    source: str = "filename"

    def provenance(self) -> dict:
        return {
            "checkpoint_role": self.role,
            "checkpoint_path": str(self.path),
            "checkpoint_rank": self.rank,
            "checkpoint_sha256": self.sha256,
            "role_source": self.source,
        }


def ranked_entry(manifest: dict, rank: int = 1) -> dict:
    """The entry of a ranked retention manifest at ``rank``, or a refusal saying why there is none.

    The single reader of a manifest: consumers that need the checkpoint a task metric chose call this
    rather than indexing ``checkpoints[0]``, so "rank 1" means the same thing -- and carries the same
    refusals -- everywhere. Retained top-k candidates are addressed by rank. Both retention schemas
    are read; a v2 retention is only readable once its fit has completed (see ``RETENTION_SCHEMAS``).
    """
    schema = manifest.get("schema_version")
    if schema not in RETENTION_SCHEMAS:
        raise CheckpointRoleError(f"unsupported scientific retention schema {schema!r}; supported: {RETENTION_SCHEMAS}")
    if schema == RETENTION_SCHEMA_V2 and manifest.get("status") != RETENTION_COMPLETED_STATUS:
        raise CheckpointRoleError(
            f"a {RETENTION_SCHEMA_V2} retention with status {manifest.get('status')!r} (generation "
            f"{manifest.get('generation')!r}) describes a fit still in progress: its rank-{rank} entry is the best "
            f"so far, not a selection. Only a {RETENTION_COMPLETED_STATUS!r} retention is persisted scientific authority."
        )
    entries = manifest.get("checkpoints") or []
    ranked = [entry for entry in entries if entry.get("rank") == rank]
    if len(ranked) != 1:
        raise CheckpointRoleError(f"a retention manifest must declare exactly one rank-{rank} checkpoint, found {len(ranked)}")
    entry = ranked[0]
    if entry.get("metadata_incomplete"):
        raise CheckpointRoleError(
            f"rank-{rank} checkpoint {entry.get('path')!r} carries incomplete retention metadata -- it was "
            "recovered from a state written before ranked provenance existed, so its digest, epoch "
            "and selection cohort are unknown. It cannot be the authority for a measurement; "
            "there is no fallback."
        )
    if not entry.get("path") or not entry.get("sha256"):
        raise CheckpointRoleError(f"rank-{rank} checkpoint entry names no path or no digest: {entry!r}")
    return entry


def checkpoint_file(run_dir, role: str) -> Path:
    """Where a non-ranked file-backed role is written by the training callbacks."""
    require_role(role)
    if role not in (BEST, LAST):
        raise CheckpointRoleError(f"{role!r} is not written under a fixed filename; resolve it through the run's manifest")
    return Path(run_dir) / "checkpoints" / f"{role}.ckpt"


def resolve_persisted(run_dir, role: str, *, rank: int = 1, verify_digest: bool = True) -> ResolvedCheckpoint:
    """The file a finished run's ``role`` names, with the provenance of how it was identified.

    ``scientific_best`` (and any other ranked role) is read from the run's own ranked retention
    manifest -- never a glob, never ``best.ckpt``, never the newest file. There is no fallback: a run
    without a usable manifest cannot name its rank-1 checkpoint, and a measurement from an
    unidentified checkpoint is not a measurement of anything nameable. ``current`` has no file at all.
    """
    require_role(role)
    run_dir = Path(run_dir)
    if role == CURRENT:
        raise CheckpointRoleError(
            "'current' evaluates the in-memory end-of-fit weights and has no persisted checkpoint; "
            "a caller that needs a file must ask for a file-backed role"
        )
    if role not in RANKED_ROLES:
        path = checkpoint_file(run_dir, role)
        if not path.is_file():
            raise CheckpointRoleError(f"{run_dir} has no {role} checkpoint at {path}")
        return ResolvedCheckpoint(role=role, path=path, source="filename")

    manifest_path = run_dir / RETENTION_FILENAME
    if not manifest_path.is_file():
        raise CheckpointRoleError(
            f"{run_dir} has no {RETENTION_FILENAME}, so its rank-{rank} {role!r} checkpoint cannot be "
            f"identified. There is no fallback to best.ckpt, which means {ROLE_SEMANTICS[BEST]}."
        )
    import json

    try:
        entry = ranked_entry(json.loads(manifest_path.read_text()), rank)
    except CheckpointRoleError as exc:
        raise CheckpointRoleError(f"{run_dir}: {exc}") from exc
    path = Path(entry["path"])
    if not path.is_absolute():
        path = run_dir / path
    if not path.is_file():
        raise CheckpointRoleError(f"{run_dir} names rank-{rank} checkpoint {path}, but that file is not on disk.")
    digest = None
    if verify_digest:
        from functional.digest import sha256_file

        digest = sha256_file(path)
        if digest != entry["sha256"]:
            raise CheckpointRoleError(
                f"{run_dir}: rank-{rank} checkpoint {path} hashes to {digest}, but the retention manifest records "
                f"{entry['sha256']}. The file has changed since it was selected."
            )
    return ResolvedCheckpoint(role=role, path=path, rank=int(entry["rank"]), sha256=digest, source="retention_manifest")
