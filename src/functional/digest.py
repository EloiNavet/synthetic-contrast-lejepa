"""Canonical digests for self-describing JSON documents and for files on disk.

The repository pins evidence by content, so the *exact* bytes that get hashed are part of the
contract. Both functions here were re-implemented in a dozen modules with small, silent
differences -- some excluding one self-digest field, some excluding four, some none -- which is
precisely the kind of drift that turns "the digest does not match" into an afternoon of
archaeology.

``canonical_sha256`` exists because a document that carries its own digest cannot include that
field while computing it. Which field to exclude is the caller's business, so it is a required
keyword rather than a default that quietly does the wrong thing for the next caller.

Serialisation is fixed: ``sort_keys=True`` and ``separators=(",", ":")``. Do not change either.
They define the byte string that every recorded digest in this repository was computed over.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_sha256(payload: dict, *, digest_field: str) -> str:
    """SHA-256 of ``payload`` serialised canonically, with ``digest_field`` removed.

    ``digest_field`` names the key the digest will itself be stored under. Excluding exactly one
    field keeps the document self-verifying: recompute, compare, done.
    """
    body = {key: value for key, value in payload.items() if key != digest_field}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, read incrementally so a large checkpoint does not land in RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()
