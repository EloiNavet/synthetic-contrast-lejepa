"""Ordered vocabulary for the 133 regional volume targets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functional.paths import get_repo_root
from functools import lru_cache
from pathlib import Path

LUT_SCHEMA = "synthetic-an-region-lut-v1"
LUT_RELATIVE_PATH = Path("configs/projects/synthetic_an/region_lut_133.json")
EXTERNAL_CSF_LABEL = 1
LESION_SENTINEL_LABEL = 255


@dataclass(frozen=True)
class RegionLut:
    """The ordered region partition: ``label_ids[i]`` is the label of compact index ``i``."""

    label_ids: tuple[int, ...]
    names: tuple[str, ...]
    sha256: str

    @property
    def n_regions(self) -> int:
        return len(self.label_ids)

    def as_record(self) -> dict:
        return {"schema": LUT_SCHEMA, "sha256": self.sha256, "label_ids": list(self.label_ids), "names": list(self.names)}


def _sha256_canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def region_lut_from_document(document: dict) -> RegionLut:
    if document.get("schema") != LUT_SCHEMA:
        raise ValueError(f"region LUT schema must be {LUT_SCHEMA!r}, got {document.get('schema')!r}")
    regions = list(document.get("regions") or [])
    if [r.get("index") for r in regions] != list(range(len(regions))):
        raise ValueError("region LUT indices must be 0..R-1 in order")
    ids = tuple(int(r["label_id"]) for r in regions)
    if not ids or list(ids) != sorted(set(ids)) or ids[0] < 1 or ids[-1] >= LESION_SENTINEL_LABEL:
        raise ValueError("region LUT label ids must be unique, ascending and inside [1, 254]")
    if EXTERNAL_CSF_LABEL not in ids:
        raise ValueError("region LUT must contain the external-CSF label so that it partitions the mask")
    names = tuple(str(r["name"]) for r in regions)
    return RegionLut(label_ids=ids, names=names, sha256=_sha256_canonical({"label_ids": list(ids), "names": list(names)}))


@lru_cache(maxsize=None)
def load_region_lut(path: str | None = None) -> RegionLut:
    """The protocol's region LUT (the tracked file unless ``path`` names another)."""
    lut_path = Path(path) if path is not None else get_repo_root() / LUT_RELATIVE_PATH
    return region_lut_from_document(json.loads(lut_path.read_text()))
