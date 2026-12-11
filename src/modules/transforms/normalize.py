"""The presets' intensity normalization: the volume-wise z-score, unless the corpus normalized the case already.

A conversion may normalize a case itself when its contract asks for statistics the volume-wise z-score cannot give
(``pipeline.data_prep.inhouse_convert``: a z-score whose mean and standard deviation come from the brain mask). It
then says so in the case's sidecar (``<scan>.pkl``, key ``NORMALIZED_AT_CONVERSION``), and every preset that
normalizes -- training, validation, the full-volume pass, inference, the frozen-encoder embedding -- leaves that case
as it is, so no case is normalized twice and every stage sees the same intensities. A case whose sidecar does not say
so (every historical corpus) is z-scored over its whole volume exactly as before.

The sidecar is also where a contract's padding rule reaches the presets (``PAD_VALUE_AT_CONVERSION``, read by
``modules.transforms.pad.Torch_Pad``): what a case declares travels with the case, so it is the same for every encoder
and every stage, and a case that declares nothing keeps the historical convention.
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from gardening_tools.modules.transforms.normalize import Torch_Normalize as _VolumeNormalize
from pathlib import Path

#: The sidecar (and data-dict) key a conversion sets when it normalized the case; its value describes how.
NORMALIZED_AT_CONVERSION = "normalized_at_conversion"
#: The sidecar (and data-dict) key a conversion sets when the contract fixes the value padding surrounds the case with.
PAD_VALUE_AT_CONVERSION = "pad_value_at_conversion"


@lru_cache(maxsize=65536)
def _sidecar(path: str) -> dict:
    sidecar = Path(path).with_suffix(".pkl")
    if not sidecar.is_file():
        return {}
    with sidecar.open("rb") as handle:
        properties = pickle.load(handle)
    return properties if isinstance(properties, dict) else {}


def conversion_declaration(data_dict: dict, key: str):
    """What the conversion declared under ``key`` for this case (``None`` when it declared nothing): the data dict's
    own key, else its ``properties``, else the sidecar beside its ``.pt`` file. Zero is a declaration."""
    if data_dict.get(key) is not None:
        return data_dict[key]
    properties = data_dict.get("properties")
    if isinstance(properties, dict) and properties.get(key) is not None:
        return properties[key]
    path = data_dict.get("file_path")
    if isinstance(path, str) and path.endswith(".pt"):
        return _sidecar(path).get(key)
    return None


def normalized_at_conversion(data_dict: dict):
    """How the conversion normalized this case, ``None`` when it did not."""
    return conversion_declaration(data_dict, NORMALIZED_AT_CONVERSION)


def pad_value_at_conversion(data_dict: dict):
    """The constant this case's contract pads it with, ``None`` when it declares none."""
    return conversion_declaration(data_dict, PAD_VALUE_AT_CONVERSION)


class Torch_Normalize(_VolumeNormalize):
    """gardening_tools' ``Torch_Normalize`` that skips a case the conversion already normalized
    (``normalized_at_conversion``). It keeps the stage's name on purpose: the composition audits and tests that pin
    the historical presets key on it, and for every case without a declaration it behaves exactly as the original."""

    def __call__(self, data_dict):
        if self.normalize and normalized_at_conversion(data_dict):
            return data_dict
        return super().__call__(data_dict)
