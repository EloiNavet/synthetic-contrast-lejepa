"""Load aligned MRI volumes and provide the parent images for view extraction."""

import nibabel as nib
import numpy as np
import torch
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

MISSING_GENERATOR = "synthetic contrast generation is not part of this release"


@dataclass(frozen=True)
class Anatomy:
    t1: torch.Tensor
    regions: torch.Tensor
    mask: torch.Tensor


def load_anatomy(row: dict, directory: Path) -> Anatomy:
    images = [nib.load(directory / row[key]) for key in ("t1", "regions", "mask")]
    affine, shape = images[0].affine, images[0].shape
    if len(shape) != 3 or not np.allclose(nib.affines.voxel_sizes(affine), 1.0):
        raise ValueError("the anatomy must be a 3D image affinely registered to 1 mm MNI space")
    if any(img.shape != shape or not np.allclose(img.affine, affine) for img in images[1:]):
        raise ValueError("T1, regions and mask must share a grid")
    t1, labels, raw_mask = (np.asanyarray(img.dataobj) for img in images)
    mask = raw_mask != 0
    if not np.isfinite(labels).all() or not np.isin(raw_mask, [0, 1]).all():
        raise ValueError("the label map must be finite and the mask binary")
    if labels.min() < 0 or labels.max() > 254 or not np.equal(labels, labels.astype(np.int16)).all():
        raise ValueError("region labels must be integers in [0, 254]")
    if not np.array_equal(labels > 0, mask) or not np.any(labels == 1):
        raise ValueError("region labels, including external CSF (label 1), must partition the intracranial mask")
    if not np.isfinite(t1[mask]).all():
        raise FloatingPointError("nonfinite T1 values inside the intracranial mask")
    return Anatomy(
        torch.from_numpy(np.array(t1, dtype=np.float32, copy=True)),
        torch.from_numpy(np.array(labels, dtype=np.int16, copy=True)),
        torch.from_numpy(np.array(mask, copy=True)),
    )


def resolve_generator(reference: str | None):
    if reference is None:
        raise ValueError(MISSING_GENERATOR)
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError("use --generator module:callable")
    generator = getattr(import_module(module), name)
    if not callable(generator):
        raise TypeError("the generator must be callable")
    return generator


def parent_images(anatomy: Anatomy, n_contrasts: int, generator, seed: int) -> torch.Tensor:
    if generator is None:
        image = torch.where(anatomy.mask, anatomy.t1, 0)
        return image[None].repeat(n_contrasts, 1, 1, 1)
    images = torch.as_tensor(generator(anatomy, seed))
    if images.shape != (n_contrasts, *anatomy.t1.shape) or images.dtype != torch.float32 or images.device.type != "cpu":
        raise ValueError("the generator must return float32 CPU volumes on the anatomy grid")
    if not bool(torch.isfinite(images).all()) or bool((images[:, ~anatomy.mask] != 0).any()):
        raise ValueError("generated images must be finite and zero outside the mask")
    return images
