"""One spatial transform per synthetic contrast, applied with the same grid to image, regions and mask.

The transform is batchgeneratorsv2's ``SpatialTransform`` (the generator's own spatial operator):
elastic offsets, rotation and scaling composed into one sampling grid, so each array is resampled
once. The image is interpolated linearly, the region map and the mask with nearest neighbour, in the
same call. Its random draws come from numpy's and torch's global generators; they run here inside
``isolated_rng(seed)`` so a geometry is a pure function of its seed and leaves the caller's streams
untouched.
"""

from __future__ import annotations

import math
import numpy as np
import time
import torch
from dataclasses import dataclass
from modules.lightning_modules.ssl.rng import isolated_rng
from modules.synthetic.spec import GeometrySpec


@dataclass
class WarpedContrast:
    image: torch.Tensor  # canvas, float32
    regions: torch.Tensor  # canvas, int16
    mask: torch.Tensor  # canvas, bool
    record: dict


def spatial_transform(spec: GeometrySpec):
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform

    angle = math.radians(spec.rotation_degrees)
    return SpatialTransform(
        patch_size=spec.canvas,
        patch_center_dist_from_border=0,
        random_crop=False,
        p_elastic_deform=spec.p_elastic,
        elastic_deform_scale=spec.elastic_scale,
        elastic_deform_magnitude=spec.elastic_magnitude,
        p_rotation=spec.p_rotation,
        rotation=(-angle, angle),
        p_rot_per_axis=1.0,
        p_scaling=spec.p_scaling,
        scaling=spec.scaling,
        p_synchronize_scaling_across_axes=1.0 if spec.isotropic_scaling else 0.0,
        bg_style_seg_sampling=False,
        mode_seg="nearest",
        mode_image="bilinear",
    )


def _affine_record(affine) -> dict:
    if affine is None:
        return {"rotation_degrees": 0.0, "scale": 1.0, "affine": None}
    matrix = np.asarray(affine, dtype=np.float64)
    scale = abs(np.linalg.det(matrix)) ** (1.0 / 3.0)
    cosine = np.clip((np.trace(matrix / scale) - 1.0) / 2.0, -1.0, 1.0)
    return {
        "rotation_degrees": float(np.degrees(np.arccos(cosine))),
        "scale": float(scale),
        "affine": matrix.round(6).tolist(),
    }


def elastic_jacobian(offsets: torch.Tensor, mask: torch.Tensor) -> dict:
    """det(I + grad u) of the elastic offset field (voxels) over the transformed mask; <= 0 is a fold."""
    u = offsets.permute(3, 0, 1, 2).float()  # [3, X, Y, Z]
    g = [[d[mask] for d in torch.gradient(u[i])] for i in range(3)]  # g[i][j] = du_i/dx_j on the mask
    a, b, c = 1 + g[0][0], g[0][1], g[0][2]
    d, e, f = g[1][0], 1 + g[1][1], g[1][2]
    h, i, k = g[2][0], g[2][1], 1 + g[2][2]
    det = a * (e * k - f * i) - b * (d * k - f * h) + c * (d * i - e * h)
    if det.numel() == 0:
        return {"jacobian_min": None, "jacobian_max": None, "folded_voxels": 0}
    return {
        "jacobian_min": float(det.min()),
        "jacobian_max": float(det.max()),
        "jacobian_mean": float(det.mean()),
        "folded_voxels": int((det <= 0).sum()),
        "max_displacement_voxels": float(offsets.norm(dim=-1).max()),
    }


def _touches_border(mask: torch.Tensor) -> bool:
    return bool(
        mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any() or mask[:, :, 0].any() or mask[:, :, -1].any()
    )


def warp_contrast(
    image: torch.Tensor,
    regions: torch.Tensor,
    mask: torch.Tensor,
    spec: GeometrySpec,
    seed: int,
    *,
    transform=None,
    jacobian: bool = False,
    timings: dict | None = None,
) -> WarpedContrast:
    """Draw one geometry from ``seed`` and apply it to ``image``, ``regions`` and ``mask`` ([X, Y, Z] each).
    ``timings`` (a dict, measurements only) accumulates the parameter draw and the two resamplings, in seconds."""
    if not (image.shape == regions.shape == mask.shape) or image.ndim != 3:
        raise ValueError("image, regions and mask must be [X, Y, Z] arrays of one grid")
    transform = transform or spatial_transform(spec)
    image = image.float()[None]
    labels = torch.stack([regions.to(torch.int16), mask.to(torch.int16)])
    t0 = time.perf_counter()
    with isolated_rng(int(seed)):
        params = transform.get_parameters(image=image, segmentation=labels)
    t1 = time.perf_counter()
    warped_image = transform._apply_to_image(image, **params)[0]
    t2 = time.perf_counter()
    warped_labels = transform._apply_to_segmentation(labels, **params)
    if timings is not None:
        t3 = time.perf_counter()
        for key, seconds in (("geometry_params_s", t1 - t0), ("geometry_image_s", t2 - t1), ("geometry_labels_s", t3 - t2)):
            timings[key] = timings.get(key, 0.0) + seconds
    warped_regions, warped_mask = warped_labels[0], warped_labels[1] > 0
    if not torch.equal(warped_regions > 0, warped_mask):
        raise RuntimeError("the warped region map and mask disagree although they share one nearest-neighbour grid")
    record = _affine_record(params["affine"])
    record.update(
        {
            "seed": int(seed),
            "elastic": params["elastic_offsets"] is not None,
            "mask_voxels_source": int(mask.sum()),
            "mask_voxels_warped": int(warped_mask.sum()),
            "touches_canvas_border": _touches_border(warped_mask),
        }
    )
    if jacobian and params["elastic_offsets"] is not None:
        record.update(elastic_jacobian(params["elastic_offsets"], warped_mask))
    return WarpedContrast(image=warped_image, regions=warped_regions, mask=warped_mask, record=record)
