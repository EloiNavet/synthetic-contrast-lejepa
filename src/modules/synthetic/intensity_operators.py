"""Bias-field and low-resolution operators for single-view intensity augmentation."""

import torch
import torch.nn.functional as F
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from typing import Tuple


def generate_synthseg_style_bias_field(
    spatial_shape: Tuple[int, int, int],
    scale: float,
    std: float,
    device=None,
    dtype=None,
    clamp_range: Tuple[float, float] = (0.125, 8.0),
) -> torch.Tensor:
    grid_shape = tuple(max(2, int(round(dim * scale))) for dim in spatial_shape)
    small = torch.randn(1, 1, *grid_shape, device=device, dtype=dtype) * std
    field_log = F.interpolate(small, size=tuple(spatial_shape), mode="trilinear", align_corners=False)[0, 0]
    field = torch.exp(field_log)
    if clamp_range is not None:
        field.clamp_(min=clamp_range[0], max=clamp_range[1])
    return field


class SynthSegStyleBiasFieldTransform(ImageOnlyTransform):
    def __init__(
        self,
        scale: Tuple[float, float] = (0.025, 0.05),
        std: Tuple[float, float] = (0.1, 0.6),
        synchronize_channels: bool = True,
        p_per_channel: float = 1.0,
        clamp_range: Tuple[float, float] = (0.125, 8.0),
    ):
        super().__init__()
        self.scale = scale
        self.std = std
        self.synchronize_channels = synchronize_channels
        self.p_per_channel = float(p_per_channel)
        self.clamp_range = clamp_range

    def get_parameters(self, **data_dict) -> dict:
        img: torch.Tensor = data_dict["image"]
        c, *spatial_shape = img.shape
        device, dtype = img.device, img.dtype

        apply_idx = (torch.rand(c, device=device) < self.p_per_channel).nonzero(as_tuple=False).flatten()
        if apply_idx.numel() == 0:
            return {"apply_to_channel": apply_idx, "fields": None}

        def draw_one():
            s = float(torch.empty(1).uniform_(*self.scale).item())
            sd = float(torch.empty(1).uniform_(*self.std).item())
            return generate_synthseg_style_bias_field(
                tuple(spatial_shape), s, sd, device=device, dtype=dtype, clamp_range=self.clamp_range
            )

        if self.synchronize_channels:
            field = draw_one()
            fields = [field] * apply_idx.numel()
        else:
            fields = [draw_one() for _ in range(apply_idx.numel())]

        return {"apply_to_channel": apply_idx, "fields": fields}

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        idx: torch.Tensor = params["apply_to_channel"]
        fields = params["fields"]
        if fields is None or idx.numel() == 0:
            return img
        for k in range(idx.numel()):
            img[int(idx[k])].mul_(fields[k])
        return img


class SynthSegStyleLowResolutionTransform(SimulateLowResolutionTransform):
    def __init__(
        self,
        scale_iso: Tuple[float, float] = (0.25, 1.0),
        scale_aniso: Tuple[float, float] = (0.125, 1.0),
        prob_iso: float = 0.1,
        synchronize_channels: bool = False,
        p_per_channel: float = 1.0,
        allowed_channels: Tuple[int, ...] = None,
    ):
        # scale=scale_iso / synchronize_axes=True / ignore_axes=None here are only placeholders
        # for the base class's __init__ bookkeeping -- get_parameters() below never calls
        # sample_scalar with them, it samples scale_iso/scale_aniso/prob_iso directly.
        super().__init__(
            scale=scale_iso,
            synchronize_channels=synchronize_channels,
            synchronize_axes=True,
            ignore_axes=None,
            allowed_channels=allowed_channels,
            p_per_channel=p_per_channel,
        )
        self.scale_iso = scale_iso
        self.scale_aniso = scale_aniso
        self.prob_iso = prob_iso

    def get_parameters(self, **data_dict) -> dict:
        shape = data_dict["image"].shape
        n_axes = len(shape) - 1

        if self.allowed_channels is None:
            apply_to_channel = torch.where(torch.rand(shape[0]) < self.p_per_channel)[0]
        else:
            apply_to_channel = torch.as_tensor(
                [i for i in self.allowed_channels if torch.rand(1) < self.p_per_channel], dtype=torch.long
            )

        rows = []
        for _ in range(len(apply_to_channel)):
            if torch.rand(1).item() < self.prob_iso:
                s = torch.empty(1).uniform_(*self.scale_iso).item()
                rows.append([s] * n_axes)
            else:
                axis = int(torch.randint(0, n_axes, (1,)).item())
                s = torch.empty(1).uniform_(*self.scale_aniso).item()
                row = [1.0] * n_axes
                row[axis] = s
                rows.append(row)

        scales = torch.tensor(rows) if rows else torch.empty((0, n_axes))
        return {"apply_to_channel": apply_to_channel, "scales": scales}
