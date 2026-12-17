"""Apply independent intensity perturbations to each view on its source grid."""

from __future__ import annotations

import torch
from modules.lightning_modules.ssl.rng import isolated_rng
from modules.synthetic.intensity_operators import SynthSegStyleBiasFieldTransform, SynthSegStyleLowResolutionTransform
from modules.synthetic.spec import AppearanceSpec


def normalize_in_mask(image: torch.Tensor, mask: torch.Tensor, percentiles: tuple[float, float]) -> torch.Tensor:
    """Clip to percentiles of the masked voxels, z-score over them, background 0."""
    values = image[mask]
    if values.numel() == 0:
        raise ValueError("cannot normalize a view with an empty mask")
    q = torch.tensor([percentiles[0] / 100.0, percentiles[1] / 100.0], dtype=torch.float64)
    sample = values.double()
    if sample.numel() > 16_000_000:  # torch.quantile's input limit; never reached on the 1 mm MNI grid
        sample = sample[:: sample.numel() // 16_000_000 + 1]
    low, high = torch.quantile(sample, q).tolist()
    clipped = image.clamp(low, high)
    inside = clipped[mask].double()
    mean, std = float(inside.mean()), float(inside.std(unbiased=False))
    out = (clipped - mean) / max(std, 1e-6)
    return torch.where(mask, out, torch.zeros_like(out)).float()


class AppearanceStage:
    def __init__(self, spec: AppearanceSpec):
        from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
        from batchgeneratorsv2.transforms.intensity.contrast import BGContrast, ContrastTransform
        from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
        from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
        from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform

        self.spec = spec
        self.stage_a = [
            (
                "bias_field",
                spec.bias_field_p,
                SynthSegStyleBiasFieldTransform(
                    scale=spec.bias_field_scale, std=spec.bias_field_std, synchronize_channels=False, p_per_channel=1.0
                ),
            ),
            (
                "blur",
                spec.blur_p,
                GaussianBlurTransform(
                    blur_sigma=spec.blur_sigma, synchronize_channels=False, synchronize_axes=False, p_per_channel=1.0
                ),
            ),
            (
                "low_resolution",
                spec.lowres_p,
                SynthSegStyleLowResolutionTransform(
                    scale_iso=spec.lowres_scale_iso,
                    scale_aniso=spec.lowres_scale_aniso,
                    prob_iso=spec.lowres_prob_iso,
                    synchronize_channels=False,
                    p_per_channel=1.0,
                ),
            ),
            (
                "inverted_gamma",
                spec.inverted_gamma_p,
                GammaTransform(
                    gamma=BGContrast(spec.gamma_range),
                    p_invert_image=1,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
            ),
            (
                "gamma",
                spec.gamma_p,
                GammaTransform(
                    gamma=BGContrast(spec.gamma_range),
                    p_invert_image=0,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
            ),
        ]
        self.stage_b = [
            (
                "noise",
                spec.noise_p,
                GaussianNoiseTransform(noise_variance=spec.noise_variance, p_per_channel=1, synchronize_channels=True),
            ),
            (
                "brightness",
                spec.brightness_p,
                MultiplicativeBrightnessTransform(
                    multiplier_range=BGContrast(spec.brightness_range), synchronize_channels=False, p_per_channel=1
                ),
            ),
            (
                "contrast",
                spec.contrast_p,
                ContrastTransform(
                    contrast_range=BGContrast(spec.contrast_range),
                    preserve_range=True,
                    synchronize_channels=False,
                    p_per_channel=1,
                ),
            ),
        ]

    @staticmethod
    def _run(stage, image: torch.Tensor) -> torch.Tensor:
        for _, probability, transform in stage:
            if torch.rand(1).item() < probability:
                params = transform.get_parameters(image=image)
                image = transform.apply({"image": image}, **params)["image"]
        return image

    def __call__(self, image: torch.Tensor, mask: torch.Tensor, seed: int) -> torch.Tensor:
        with isolated_rng(int(seed)):
            x = image.float()[None].clone()
            x = self._run(self.stage_a, x)
            x = normalize_in_mask(x[0], mask, self.spec.clip_percentiles)[None]
            x = self._run(self.stage_b, x)
        out = torch.where(mask, x[0], torch.zeros_like(x[0]))
        if not torch.isfinite(out).all():
            raise FloatingPointError("nonfinite view after intensity augmentation")
        return out
