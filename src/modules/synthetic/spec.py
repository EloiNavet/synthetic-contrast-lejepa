"""Configuration of spatial and intensity transforms and the multi-scale view layout."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


def _pair(value, name: str, *, low: float | None = None, high: float | None = None) -> tuple[float, float]:
    pair = tuple(float(v) for v in value)
    if len(pair) != 2 or pair[0] > pair[1]:
        raise ValueError(f"{name} must be an ordered pair, got {value!r}")
    if (low is not None and pair[0] < low) or (high is not None and pair[1] > high):
        raise ValueError(f"{name} must lie in [{low}, {high}], got {pair}")
    return pair


def _probability(value, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a probability, got {value}")
    return value


def _size(value, name: str, *, minimum: int = 1) -> tuple[int, int, int]:
    size = tuple(int(v) for v in value)
    if len(size) != 3 or min(size) < minimum:
        raise ValueError(f"{name} must be three integers >= {minimum}, got {value!r}")
    return size


def _strict(config: dict, allowed: set[str], where: str) -> dict:
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown {where} keys {unknown}; allowed {sorted(allowed)}")
    return config


@dataclass(frozen=True)
class GeometrySpec:
    """One spatial transform per contrast (batchgeneratorsv2 ``SpatialTransform``, one composed grid).

    ``canvas`` is the output grid (source voxels, 1 mm), larger than the 181x217x181 MNI source so that
    rotation and zoom keep the brain inside it. ``scaling`` follows the library's convention: values
    above 1 make objects smaller. For an elastic transform, the offset
    field's Gaussian sigma is ``elastic_scale`` times the canvas edge, its maximum displacement is
    ``elastic_magnitude`` voxels.
    """

    canvas: tuple[int, int, int] = (224, 256, 224)
    p_rotation: float = 1.0
    rotation_degrees: float = 15.0
    p_scaling: float = 1.0
    scaling: tuple[float, float] = (0.9, 1.1)
    isotropic_scaling: bool = True
    p_elastic: float = 0.3
    elastic_scale: tuple[float, float] = (0.03, 0.06)
    elastic_magnitude: tuple[float, float] = (0.0, 4.0)
    attempts: int = 3

    @classmethod
    def from_config(cls, config: dict | None) -> "GeometrySpec":
        cfg = _strict(dict(config or {}), set(cls.__dataclass_fields__), "geometry")
        default = cls()
        spec = cls(
            canvas=_size(cfg.get("canvas", default.canvas), "geometry.canvas", minimum=32),
            p_rotation=_probability(cfg.get("p_rotation", default.p_rotation), "geometry.p_rotation"),
            rotation_degrees=float(cfg.get("rotation_degrees", default.rotation_degrees)),
            p_scaling=_probability(cfg.get("p_scaling", default.p_scaling), "geometry.p_scaling"),
            scaling=_pair(cfg.get("scaling", default.scaling), "geometry.scaling", low=0.1),
            isotropic_scaling=bool(cfg.get("isotropic_scaling", default.isotropic_scaling)),
            p_elastic=_probability(cfg.get("p_elastic", default.p_elastic), "geometry.p_elastic"),
            elastic_scale=_pair(cfg.get("elastic_scale", default.elastic_scale), "geometry.elastic_scale", low=0.0),
            elastic_magnitude=_pair(
                cfg.get("elastic_magnitude", default.elastic_magnitude), "geometry.elastic_magnitude", low=0.0
            ),
            attempts=int(cfg.get("attempts", default.attempts)),
        )
        if not 0.0 <= spec.rotation_degrees <= 180.0 or spec.attempts < 1:
            raise ValueError("geometry.rotation_degrees must be in [0, 180] and geometry.attempts >= 1")
        return spec


@dataclass(frozen=True)
class AppearanceSpec:
    """Per-view intensity operator probabilities and ranges."""

    bias_field_p: float = 0.125
    bias_field_scale: tuple[float, float] = (0.025, 0.05)
    bias_field_std: tuple[float, float] = (0.1, 0.6)
    blur_p: float = 0.1
    blur_sigma: tuple[float, float] = (0.5, 4.0)
    lowres_p: float = 0.25
    lowres_scale_iso: tuple[float, float] = (0.25, 1.0)
    lowres_scale_aniso: tuple[float, float] = (0.125, 1.0)
    lowres_prob_iso: float = 0.1
    inverted_gamma_p: float = 0.05
    gamma_p: float = 0.15
    gamma_range: tuple[float, float] = (0.7, 1.5)
    clip_percentiles: tuple[float, float] = (0.5, 99.5)
    noise_p: float = 0.05
    noise_variance: tuple[float, float] = (0.0, 0.1)
    brightness_p: float = 0.075
    brightness_range: tuple[float, float] = (0.75, 1.25)
    contrast_p: float = 0.075
    contrast_range: tuple[float, float] = (0.75, 1.25)

    @classmethod
    def from_config(cls, config: dict | None) -> "AppearanceSpec":
        cfg = _strict(dict(config or {}), set(cls.__dataclass_fields__), "appearance")
        default = asdict(cls())
        values = {}
        for name, fallback in default.items():
            raw = cfg.get(name, fallback)
            if name.endswith("_p") or name == "lowres_prob_iso":
                values[name] = _probability(raw, f"appearance.{name}")
            else:
                values[name] = _pair(raw, f"appearance.{name}", low=0.0)
        if values["clip_percentiles"][1] > 100.0:
            raise ValueError("appearance.clip_percentiles must lie in [0, 100]")
        return cls(**values)


@dataclass(frozen=True)
class MultiContrastViewSpec:
    n_contrasts: int = 4
    locals_per_contrast: int = 3
    global_size: tuple[int, int, int] = (160, 160, 160)
    global_margin: float = 0.05
    local_crop_voxels: int = 96
    local_size: tuple[int, int, int] = (96, 96, 96)
    min_foreground_fraction: float = 0.80
    max_pairwise_overlap: float = 0.5
    diversity_attempts: int = 64
    validation_seed: int = 20261017
    geometry: GeometrySpec = field(default_factory=GeometrySpec)
    appearance: AppearanceSpec = field(default_factory=AppearanceSpec)
    source: str = "synth"

    ENCODER_STRIDE = 32

    @property
    def num_views(self) -> int:
        return self.n_contrasts * (1 + self.locals_per_contrast)

    @property
    def global_indices(self) -> tuple[int, ...]:
        return tuple(range(self.n_contrasts))

    def contrast_of_view(self, view: int) -> int:
        if view < self.n_contrasts:
            return view
        return (view - self.n_contrasts) // self.locals_per_contrast

    def encoder_input_voxels(self) -> int:
        return self.n_contrasts * math.prod(self.global_size) + self.n_contrasts * self.locals_per_contrast * math.prod(
            self.local_size
        )

    def as_record(self) -> dict:
        record = asdict(self)
        if self.source == "synth":
            del record["source"]
        return record

    @classmethod
    def from_config(cls, config: dict | None) -> "MultiContrastViewSpec":
        cfg = dict(config or {})
        allowed = {
            "kind",
            "num_views",
            "num_val_views",
            "output_size",
            "framework_gpu_transforms",
            "n_contrasts",
            "locals_per_contrast",
            "global",
            "local",
            "geometry",
            "appearance",
            "validation_seed",
            "source",
        }
        _strict(cfg, allowed, "ssl.views (synthetic_multicontrast_3d)")
        if bool(cfg.get("framework_gpu_transforms", False)):
            raise ValueError("synthetic_multicontrast_3d views are complete on CPU; framework_gpu_transforms must be false")
        global_cfg = _strict(dict(cfg.get("global", {}) or {}), {"output_size", "margin"}, "ssl.views.global")
        local_cfg = _strict(
            dict(cfg.get("local", {}) or {}),
            {"crop_voxels", "output_size", "min_foreground_fraction", "max_pairwise_overlap", "diversity_attempts"},
            "ssl.views.local",
        )
        default = cls()
        spec = cls(
            n_contrasts=int(cfg.get("n_contrasts", default.n_contrasts)),
            locals_per_contrast=int(cfg.get("locals_per_contrast", default.locals_per_contrast)),
            global_size=_size(global_cfg.get("output_size", default.global_size), "global.output_size"),
            global_margin=float(global_cfg.get("margin", default.global_margin)),
            local_crop_voxels=int(local_cfg.get("crop_voxels", default.local_crop_voxels)),
            local_size=_size(local_cfg.get("output_size", default.local_size), "local.output_size"),
            min_foreground_fraction=_probability(
                local_cfg.get("min_foreground_fraction", default.min_foreground_fraction), "local.min_foreground_fraction"
            ),
            max_pairwise_overlap=_probability(
                local_cfg.get("max_pairwise_overlap", default.max_pairwise_overlap), "local.max_pairwise_overlap"
            ),
            diversity_attempts=int(local_cfg.get("diversity_attempts", default.diversity_attempts)),
            validation_seed=int(cfg.get("validation_seed", default.validation_seed)),
            geometry=GeometrySpec.from_config(cfg.get("geometry")),
            appearance=AppearanceSpec.from_config(cfg.get("appearance")),
            source=str(cfg.get("source", default.source)),
        )
        if spec.source not in {"synth", "real_t1"}:
            raise ValueError(f"source must be synth or real_t1, got {spec.source!r}")
        if spec.n_contrasts < 2 and spec.locals_per_contrast < 1:
            raise ValueError("LeJEPA needs at least two views per subject")
        if spec.n_contrasts < 1 or spec.locals_per_contrast < 0 or spec.diversity_attempts < 1:
            raise ValueError("n_contrasts >= 1, locals_per_contrast >= 0 and diversity_attempts >= 1 are required")
        if not 0.0 <= spec.global_margin < 1.0:
            raise ValueError("global.margin must be in [0, 1)")
        for name in ("global_size", "local_size"):
            if any(side % cls.ENCODER_STRIDE for side in getattr(spec, name)):
                raise ValueError(f"{name} {getattr(spec, name)} must be a multiple of {cls.ENCODER_STRIDE} per side")
        if spec.local_crop_voxels < 8 or spec.local_crop_voxels > min(spec.geometry.canvas):
            raise ValueError("local.crop_voxels must be in [8, min(canvas)]")
        return spec
