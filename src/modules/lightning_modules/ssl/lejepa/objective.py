"""Multi-view LeJEPA with sketched isotropic Gaussian regularization."""

from __future__ import annotations

import torch
import torch.nn as nn
from modules.lightning_modules.ssl.objectives.distributional import KINDS, regularizer_loss
from modules.lightning_modules.ssl.objectives.invariance import multiview_invariance, projection_diagnostics
from modules.lightning_modules.ssl.projector import build_projector_mlp


class LeJEPAObjective(nn.Module):
    """Shared projector + multi-view invariance + distribution regularizer."""

    def __init__(
        self,
        feature_dim: int,
        proj_dim: int = 256,
        hidden_dim: int = 1024,
        lambda_reg: float = 0.9,
        regularizer: dict | None = None,
        collapse_std_threshold: float = 0.01,
        reference_view_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(lambda_reg) <= 1.0:
            raise ValueError(f"lambda_reg must be in [0, 1], got {lambda_reg}.")
        regularizer = dict(regularizer or {})
        kind = str(regularizer.get("kind", "none")).strip().lower()
        if kind not in KINDS:
            raise ValueError(f"LeJEPA needs ssl.regularizer.kind in {list(KINDS)}, got {kind!r}.")
        self.reference_view_indices = reference_view_indices
        self.feature_dim = int(feature_dim)
        self.proj_dim = int(proj_dim)
        self.lambda_reg = float(lambda_reg)
        self.regularizer_kind = kind
        self.regularizer_config = regularizer
        self.collapse_std_threshold = float(collapse_std_threshold)
        self.projector = build_projector_mlp(self.feature_dim, int(hidden_dim), self.proj_dim)

    def regularizer_kwargs(self, *, seed: int) -> dict:
        cfg = self.regularizer_config
        kwargs = {
            "num_slices": int(cfg.get("num_slices", 256)),
            "min_global_batch": int(cfg.get("min_global_batch", 16)),
            "global_step": int(seed),
        }
        if self.regularizer_kind == "sigreg":
            kwargs.update(
                statistic=str(cfg.get("statistic", "gathered")),
                directions=str(cfg.get("directions", "seeded_shared")),
                quadrature=str(cfg.get("quadrature", "symmetric")),
                domain_max=float(cfg.get("domain_max", 3.0)),
                knots=int(cfg.get("knots", 17)),
                direction_dtype=str(cfg.get("direction_dtype", "input")),
            )
        return kwargs

    def forward(self, embeddings: torch.Tensor, *, seed: int = 0) -> dict[str, torch.Tensor]:
        """LeJEPA loss from encoder embeddings shaped ``[views, batch, feature_dim]``.

        ``seed`` drives the seeded direction modes of the regularizer; the caller passes a
        per-microbatch, rank-identical counter so directions are fresh under accumulation.
        """
        if embeddings.ndim != 3:
            raise ValueError(f"LeJEPA expects [views, batch, feature_dim], got {tuple(embeddings.shape)}.")
        views, batch_size, feature_dim = embeddings.shape
        if views < 2:
            raise ValueError("LeJEPA requires at least two augmented views.")
        if batch_size < 1:
            raise ValueError("LeJEPA received an empty local batch.")
        if feature_dim != self.feature_dim:
            raise ValueError(f"LeJEPA feature width mismatch: expected {self.feature_dim}, got {feature_dim}.")

        # [V, B, D] -> [V*B, D] before the projector, so BatchNorm normalises over every view.
        projected = self.projector(embeddings.reshape(views * batch_size, feature_dim)).view(views, batch_size, self.proj_dim)
        invariance = (
            multiview_invariance(projected)
            if self.reference_view_indices is None
            else multiview_invariance(projected, reference_view_indices=self.reference_view_indices)
        )
        regularizer, regularizer_metrics = regularizer_loss(
            self.regularizer_kind, projected, **self.regularizer_kwargs(seed=seed)
        )
        loss = self.lambda_reg * regularizer + (1.0 - self.lambda_reg) * invariance
        output = {"loss": loss, "invariance": invariance, "regularizer": regularizer, "projected": projected}
        output.update(projection_diagnostics(projected, dead_std=self.collapse_std_threshold))
        if self.reference_view_indices is not None:
            reference = set(self.reference_view_indices)
            families = {"global": list(self.reference_view_indices), "local": [v for v in range(views) if v not in reference]}
            for name, indices in families.items():
                if indices:
                    output.update(
                        {
                            f"{name}/{key}": value
                            for key, value in projection_diagnostics(
                                projected[indices], dead_std=self.collapse_std_threshold
                            ).items()
                        }
                    )
        output.update(regularizer_metrics)
        return output
