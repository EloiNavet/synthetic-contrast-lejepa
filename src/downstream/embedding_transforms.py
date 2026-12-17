"""Train-fit feature conditioning, with compact regularized whitening when D exceeds N."""

from __future__ import annotations

import hashlib
import numpy as np
from dataclasses import dataclass
from functional.evaluation.cohorts import TrainingCohort
from functional.evaluation.experiment_contract import digest, require


def aggregate_embeddings(views, method="mean"):
    views = np.asarray(views, dtype=np.float64)
    require(views.ndim == 3 and min(views.shape) > 0 and np.isfinite(views).all(), "expected finite M x N x D embeddings")
    if method == "mean":
        return views.mean(axis=0)
    if method == "concat":
        return views.transpose(1, 0, 2).reshape(views.shape[1], -1)
    if method == "mean_std":
        return np.concatenate((views.mean(axis=0), views.std(axis=0, ddof=0)), axis=1)
    raise ValueError(f"unknown embedding aggregation {method}")


@dataclass(frozen=True)
class EmbeddingTransform:
    method: str
    mean: np.ndarray
    scale: np.ndarray
    directions: np.ndarray
    corrections: np.ndarray
    isotropic_scale: float
    metadata: dict

    @classmethod
    def fit(cls, cohort: TrainingCohort, case_ids, features, *, method="raw", alpha=0.1):
        require(isinstance(cohort, TrainingCohort), "conditioning requires sanctioned training rows")
        cohort.validate_rows(case_ids)
        x = np.asarray(features, dtype=np.float64)
        require(x.ndim == 2 and x.shape[0] == len(case_ids) and min(x.shape) > 0, "invalid training feature shape")
        require(np.isfinite(x).all(), "nonfinite training features")
        require(method in ("raw", "center", "zscore", "shrinkage_whitening"), "unknown conditioning method")
        n, d = x.shape
        mean = np.zeros(d) if method == "raw" else x.mean(axis=0)
        scale, directions, corrections, isotropic = np.ones(d), np.empty((0, d)), np.empty(0), 1.0
        metadata = {
            "schema_version": "fomo26-embedding-transform-v1",
            "method": method,
            "training": cohort.receipt,
            "n": n,
            "d": d,
            "ddof_standardization": 0,
            "feature_digest": digest(
                {
                    "shape": list(x.shape),
                    "dtype": str(x.dtype),
                    "sha256": hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
                }
            ),
        }
        if method == "zscore":
            scale = x.std(axis=0, ddof=0)
            metadata["constant_features"] = np.flatnonzero(scale == 0).tolist()
            scale[scale == 0] = 1.0
        elif method == "shrinkage_whitening":
            require(n >= 2 and np.isfinite(alpha) and 0 < alpha <= 1, "whitening needs N>=2 and 0<alpha<=1")
            centered = x - mean
            tau = float(np.sum(centered * centered) / ((n - 1) * d))
            require(tau > 0 and np.isfinite(tau), "whitening covariance has no finite positive trace")
            _, singular, directions = np.linalg.svd(centered, full_matrices=False)
            eigenvalues = singular**2 / (n - 1)
            beta = alpha * tau
            isotropic = beta**-0.5
            corrections = ((1 - alpha) * eigenvalues + beta) ** -0.5 - isotropic
            metadata.update(
                alpha=float(alpha),
                tau=tau,
                covariance_ddof=1,
                condition_upper_bound=float(((1 - alpha) * eigenvalues.max() + beta) / beta),
            )
        for array in (mean, scale, directions, corrections):
            array.setflags(write=False)
        return cls(method, mean, scale, directions, corrections, isotropic, metadata)

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        require(x.ndim == 2 and x.shape[1] == len(self.mean) and np.isfinite(x).all(), "incompatible transform input")
        centered = x - self.mean
        if self.method == "shrinkage_whitening":
            return centered * self.isotropic_scale + ((centered @ self.directions.T) * self.corrections) @ self.directions
        return centered / self.scale

    def artifact(self):
        payload = {
            "metadata": self.metadata,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "directions": self.directions.tolist(),
            "corrections": self.corrections.tolist(),
            "isotropic_scale": self.isotropic_scale,
        }
        return {**payload, "sha256": digest(payload)}

    @classmethod
    def from_artifact(cls, payload):
        value = {k: v for k, v in payload.items() if k != "sha256"}
        require(digest(value) == payload["sha256"], "conditioning artifact digest mismatch")
        arrays = [np.asarray(value[k], dtype=np.float64) for k in ("mean", "scale", "directions", "corrections")]
        d = value["metadata"]["d"]
        arrays[2] = arrays[2].reshape(-1, d)
        require(
            arrays[0].shape == arrays[1].shape == (d,) and arrays[3].shape == (len(arrays[2]),),
            "conditioning artifact shape mismatch",
        )
        require(all(np.isfinite(a).all() for a in arrays) and (arrays[1] > 0).all(), "invalid conditioning parameters")
        require(
            value["metadata"]["method"] in ("raw", "center", "zscore", "shrinkage_whitening"), "unknown conditioning artifact"
        )
        require(np.isfinite(value["isotropic_scale"]) and value["isotropic_scale"] > 0, "invalid whitening scale")
        for array in arrays:
            array.setflags(write=False)
        return cls(value["metadata"]["method"], *arrays, value["isotropic_scale"], value["metadata"])
