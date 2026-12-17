"""Multi-scale LeJEPA with a regional-volume head and adaptive gradient weighting."""

from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from modules.lightning_modules.lejepa import LeJEPASelfSupervisedModule
from modules.synthetic import readout as readouts
from modules.synthetic.beta_control import BetaControl, term_gradients
from torch.utils.checkpoint import checkpoint
from typing import Any

MORPHOMETRIC_KEYS = {
    "n_regions",
    "region_label_ids",
    "region_lut_sha256",
    "output",
    "huber_delta",
    "beta_vol",
    "head_learning_rate",
    "beta_control",
    "view_weights",
}


class SyntheticMorphometricLeJEPAModule(LeJEPASelfSupervisedModule):
    def __init__(
        self,
        model: nn.Module,
        *args: Any,
        ssl_jepa: dict | None = None,
        morphometric: dict | None = None,
        encoder_chunk_size: int = 4,
        activation_checkpointing: bool = False,
        readout: str = "last",
        **kwargs: Any,
    ) -> None:
        readouts.check_model(model)
        if readout not in readouts.READOUTS:
            raise ValueError(f"readout must be one of {readouts.READOUTS}, got {readout!r}")
        # h_in feeds both heads: the projector's input width is the readout's, whatever the inherited recipe says.
        ssl_jepa = deepcopy(dict(ssl_jepa or {}))
        ssl_jepa.setdefault("lejepa", {})
        ssl_jepa["lejepa"] = dict(ssl_jepa["lejepa"], feature_dim=readouts.readout_dim(model, readout))
        super().__init__(model, *args, ssl_jepa=ssl_jepa, **kwargs)
        if not self.synthetic_multicontrast:
            raise ValueError("SyntheticMorphometricLeJEPAModule requires ssl.views.kind=synthetic_multicontrast_3d")
        cfg = dict(morphometric or {})
        unknown = sorted(set(cfg) - MORPHOMETRIC_KEYS)
        if unknown or not {"n_regions", "region_label_ids", "region_lut_sha256"} <= set(cfg):
            raise ValueError(f"morphometric block: unknown keys {unknown} or missing region LUT identity")
        self.n_regions = int(cfg["n_regions"])
        if len(cfg["region_label_ids"]) != self.n_regions:
            raise ValueError("morphometric.region_label_ids must list n_regions labels")
        self.region_label_ids = [int(v) for v in cfg["region_label_ids"]]
        self.region_lut_sha256 = str(cfg["region_lut_sha256"])
        self.morphometric_output = str(cfg.get("output", "linear"))
        if self.morphometric_output != "linear":
            raise ValueError("morphometric.output must be linear")
        self.huber_delta = float(cfg.get("huber_delta", 1.0))
        self.beta_vol = float(cfg.get("beta_vol", 0.0))
        if self.huber_delta <= 0 or self.beta_vol < 0:
            raise ValueError("morphometric.huber_delta must be > 0 and beta_vol >= 0")
        head_lr = cfg.get("head_learning_rate")
        self.head_learning_rate = None if head_lr is None else float(head_lr)
        if self.head_learning_rate is not None and not (0 < self.head_learning_rate < float("inf")):
            raise ValueError("morphometric.head_learning_rate must be a positive finite number")
        # L_vol's weight per view type: a weighted mean over views divided by the sum of the active weights. The default
        # (1, 1) is the plain mean over every view (the earlier arms, V_all); (1, 0) is V_global, the 4 global views.
        weights = dict(cfg.get("view_weights") or {"global": 1.0, "local": 1.0})
        if set(weights) != {"global", "local"}:
            raise ValueError("morphometric.view_weights needs exactly the keys global and local")
        self.view_weights = {k: float(v) for k, v in weights.items()}
        if self.view_weights != {"global": 1.0, "local": 1.0}:
            raise ValueError("all views must have unit weight for volumetric supervision")
        self.beta_control = None
        if cfg.get("beta_control"):
            if self.beta_vol <= 0:
                raise ValueError("morphometric.beta_control needs an initial beta_vol > 0 (the rule's beta_max)")
            self.beta_control = BetaControl.from_config(cfg["beta_control"], initial_beta=self.beta_vol)
        self.encoder_chunk_size = int(encoder_chunk_size)
        self.activation_checkpointing = bool(activation_checkpointing)
        if self.encoder_chunk_size < 1:
            raise ValueError("encoder_chunk_size must be >= 1")
        self.view_spec = self.synthetic_view_spec
        self.n_contrasts = self.view_spec.n_contrasts
        self.readout = readout
        self.stage_channels = readouts.stage_channels(self._online_model)
        self.morphometric_head = nn.Linear(self.feature_dim, self.n_regions)
        self._applied_optimizer_steps = 0
        self._skipped_optimizer_steps = 0

    # ------------------------------------------------------------------ encoding
    def _encode_multiscale(self, views: torch.Tensor) -> torch.Tensor:
        return readouts.encode_multiscale(self._online_model, views)

    def _encode_group(self, views: torch.Tensor) -> torch.Tensor:
        """``h_multi`` of same-shape views ``[N, 1, D, H, W]``, in chunks; optionally recompute the encoder in backward."""
        outputs = []
        for chunk in views.split(self.encoder_chunk_size):
            if self.activation_checkpointing and torch.is_grad_enabled():
                outputs.append(checkpoint(self._encode_multiscale, chunk, use_reentrant=False))
            else:
                outputs.append(self._encode_multiscale(chunk))
        return torch.cat(outputs, dim=0)

    def _direction_seed(self, *, training: bool) -> int:
        if training:
            return int(self._ssl_microbatch_count.item())
        return int(self.view_spec.validation_seed)

    def _views_and_targets(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spec = self.view_spec
        global_views, local_views, targets = batch["global_views"], batch["local_views"], batch["targets"]
        batch_size = global_views.shape[0]
        expected_global = (batch_size, spec.n_contrasts, 1, *spec.global_size)
        expected_local = (batch_size, spec.n_contrasts * spec.locals_per_contrast, 1, *spec.local_size)
        if tuple(global_views.shape) != expected_global or tuple(local_views.shape) != expected_local:
            raise ValueError(
                f"synthetic views {tuple(global_views.shape)} / {tuple(local_views.shape)} differ from the declared "
                f"{expected_global} / {expected_local}"
            )
        if tuple(targets.shape) != (batch_size, spec.num_views, self.n_regions):
            raise ValueError(f"targets {tuple(targets.shape)} differ from [B, {spec.num_views}, {self.n_regions}]")
        if not (torch.isfinite(global_views).all() and torch.isfinite(local_views).all() and torch.isfinite(targets).all()):
            raise RuntimeError("synthetic views or targets contain NaN/Inf")
        return global_views, local_views, targets

    def _forward_lejepa(self, batch: dict, *, num_views: int, training: bool, direction_seed: int | None = None):
        spec = self.view_spec
        global_views, local_views, targets = self._views_and_targets(batch)
        batch_size = global_views.shape[0]
        # View-major [V, B, ...]: the C globals, then the C*L locals; one encoder pass per shape group.
        g = global_views.transpose(0, 1).reshape(-1, *global_views.shape[2:])
        loc = local_views.transpose(0, 1).reshape(-1, *local_views.shape[2:])
        width = sum(self.stage_channels)
        h_multi = torch.cat(
            [
                self._encode_group(g).view(spec.n_contrasts, batch_size, width),
                self._encode_group(loc).view(-1, batch_size, width),
            ],
            dim=0,
        )
        embeddings = readouts.select(h_multi, self.readout, self.stage_channels)
        if embeddings.shape[-1] != self.feature_dim:
            raise RuntimeError(f"h_in has {embeddings.shape[-1]} columns, the heads expect {self.feature_dim}")
        # The projector runs once on all V * B rows (inside LeJEPAObjective): one BatchNorm population.
        seed = self._direction_seed(training=training) if direction_seed is None else int(direction_seed)
        metrics = self.lejepa(embeddings, seed=seed)
        metrics["h_multi"], metrics["h_in"] = h_multi, embeddings
        metrics["loss_lejepa"] = metrics["loss"]
        metrics.update(self._morphometric_terms(embeddings, targets.transpose(0, 1)))
        metrics["loss"] = metrics["loss_lejepa"] + self.beta_vol * metrics["vol"]
        projected = metrics["projected"].detach()
        centre = projected[: spec.n_contrasts].mean(dim=0, keepdim=True)
        metrics["invariance_global"] = (projected[: spec.n_contrasts] - centre).square().mean()
        metrics["invariance_local"] = (projected[spec.n_contrasts :] - centre).square().mean()
        return metrics, global_views[:, 0], embeddings

    def _morphometric_terms(self, embeddings: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """``embeddings`` [V, B, D], ``targets`` [V, B, R] -> the head's loss and its diagnostics."""
        spec = self.view_spec
        # The fractions are small (most below 0.05): the head and its loss stay in float32 under mixed precision.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            prediction = self.morphometric_head(embeddings.float())
        supervised = F.smooth_l1_loss(prediction, targets.float(), beta=self.huber_delta, reduction="none")
        vol = supervised.mean()
        detached = prediction.detach()
        error = (detached - targets).abs()
        present = targets > 0
        out = {
            "vol": vol,
            "vol_global": supervised[: spec.n_contrasts].mean().detach(),
            "vol_local": supervised[spec.n_contrasts :].mean().detach(),
            "vol_mae_macro": error.mean(dim=(0, 1)).mean(),
            "vol_mae_present": error[present].mean() if present.any() else error.new_zeros(()),
            "vol_mae_absent": error[~present].mean() if (~present).any() else error.new_zeros(()),
            "pred_sum_mean": detached.sum(-1).mean(),
            "pred_negative_fraction": (detached < 0).float().mean(),
            "target_sum_min": targets.sum(-1).min(),
            "target_sum_max": targets.sum(-1).max(),
            "target_zero_fraction_global": (targets[: spec.n_contrasts] == 0).float().mean(),
            "target_zero_fraction_local": (targets[spec.n_contrasts :] == 0).float().mean(),
            "target_regions_present_local": present[spec.n_contrasts :].sum(-1).float().mean(),
            "target_max_fraction": targets.max(),
        }
        for c in range(spec.n_contrasts):
            views = [c] + [spec.n_contrasts + c * spec.locals_per_contrast + j for j in range(spec.locals_per_contrast)]
            out[f"vol_contrast{c}"] = supervised[views].mean().detach()
        return out

    def _control_beta(self, metrics: dict[str, torch.Tensor], step: int) -> dict[str, float]:
        """Measure the three terms on this step's graph, update beta by the rule, reweigh this step's loss."""
        lam = float(self.lejepa.lambda_reg)
        params = [p for p in self._online_model.encoder.parameters() if p.requires_grad]
        trainer = self._trainer
        scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None) if trainer is not None else None
        scale = float(scaler.get_scale()) if scaler is not None else 1.0
        started = time.perf_counter()
        # The step runs inside the trainer's fp16 autocast region, but the optimizer's backward runs outside it. The
        # measurement's backward passes are taken outside it too: inside it, the scaled L_vol gradient on q's outputs
        # (beta x loss scale x residual / delta / N) is cast to fp16 and overflows once beta x scale exceeds about 1e9
        # (V_global's beta* = 69,000); below that the values are the same (the forward graph is unchanged).
        with torch.autocast(device_type=metrics["vol"].device.type, enabled=False):
            norms = term_gradients(
                {"pred": (1.0 - lam) * metrics["invariance"], "reg": lam * metrics["regularizer"], "vol": metrics["vol"]},
                params,
                beta=self.beta_control.beta,
                loss_scale=scale,
            )
        record = self.beta_control.update(step, norms)
        self.beta_vol = self.beta_control.beta
        metrics["loss"] = metrics["loss_lejepa"] + self.beta_vol * metrics["vol"]
        record["seconds"] = time.perf_counter() - started
        return record

    def _log_values(self, metrics: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        keys = (
            "loss",
            "loss_lejepa",
            "invariance",
            "invariance_global",
            "invariance_local",
            "regularizer",
            "proj_std",
            "dead_dims",
            "view_variance",
        )
        values = {f"{prefix}/{key}": metrics[key].detach() for key in keys if key in metrics}
        lam = float(self.lejepa.lambda_reg)
        values[f"{prefix}/invariance_weighted"] = ((1.0 - lam) * metrics["invariance"]).detach()
        values[f"{prefix}/regularizer_weighted"] = (lam * metrics["regularizer"]).detach()
        values[f"{prefix}/vol_weighted"] = (self.beta_vol * metrics["vol"]).detach()
        values.update(
            {
                f"{prefix}/{key}": value.detach()
                for key, value in metrics.items()
                if key.startswith(("vol", "pred_", "target_", "consistency_"))
            }
        )
        values.update(self._regularizer_log_values(metrics, prefix))
        return values

    def training_step(self, batch, batch_idx):
        metrics, x, _ = self._forward_lejepa(batch, num_views=self.num_views, training=True)
        self._check_health(metrics, stage="train")
        self._ssl_microbatch_count.add_(1)
        step = int(self.global_step)
        if self.beta_control is not None:
            if self.beta_control.due(step):
                record = self._control_beta(metrics, step)
                self.log_dict(
                    {f"train/beta_control/{k}": float(v) for k, v in record.items() if k != "step"},
                    on_step=True,
                    on_epoch=False,
                    batch_size=x.shape[0],
                )
            self.log_dict({"train/beta_control/beta_in_force": float(self.beta_vol)}, on_step=True, on_epoch=False)
        if step % max(1, int(self.log_every_n_steps)) == 0:
            values = self._log_values(metrics, "train/synthetic")
            subjects = batch["subject_index"]
            values["train/synthetic/distinct_subjects"] = float(len(set(subjects.tolist())))
            values["train/synthetic/duplicate_subjects"] = float(len(subjects) - len(set(subjects.tolist())))
            self.log_dict(values, on_step=True, on_epoch=False, sync_dist=True, batch_size=x.shape[0])
        return metrics["loss"]

    def validation_step(self, batch, batch_idx):
        metrics, x, _ = self._forward_lejepa(batch, num_views=self.num_val_views, training=False)
        self._check_health(metrics, stage="val")
        self.log_dict(
            self._log_values(metrics, "val/synthetic"),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=x.shape[0],
        )
        return metrics["loss"]

    #: Under fp16 mixed precision the GradScaler skips a step whose unscaled gradients overflow and lowers its
    #: scale; that is its normal calibration, not a divergence. This many overflows in a row is one.
    MAX_CONSECUTIVE_AMP_OVERFLOWS = 20

    def on_before_optimizer_step(self, optimizer):
        scaler = getattr(getattr(self.trainer, "precision_plugin", None), "scaler", None)
        if scaler is None:
            return super().on_before_optimizer_step(optimizer)
        finite = all(
            bool(torch.isfinite(p.grad).all())
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        )
        if finite:
            self._amp_overflows = 0
            self._applied_optimizer_steps += 1
            self.log_dict(
                {
                    "train/synthetic/amp_scale": float(scaler.get_scale()),
                    "train/synthetic/amp_applied_steps": float(self._applied_optimizer_steps),
                    "train/synthetic/amp_skipped_steps": float(self._skipped_optimizer_steps),
                },
                on_step=True,
                on_epoch=False,
            )
            return super().on_before_optimizer_step(optimizer)
        self._amp_overflows = getattr(self, "_amp_overflows", 0) + 1
        self._skipped_optimizer_steps += 1
        self.log_dict(
            {
                "train/synthetic/amp_overflow_skipped_step": 1.0,
                "train/synthetic/amp_scale": float(scaler.get_scale()),
                "train/synthetic/amp_skipped_steps": float(self._skipped_optimizer_steps),
            },
            on_step=True,
            on_epoch=False,
        )
        if self._amp_overflows >= self.MAX_CONSECUTIVE_AMP_OVERFLOWS:
            raise RuntimeError(f"{self._amp_overflows} consecutive fp16 overflows: the optimization diverged")
        return None

    def _parameter_groups(self) -> list[dict]:
        groups = super()._parameter_groups()
        if self.head_learning_rate is None:
            return groups
        head = {id(p) for p in self.morphometric_head.parameters()}
        split = []
        for group in groups:
            rest = [p for p in group["params"] if id(p) not in head]
            own = [p for p in group["params"] if id(p) in head]
            if rest:
                split.append({**group, "params": rest})
            if own:
                split.append(
                    {**group, "params": own, "name": f"{group['name']}_morphometric_head", "lr": self.head_learning_rate}
                )
        return split

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        super().on_save_checkpoint(checkpoint)
        checkpoint["synthetic_an"] = {
            "region_label_ids": self.region_label_ids,
            "region_lut_sha256": self.region_lut_sha256,
            "view_spec": self.view_spec.as_record(),
            "morphometric": {
                "output": self.morphometric_output,
                "huber_delta": self.huber_delta,
                "beta_vol": self.beta_vol,
                "head_learning_rate": self.head_learning_rate,
                "view_weights": dict(self.view_weights),
                "aggregation": None,
            },
            "readout": self.readout,
            "stage_channels": list(self.stage_channels),
            "lambda_reg": float(self.lejepa.lambda_reg),
        }
        if self.beta_control is not None:
            checkpoint["synthetic_an"]["beta_control"] = self.beta_control.state_dict()

    def restore_beta_control(self, meta: dict) -> None:
        """Set the controller (and beta_vol) to the state a checkpoint recorded; refuse a missing or foreign one."""
        state = (meta or {}).get("beta_control")
        if self.beta_control is None:
            if state is not None:
                raise ValueError("the checkpoint carries a beta_control state the module does not declare")
            return
        if state is None:
            raise ValueError("the module declares beta_control and the checkpoint carries no controller state")
        self.beta_control.load_state_dict(state)
        self.beta_vol = self.beta_control.beta
        if float(meta["morphometric"]["beta_vol"]) != self.beta_vol:
            raise ValueError("the checkpoint's beta_vol differs from its controller state")

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        super().on_load_checkpoint(checkpoint)
        self.restore_beta_control(checkpoint.get("synthetic_an"))
