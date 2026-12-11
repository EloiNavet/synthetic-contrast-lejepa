"""Lightning lifecycle for the shared-encoder LeJEPA objective."""

import logging
import torch
from modules.lightning_modules.base_module import BaseModule
from modules.lightning_modules.ssl.lejepa import LeJEPAObjective
from modules.synthetic.spec import MultiContrastViewSpec
from torch import nn


class LeJEPASelfSupervisedModule(BaseModule):
    def __init__(
        self,
        model: nn.Module,
        *args,
        ssl_jepa,
        log_every_n_steps=50,
        log_images_every_n_epoch=None,
        enable_mse_loss=False,
        **kwargs,
    ):
        if ssl_jepa["objective"] != "lejepa" or enable_mse_loss:
            raise ValueError("the encoder is trained with LeJEPA")
        super().__init__(model, *args, **kwargs)
        object.__setattr__(self, "_online_model", self.model)
        self.log_every_n_steps = int(log_every_n_steps)
        self.synthetic_multicontrast = True
        self.synthetic_view_spec = MultiContrastViewSpec.from_config(ssl_jepa["views"])
        self.num_views = self.num_val_views = self.synthetic_view_spec.num_views
        self.register_buffer("_ssl_microbatch_count", torch.zeros((), dtype=torch.long))
        stages = len(model.encoder_feature_channels)
        self.register_buffer("_jepa_trained_encoder_stages", torch.tensor(stages, dtype=torch.long))
        self.register_buffer("_jepa_encoder_stage_total", torch.tensor(stages, dtype=torch.long))
        for name in (
            "decoder",
            "decoder_films",
            "stage2_factorized_head",
            "stage2_anatomy_projector",
            "stage2_decoder",
            "head_demo",
            "head_patho",
            "scanner_embedding_head",
            "scanner_classifiers",
            "inv_embedding_head",
            "inv_discriminators",
            "head_stage1_anatomy",
            "modality_embedding",
            "encoder_films",
        ):
            component = getattr(model, name, None)
            if component is not None:
                component.requires_grad_(False)
        head = ssl_jepa["lejepa"]
        self.abort_on_nonfinite = bool(head["abort_on_nonfinite"])
        self.lejepa = LeJEPAObjective(
            feature_dim=head["feature_dim"],
            proj_dim=head["proj_dim"],
            hidden_dim=head["projector_hidden_dim"],
            lambda_reg=head["lambda_reg"],
            regularizer=ssl_jepa["regularizer"],
            collapse_std_threshold=head["collapse_std_threshold"],
            reference_view_indices=self.synthetic_view_spec.global_indices,
        )
        self.feature_dim = self.lejepa.feature_dim

    def _check_health(self, metrics: dict[str, torch.Tensor], *, stage: str) -> None:
        if not torch.isfinite(metrics["loss"]):
            message = f"LeJEPA {stage} loss is non-finite at global_step={int(self.global_step)}."
            if self.abort_on_nonfinite:
                raise RuntimeError(message)
            logging.warning(message)
        proj_std = float(metrics["proj_std"])
        if proj_std < self.lejepa.collapse_std_threshold:
            logging.warning(
                "Possible LeJEPA collapse at step %d: proj_std=%.4g < %.4g, dead_dims=%.3f.",
                int(self.global_step),
                proj_std,
                self.lejepa.collapse_std_threshold,
                float(metrics["dead_dims"]),
            )

    @staticmethod
    def _regularizer_log_values(metrics: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        values = {}
        for key, value in metrics.items():
            if key.startswith(("visreg", "sigreg", "vicreg", "global/", "local/")):
                values[f"{prefix}/{key}"] = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        return values

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        gradients = [
            parameter.grad for group in optimizer.param_groups for parameter in group["params"] if parameter.grad is not None
        ]
        if not gradients:
            raise RuntimeError("LeJEPA has no optimization gradients")
        finite = torch.stack([torch.isfinite(gradient).all() for gradient in gradients]).all().to(torch.int32)
        # Every rank makes the same integrity decision, independently of the diagnostic
        # representation-collapse thresholds, which do not stop this campaign.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not bool(finite):
            raise RuntimeError("LeJEPA optimization gradients are non-finite")
        if int(self.global_step) % max(1, int(self.log_every_n_steps)) == 0:
            values = {"train/lejepa/gradients_finite": finite.float()}
            for name, model in (("encoder", self._online_model.encoder), ("projector", self.lejepa.projector)):
                squares = [p.grad.detach().float().square().sum() for p in model.parameters() if p.grad is not None]
                if squares:
                    values[f"train/lejepa/{name}_grad_norm"] = torch.stack(squares).sum().sqrt()
            self.log_dict(values, on_step=True, on_epoch=False, sync_dist=True)
