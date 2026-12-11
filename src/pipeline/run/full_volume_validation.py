"""Full-volume, source-space segmentation validation -- the metric the challenge actually scores.

What it replaces
----------------
``SegmentationModule.validation_step`` predicts a single crop taken by ``CPU_seg_val_transforms``,
whose final stage is a *random* ``Torch_Crop`` with ``p_oversample_foreground=0.0``. For a target
occupying ~1e-5 of the volume that crop usually contains no foreground at all, so ``val/loss`` and
``val/dice`` describe a random patch rather than the case. Nothing in that path resembles what runs
at inference.

This callback runs the deployment operations instead, on the module's own configured policy:

    CPU_seg_test_transforms  ->  _sliding_window_predict_padded  ->  reverse_preprocessing
    ->  argmax  ->  dsc_nsd against the untouched source-space label

and reduces per-case, per-class values through ``functional.evaluation.seg_reduction`` -- the
same reducer the offline evaluator uses, so the monitor and the report cannot drift apart.

Cost and cadence
----------------
A full-volume pass over the cohort is expensive, so it runs every *n-th validation event*. The unit
is validation events, not epochs, precisely so it cannot silently intersect with
``check_val_every_n_epoch`` at the two cadences' least common multiple: with
``check_val_every_n_epoch=5`` and a cadence expressed in epochs, "every 3 epochs" would in fact mean
every 15. It always runs on the final epoch as well, so a run's last state is always measured.

Distribution
------------
The pass runs on global rank zero against the unwrapped module -- ``pl_module`` in a callback is the
LightningModule itself, and ``_sliding_window_predict_padded`` calls ``self.model`` directly, so no
DDP collective is involved. The resulting marker is then broadcast, so every rank publishes the same
value and the checkpoint callback's collectives stay balanced.
"""

from __future__ import annotations

import torch
from dataclasses import asdict
from functional.evaluation.metrics import dsc_nsd
from functional.evaluation.seg_reduction import METRIC_DEFINITION_VERSION, cohort_means
from functional.reverse_preprocessing import reverse_preprocessing
from functional.utils import fit_patch_size_to_image_size
from lightning.pytorch.callbacks import Callback
from modules.datasets.TrainDataset import SegTestDataset
from modules.transforms.presets import CPU_seg_test_transforms
from pipeline.run.distributed_counters import counters_for
from pipeline.run.scientific_metric_checkpoint import (
    ScientificMetricMarker,
    cohort_digest,
    publish_scientific_metric,
)
from pipeline.run.seg_validation_preflight import reoriented_source_geometry, subject_id_for

#: Logged metric names. One reduction, so one primary key: for Task 2, whose only foreground class is
#: 1, the mean over foreground classes IS the foreground DSC, and a second name for the same number
#: would only invite a config to monitor the alias while the report quotes the original.
FULL_VOLUME_DSC = "val/full_volume_dsc_fg_mean"
FULL_VOLUME_NSD = "val/full_volume_nsd_fg_mean"


class FullVolumeSegValidation(Callback):
    def __init__(
        self,
        val_files,
        n_classes: int,
        patch_size,
        runtime_target_spacing=None,
        every_n_validations: int = 1,
        nsd_tolerance_mm: float = 1.0,
        metric_name: str = FULL_VOLUME_DSC,
        mode: str = "max",
        execution_id: str = "",
        observers=(),
    ) -> None:
        super().__init__()
        #: Read-only consumers of each predicted case (``pipeline.run.observability.seg_panel``): ``wants(index)`` and
        #: ``observe(index, item=, image=, logits=, prediction=, reference=, per_class=, voxel_volume_mm3=)``. They see
        #: what this pass computed and change none of it.
        self.observers = list(observers)
        self.val_files = [str(path) for path in val_files]
        self.n_classes = int(n_classes)
        self.patch_size = list(patch_size)
        self.runtime_target_spacing = runtime_target_spacing
        self.every_n_validations = max(1, int(every_n_validations))
        self.nsd_tolerance_mm = float(nsd_tolerance_mm)
        self.metric_name = str(metric_name)
        self.mode = str(mode)
        self.execution_id = str(execution_id)
        self.cohort_digest = cohort_digest(subject_id_for(case) for case in self.val_files)
        self._validation_events = 0
        #: The last computed cohort summary, for provenance and for tests.
        self.last_summary: dict | None = None

    def state_dict(self):
        return {
            "validation_events": self._validation_events,
            "cohort_digest": self.cohort_digest,
            "cadence": self.every_n_validations,
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("cohort_digest") != self.cohort_digest or state_dict.get("cadence") != self.every_n_validations:
            raise ValueError("Full-volume resume changed the validation cohort or cadence")
        events = state_dict.get("validation_events")
        if type(events) is not int or events < 0:
            raise ValueError("Invalid full-volume validation counter")
        self._validation_events = events

    # ------------------------------------------------------------------ cadence

    def _is_final_epoch(self, trainer) -> bool:
        max_epochs = getattr(trainer, "max_epochs", None)
        return max_epochs is not None and int(trainer.current_epoch) + 1 >= int(max_epochs)

    def should_run(self, trainer) -> bool:
        """Cadence in validation events, plus an unconditional run on the final epoch."""
        return self._validation_events % self.every_n_validations == 0 or self._is_final_epoch(trainer)

    # ------------------------------------------------------------------ metric

    @torch.no_grad()
    def evaluate_cohort(self, pl_module) -> tuple[dict, list[dict]]:
        """Full-volume source-space DSC/NSD for every validation case. Rank-zero work."""
        dataset = SegTestDataset(
            self.val_files,
            transforms=CPU_seg_test_transforms(
                patch_size=self.patch_size,
                runtime_target_spacing=self.runtime_target_spacing,
            ),
        )
        was_training = pl_module.training
        pl_module.eval()
        cases, per_case_classes = [], []
        try:
            for index in range(len(dataset)):
                item = dataset[index]
                image = item["image"].unsqueeze(0).to(pl_module.device)
                patch_size = fit_patch_size_to_image_size(self.patch_size, list(image.shape[2:]))
                logits = pl_module._sliding_window_predict_padded(image, patch_size)
                src_logits = reverse_preprocessing(logits.float().cpu(), item["properties"])
                prediction = src_logits.argmax(dim=1)

                reference = item["src_label"]
                reference = reference[0] if isinstance(reference, (list, tuple)) else reference
                reference = reference.cpu()
                while reference.ndim > prediction.ndim:
                    reference = reference.squeeze(1)

                spacing, voxel_volume = reoriented_source_geometry(self.val_files[index], item["properties"])
                per_class = dsc_nsd(
                    prediction,
                    reference,
                    self.n_classes,
                    spacing=spacing,
                    nsd_tolerance_mm=self.nsd_tolerance_mm,
                )
                per_case_classes.append(per_class)
                for observer in self.observers:
                    if observer.wants(index):
                        observer.observe(
                            index,
                            item=item,
                            image=image,
                            logits=logits,
                            prediction=prediction,
                            reference=reference,
                            per_class=per_class,
                            voxel_volume_mm3=voxel_volume,
                        )
                cases.append(
                    {
                        "subject_id": subject_id_for(self.val_files[index]),
                        "case": self.val_files[index],
                        "spacing": list(spacing),
                        # Recorded, not recomputed downstream: this is abs(det(affine[:3, :3])),
                        # which is NOT the product of the spacing norms once the affine is oblique.
                        # A consumer deriving it from `spacing` would silently reintroduce the
                        # approximation `source_spacing_and_volume` exists to avoid.
                        "voxel_volume_mm3": voxel_volume,
                        "per_class": {str(key): dict(value) for key, value in per_class.items()},
                    }
                )
        finally:
            if was_training:
                pl_module.train()
        return cohort_means(per_case_classes), cases

    # ------------------------------------------------------------------ hook

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        counters_for(trainer).reset_per_validation()

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        run = self.should_run(trainer)
        # Counted on every rank so the cadence decision stays a pure function of identical state.
        self._validation_events += 1
        if not run or getattr(trainer, "sanity_checking", False):
            return

        counters = counters_for(trainer)
        payload = None
        if trainer.is_global_zero:
            summary, cases = self.evaluate_cohort(pl_module)
            self.last_summary = {"summary": summary, "cases": cases}
            # Rank 0 is the only rank that runs a full-volume forward at all: the other ranks do
            # not evaluate the cohort, they receive the result.
            counters.scientific_forwards += len(cases)
            counters.scientific_ids_produced_local += len(cases)
            counters.reducer_inputs = len(cases)
            counters.reducer_subject_ids = [case["subject_id"] for case in cases]
            payload = {
                "summary": summary,
                "marker": asdict(
                    ScientificMetricMarker(
                        value=float(summary["dsc"]),
                        metric_name=self.metric_name,
                        mode=self.mode,
                        epoch=int(trainer.current_epoch),
                        global_step=int(trainer.global_step),
                        execution_id=self.execution_id,
                        cohort_digest=self.cohort_digest,
                        metric_definition_version=METRIC_DEFINITION_VERSION,
                    )
                ),
            }
        payload = trainer.strategy.broadcast(payload, src=0)
        counters.broadcasts_on_scientific_path += 1
        if payload is None:
            return
        if not trainer.is_global_zero:
            counters.scientific_ids_received_broadcast += int(payload["summary"]["n_cases"])

        summary = payload["summary"]
        publish_scientific_metric(trainer, ScientificMetricMarker(**payload["marker"]))

        pl_module.log(FULL_VOLUME_DSC, float(summary["dsc"]), on_step=False, on_epoch=True, sync_dist=False)
        pl_module.log(FULL_VOLUME_NSD, float(summary["nsd"]), on_step=False, on_epoch=True, sync_dist=False)
        for key, value in summary["per_class"].items():
            pl_module.log(f"{FULL_VOLUME_DSC}_c{key}", float(value["dsc"]), on_step=False, on_epoch=True, sync_dist=False)
