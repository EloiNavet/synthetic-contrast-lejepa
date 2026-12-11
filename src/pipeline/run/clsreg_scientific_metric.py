"""Publish the classification / regression scientific metric from ONE global producer.

Unlike segmentation, T1/T3/T5 need no second inference pass: ``ClsRegModule.validation_step`` already
accumulates the challenge metric (``MulticlassAUROC`` for classification, ``MeanAbsoluteError`` for
regression) over whatever the validation loader served. What was missing is the *guarantee about what
it served*, a record of it, and -- under DDP -- a statement of which rank's numbers count.

With ``training.validation.val_sampling: deterministic`` and no ``limit_val_batches`` truncation the
loader walks the cohort exactly once in dataset order, so that accumulated value is a genuine
full-cohort metric.

The distributed contract
------------------------
Every rank runs the diagnostic forwards over the SAME replicated cohort. That is deliberate: a
strided split would give the ranks unequal iteration counts, and a DDP-wrapped forward still runs
buffer-broadcast collectives, so unequal counts can hang rather than fail.

But only **rank 0** turns its accumulation into the scientific value. Its result and the subject
identities behind it are then **broadcast** to every other rank, which produce nothing of their own.
So a 7-subject cohort at ``world_size=4`` performs 28 diagnostic forwards and reduces over exactly 7
values -- once, globally.

**Nothing on this path is gathered.** A gather of the replicated per-rank predictions would feed the
reducer 7xW values, each subject counted W times, and the resulting metric would look entirely
plausible. Broadcast cannot do that: it only moves rank 0's already-reduced result outward. The
counters in ``distributed_counters`` record the asymmetry so a test can assert it.

Two cases where the number exists but means nothing are refused:

* a non-finite value;
* an AUROC over a cohort that does not contain both classes -- ``MulticlassAUROC`` returns a
  degenerate constant there rather than raising.

Refusals are decided on rank 0 and broadcast too, so every rank raises together instead of one rank
raising while the others block forever in the next collective.

Hook choice: lightning 2.4 calls callback ``on_validation_epoch_end`` *before* the LightningModule's,
and the module computes and logs the metric in its own hook. So this reads ``callback_metrics`` in
``on_validation_end``, which fires afterwards. It must be registered BEFORE
``ScientificMetricCheckpoint`` in the trainer's callback list, since that callback also acts on
``on_validation_end`` and callbacks fire in list order.
"""

from __future__ import annotations

import math
import torch
from dataclasses import asdict
from lightning.pytorch.callbacks import Callback
from pathlib import Path
from pipeline.run.distributed_counters import counters_for
from pipeline.run.scientific_metric_checkpoint import (
    ScientificMetricError,
    ScientificMetricMarker,
    cohort_digest,
    publish_scientific_metric,
)

#: Metric definition identity for the cls/reg path: the torchmetrics objects configured by
#: ``ClsRegModule.configure_metrics``, reduced by ``format_multilabel_metrics``.
METRIC_DEFINITION_VERSION = "fomo26-clsreg-torchmetrics-v1"


class ClsRegScientificMetric(Callback):
    def __init__(
        self,
        metric_name: str,
        mode: str,
        *,
        requires_both_classes: bool,
        expected_cohort_size: int,
        execution_id: str = "",
        metric_definition_version: str = METRIC_DEFINITION_VERSION,
        expected_classes: int | None = None,
    ) -> None:
        super().__init__()
        self.metric_name = str(metric_name)
        self.mode = str(mode)
        self.requires_both_classes = bool(requires_both_classes)
        self.expected_cohort_size = int(expected_cohort_size)
        self.execution_id = str(execution_id)
        self.metric_definition_version = str(metric_definition_version)
        self.expected_classes = expected_classes
        self._labels: list[float] = []
        self._paths: list[str] = []

    def on_validation_epoch_start(self, trainer, pl_module) -> None:
        self._labels = []
        self._paths = []
        counters_for(trainer).reset_per_validation()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        label = batch.get("CLSREG_label") if isinstance(batch, dict) else None
        paths = batch.get("file_path") if isinstance(batch, dict) else None
        counters = counters_for(trainer)
        if label is not None:
            values = torch.as_tensor(label).detach().cpu().reshape(-1)
            self._labels.extend(float(value) for value in values)
            # Replicated on every rank, on purpose: this is what keeps the collectives balanced.
            counters.diagnostic_forwards += len(values)
        if paths is not None:
            self._paths.extend([str(paths)] if isinstance(paths, str) else [str(value) for value in paths])

    # ------------------------------------------------------------------ producer

    def _rank_zero_payload(self, trainer) -> dict:
        """Everything rank 0 decides. Returns either a marker payload or a refusal to broadcast."""
        value = trainer.callback_metrics.get(self.metric_name, None)
        if self.metric_name in ("val/auroc_macro", "val/f1_macro") and self.expected_classes is not None:
            prefix = self.metric_name.removesuffix("_macro")
            components = [trainer.callback_metrics.get(f"{prefix}_{i}") for i in range(self.expected_classes)]
            if all(v is not None for v in components):
                value = torch.stack([torch.as_tensor(v) for v in components]).mean()
        if value is None:
            return {
                "error": (
                    f"the scientific monitor {self.metric_name!r} was not logged this validation. "
                    f"Available keys: {sorted(trainer.callback_metrics)}"
                )
            }
        value = float(torch.as_tensor(value).detach().cpu().item())
        if not math.isfinite(value):
            return {"error": f"{self.metric_name!r} is {value!r}; a non-finite metric cannot select a checkpoint."}

        seen = sorted(set(self._paths))
        if len(seen) != len(self._paths):
            return {
                "error": (
                    f"the validation cohort served {len(self._paths)} items for {len(seen)} distinct cases; "
                    "a scientific metric must see every subject exactly once. Is val_sampling deterministic "
                    "and limit_val_batches unset?"
                )
            }
        if self.expected_cohort_size and len(seen) != self.expected_cohort_size:
            return {
                "error": (
                    f"the validation cohort served {len(seen)} of {self.expected_cohort_size} declared "
                    "subjects; a truncated cohort is not the scientific cohort."
                )
            }
        if self.requires_both_classes:
            classes = {int(label) for label in self._labels}
            if len(classes) < 2 or (self.expected_classes is not None and classes != set(range(self.expected_classes))):
                return {
                    "error": (
                        f"{self.metric_name!r} is an AUROC but this validation cohort contains only "
                        f"class(es) {sorted(classes)}. AUROC is undefined on one class and must not "
                        "select a checkpoint."
                    )
                }

        marker = ScientificMetricMarker(
            value=value,
            metric_name=self.metric_name,
            mode=self.mode,
            epoch=int(trainer.current_epoch),
            global_step=int(trainer.global_step),
            execution_id=self.execution_id,
            # The cohort as the cohort authority holds it: each case's path resolved through its links (CohortAuthority
            # stores `Path(path).resolve()`, and the inference recomputes this digest from it, `validation_digest`). The
            # served path and the resolved one are the same file; they differ only where the converted root links its
            # tensors may use aliases that must resolve consistently.
            cohort_digest=cohort_digest(sorted(str(Path(path).resolve()) for path in seen)),
            metric_definition_version=self.metric_definition_version,
        )
        return {"marker": asdict(marker), "subject_ids": seen}

    def on_validation_end(self, trainer, pl_module) -> None:
        if getattr(trainer, "sanity_checking", False):
            return
        counters = counters_for(trainer)

        # ONE producer. Every other rank computes nothing and contributes nothing to the reducer,
        # even though it holds an identical accumulation -- consuming those too would count each
        # subject once per rank.
        payload = self._rank_zero_payload(trainer) if trainer.is_global_zero else None
        if trainer.is_global_zero and "marker" in payload:
            counters.scientific_forwards += len(payload["subject_ids"])
            counters.scientific_ids_produced_local += len(payload["subject_ids"])
            counters.reducer_inputs = len(payload["subject_ids"])
            counters.reducer_subject_ids = list(payload["subject_ids"])

        payload = trainer.strategy.broadcast(payload, src=0)
        counters.broadcasts_on_scientific_path += 1

        # A refusal is broadcast too: rank 0 raising alone would leave the others blocked in the
        # next collective rather than failing the run.
        if payload is None or "error" in (payload or {}):
            raise ScientificMetricError((payload or {}).get("error", "no scientific payload was broadcast"))

        if not trainer.is_global_zero:
            counters.scientific_ids_received_broadcast += len(payload["subject_ids"])

        publish_scientific_metric(trainer, ScientificMetricMarker(**payload["marker"]))
