import logging
import numpy as np
import os
import torch
import torch.nn as nn
import torchmetrics.functional

try:
    import wandb
except ImportError:
    wandb = None

from functional.evaluation.metrics import dsc_nsd
from functional.metrics.utils import format_multilabel_metrics
from functional.reverse_preprocessing import reverse_preprocessing

# Use the asparagus copy of fit_patch_size_to_image_size: identical to gardening_tools' except it never
# floors an axis shorter than 32 voxels to a zero-size patch, which crashed sliding-window
# inference at test time. fit_image_to_patch_size gives the padded target so the image is never smaller
# than the patch.
from functional.utils import fit_image_to_patch_size, fit_patch_size_to_image_size
from gardening_tools.functional.metrics import (
    FN,
    FP,
    TP,
    dice,
    f1,
    jaccard,
    precision,
    sensitivity,
    specificity,
    total_pos_gt,
    total_pos_pred,
    volume_similarity,
)
from gardening_tools.functional.paths.write import save_json
from gardening_tools.modules.losses.deep_supervision import DeepSupervisionLoss
from gardening_tools.modules.losses.DiceCE import DiceCE
from gardening_tools.modules.metrics import GeneralizedDiceScore
from modules.lightning_modules.base_module import BaseModule
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassF1Score
from torchvision import transforms
from typing import Optional

#: Sliding-window logit blending. ``none`` is the historical vendored path (raw ``+=`` accumulation
#: with no normalisation); the other two divide by accumulated weight so overlap bands are not
#: systematically sharpened. Switching away from ``none`` moves every segmentation number.
_WINDOW_BLENDING_MODES = ("none", "uniform", "gaussian")


def inspect_window_geometry(spatial, patch_size, *, overlap=0.5, blending="none", batch_size=1):
    """Network-free inspection using the exact installed sliding-window origin generator."""
    from functional.evaluation.experiment_contract import require
    from gardening_tools.modules.networks.utils import get_steps_for_sliding_window

    require(
        len(spatial) == len(patch_size) == 3 and all(int(s) > 0 for s in spatial),
        "dense inference expects positive 3-D geometry",
    )
    require(
        0 <= overlap < 1 and all(int(p) > 0 and int(p * (1 - overlap)) > 0 for p in patch_size),
        "sliding-window overlap implies an invalid or zero stride",
    )
    require(
        blending in _WINDOW_BLENDING_MODES and type(batch_size) is int and batch_size > 0, "invalid dense inference policy"
    )
    require(
        blending != "none" or batch_size == 1, "historical unnormalized blending does not support requested window batching"
    )
    padded = [int(t) for t in fit_image_to_patch_size(patch_size, spatial)]
    steps = get_steps_for_sliding_window(padded, patch_size, overlap)
    count = int(np.prod([len(axis) for axis in steps]))
    return {
        "windows": count,
        "forward_calls": (count + batch_size - 1) // batch_size,
        "batch_size": batch_size,
        "padded_shape": padded,
        "patch_size": list(patch_size),
        "overlap": overlap,
        "blending": blending,
        "accumulation_dtype": "float32",
    }


#: Gaussian importance maps, cached by PRIMITIVE key only.
#:
#: Deliberately not an ``lru_cache`` on the method: that keys on ``self`` and would keep both the
#: module and its CUDA tensors alive for the process lifetime, which on a container that builds five
#: fold ensembles in sequence is five leaked models' worth of device memory. Bounded, clearable, and
#: holding no reference to any module.
_WINDOW_WEIGHT_CACHE: dict[tuple, torch.Tensor] = {}
_WINDOW_WEIGHT_CACHE_MAX = 8


def clear_window_weight_cache() -> None:
    """Drop every cached importance map. Call it when a device is about to be released."""
    _WINDOW_WEIGHT_CACHE.clear()


def _window_weight_cached(blending: str, patch_size: tuple[int, ...], device: str) -> torch.Tensor:
    key = (blending, patch_size, device)
    cached = _WINDOW_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    weight = _build_window_weight(blending, patch_size, device)
    if len(_WINDOW_WEIGHT_CACHE) >= _WINDOW_WEIGHT_CACHE_MAX:
        # Bounded: evict in insertion order rather than growing without limit across patch sizes.
        _WINDOW_WEIGHT_CACHE.pop(next(iter(_WINDOW_WEIGHT_CACHE)))
    _WINDOW_WEIGHT_CACHE[key] = weight
    return weight


def _build_window_weight(blending: str, patch_size, device) -> torch.Tensor:
    if blending == "uniform":
        return torch.ones((1, 1, *patch_size), device=device, dtype=torch.float32)
    # Separable Gaussian centred on the patch, sigma = 1/8 of the extent (nnU-Net's choice),
    # normalised to a peak of 1 so a single-window case is an exact no-op.
    axes = []
    for extent in patch_size:
        coords = torch.arange(extent, device=device, dtype=torch.float32)
        centre = (extent - 1) / 2.0
        sigma = max(extent / 8.0, 1e-6)
        axes.append(torch.exp(-((coords - centre) ** 2) / (2 * sigma**2)))
    weight = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    weight = weight / weight.max()
    # A hard zero would make an uncovered voxel undefined; keep the tail strictly positive.
    return weight.clamp_min(1e-3)[None, None]


def symmetric_pad_to_spatial_shape(x: torch.Tensor, target: list[int] | tuple[int, ...]):
    """Symmetrically zero-pad a ``[B,C,*spatial]`` tensor and return its exact unpad slice."""
    spatial = [int(value) for value in x.shape[2:]]
    target = [int(value) for value in target]
    if len(spatial) != len(target) or any(wanted < current for current, wanted in zip(spatial, target)):
        raise ValueError(f"target spatial shape {target} must dominate input shape {spatial}")
    lower = [(wanted - current) // 2 for current, wanted in zip(spatial, target)]
    upper = [wanted - current - low for current, wanted, low in zip(spatial, target, lower)]
    padding = []
    for low, high in reversed(list(zip(lower, upper))):
        padding.extend((low, high))
    padded = nn.functional.pad(x, padding) if any(padding) else x
    crop = (slice(None), slice(None)) + tuple(slice(low, low + size) for low, size in zip(lower, spatial))
    return padded, crop, tuple(zip(lower, upper))


class SegmentationModule(BaseModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-2,
        warmup_epochs: int = 10,
        decoder_warmup_epochs: int = 0,
        cosine_period_ratio: float = 1,
        compile_mode: str = None,
        weights: dict = None,
        deep_supervision: bool = False,
        train_transforms: Optional[transforms.Compose] = None,
        test_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        optimizer: str = "SGD",
        inference_patch_size: list = [],
        inference_mode: str | None = None,
        sliding_window_overlap: float = 0.5,
        window_blending: str = "none",
        sw_batch_size: int = 1,
        test_output_path: str = None,
        log_image_every_n_epochs: int = 50,
        weight_decay: float = 3e-5,
        nesterov: bool = True,
        momentum: float = 0.99,
        load_decoder: bool = True,
        repeat_stem_weights: bool = True,
        freeze_encoder: bool = False,
    ):
        super().__init__(
            model=model,
            learning_rate=learning_rate,
            warmup_epochs=warmup_epochs,
            decoder_warmup_epochs=decoder_warmup_epochs,
            cosine_period_ratio=cosine_period_ratio,
            compile_mode=compile_mode,
            weights=weights,
            optimizer=optimizer,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            weight_decay=weight_decay,
            nesterov=nesterov,
            momentum=momentum,
            load_decoder=load_decoder,
            repeat_stem_weights=repeat_stem_weights,
        )
        self.inference_patch_size = inference_patch_size
        self.inference_mode = inference_mode
        self.sliding_window_overlap = float(sliding_window_overlap)
        if not 0.0 <= self.sliding_window_overlap < 1.0:
            raise ValueError(f"sliding_window_overlap must be in [0, 1), got {self.sliding_window_overlap}.")
        self.window_blending = str(window_blending)
        if self.window_blending not in _WINDOW_BLENDING_MODES:
            raise ValueError(f"window_blending must be one of {sorted(_WINDOW_BLENDING_MODES)}, got {self.window_blending!r}.")
        self.sw_batch_size = int(sw_batch_size)
        if self.sw_batch_size < 1:
            raise ValueError(f"sw_batch_size must be >= 1, got {sw_batch_size!r}.")
        self.test_output_path = test_output_path
        self.num_classes = model.num_classes
        self.log_image_every_n_epochs = log_image_every_n_epochs
        self.deep_supervision = deep_supervision

        self.train_metrics = self.configure_metrics("train")
        self.val_metrics = self.configure_metrics("val")

        self.train_loss = DiceCE()
        self.val_loss = DiceCE()

        if self.deep_supervision:
            self.train_loss = DeepSupervisionLoss(loss=self.train_loss, weights=None)

        # Frozen-encoder protocol (spatial decoder on a frozen representation): off by default.
        self.freeze_encoder = bool(freeze_encoder)
        if self.freeze_encoder:
            self._freeze_encoder()

    def _network(self):
        return getattr(self.model, "_orig_mod", self.model)

    def _freeze_encoder(self):
        """Freeze the encoder after the weights are loaded: no gradient, eval mode, only the decoder trains.

        Refused with the sawtooth schedule (``decoder_warmup_epochs > 0``), which describes an encoder that trains,
        and for a network without an encoder and a decoder. The trainable set must then lie in the decoder.
        """
        if self.decoder_warmup_epochs > 0:
            raise ValueError("a frozen encoder has no warmup of its own: refused with decoder_warmup_epochs > 0")
        network = self._network()
        if not hasattr(network, "encoder") or not hasattr(network, "decoder"):
            raise ValueError(f"{type(network).__name__} has no encoder and decoder: nothing to freeze")
        network.encoder.requires_grad_(False)
        network.encoder.eval()
        trainable = [name for name, parameter in self.named_parameters() if parameter.requires_grad]
        if not trainable or not all(".decoder." in f".{name}" for name in trainable):
            raise ValueError(f"freezing the encoder left trainable parameters outside the decoder: {trainable[:5]}")

    def train(self, mode: bool = True):
        """Lightning puts the module in training mode at every epoch; a frozen encoder stays in eval mode."""
        super().train(mode)
        if getattr(self, "freeze_encoder", False) and mode:
            self._network().encoder.eval()
        return self

    def configure_metrics(self, prefix: str):
        return MetricCollection(
            {
                f"{prefix}/dice": GeneralizedDiceScore(
                    num_classes=self.num_classes,
                    weight_type="linear",
                    per_class=True,
                    input_format="index",
                ),
                f"{prefix}/F1": MulticlassF1Score(
                    num_classes=self.num_classes,
                    ignore_index=0 if self.num_classes > 1 else None,
                    average=None,
                ),
            },
        )

    def training_step(self, batch, batch_idx):
        batch = self._apply_train_transforms(batch)
        x, y = batch["image"], batch["label"]

        pred = self.model(x)
        loss = self.train_loss(pred, y)
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )

        if self.deep_supervision:
            # If deep_supervision is enabled output and target will be a list of
            # (downsampled) tensors. We only need the original ground truth and
            # its corresponding prediction which is always the first entry in each list.
            pred = pred[0]
            y = y[0]

        metrics = self.train_metrics(pred, y.squeeze(1))
        self.log_dict(
            format_multilabel_metrics(metrics, ignore_index=self.ignore_index_in_metrics),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )
        if batch_idx == 0 and wandb is not None and wandb.run is not None and self._media_due("train"):
            self._log_dict_of_images_to_wandb(
                {
                    "input": x.detach().cpu().to(torch.float32).numpy(),
                    "target": y.detach().cpu().to(torch.float32).numpy(),
                    "output": pred.detach().cpu().to(torch.float32).numpy(),
                    "file": batch["file_path"],
                },
                log_key="train",
                task_type="segmentation",
            )

        return loss

    def validation_step(self, batch, batch_idx):
        batch = self._apply_val_transforms(batch)
        x, y = batch["image"], batch["label"]
        pred = self.model(x)
        loss = self.val_loss(pred, y)
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )

        metrics = self.val_metrics(pred, y.squeeze(1))
        self.log_dict(
            format_multilabel_metrics(metrics, ignore_index=self.ignore_index_in_metrics),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )
        if batch_idx == 0 and wandb is not None and wandb.run is not None and self._media_due("val"):
            self._log_dict_of_images_to_wandb(
                {
                    "input": x.detach().cpu().to(torch.float32).numpy(),
                    "target": y.detach().cpu().to(torch.float32).numpy(),
                    "output": pred.detach().cpu().to(torch.float32).numpy(),
                    "file": batch["file_path"],
                },
                log_key="val",
                task_type="segmentation",
            )

    def on_test_epoch_start(self):
        self.test_metrics = [
            dice,
            f1,
            jaccard,
            precision,
            sensitivity,
            specificity,
            TP,
            FP,
            FN,
            total_pos_gt,
            total_pos_pred,
            volume_similarity,
        ]
        self.results = {}
        return super().on_test_epoch_start()

    def _sliding_window_predict_padded(self, x, patch_size):
        """Sliding-window inference that pads the image up to the patch size before prediction.

        The encoder requires patches that are multiples of its total stride; when a spatial axis is
        smaller than the patch (e.g. a 30-slice volume vs a 32-deep patch) the sliding window extracts a
        degenerate boundary patch (negative start index) and crashes inside the residual blocks. Pad each
        axis up to at least the patch size, predict, then crop the logits back to the original extent.
        """
        patch_size = getattr(self.model, "fixed_sliding_window_patch_size", patch_size)
        spatial = list(x.shape[2:])
        target = [int(t) for t in fit_image_to_patch_size(patch_size, spatial)]
        crop = (slice(None), slice(None)) + tuple(slice(0, size) for size in spatial)
        if target != spatial:
            x, crop, pad_pairs = symmetric_pad_to_spatial_shape(x, target)
            logging.info(
                "Symmetrically padding image from %s to %s (pairs=%s) for sliding-window patch %s.",
                spatial,
                target,
                pad_pairs,
                list(patch_size),
            )
        if self.window_blending == "none":
            # Historical path, preserved bit-for-bit so existing numbers stay reproducible.
            logits = self.model.sliding_window_predict(data=x, patch_size=patch_size, overlap=self.sliding_window_overlap)
        else:
            logits = self._normalized_sliding_window(x, patch_size)
        return logits[crop]

    def inspect_sliding_windows(self, spatial, patch_size):
        """Research preflight using the very same padding and origin generator as inference."""
        patch_size = getattr(self.model, "fixed_sliding_window_patch_size", patch_size)
        return inspect_window_geometry(
            spatial,
            patch_size,
            overlap=self.sliding_window_overlap,
            blending=self.window_blending,
            batch_size=self.sw_batch_size,
        )

    def _window_origins(self, spatial, patch_size):
        """Yield window origins lazily, in the vendored window's own order.

        A generator rather than a list: a 360x512x512 volume at overlap 0.5 has thousands of
        windows, and materialising every extracted patch at once is how a batched implementation
        turns a throughput win into an out-of-memory error.
        """
        # Same step generator the vendored window uses, so only the accumulation differs.
        from gardening_tools.modules.networks.utils import get_steps_for_sliding_window

        steps = get_steps_for_sliding_window(spatial, patch_size, self.sliding_window_overlap)
        for xs in steps[0]:
            for ys in steps[1]:
                for zs in steps[2]:
                    yield int(xs), int(ys), int(zs)

    def _normalized_sliding_window(self, x, patch_size):
        """Sliding window that divides accumulated logits by their accumulated weight.

        The vendored ``gardening_tools`` window accumulates raw logits into a zero canvas with
        ``+=`` and never divides by an overlap count or weight map, so a voxel covered by k windows
        carries k summed logits before the softmax. That systematically sharpens predictions inside
        overlap bands, and it is invisible whenever the volume fits in a single window -- so small
        cases never reveal it.

        ``gaussian`` additionally down-weights each window's border, where the receptive field is
        truncated, which is the standard nnU-Net behaviour.

        NOTE: this changes every segmentation number relative to ``window_blending: none``. It is
        opt-in for exactly that reason; the fold-0 delta must be measured and recorded before a
        campaign adopts it.

        ``sw_batch_size`` forwards several windows in one call. At 1 this is the original
        one-window-per-iteration loop; above 1 the only difference is how many windows share a
        forward, so the arithmetic is unchanged up to floating-point reduction order. The canvas,
        the weight map and the accumulation stay FP32 regardless of the model's execution precision.
        """
        spatial = list(x.shape[2:])
        canvas = torch.zeros((1, self.num_classes, *spatial), device=x.device, dtype=torch.float32)
        weights = torch.zeros((1, 1, *spatial), device=x.device, dtype=torch.float32)
        window_weight = self._window_weight(patch_size, device=x.device)

        batch: list[tuple[int, int, int]] = []
        for origin in self._window_origins(spatial, patch_size):
            batch.append(origin)
            if len(batch) == self.sw_batch_size:
                self._forward_and_scatter(x, batch, patch_size, canvas, weights, window_weight)
                batch = []
        if batch:
            # The last batch is normally partial; dropping it would leave a slab of the volume
            # unpredicted, which the weight map would then divide by ~zero.
            self._forward_and_scatter(x, batch, patch_size, canvas, weights, window_weight)

        # Every voxel is covered by at least one window, so the clamp only guards against a zero
        # produced by an all-zero Gaussian tail rather than by missing coverage.
        return canvas / weights.clamp_min(torch.finfo(torch.float32).eps)

    def _forward_and_scatter(self, x, origins, patch_size, canvas, weights, window_weight) -> None:
        """One forward over ``len(origins)`` stacked windows, scattered back to their own places."""
        px, py, pz = patch_size
        patches = torch.cat(
            [x[:, :, xs : xs + px, ys : ys + py, zs : zs + pz] for xs, ys, zs in origins],
            dim=0,
        )
        out = self.model.forward(patches).float()
        for index, (xs, ys, zs) in enumerate(origins):
            view = (slice(None), slice(None), slice(xs, xs + px), slice(ys, ys + py), slice(zs, zs + pz))
            canvas[view] += out[index : index + 1] * window_weight
            weights[:, :, xs : xs + px, ys : ys + py, zs : zs + pz] += window_weight[0, 0]

    def _window_weight(self, patch_size, *, device):
        return _window_weight_cached(self.window_blending, tuple(int(value) for value in patch_size), str(device))

    def test_step(self, batch, batch_idx):
        batch = self._apply_test_transforms(batch)
        x = batch["image"]

        patch_size = fit_patch_size_to_image_size(self.inference_patch_size, list(x.shape[2:]))
        logits = self._sliding_window_predict_padded(x, patch_size)

        src_logits = reverse_preprocessing(logits, batch["properties"])
        src_label = batch["src_label"]
        metrics = self.compute_metrics_from_confusion_matrix(src_logits, src_label)
        properties = batch["properties"]
        properties = properties[0] if isinstance(properties, (list, tuple)) else properties
        spacing = None
        if isinstance(properties, dict):
            for key in ("spacing", "itk_spacing", "original_spacing", "spacing_after_resampling"):
                if properties.get(key) is not None:
                    spacing = tuple(float(value) for value in properties[key])
                    break
        target = src_label
        if isinstance(target, (list, tuple)):
            target = target[0]
        if target.ndim == src_logits.ndim:
            target = target.squeeze(1)
        challenge_metrics = dsc_nsd(
            src_logits.argmax(dim=1).cpu(),
            target.cpu(),
            src_logits.shape[1],
            spacing=spacing,
        )
        for class_index, values in challenge_metrics.items():
            metrics[str(class_index)].update(values)
        self.results[batch["file_path"]] = metrics

    def on_test_epoch_end(self):
        avg_results = {}
        first_file = list(self.results.keys())[0]
        logging.info(f"Test results for {len(self.results)} files:")
        for label in self.results[first_file].keys():
            avg_results[label] = {}
            for metric in self.results[first_file][label].keys():
                avg_results[label][metric] = round(
                    np.nanmean([self.results[path][label][metric] for path in self.results]),
                    4,
                )
                logging.info(f"{label} {metric}: {avg_results[label][metric]}")
        self.results["mean"] = avg_results
        os.makedirs(os.path.split(self.test_output_path)[0], exist_ok=True)
        save_json(self.results, self.test_output_path)

    def predict_step(self, batch, batch_idx):
        batch = self._apply_test_transforms(batch)
        x = batch["image"]
        patch_size = fit_patch_size_to_image_size(self.inference_patch_size, list(x.shape[2:]))
        logits = self._sliding_window_predict_padded(x, patch_size)
        logits = reverse_preprocessing(
            array=logits,
            image_properties=batch["properties"],
        )
        batch["logits"] = logits
        return batch

    def compute_metrics_from_confusion_matrix(self, logits, label):
        metrics = {}
        labels = logits.shape[1]
        cmat = torchmetrics.functional.confusion_matrix(
            logits, label.squeeze(1), task="multiclass", num_classes=logits.shape[1]
        )
        for label in range(labels):
            metrics_for_label = {}
            tp = cmat[label, label]
            fp = torch.sum(cmat[:, label]) - tp
            fn = torch.sum(cmat[label, :]) - tp
            tn = torch.sum(cmat) - tp - fp - fn
            for metric in self.test_metrics:
                metrics_for_label[metric.__name__] = float(metric(tp, fp, tn, fn))
            metrics[str(label)] = metrics_for_label
        return metrics
