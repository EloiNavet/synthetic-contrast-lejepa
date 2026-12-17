"""Train the paper's ResEnc L task heads and decoder on user-supplied folds."""

import argparse
import json
import lightning as L
import torch
from functional.paths import get_repo_root
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from modules.data_modules.training import ClsRegDataModule, SegDataModule
from modules.lightning_modules.clsreg_module import ClassificationModule, RegressionModule
from modules.lightning_modules.segmentation_module import SegmentationModule
from modules.transforms.presets import (
    CPU_clsreg_train_transforms_crop,
    CPU_clsreg_val_test_transforms_crop,
    CPU_seg_train_transforms,
    CPU_seg_val_transforms_deterministic,
    GPU_all_train_transforms,
)
from omegaconf import OmegaConf
from pathlib import Path
from pipeline.auto_configuration.pretrained import extract_pretrained_encoder_state, require_pretrained_encoder_pooling
from pipeline.run.clsreg_scientific_metric import ClsRegScientificMetric
from pipeline.run.full_volume_validation import FullVolumeSegValidation
from pipeline.run.scientific_metric_checkpoint import ScientificMetricCheckpoint

RECIPES = ("brain_age_t1", "brain_age_t2", "diagnosis", "ms_lesions", "acute_stroke", "chronic_stroke")


def load_recipe(name, overrides=()):
    if name not in RECIPES:
        raise ValueError(f"unknown fine-tuning recipe {name!r}")
    config = OmegaConf.load(get_repo_root() / "configs" / "finetune" / f"{name}.yaml")
    return OmegaConf.to_container(OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides))), resolve=True)


def partition_cases(manifest, heldout):
    cases = json.loads(manifest.read_text())["cases"]
    subject_fold, tensors = {}, set()
    grouped = {i: [] for i in range(5)}
    for case in sorted(cases, key=lambda row: row.get("case_id", row["tensor"])):
        subject, fold = case["subject"], case["fold"]
        tensor = (manifest.parent / case["tensor"]).resolve()
        if fold not in grouped or subject_fold.get(subject, fold) != fold or tensor in tensors:
            raise ValueError("the fivefold rotation requires disjoint patients and distinct tensors")
        subject_fold[subject] = fold
        tensors.add(tensor)
        grouped[fold].append(str(tensor))
    if any(not cases for cases in grouped.values()):
        raise ValueError("each of the five folds requires at least one case")
    selection = (heldout + 1) % 5
    return [case for i, cases in grouped.items() if i not in (heldout, selection) for case in cases], grouped[selection]


def build_model(config):
    return instantiate(config["network"], input_channels=config["input_channels"], output_channels=config["classes"])


def checkpoint_state(checkpoint):
    stored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    return stored.get("state_dict", stored)


def encoder_weights(model, checkpoint):
    require_pretrained_encoder_pooling(model)
    shapes = {f"model.{k}": tuple(v.shape) for k, v in model.state_dict().items()}
    targets = {k for k in shapes if k.startswith("model.encoder.")}
    weights, _ = extract_pretrained_encoder_state(
        checkpoint_state(checkpoint),
        {
            "source": "online",
            "load_scope": "encoder_only",
            "strict_shapes": True,
            "fail_if_no_encoder_keys_loaded": True,
            "fail_if_missing_encoder_keys": True,
        },
        targets,
        checkpoint_path=str(checkpoint),
        target_state_shapes=shapes,
    )
    return weights


def make_module(config, model, *, weights=None, train_transforms=None):
    training = {
        "model": model,
        "weights": weights,
        "train_transforms": train_transforms,
        "optimizer": config["optimizer"],
        "learning_rate": config["learning_rate"],
        "weight_decay": config["weight_decay"],
        "warmup_epochs": config["warmup_epochs"],
        "load_decoder": False,
        "repeat_stem_weights": True,
    }
    if config["kind"] == "segmentation":
        return SegmentationModule(
            **training,
            decoder_warmup_epochs=config["decoder_warmup_epochs"],
            inference_patch_size=config["spatial_size"],
            deep_supervision=config["network"]["deep_supervision"],
        )
    module = ClassificationModule if config["kind"] == "classification" else RegressionModule
    return module(**training)


def main(kind, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", choices=RECIPES, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--checkpoint", type=Path, help="Pretrained encoder checkpoint. Omit for random initialization.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--accelerator", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    config = load_recipe(args.config_name, args.overrides)
    if config["kind"] != kind:
        parser.error(f"{args.config_name} is a {config['kind']} recipe")
    train, val = partition_cases(args.manifest, args.fold)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    L.seed_everything(config["seed"], workers=True)
    geom = config["spatial_size"]
    seg = kind == "segmentation"
    callbacks = []
    if seg:
        train_cpu = CPU_seg_train_transforms(geom, p_oversample_foreground=config["p_oversample_foreground"])
        val_cpu = CPU_seg_val_transforms_deterministic(geom)
        datamodule_type = SegDataModule
        callbacks.append(FullVolumeSegValidation(val_files=val, n_classes=config["classes"], patch_size=geom))
    else:
        train_cpu, val_cpu = CPU_clsreg_train_transforms_crop(geom), CPU_clsreg_val_test_transforms_crop(geom)
        datamodule_type = ClsRegDataModule
    datamodule = datamodule_type(
        train_split=train,
        val_split=val,
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        train_transforms=train_cpu,
        val_transforms=val_cpu,
        val_sampling="deterministic",
    )
    model = build_model(config)
    weights = encoder_weights(model, args.checkpoint) if args.checkpoint else None
    module = make_module(
        config,
        model,
        weights=weights,
        train_transforms=GPU_all_train_transforms(ndim=3, deep_supervision=config["network"].get("deep_supervision", False)),
    )
    selection = config["selection"]
    if not seg:
        callbacks.append(
            ClsRegScientificMetric(
                selection["metric"],
                selection["mode"],
                requires_both_classes=kind == "classification",
                expected_cohort_size=len(val),
                expected_classes=config["classes"] if kind == "classification" else None,
            )
        )
    selected = ScientificMetricCheckpoint(
        dirpath=args.run_dir / "checkpoints",
        monitor=selection["metric"],
        mode=selection["mode"],
        save_top_k=1,
        run_dir=args.run_dir,
    )
    callbacks.extend(
        [
            selected,
            ModelCheckpoint(dirpath=args.run_dir / "checkpoints", save_top_k=0, save_last=True),
        ]
    )
    loggers = [CSVLogger(args.run_dir, name="metrics")]
    if config["wandb"]:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(WandbLogger(save_dir=args.run_dir))
    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=1,
        precision=config["precision"],
        max_epochs=config["epochs"],
        limit_train_batches=config["updates_per_epoch"],
        check_val_every_n_epoch=config["validate_every_epochs"],
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=args.run_dir,
    )
    trainer.fit(module, datamodule=datamodule)
    if not selected.best_model_path:
        raise RuntimeError("no checkpoint selected on the validation fold")
    selected_checkpoint = Path(selected.best_model_path).resolve().relative_to(args.run_dir.resolve())
    (args.run_dir / "run.json").write_text(
        json.dumps(
            {
                "fold": args.fold,
                "steps": trainer.global_step,
                "recipe": config,
                "selected_checkpoint": str(selected_checkpoint),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Completed {trainer.global_step} {kind} fine-tuning steps")
