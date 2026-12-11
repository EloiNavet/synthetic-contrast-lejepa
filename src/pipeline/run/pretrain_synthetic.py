"""Pretrain the shared ResEnc L encoder with LeJEPA and optional volumetric supervision."""

import argparse
import json
import lightning as L
import numpy as np
import torch
from copy import deepcopy
from functional.digest import sha256_file
from functional.paths import get_repo_root
from functional.protocols.synthetic_an import load_region_lut
from hydra.utils import instantiate
from itertools import islice
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from modules.data_modules.synthetic_pretraining import SyntheticContrastDataModule
from modules.lightning_modules.synthetic_lejepa import SyntheticMorphometricLeJEPAModule
from modules.synthetic import initialization, readout
from modules.synthetic.anatomy import resolve_generator
from modules.synthetic.spec import MultiContrastViewSpec
from omegaconf import OmegaConf
from pathlib import Path

ARMS = ("real_t1", "real_t1_morpho", "synth", "synth_morpho")


def load_recipe(arm, overrides):
    path = get_repo_root() / "configs" / "pretrain" / f"{arm}.yaml"
    cfg = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def load_data(manifest: Path, recipe, generator):
    document = json.loads(manifest.read_text())
    rows, train, val = document["anatomies"], document["train"], document["val"]
    training = recipe["training"]
    if len(train) != training["train_anatomies"] or len(val) != training["validation_anatomies"]:
        raise ValueError("the manifest does not match the declared training and validation cohort sizes")
    if len(set(train + val)) != len(train) + len(val) or not set(train + val) <= rows.keys():
        raise ValueError("training and validation must be disjoint duplicate-free lists of declared anatomies")
    if training["batch_size"] > len(train) or len(val) % training["val_batch_size"]:
        raise ValueError("the declared training and validation splits must supply complete batches")
    for key in ("batch_size", "val_batch_size"):
        if training[key] % training["devices"]:
            raise ValueError(f"{key} must divide evenly across the declared training devices")
    spec = MultiContrastViewSpec.from_config(recipe["views"])
    lut = load_region_lut()
    data = SyntheticContrastDataModule(
        dataset_kwargs=dict(rows=rows, directory=manifest.parent, spec=spec, lut=lut, generator=generator),
        train_subjects=train,
        val_subjects=val,
        training=training,
        validation_seed=spec.validation_seed,
    )
    return data, lut, spec


def build_module(recipe, lut, *, readout_name="multiscale", seed=None, state=None, calibration=None):
    training, optimizer = recipe["training"], recipe["optimizer"]
    torch.manual_seed(training["seed"] if seed is None else seed)
    network = instantiate(recipe["network"])
    ssl = deepcopy(recipe["ssl"])
    ssl.update(views=recipe["views"], input_size=recipe["views"]["global"]["output_size"], max_steps=training["steps"])
    ssl["regularizer"]["min_global_batch"] = training["batch_size"]
    morphometric = dict(recipe["morphometric"])
    lr_fraction = morphometric.pop("head_lr_fraction")
    morphometric.update(n_regions=lut.n_regions, region_label_ids=list(lut.label_ids), region_lut_sha256=lut.sha256)
    if calibration is not None:
        morphometric["head_learning_rate"] = initialization.head_learning_rate(
            calibration, readout_name, readout.readout_dim(network, readout_name), lr_fraction
        )
    module = SyntheticMorphometricLeJEPAModule(
        model=network,
        learning_rate=optimizer["learning_rate"],
        warmup_steps=training["warmup_steps"],
        ssl_jepa=ssl,
        optimizer=optimizer["name"],
        weight_decay=optimizer["weight_decay"],
        weight_decay_grouping=optimizer["weight_decay_grouping"],
        enable_mse_loss=False,
        log_every_n_steps=training["log_every_n_steps"],
        log_images_every_n_epoch=10**9,
        morphometric=morphometric,
        encoder_chunk_size=training["encoder_chunk_size"],
        activation_checkpointing=training["activation_checkpointing"],
        readout=readout_name,
    )
    if state is not None:
        module.initialization_record = initialization.apply_initial_state(
            module, state, redraw_projector_output=recipe["initialization"]["redraw_projector_output"]
        )
    if calibration is not None:
        initialization.train_mean_head(
            module,
            bias=calibration["mean_target"],
            weight_std=calibration["weight_std"][readout_name],
            seed=calibration["head_seed"],
        )
    return module


def paired_state(recipe, lut):
    seed = recipe["initialization"]["seed"]
    last = build_module(recipe, lut, readout_name="last", seed=seed)
    multiscale = build_module(recipe, lut, seed=seed)
    return initialization.make_initial_state(last, multiscale, seed=seed)


def calibrate_head(recipe, data, lut, spec, state, accelerator):
    config = recipe["calibration"]
    globals_, locals_ = [], []
    for batch in islice(data.train_dataloader(), config["train_steps"]):
        targets = batch["targets"].double()
        globals_.append(targets[:, : spec.n_contrasts].reshape(-1, lut.n_regions))
        locals_.append(targets[:, spec.n_contrasts :].reshape(-1, lut.n_regions))
    targets = torch.cat([*globals_, *locals_]).numpy()
    if not np.allclose(targets.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("regional target fractions must sum to one")
    mean = targets.mean(axis=0)
    rms = float(np.sqrt(np.mean(np.square(targets - mean))))
    device = torch.device("cuda" if accelerator == "gpu" else "cpu")
    batch = next(iter(data.val_dataloader()))
    model = build_module(recipe, lut, state=state).to(device).eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        h = torch.cat(
            [
                model._encode_group(batch[key].transpose(0, 1).flatten(0, 1).float().to(device))
                for key in ("global_views", "local_views")
            ]
        ).float()
    features = readout.select(h, "multiscale", model.stage_channels)
    norm = float(features.norm(dim=-1).square().mean().sqrt())
    return {
        "schema": "synthetic-an-head-calibration-v1",
        "mean_target": mean.tolist(),
        "residuals": {"pooled": {"rms": rms}},
        "head_seed": config["head_seed"],
        "view_weights": {"global": 1.0, "local": 1.0},
        "h_in_rms_norm": {"multiscale": norm},
        "weight_std": {"multiscale": config["init_fraction"] * rms / norm},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", required=True, choices=ARMS)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--generator", help="module:callable for the synthetic arms")
    parser.add_argument("--accelerator", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--initialization", type=Path, help="Reuse a paired initialization state")
    parser.add_argument("--head-calibration", type=Path, help="Reuse a matching regional head calibration")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    recipe = load_recipe(args.config_name, args.overrides)
    try:
        generator = resolve_generator(args.generator) if recipe["views"]["source"] == "synth" else None
    except ValueError as exc:
        parser.error(str(exc))
    data, lut, spec = load_data(args.manifest, recipe, generator)
    training = recipe["training"]
    if args.calibrate_only and training["devices"] != 1:
        parser.error("set training.devices=1 for calibration")
    if training["devices"] > 1 and not args.head_calibration:
        parser.error("run --calibrate-only with one device, then pass --head-calibration")
    args.run_dir.mkdir(parents=True, exist_ok=args.head_calibration is not None)
    if (args.run_dir / "final.ckpt").exists():
        parser.error("choose a new run directory")
    state = (
        torch.load(args.initialization, map_location="cpu", weights_only=True)
        if args.initialization
        else paired_state(recipe, lut)
    )
    if args.head_calibration is not None:
        calibration = json.loads(args.head_calibration.read_text())
    else:
        calibration = calibrate_head(recipe, data, lut, spec, state, args.accelerator)
        with (args.run_dir / "head-calibration.json").open("x") as handle:
            json.dump(calibration, handle, indent=2)
    if args.calibrate_only:
        return
    model = build_module(recipe, lut, state=state, calibration=calibration)
    del state
    callbacks = [
        ModelCheckpoint(
            dirpath=args.run_dir / "checkpoints",
            every_n_train_steps=training["checkpoint_every_n_steps"],
            filename="step_{step}",
            auto_insert_metric_name=False,
            save_top_k=-1,
            save_last=True,
        ),
    ]
    loggers = [CSVLogger(args.run_dir, name="metrics")]
    if recipe["wandb"]:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(WandbLogger(save_dir=args.run_dir))
    strategy = "auto"
    if training["devices"] > 1:
        from lightning.pytorch.strategies import DDPStrategy

        strategy = DDPStrategy(find_unused_parameters=True)
    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=training["devices"],
        strategy=strategy,
        sync_batchnorm=training["devices"] > 1,
        use_distributed_sampler=False,
        precision=training["precision"],
        max_steps=training["steps"],
        max_epochs=1,
        val_check_interval=min(training["steps"], training["val_every_n_steps"]),
        num_sanity_val_steps=0,
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=args.run_dir,
        log_every_n_steps=training["log_every_n_steps"],
    )
    trainer.fit(model, datamodule=data)
    if trainer.global_step != training["steps"]:
        raise RuntimeError(f"training stopped at step {trainer.global_step} of {training['steps']}")
    final = args.run_dir / "final.ckpt"
    trainer.save_checkpoint(final)
    if trainer.is_global_zero:
        (args.run_dir / "run.json").write_text(
            json.dumps(
                {
                    "steps": trainer.global_step,
                    "recipe": recipe,
                    "manifest_sha256": sha256_file(args.manifest),
                    "checkpoint_sha256": sha256_file(final),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Completed {trainer.global_step} pretraining steps")


if __name__ == "__main__":
    main()
