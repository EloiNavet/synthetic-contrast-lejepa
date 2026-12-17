"""Predict on aligned inputs from one model or an ensemble of fold checkpoints."""

import argparse
import json
import nibabel as nib
import numpy as np
import torch
from downstream.aggregation import EnsembleReducer
from functional.restitution import restore_to_evaluation_grid
from modules.transforms.normalize import NORMALIZED_AT_CONVERSION
from modules.transforms.presets import CPU_clsreg_val_test_transforms_crop, CPU_seg_test_transforms
from pathlib import Path
from pipeline.run.midl_finetune import RECIPES, build_model, checkpoint_state, load_recipe, make_module


def read_modalities(paths):
    images = [nib.load(p) for p in paths]
    geometry = images[0]
    if len(geometry.shape) != 3 or not np.allclose(nib.affines.voxel_sizes(geometry.affine), 1.0):
        raise ValueError("the inputs must be 3D images in 1 mm MNI space")
    if any(img.shape != geometry.shape or not np.allclose(img.affine, geometry.affine) for img in images[1:]):
        raise ValueError("the input modalities must share a grid")
    data = torch.from_numpy(np.stack([img.get_fdata(dtype=np.float32) for img in images]))
    if not bool(torch.isfinite(data).all()):
        raise ValueError("the input image must be finite")
    return data, geometry.affine


def prepare_images(config, data):
    size = config["spatial_size"]
    transform = (
        CPU_seg_test_transforms(size) if config["kind"] == "segmentation" else CPU_clsreg_val_test_transforms_crop(size)
    )
    return transform(
        {
            "image": data,
            "properties": {},
            "transforms_applied": {},
            NORMALIZED_AT_CONVERSION: config.get("input_normalization"),
        }
    )


@torch.inference_mode()
def predict(config, checkpoints, data, device="cpu"):
    seg = config["kind"] == "segmentation"
    size = config["spatial_size"]
    batch = prepare_images(config, data)
    image = batch["image"].unsqueeze(0).to(device)
    model = build_model(config)
    module = make_module(config, model).to(device).eval() if seg else None
    model.to(device).eval()

    def members():
        for checkpoint in checkpoints:
            state = checkpoint_state(checkpoint)
            state = {k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")}
            model.load_state_dict(state, strict=True)
            out = module._sliding_window_predict_padded(image, size) if seg else model(image)
            yield out[0].float().cpu()

    weights = [1 / len(checkpoints)] * len(checkpoints)
    reducer = EnsembleReducer(config["kind"], config["aggregation"])
    result = reducer.reduce(members(), weights)
    if seg:
        from functional.reverse_preprocessing import unpad_array

        props = batch["properties"]
        if props.get("pad_box"):
            result = unpad_array(result[None], props["pad_box"])[0]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", choices=RECIPES, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--image", type=Path, action="append", required=True, help="DWI first, ADC second for acute stroke")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluation-grid", type=Path, help="JSON grid and affine map for native-grid segmentation")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    config = load_recipe(args.config_name, args.overrides)
    if len(args.image) != config["input_channels"]:
        parser.error("the number of --image arguments must match the configured modality count")
    if args.output.exists():
        parser.error("the output path already exists")
    data, affine = read_modalities(args.image)
    result = predict(config, args.checkpoint, data, args.device)
    if config["kind"] == "segmentation":
        probabilities = result.numpy()
        if args.evaluation_grid:
            grid = json.loads(args.evaluation_grid.read_text())
            grid["label"] = str(args.evaluation_grid.parent / grid["label"])
            if not np.allclose(affine, grid["prediction_grid_affine"]):
                raise ValueError("evaluation map and prediction affine differ")
            probabilities = restore_to_evaluation_grid(probabilities, grid)
            affine = nib.load(grid["label"]).affine
        nib.save(nib.Nifti1Image(probabilities.argmax(axis=0).astype(np.int16), affine), args.output)
    else:
        with args.output.open("x") as handle:
            json.dump({"prediction": result.tolist()}, handle, allow_nan=False)
    print(f"Predicted with {len(args.checkpoint)} checkpoint(s)")


if __name__ == "__main__":
    main()
