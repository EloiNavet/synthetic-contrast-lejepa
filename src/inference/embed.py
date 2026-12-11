"""Extract a 1,120-dimensional embedding from a frozen ResEnc L."""

import argparse
import numpy as np
import torch
from hydra.utils import instantiate
from inference.predict import read_modalities
from modules.synthetic.readout import encode_multiscale
from modules.transforms.presets import CPU_clsreg_val_test_transforms_crop
from pathlib import Path
from pipeline.run.midl_finetune import encoder_weights
from pipeline.run.pretrain_synthetic import load_recipe


@torch.inference_mode()
def embed(input_path, checkpoint, *, target_size=(192, 224, 192), device="cpu"):
    model = instantiate(load_recipe("real_t1", [])["network"])
    weights = encoder_weights(model, checkpoint)
    model.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=False)
    model.to(device).eval()
    tensor, _ = read_modalities([input_path])
    transform = CPU_clsreg_val_test_transforms_crop(target_size)
    x = transform({"image": tensor, "transforms_applied": {}})["image"].unsqueeze(0)
    return encode_multiscale(model, x.to(device))[0].float().cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, nargs=3, default=(192, 224, 192))
    args = parser.parse_args(argv)
    with args.output.open("xb") as handle:
        np.save(handle, embed(args.image, args.checkpoint, target_size=args.size, device=args.device), allow_pickle=False)


if __name__ == "__main__":
    main()
