"""Write small random volumes, labelled tensors and embeddings for CPU examples."""

import argparse
import json
import nibabel as nib
import numpy as np
import pickle
import torch
from functional.protocols.synthetic_an import load_region_lut
from pathlib import Path


def make_toy_data(output):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    affine = np.eye(4)
    shape = (48, 48, 64)
    lut = load_region_lut()
    anatomy = {"anatomies": {}, "train": [], "val": []}
    mask = np.zeros(shape, dtype=np.uint8)
    mask[3:-3, 3:-3, 3:-3] = 1
    inside = mask.astype(bool)

    def save(name, value):
        nib.save(nib.Nifti1Image(value, affine), output / name)

    save("mask.nii.gz", mask)
    for i in range(6):
        label_map = np.zeros(shape, dtype=np.int16)
        label_map[inside] = rng.choice(lut.label_ids, size=inside.sum())
        label_map[4, 4, 4] = 1
        scan = f"anatomy-{i}.nii.gz"
        regions = f"regions-{i}.nii.gz"
        save(scan, rng.normal(size=shape).astype(np.float32))
        save(regions, label_map)
        key = f"toy-{i:02d}"
        anatomy["anatomies"][key] = {"t1": scan, "regions": regions, "mask": "mask.nii.gz"}
        anatomy["train" if i < 4 else "val"].append(key)
    (output / "anatomies.json").write_text(json.dumps(anatomy, indent=2))

    tasks = {"regression": [], "classification": [], "segmentation": []}
    for i in range(10):
        image = torch.tensor(rng.normal(size=shape), dtype=torch.float32)
        sid = f"example-{i:02d}"
        fold = i // 2
        tensor = f"regression-{i}.pt"
        torch.save((image[None], torch.tensor([20.0 + i])), output / tensor)
        tasks["regression"].append({"subject": sid, "fold": fold, "tensor": tensor})
        label = torch.zeros(shape)
        label[10:20, 10:20, 15:25] = 1
        label_path = f"label-{i}.nii.gz"
        save(label_path, label.numpy().astype(np.uint8))
        adc = torch.tensor(rng.normal(size=shape), dtype=torch.float32)
        tensor = f"segmentation-{i}.pt"
        torch.save(torch.stack([image, adc, label]), output / tensor)
        properties = {
            "source_label": label_path,
            "original_orientation": "RAS",
            "new_direction": "RAS",
            "original_size": list(shape),
            "new_spacing": [1.0, 1.0, 1.0],
            "pad_box": [],
            "crop_box": [],
            "foreground_locations": [(15, 15, 20)],
        }
        with (output / f"segmentation-{i}.pkl").open("xb") as handle:
            pickle.dump(properties, handle)
        tasks["segmentation"].append({"subject": sid, "fold": fold, "tensor": tensor})
        if i == 0:
            save("dwi.nii.gz", image.numpy())
            save("adc.nii.gz", adc.numpy())
    for fold in range(5):
        for label in range(7):
            tensor = f"classification-{fold}-{label}.pt"
            image = torch.tensor(rng.normal(size=shape), dtype=torch.float32)
            torch.save((image[None], torch.tensor(label)), output / tensor)
            tasks["classification"].append({"subject": f"example-{fold}-{label}", "fold": fold, "tensor": tensor})
    for name, cases in tasks.items():
        (output / f"{name}.json").write_text(json.dumps({"cases": cases}, indent=2))
    names = np.array([f"example-{i:02d}" for i in range(10)])
    np.savez(
        output / "embeddings.npz",
        embeddings=rng.normal(size=(10, 1120)).astype(np.float32),
        case_id=names,
        subject_id=names,
        labels=np.arange(10) % 2,
        fold=np.arange(10) // 2,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    make_toy_data(parser.parse_args().out)
