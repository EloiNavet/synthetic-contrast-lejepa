# Reproduction guide

Run the commands from the repository root after [installation](../README.md#quick-start).

## Inputs

Supply volumes affinely registered to the BrainWeb template in MNI space (181 × 217 × 181 voxels at 1 mm). The [AssemblyNet Docker image](https://github.com/volBrain-net/AssemblyNet) produces the three pretraining images from a T1w image. Use its `mni_t1` output as `t1` and `mni_mask` as `mask`. Use `mni_structures` as `regions`, with label 1 set on the mask voxels that carry no structure. A pretraining manifest is JSON with ordered `train` and `val` lists and an `anatomies` mapping from each listed key to `t1`, `regions` and `mask` NIfTI paths relative to the manifest. The paper recipes use disjoint cohorts of 5,000 training and 500 validation anatomies. Region labels follow the ordered 133-region vocabulary under `configs/projects/synthetic_an/`. The binary mask equals the positive label region, including external CSF as label 1. The three images share one grid.

Fine-tuning accepts a JSON `cases` list, with `subject`, `fold` (0–4) and `tensor` for each case. `case_id` is optional. Fold `k` is evaluated, fold `(k + 1) % 5` selects checkpoints and the remaining three folds train the model. Classification and regression tensors contain `(C×X×Y×Z image, label)`. Use an integer classification label or a one-element floating regression label. Segmentation tensors carry the input channels followed by the mask channel. Acute stroke uses DWI then ADC. A same-stem properties sidecar supplies foreground coordinates, source label path, orientation, spacing and crop and pad bounds. The toy generator writes complete examples. For chronic stroke, supply T1w intensities standardized using the brain mask with values outside it preserved. Declare the prior normalization in the training sidecar with `normalized_at_conversion`. The inference recipe takes those prepared intensities directly.

## Pretraining

The paper recipes use four CUDA devices for pretraining and one for fine-tuning. Install the `wandb` extra and set `wandb=true` to enable Weights & Biases logging.

Prepare the matching head calibration on one device, then pass the resulting JSON to the training command. Use the calibration command with `--config-name synth --generator my_package:generate` and `--run-dir runs/cal-synth` for the synthetic source.

```bash
uv run --locked python -m pipeline.run.pretrain_synthetic \
  --config-name real_t1 --manifest anatomies.json --run-dir runs/cal-real-t1 \
  --calibrate-only training.devices=1
uv run --locked python -m pipeline.run.pretrain_synthetic \
  --config-name real_t1 --manifest anatomies.json --run-dir runs/real-t1 \
  --head-calibration runs/cal-real-t1/head-calibration.json
uv run --locked python -m pipeline.run.pretrain_synthetic \
  --config-name real_t1_morpho --manifest anatomies.json --run-dir runs/real-t1-vol \
  --head-calibration runs/cal-real-t1/head-calibration.json
uv run --locked python -m pipeline.run.pretrain_synthetic \
  --config-name synth --manifest anatomies.json --run-dir runs/synth \
  --generator my_package:generate --head-calibration runs/cal-synth/head-calibration.json
uv run --locked python -m pipeline.run.pretrain_synthetic \
  --config-name synth_morpho --manifest anatomies.json --run-dir runs/synth-vol \
  --generator my_package:generate --head-calibration runs/cal-synth/head-calibration.json
```

The generator callable takes an `Anatomy(t1, regions, mask)` and the deterministic integer seed for that presentation. It returns four float32 CPU volumes stacked on the first axis, sharing the anatomy grid and zero outside the mask. The loader applies spatial and intensity augmentations, builds one global and three local views per image, and computes regional-volume fractions. The real source uses four copies of the acquired T1w.

## Frozen probing, fine-tuning and inference

The released weights in the [README](../README.md#pretrained-weights) can replace `runs/real-t1/final.ckpt` in every command below.

Stack the output vectors in the `embeddings` field of one NPZ as an `N×1120` array. Add the aligned arrays `case_id`, `subject_id`, `fold` and `labels`. The probe standardizes features separately on each training partition, then fits logistic regression or ridge regression. An optional `--external` NPZ takes the same fields with the fold omitted.

```bash
uv run --locked python -m inference.embed \
  --image input.nii.gz --checkpoint runs/real-t1/final.ckpt --output embedding.npy
uv run --locked python -m pipeline.run.linear_probe \
  --kind classification --embeddings embeddings.npz --output predictions.json
uv run --locked python -m pipeline.run.finetune_cls \
  --config-name diagnosis --fold 0 --manifest diagnosis.json \
  --checkpoint runs/real-t1/final.ckpt --run-dir runs/diagnosis-0
uv run --locked python -m pipeline.run.finetune_reg \
  --config-name brain_age_t1 --fold 0 --manifest age.json --checkpoint runs/real-t1/final.ckpt \
  --run-dir runs/age-0
uv run --locked python -m pipeline.run.finetune_seg \
  --config-name acute_stroke --fold 0 --manifest stroke.json \
  --checkpoint runs/real-t1/final.ckpt --run-dir runs/stroke-0
uv run --locked python -m inference.predict \
  --config-name acute_stroke --checkpoint selected.ckpt --image dwi.nii.gz --image adc.nii.gz \
  --output lesion.nii.gz
uv run --locked python -m downstream.score \
  --kind classification --predictions predictions.json --compare comparison.json \
  --output bootstrap.json
```

The validation-selected checkpoint is recorded in `run.json`. To score pooled in-domain cases, predict each case with its held-out fold's checkpoint. For external cases, pass each fold's checkpoint through repeated `--checkpoint` arguments. Classification and segmentation average logits before activation. Regression averages the predicted values. For native-grid segmentation, provide `--evaluation-grid` with the reference `label`, `prediction_grid_affine`, `to_prediction_grid` in RAS coordinates, and `interpolation: linear`.

The scorer accepts patient-keyed cases with `case_id`, `subject_id`, `label` and `prediction`. For differential diagnosis, pass `--classes 7`. To score the probe's external predictions, pass `--cohort external`. Segmentation entries supply `prediction_map` and `label_map` on a common evaluation grid. Paired comparisons use the same patients and 10,000 shared draws.
