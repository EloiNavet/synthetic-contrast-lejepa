# Synthetic Contrast LeJEPA

Pretrain a 3D ResEnc L on acquired T1w images or supplied synthetic MRI contrasts using LeJEPA, SIGReg and optional volumetric supervision. Use the encoder for frozen probing, end-to-end fine-tuning and inference.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/framework-overview-dark.svg">
  <img width="100%" src="docs/framework-overview.svg" alt="Figure 1. Synthesis, multi-scale views, pretraining objective, and downstream adaptation">
</picture>

*Figure 1. Overview of the framework.*

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked python scripts/make_toy_data.py --out example
```

Use volumes affinely registered to the BrainWeb template in MNI space (181 × 217 × 181 voxels at 1 mm). The [reproduction guide](docs/usage.md) covers input formats, the four pretraining recipes, and downstream evaluation.

Dataset preprocessing and synthetic contrast generation are outside the scope of this release.

## Pretrained weights

The [v1.0 release](https://github.com/EloiNavet/synthetic-contrast-lejepa/releases/tag/v1.0) provides the encoders of the four models in the paper. Each was pretrained for 46,875 steps (750,000 subject presentations) on 5,000 source anatomies. A file holds the fp32 encoder weights only and replaces a pretraining checkpoint in `inference.embed` and the three fine-tuning commands.

| File | Model | SHA-256 |
|---|---|---|
| `real-t1.ckpt` | Real-T1 | `6e0df43b4913ae779a2201da83fd4d306a019d30edf250bd39d6e86c91c370b5` |
| `real-t1-vol.ckpt` | Real-T1+Vol | `99d0cc97edfea0702f8232662957553fe06ea04d8b403ded1053715703d0ed4a` |
| `synth.ckpt` | Synth | `36b05390699e6ee10686a339adf4da2d33fc6f19c6c0ba910023465a3feb1e61` |
| `synth-vol.ckpt` | Synth+Vol | `0f37b6b7dcf8ae47aa74d008de98e2a49143f754238489cdf57727f01851cebd` |

```bash
curl -LO https://github.com/EloiNavet/synthetic-contrast-lejepa/releases/download/v1.0/synth-vol.ckpt
uv run --locked python -m inference.embed --image t1.nii.gz --checkpoint synth-vol.ckpt --output embedding.npy
```

## Citation and licence

```bibtex
@inproceedings{navet2027synthetic,
  author = {Navet, Eloi and Giraud, R{\'e}mi and Mansencal, Boris and Morandat, Flor{\'e}al and Tourdias, Thomas and Manj{\'o}n, Jos{\'e} V. and Coup{\'e}, Pierrick},
  title = {Synthetic Contrasts and Volumetric Supervision for Data-Efficient Brain {MRI} Pretraining with {LeJEPA}},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year = {2027}
}
```

The code is licensed under [Apache-2.0](LICENSE), and the pretrained weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [Attribution](ATTRIBUTION.md) for upstream sources.
