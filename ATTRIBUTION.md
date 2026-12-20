# Attribution

Code derived from [Asparagus](https://github.com/Sllambias/asparagus) and [Yucca](https://github.com/Sllambias/yucca) retains their [Apache-2.0](LICENSE-APACHE) terms. The 3D residual encoder follows the [nnU-Net ResEnc L architecture](https://github.com/MIC-DKFZ/nnUNet), whose implementation is licensed under Apache-2.0.

The LeJEPA objective follows [Balestriero and LeCun](https://arxiv.org/abs/2511.08544). The official implementation at [revision c293d29](https://github.com/galilai-group/lejepa/tree/c293d291ca87cd4fddee9d3fffe4e914c7272052) was used as the numerical reference for SIGReg parity. The objective here is implemented in this repository.

The bias-field and low-resolution operators in `intensity_operators.py` are reused with permission from Pierrick Coupé. The operators retain their original numerical behavior under [Apache-2.0](LICENSE-APACHE).

The regional label vocabulary follows the [AssemblyNet anatomical segmentation protocol](https://github.com/volBrain-net/AssemblyNet).
