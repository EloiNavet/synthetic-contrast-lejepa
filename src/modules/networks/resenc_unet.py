import logging
import torch
from gardening_tools.modules.networks.BaseNet import BaseNet
from gardening_tools.modules.networks.components.blocks import ResidualBlock
from gardening_tools.modules.networks.components.encoders import ResidualUNetEncoder
from gardening_tools.modules.networks.components.heads import ClsRegHead
from gardening_tools.modules.networks.resunet import ResidualEncoderUNet
from torch import nn
from typing import List, Tuple, Type, Union

#: How a pretrained ResEnc encoder downsamples the shortcut of each strided residual block. The blocks
#: are ResNet-D, as in nnU-Net's ResEnc: the shortcut pools, then projects with a 1x1 convolution. Every
#: ResEnc encoder a pretraining here produces -- `ResidualEncoderUNetSSL`, whatever objective trains it,
#: and the segmentation `ResidualEncoderUNet` -- pools with average pooling. `ResidualEncoderUNetCLSREG`
#: is the one network that makes it configurable (`encoder_pool`, historical default max).
PRETRAINED_ENCODER_POOL = "avg"

_POOL_KINDS = {nn.AvgPool2d: "avg", nn.AvgPool3d: "avg", nn.MaxPool2d: "max", nn.MaxPool3d: "max"}


def is_resenc_encoder(module) -> bool:
    return isinstance(module, ResidualUNetEncoder)


def encoder_pool_kind(encoder: nn.Module) -> str | None:
    """The pooling an encoder's modules actually use (avg or max), or None when it has no pooling layer.

    Read from the built modules rather than from a configuration string, because pooling carries no
    weights: a checkpoint cannot say which one produced it, and a config key can disagree with the net.
    """
    kinds = {kind for module in encoder.modules() for cls, kind in _POOL_KINDS.items() if type(module) is cls}
    if len(kinds) > 1:
        raise ValueError(f"encoder mixes pooling kinds {sorted(kinds)}")
    return next(iter(kinds), None)


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class ModalityFiLM(nn.Module):
    def __init__(self, channels: int, embedding_dim: int):
        super().__init__()
        self.affine = nn.Linear(embedding_dim, channels * 2)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x: torch.Tensor, modality_embedding: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.affine(modality_embedding)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        shape = (x.shape[0], x.shape[1]) + (1,) * (x.ndim - 2)
        gamma = gamma.view(shape)
        beta = beta.view(shape)
        return x * (1.0 + gamma) + beta


class ResidualEncoderUNetCLSREG(BaseNet):
    """Late-fusion classification/regression network.

    Each input modality (channel group) is processed independently through a shared encoder.
    The resulting features are concatenated along the channel dimension and passed through
    a ClsRegHead (global pool + linear).
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        dimensions: str,
        kernel_size: int,
        stride: int,
        features_per_stage: list,
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_bias: bool = True,
        encoder_basic_block: Type[ResidualBlock] = ResidualBlock,
        decoder: nn.Module = ClsRegHead,
        norm_op_kwargs={"eps": 1e-05, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        late_fusion: bool = False,
        encoder_pool: str = "max",
    ):
        super().__init__()

        # Extract dropout rates from kwargs
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {}

        encoder_dropout_rate = dropout_op_kwargs.get("encoder_dropout_rate", 0.0)
        decoder_dropout_rate = dropout_op_kwargs.get("decoder_dropout_rate", 0.0)
        inplace = dropout_op_kwargs.get("inplace", True)

        encoder_pool = str(encoder_pool).strip().lower()
        if encoder_pool not in {"avg", "max"}:
            raise ValueError(f"encoder_pool must be 'avg' or 'max', got {encoder_pool!r}.")
        if dimensions == "2D":
            conv_op = nn.Conv2d
            norm_op = nn.InstanceNorm2d
            pool_op = nn.AvgPool2d if encoder_pool == "avg" else nn.MaxPool2d
            clsreg_pool_op = nn.AdaptiveAvgPool2d
            if encoder_dropout_rate > 0.0:
                dropout_op = nn.Dropout2d
        elif dimensions == "3D":
            conv_op = nn.Conv3d
            norm_op = nn.InstanceNorm3d
            pool_op = nn.AvgPool3d if encoder_pool == "avg" else nn.MaxPool3d
            clsreg_pool_op = nn.AdaptiveAvgPool3d
            if encoder_dropout_rate > 0.0:
                dropout_op = nn.Dropout3d
        else:
            logging.warning("Uuh, dimensions not in ['2D', '3D']")

        self.num_classes = output_channels
        self.late_fusion = late_fusion
        self.encoder_pool = encoder_pool
        self.pretrained_backbone_prefixes = ("encoder.",)

        self.encoder = ResidualUNetEncoder(
            input_channels=1 if late_fusion else input_channels,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_size=kernel_size,
            stride=stride,
            n_blocks_per_stage=n_blocks_per_stage,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs={"p": encoder_dropout_rate, "inplace": inplace},
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            block=encoder_basic_block,
            pool_op=pool_op,
        )

        self.decoder = decoder(
            pool_op=clsreg_pool_op,
            input_channels=features_per_stage[-1] * input_channels if late_fusion else features_per_stage[-1],
            output_channels=output_channels,
            dropout_rate=decoder_dropout_rate,
        )

    def _encode(self, x):
        if not self.late_fusion:
            return self.encoder(x)  # early-fusion of modalities

        # late-fusion of modalities
        B, N = x.shape[:2]
        skips = self.encoder(x.view(B * N, -1, *x.shape[2:]))
        return [s.view(B, N * s.shape[1], *s.shape[2:]) for s in skips]

    def forward(self, x):
        skips = self._encode(x)
        return self.decoder(skips)

    def forward_with_features(self, x):
        skips = self._encode(x)
        output = self.decoder(skips)
        return output, skips[-1]

    def forward_encoder_only(self, x):
        skips = self._encode(x)
        return skips[-1]

    def freeze_backbone(self):
        """Freeze the encoder backbone for linear probing."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()


class ResidualEncoderUNetSSL(ResidualEncoderUNet):
    supports_reconstruction = True
    supports_multiscale_features = True
    supports_segmentation = True
    supports_tokens = False  # CNN backbone: no native patch/token seam (input-masking JEPA only)
    pretrained_backbone_prefixes = ("encoder.",)

    def __init__(
        self,
        dimensions: str,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        stride: int,
        features_per_stage: list,
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage_decoder: Union[int, List[int], Tuple[int, ...]],
        conv_bias: bool = True,
        encoder_basic_block: Type[ResidualBlock] = ResidualBlock,
        norm_op_kwargs={"eps": 1e-05, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision: bool = False,
        use_skip_connections: bool = True,
        head_out_dim: int = 256,
        head_hidden_dim: int = 512,
        num_modalities: int = 15,
        modality_embedding_dim: int = 64,
        modality_conditioning: bool = True,
        decoder_modality_conditioning: bool = False,
        stage2_decoder_enabled: bool = False,
        h_global_layer_norm: bool = False,
    ):
        super().__init__(
            dimensions=dimensions,
            input_channels=input_channels,
            output_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride,
            features_per_stage=features_per_stage,
            n_blocks_per_stage=n_blocks_per_stage,
            n_conv_per_stage_decoder=n_conv_per_stage_decoder,
            conv_bias=conv_bias,
            encoder_basic_block=encoder_basic_block,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            deep_supervision=deep_supervision,
            use_skip_connections=use_skip_connections,
        )

        self.encoder_feature_channels = tuple(int(channels) for channels in features_per_stage)
        self.global_feature_dim = sum(self.encoder_feature_channels)
        self.h_global_layer_norm_enabled = bool(h_global_layer_norm)
        self.h_global_norm = nn.LayerNorm(self.global_feature_dim) if self.h_global_layer_norm_enabled else nn.Identity()

        self.head_demo = ProjectionHead(self.global_feature_dim, head_hidden_dim, head_out_dim)
        self.head_patho = ProjectionHead(self.global_feature_dim, head_hidden_dim, head_out_dim)
        self.head_stage1_anatomy = ProjectionHead(self.global_feature_dim, head_hidden_dim, head_out_dim)
        self.num_modalities = int(num_modalities)
        if modality_conditioning or decoder_modality_conditioning or stage2_decoder_enabled:
            raise ValueError("the paper encoder uses unconditioned residual stages")
        self.modality_conditioning = bool(modality_conditioning)
        self.decoder_modality_conditioning = bool(decoder_modality_conditioning)
        self.modality_embedding = nn.Embedding(self.num_modalities + 1, modality_embedding_dim)
        self.encoder_films = nn.ModuleList([ModalityFiLM(channels, modality_embedding_dim) for channels in features_per_stage])
        self.decoder_films = nn.ModuleList([ModalityFiLM(channels, modality_embedding_dim) for channels in features_per_stage])

    def _encode_skips(self, x: torch.Tensor):
        return self.encoder(x)


def resenc_unet_b(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    **_unused,
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
    )


def resenc_unet_b_ssl(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    head_out_dim: int = 256,
    head_hidden_dim: int = 512,
    num_modalities: int = 15,
    modality_embedding_dim: int = 64,
    modality_conditioning: bool = True,
    decoder_modality_conditioning: bool = False,
    stage2_decoder_enabled: bool = False,
    h_global_layer_norm: bool = False,
):
    return ResidualEncoderUNetSSL(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
        head_out_dim=head_out_dim,
        head_hidden_dim=head_hidden_dim,
        num_modalities=num_modalities,
        modality_embedding_dim=modality_embedding_dim,
        modality_conditioning=modality_conditioning,
        decoder_modality_conditioning=decoder_modality_conditioning,
        stage2_decoder_enabled=stage2_decoder_enabled,
        h_global_layer_norm=h_global_layer_norm,
    )


# Encoder 90M parameters
# Full model - 90.3 M    Total params
def resenc_unet_b_clsreg(
    input_channels: int = 1,
    output_channels: int = 1,
    dimensions: str = "3D",
    dropout_op_kwargs: dict = None,
    late_fusion: bool = False,
    encoder_pool: str = "max",
):
    # input_channels is the number of modalities (e.g. 2 for T1+T2).
    # Each modality is a single-channel volume, so the encoder always uses input_channels=1.
    return ResidualEncoderUNetCLSREG(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        dropout_op_kwargs=dropout_op_kwargs,
        late_fusion=late_fusion,
        encoder_pool=encoder_pool,
    )
