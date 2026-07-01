import torch
from torch import nn
from model.blocks import ConvBlock
from utils.model_util import use_bias


class PatchGANDiscriminator(nn.Module):

    def __init__(
        self,
        image_in_channels,
        n_discriminator_features=64,
        n_layers=3,
        norm_layer=nn.InstanceNorm2d,
        padding_mode: str = "reflect",
    ) -> None:
        super().__init__()

        bias = use_bias(norm_layer)

        kernel_size = 4
        padding = 1
        model = [
            nn.Conv2d(
                image_in_channels,
                n_discriminator_features,
                kernel_size=kernel_size,
                stride=2,
                padding=padding,
                padding_mode=padding_mode,
                bias=bias,
            ),
            nn.LeakyReLU(0.2, True),
        ]

        n_features_mult = 1
        n_features_mult_previous = 1

        for i in range(1, n_layers + 1):
            n_features_mult_previous = n_features_mult
            n_features_mult = min(2**i, 8)

            stride = 2
            if i == n_layers:
                stride = 1

            model += [
                ConvBlock(
                    n_discriminator_features * n_features_mult_previous,
                    n_discriminator_features * n_features_mult,
                    padding_mode=padding_mode,
                    norm_layer=norm_layer,
                    model_type="discriminator",
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    bias=bias,
                )
            ]

        model += [
            nn.Conv2d(
                n_discriminator_features * n_features_mult,
                1,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                padding_mode=padding_mode,
            )
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x) -> torch.Tensor:
        return self.model(
            x
        )
