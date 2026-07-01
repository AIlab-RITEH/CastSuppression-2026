import torch
from torch import nn
from model.blocks import ConvBlock, ResidualBlock
from model.blocks import UnetDownBlock, UnetBottleneck, UnetUpBlock
from utils.model_util import use_bias


class ResnetGenerator(nn.Module):

    def __init__(
        self,
        image_in_channels: int,
        image_out_channels: int,
        n_generator_features: int = 64,
        norm_layer: nn.Module = nn.InstanceNorm2d,
        use_dropout: bool = False,
        dropout_rate: float = 0.5,
        n_resnet_blocks: int = 6,
        padding_mode: str = "reflect",
    ) -> None:
        super().__init__()

        bias = use_bias(norm_layer)

        # model = [nn.ReflectionPad2d(3)]
        model = [
            ConvBlock(
                image_in_channels,
                n_generator_features,
                down=True,
                use_act=True,
                norm_layer=norm_layer,
                kernel_size=7,
                padding=3,
                stride=1,
                bias=bias,
            )
        ]

        # add downsampling layers
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2**i
            model += [
                ConvBlock(
                    n_generator_features * mult,
                    n_generator_features * mult * 2,
                    padding_mode=padding_mode,
                    norm_layer=norm_layer,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=bias,
                )
            ]

        # add residual blocks
        mult = 2**n_downsampling
        for i in range(n_resnet_blocks):
            model += [
                ResidualBlock(
                    n_generator_features * mult,
                    padding_mode=padding_mode,
                    norm_layer=norm_layer,
                    use_dropout=use_dropout,
                    dropout_rate=dropout_rate,
                )
            ]

        # add upsampling blocks
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [
                ConvBlock(
                    n_generator_features * mult,
                    int(n_generator_features * mult / 2),
                    down=False,
                    padding_mode=padding_mode,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    bias=bias,
                )
            ]

        # model += [nn.ReflectionPad(3)]
        model += [
            nn.Conv2d(
                n_generator_features,
                image_out_channels,
                kernel_size=7,
                stride=1,
                padding=3,
                padding_mode="reflect",
            )
        ]

        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, x) -> torch.Tensor:
        return self.model(x)
    

class UNetGenerator(nn.Module):
    def __init__(
        self,
        image_in_channels: int,
        image_out_channels: int,
        channels: int, # Num of Channels after first Conv, doubles/halves each down/up block
        n_downsample: int,
        norm_layer: nn.Module = nn.InstanceNorm2d,
        use_dropout: bool = False,
        dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()

        self.unet_down_blocks = nn.ModuleList()
        for i in range(n_downsample):
            self.unet_down_blocks.append(
                UnetDownBlock(
                    in_channels=image_in_channels if i == 0 else channels,
                    out_channels=channels if i == 0 else channels*2,
                    norm_layer=norm_layer,
                    use_dropout=use_dropout,
                    dropout_rate=dropout_rate
                ))
            if i > 0:
                channels *= 2


        self.unet_bottleneck = UnetBottleneck(
            in_channels=channels,
            out_channels=channels*2,
            norm_layer=norm_layer,
            use_dropout=use_dropout,
            dropout_rate=dropout_rate
        )
        channels *= 2

        self.unet_up_blocks = nn.ModuleList()
        for i in range(n_downsample):
            self.unet_up_blocks.append(
                UnetUpBlock(
                    in_channels=channels,
                    out_channels=channels//2,
                    norm_layer=norm_layer,
                    use_dropout=use_dropout,
                    dropout_rate=dropout_rate
                ))
            channels //= 2

        bias = use_bias(norm_layer)

        self.last_conv = ConvBlock(
                in_channels=channels, 
                out_channels=image_out_channels,
                kernel_size=1,
                norm_layer=norm_layer,
                bias=bias
            )

    def forward(self, x):
        residuals = []
        for down_block in self.unet_down_blocks:
            x, residual = down_block(x)
            residuals.append(residual)

        x = self.unet_bottleneck(x)

        for up_block, residual in zip(self.unet_up_blocks, reversed(residuals)):
            x = up_block(x, residual)
        
        x = self.last_conv(x)
        
        return x

