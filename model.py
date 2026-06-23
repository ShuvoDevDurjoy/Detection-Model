
import torch
from torch import nn
from config import get_network_from_config



class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride_size = 1, use_bn_act = True):
        super().__init__()
        paddings = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride_size, paddings, bias = not use_bn_act)
        self.use_bn_act = use_bn_act
        #if batch normalization to use or not
        #leaky relu value is followed from YOLO paper
        if self.use_bn_act:
            self.batch_norm = nn.BatchNorm2d(out_channels)
            self.leaky_relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        out = self.conv(x)
        if self.use_bn_act:
            out = self.leaky_relu(self.batch_norm(out))
        return out


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, num_repeats = 1):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_repeats):
            self.layers.append(
                nn.Sequential(
                    ConvBlock(in_channels, in_channels // 2, kernel_size = 1),
                    ConvBlock(in_channels // 2, in_channels, kernel_size = 3)
                )
            )

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x



class ScalePrediction(nn.Module):
    def __init__(self, in_channels, num_anchors = 3, num_classes = 20):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.layers = nn.Sequential(
            ConvBlock(in_channels, in_channels * 2, 3),
            ConvBlock(in_channels * 2, num_anchors * (num_classes + 5), 1, use_bn_act = False)
        )

    def forward(self, x):
        out = self.layers(x)
        B, A, S, _ = out.shape
        out = out.reshape(B, self.num_anchors, self.num_classes + 5, S, S)
        out = out.permute(0, 1, 3, 4, 2)
        return out


class DevModel(nn.Module):
    def __init__(self, in_channels, num_classes, num_anchors=3):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.network_config = get_network_from_config(num_classes)
        self.layers = self._build_backbone_and_head()

    def _build_backbone_and_head(self):
        layers = nn.ModuleList()
        in_channels = self.in_channels
        for module in self.network_config:
            if isinstance(module, tuple):
                input_channels, out_channels, kernel_size, stride_size = module
                layers.append(ConvBlock(input_channels, out_channels, kernel_size, stride_size))
                in_channels = out_channels
            elif isinstance(module, list):
                module_type = module[0]
                if module_type == "R":
                    num_repeats = module[1]
                    layers.append(ResidualBlock(in_channels, num_repeats))
                elif module_type == "U":
                    scale_factor = module[1]
                    layers.append(nn.Upsample(scale_factor=scale_factor))
                elif module_type == "S":
                    input_channels, num_anchors, num_classes = module[1:]
                    layers.append(ScalePrediction(input_channels, num_anchors, num_classes))
        return layers

    def forward(self, x):
        outputs = []
        residual_blocks = []
        for layer in self.layers:
            if isinstance(layer, ScalePrediction):
                outputs.append(layer(x))
                continue

            x = layer(x)
            if isinstance(layer, ResidualBlock) and len(layer.layers) == 8:
                residual_blocks.append(x)
            elif isinstance(layer, nn.Upsample):
                x = torch.cat([x, residual_blocks[-1]], dim=1)
                residual_blocks.pop()

        return outputs


