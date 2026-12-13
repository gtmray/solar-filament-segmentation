"""Residual attention U-Net with grayscale ResNet encoders."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models as vision_models

MODEL_ARCHITECTURE = "residual_attention_unet_v1"


def group_norm(channels):
    """Use up to eight groups, including at the smallest decoder width."""
    return nn.GroupNorm(math.gcd(8, channels), channels)


class ResidualConvBlock(nn.Module):
    """Refine features with two convolutions and a projected residual path."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            group_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            group_norm(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.convolutions(x) + self.shortcut(x))


class ResNetEncoder(nn.Module):
    """Expose five feature scales from a grayscale torchvision ResNet."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        specifications = {
            "resnet18": (
                vision_models.resnet18,
                vision_models.ResNet18_Weights.DEFAULT,
                (64, 64, 128, 256, 512),
            ),
            "resnet34": (
                vision_models.resnet34,
                vision_models.ResNet34_Weights.DEFAULT,
                (64, 64, 128, 256, 512),
            ),
            "resnet50": (
                vision_models.resnet50,
                vision_models.ResNet50_Weights.DEFAULT,
                (64, 256, 512, 1024, 2048),
            ),
        }
        if name not in specifications:
            raise ValueError(
                f"Unsupported encoder {name!r}; choose {tuple(specifications)}"
            )
        factory, weights, self.channels = specifications[name]
        backbone = factory(weights=weights if pretrained else None)
        rgb_stem = backbone.conv1
        gray_stem = nn.Conv2d(
            1,
            rgb_stem.out_channels,
            rgb_stem.kernel_size,
            stride=rgb_stem.stride,
            padding=rgb_stem.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                gray_stem.weight.copy_(
                    rgb_stem.weight.sum(dim=1, keepdim=True)
                )
        else:
            nn.init.kaiming_normal_(
                gray_stem.weight, mode="fan_out", nonlinearity="relu"
            )
        self.stem = nn.Sequential(gray_stem, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.stages = nn.ModuleList(
            [
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            ]
        )

    def forward(self, x):
        x = self.stem(x)
        features = [x]  # 1/2 resolution
        x = self.pool(x)
        for stage in self.stages:
            x = stage(x)
            features.append(x)  # 1/4, 1/8, 1/16, 1/32
        return features


class AttentionGate(nn.Module):
    """Use decoder context to weight each spatial position in an encoder skip."""

    def __init__(self, decoder_channels, skip_channels, hidden_channels):
        super().__init__()
        self.decoder_projection = nn.Conv2d(
            decoder_channels, hidden_channels, 1
        )
        self.skip_projection = nn.Conv2d(skip_channels, hidden_channels, 1)
        self.score = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, decoder, skip):
        attention = self.score(
            self.decoder_projection(decoder) + self.skip_projection(skip)
        )
        return skip * attention


class DecoderBlock(nn.Module):
    """Upsample to the exact skip size, gate the skip, and refine fused features."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.attention = AttentionGate(
            out_channels, skip_channels, max(8, out_channels // 2)
        )
        self.refine = ResidualConvBlock(
            out_channels + skip_channels, out_channels
        )

    def forward(self, x, skip):
        x = F.interpolate(
            self.project(x),
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.refine(torch.cat([x, self.attention(x, skip)], dim=1))


class FilamentUNet(nn.Module):
    """Custom residual attention U-Net with a full-resolution grayscale skip.

    Parameters
    ----------
    encoder : {"resnet18", "resnet34", "resnet50"}, optional
        ResNet feature extractor used by the attention decoder.
    pretrained : bool, optional
        Initialize the encoder using ImageNet weights.
    """

    def __init__(self, encoder="resnet34", pretrained=True):
        super().__init__()
        self.encoder = ResNetEncoder(encoder, pretrained)
        self.detail = ResidualConvBlock(1, 16)
        skip_channels = (*reversed(self.encoder.channels[:-1]), 16)
        decoder_channels = (256, 128, 64, 32, 16)
        self.decoder = nn.ModuleList()
        in_channels = self.encoder.channels[-1]
        for skip_width, out_channels in zip(
            skip_channels, decoder_channels, strict=True
        ):
            self.decoder.append(
                DecoderBlock(in_channels, skip_width, out_channels)
            )
            in_channels = out_channels
        self.heads = nn.ModuleList(
            [nn.Conv2d(in_channels, 1, 1) for _ in range(3)]
        )

    def forward(self, image):
        features = self.encoder(image)
        skips = [*reversed(features[:-1]), self.detail(image)]
        x = features[-1]
        for block, skip in zip(self.decoder, skips, strict=True):
            x = block(x, skip)
        # Raw foreground, boundary, and distance logits for the existing loss.
        return torch.cat([head(x) for head in self.heads], dim=1)


def build_model(encoder, pretrained=True):
    """Build the custom one-channel, three-head network (no SMP dependency).

    Parameters
    ----------
    encoder : {"resnet18", "resnet34", "resnet50"}
        Torchvision encoder architecture.
    pretrained : bool, optional
        Load ImageNet weights and sum RGB stem weights into one grayscale channel.

    Returns
    -------
    FilamentUNet
        Network mapping (B, 1, H, W) images to three full-resolution logit maps.
    """
    return FilamentUNet(encoder=encoder, pretrained=pretrained)
