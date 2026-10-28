"""Unified grayscale, three-head model factory for custom and SMP networks."""

from __future__ import annotations

import math

from torch import nn
from torch.nn import functional as F

from .registry import CUSTOM_ARCHITECTURE, SMP_ARCHITECTURES
from .unet import FilamentUNet


class SMPFilamentModel(nn.Module):
    """Adapt SMP to foreground/boundary/distance logits at input resolution."""

    def __init__(self, architecture, encoder, pretrained):
        super().__init__()
        try:
            import segmentation_models_pytorch as smp
        except ImportError as error:
            raise RuntimeError(
                "Install segmentation-models-pytorch with 'uv sync'."
            ) from error
        factory = getattr(smp, SMP_ARCHITECTURES[architecture], None)
        if factory is None:
            raise ValueError(
                f"Installed SMP {smp.__version__} has no {architecture}; upgrade SMP."
            )
        try:
            kwargs = (
                {"dynamic_img_size": True} if architecture == "dpt" else {}
            )
            self.network = factory(
                encoder_name=encoder,
                encoder_weights=(
                    True if encoder.startswith("tu-") else "imagenet"
                )
                if pretrained
                else None,
                in_channels=1,
                classes=3,
                activation=None,
                **kwargs,
            )
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(
                f"Unsupported SMP pairing {architecture}:{encoder}: {error}"
            ) from error
        # PAN's feature-pyramid attention pools its deepest feature three times.
        self.minimum_size = (
            8 * self.network.encoder.output_stride
            if architecture == "pan"
            else 32
        )

    @property
    def encoder(self):
        return self.network.encoder

    def forward(self, image):
        height, width = image.shape[-2:]
        stride = math.lcm(32, self.network.encoder.output_stride)
        padded_height = max(
            self.minimum_size, math.ceil(height / stride) * stride
        )
        padded_width = max(
            self.minimum_size, math.ceil(width / stride) * stride
        )
        padded = F.pad(
            image, (0, padded_width - width, 0, padded_height - height)
        )
        logits = self.network(padded)
        if logits.shape[-2:] != padded.shape[-2:]:
            logits = F.interpolate(
                logits,
                size=padded.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits[..., :height, :width]


def build_model(
    encoder="resnet34", pretrained=True, architecture=CUSTOM_ARCHITECTURE
):
    """Build without downloading weights when ``pretrained=False``."""
    if architecture == CUSTOM_ARCHITECTURE:
        return FilamentUNet(encoder=encoder, pretrained=pretrained)
    key = architecture.removeprefix("smp_")
    if architecture.startswith("smp_") and key in SMP_ARCHITECTURES:
        return SMPFilamentModel(key, encoder, pretrained)
    raise ValueError(f"Unsupported model architecture: {architecture}")
