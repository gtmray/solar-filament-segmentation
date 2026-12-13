"""Lightweight model catalogue; importing it never loads torch or weights."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

CUSTOM_ARCHITECTURE = "residual_attention_unet_v1"
SMP_ARCHITECTURES = {
    "unet": "Unet",
    "unetplusplus": "UnetPlusPlus",
    "fpn": "FPN",
    "pspnet": "PSPNet",
    "deeplabv3": "DeepLabV3",
    "deeplabv3plus": "DeepLabV3Plus",
    "linknet": "Linknet",
    "manet": "MAnet",
    "pan": "PAN",
    "upernet": "UPerNet",
    "segformer": "Segformer",
    "dpt": "DPT",
}


@dataclass(frozen=True)
class ModelSpec:
    """One independently evaluated segmentation model or detector cascade."""

    name: str
    architecture: str
    encoder: str
    description: str = "Custom architecture/encoder experiment"
    candidates: bool = False


def _smp(name, architecture, encoder, description):
    return ModelSpec(name, f"smp_{architecture}", encoder, description)


MODEL_REGISTRY = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "attention-unet-resnet18",
            CUSTOM_ARCHITECTURE,
            "resnet18",
            "Fast custom baseline / smoke testing",
        ),
        ModelSpec(
            "attention-unet-resnet34",
            CUSTOM_ARCHITECTURE,
            "resnet34",
            "Custom residual attention baseline",
        ),
        ModelSpec(
            "attention-unet-resnet50",
            CUSTOM_ARCHITECTURE,
            "resnet50",
            "Larger custom residual attention baseline",
        ),
        _smp(
            "unet-resnet34",
            "unet",
            "resnet34",
            "Lightweight, reproducible SMP baseline",
        ),
        _smp(
            "unetpp-efficientnet-b4",
            "unetplusplus",
            "efficientnet-b4",
            "Dense skip connections for fine filament detail",
        ),
        _smp(
            "unetpp-resnet50",
            "unetplusplus",
            "resnet50",
            "Dense skip connection ablation with ResNet",
        ),
        _smp(
            "manet-efficientnet-b4",
            "manet",
            "efficientnet-b4",
            "Multi-scale attention candidate",
        ),
        _smp(
            "deeplabv3plus-resnet50",
            "deeplabv3plus",
            "resnet50",
            "Atrous context for extended filament structures",
        ),
        _smp(
            "deeplabv3plus-efficientnet-b4",
            "deeplabv3plus",
            "efficientnet-b4",
            "Atrous context with EfficientNet features",
        ),
        _smp(
            "fpn-efficientnet-b4",
            "fpn",
            "efficientnet-b4",
            "Efficient feature-pyramid comparison",
        ),
        _smp(
            "segformer-mit-b2",
            "segformer",
            "mit_b2",
            "Transformer context; moderate memory",
        ),
        _smp(
            "segformer-mit-b4",
            "segformer",
            "mit_b4",
            "Larger transformer context candidate",
        ),
        _smp(
            "upernet-convnext-tiny",
            "upernet",
            "tu-convnext_tiny",
            "Modern convolutional backbone with pyramid context",
        ),
        _smp(
            "upernet-convnext-small",
            "upernet",
            "tu-convnext_small",
            "Larger ConvNeXt candidate; higher memory",
        ),
        ModelSpec(
            "yolo26-unetpp-efficientnet-b4",
            "smp_unetplusplus",
            "efficientnet-b4",
            "Fold-trained YOLO26 proposals followed by U-Net++",
            True,
        ),
        ModelSpec(
            "yolo26-segformer-mit-b2",
            "smp_segformer",
            "mit_b2",
            "Fold-trained YOLO26 proposals followed by SegFormer",
            True,
        ),
    )
}

# A diverse shortlist, not a claim of measured superiority on this dataset.
COMPETITION_MODELS = (
    "unetpp-efficientnet-b4",
    "deeplabv3plus-resnet50",
    "segformer-mit-b2",
    "upernet-convnext-tiny",
)


def resolve_model(name: str) -> ModelSpec:
    """Resolve a preset or ``smp:architecture:encoder`` / ``yolo:...``."""
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    parts = name.split(":")
    if len(parts) == 3 and parts[0] in {"smp", "yolo"}:
        backend, architecture, encoder = parts
        if architecture in SMP_ARCHITECTURES and re.fullmatch(
            r"[A-Za-z0-9_.-]+", encoder
        ):
            return ModelSpec(
                re.sub(r"[^A-Za-z0-9_.-]", "-", name),
                f"smp_{architecture}",
                encoder,
                candidates=backend == "yolo",
            )
    raise ValueError(
        f"Unknown model {name!r}. Run 'solar-filament models' or use "
        f"smp:ARCHITECTURE:ENCODER (architectures: {', '.join(SMP_ARCHITECTURES)})."
    )


def expand_models(config):
    """Isolate each requested model while preserving legacy encoder ensembles."""
    if not config.models:
        return [config]
    expanded = []
    for name in config.models:
        spec = resolve_model(name)
        expanded.append(
            replace(
                config,
                models=(name,),
                ensemble=False,
                model_architecture=spec.architecture,
                encoders=(spec.encoder,),
                candidate_mode="yolo" if spec.candidates else "full_frame",
            )
        )
    return expanded


def model_name(config):
    """Return a filesystem-safe identity for a model or legacy ensemble."""
    if config.models:
        if len(config.models) != 1:
            raise ValueError(
                "Expand the model suite before preparing an experiment"
            )
        return resolve_model(config.models[0]).name
    prefix = (
        "attention-unet"
        if config.model_architecture == CUSTOM_ARCHITECTURE
        else config.model_architecture
    )
    name = f"{prefix}-{'-'.join(config.encoders)}"
    return re.sub(r"[^A-Za-z0-9_.-]", "-", name)
