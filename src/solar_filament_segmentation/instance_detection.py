"""Grayscale Mask R-CNN with independent, mask-derived instance targets."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import TypedDict

import cv2
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import Dataset
from torchvision.models.detection import (
    MaskRCNN,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import RPNHead
from torchvision.ops import MultiScaleRoIAlign

from .config import Config
from .data.augmentation import (
    AUGMENTATION_RECIPES,
    augment_geometry,
    augment_intensity,
)
from .data.preprocessing import normalize_gray
from .data.repository import FilamentRepository

MASK_ROI_POOL_SIZE = 28


class InstancePrediction(TypedDict):
    """Represent one local probability mask in original image coordinates."""

    mask: NDArray[np.float32]
    box: tuple[int, int, int, int]
    score: float


def _validate_image_size(image_size: int) -> None:
    if image_size < 64:
        raise ValueError("image_size must be at least 64 pixels")


def _replace_anchors(model: MaskRCNN) -> None:
    ratios = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    old_head = model.rpn.head
    new_head = RPNHead(model.backbone.out_channels, len(ratios), conv_depth=2)
    new_head.conv.load_state_dict(old_head.conv.state_dict())
    old_ratios = (0.5, 1.0, 2.0)
    with torch.no_grad():
        for index, ratio in enumerate(ratios):
            source = min(
                range(len(old_ratios)),
                key=lambda candidate: abs(
                    math.log(ratio / old_ratios[candidate])
                ),
            )
            new_head.cls_logits.weight[index].copy_(
                old_head.cls_logits.weight[source]
            )
            new_head.cls_logits.bias[index].copy_(
                old_head.cls_logits.bias[source]
            )
            new_head.bbox_pred.weight[4 * index : 4 * index + 4].copy_(
                old_head.bbox_pred.weight[4 * source : 4 * source + 4]
            )
            new_head.bbox_pred.bias[4 * index : 4 * index + 4].copy_(
                old_head.bbox_pred.bias[4 * source : 4 * source + 4]
            )
    model.rpn.head = new_head
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=(ratios,) * 5,
    )


def build_instance_detector(
    pretrained: bool = True,
    image_size: int = 1536,
    max_detections: int = 100,
) -> MaskRCNN:
    """Build a one-channel instance model with 56-pixel ROI mask predictions.

    Parameters
    ----------
    pretrained : bool, optional
        Initialize from COCO detection weights. False performs no downloads.
    image_size : int, optional
        Maximum image side during training and evaluation.
    max_detections : int, optional
        Maximum candidate instances retained before calibrated mask filtering.

    Returns
    -------
    torchvision.models.detection.MaskRCNN
        Binary filament detector taking lists of one-channel images in [0, 1].
    """
    _validate_image_size(image_size)
    if max_detections < 1:
        raise ValueError("max_detections must be positive")
    train_sizes = tuple(
        sorted({min(1024, image_size), min(1280, image_size), image_size})
    )
    model = maskrcnn_resnet50_fpn_v2(
        weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        if pretrained
        else None,
        weights_backbone=None,
        trainable_backbone_layers=5,
        min_size=train_sizes,
        max_size=image_size,
        image_mean=[0.5],
        image_std=[0.25],
        box_score_thresh=0.05,
        box_nms_thresh=0.7,
        box_detections_per_img=max_detections,
        rpn_pre_nms_top_n_train=2000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=1000,
        rpn_post_nms_top_n_test=500,
    )
    rgb_stem = model.backbone.body.conv1
    gray_stem = nn.Conv2d(
        1, rgb_stem.out_channels, 7, stride=2, padding=3, bias=False
    )
    with torch.no_grad():
        gray_stem.weight.copy_(rgb_stem.weight.sum(dim=1, keepdim=True))
    model.backbone.body.conv1 = gray_stem
    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, 2)
    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    mask_width = model.roi_heads.mask_predictor.conv5_mask.out_channels
    old_mask_predictor = model.roi_heads.mask_predictor
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_features, mask_width, 2
    )
    model.roi_heads.mask_predictor.conv5_mask.load_state_dict(
        old_mask_predictor.conv5_mask.state_dict()
    )
    model.roi_heads.mask_roi_pool = MultiScaleRoIAlign(
        featmap_names=["0", "1", "2", "3"],
        output_size=MASK_ROI_POOL_SIZE,
        sampling_ratio=2,
    )
    _replace_anchors(model)
    return model


def freeze_detector_batch_norm(model: nn.Module) -> None:
    """Keep BatchNorm statistics fixed after entering training with small batches."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _resized_shape(shape: tuple[int, int], image_size: int) -> tuple[int, int]:
    height, width = shape
    scale = min(1.0, image_size / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def _mask_targets(
    masks: Sequence[NDArray[np.bool_]], shape: tuple[int, int]
) -> dict[str, Tensor]:
    retained, boxes = [], []
    height, width = shape
    for mask in masks:
        resized = cv2.resize(
            mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        yy, xx = np.nonzero(resized)
        if yy.size == 0:
            continue
        boxes.append((xx.min(), yy.min(), xx.max() + 1, yy.max() + 1))
        retained.append(resized)
    mask_array = (
        np.stack(retained)
        if retained
        else np.zeros((0, height, width), np.uint8)
    )
    return {
        "boxes": torch.as_tensor(np.asarray(boxes, np.float32).reshape(-1, 4)),
        "labels": torch.ones(len(retained), dtype=torch.int64),
        "masks": torch.from_numpy(mask_array),
        "area": torch.as_tensor(
            mask_array.sum(axis=(1, 2)), dtype=torch.float32
        ),
        "iscrowd": torch.zeros(len(retained), dtype=torch.int64),
    }


class InstanceDetectionDataset(Dataset):
    """Sample physical observations and one independent annotator per visit.

    Parameters
    ----------
    frame : pandas.DataFrame
        Allowed annotation records, with filename and image_id columns.
    repository : FilamentRepository
        Mask-only ground-truth repository.
    image_size : int, optional
        Maximum image dimension before transfer to the accelerator.
    training : bool, optional
        Enable random independent-annotator selection and augmentation.
    preprocessing_config : Config, optional
        Full-observation normalization; defaults to the current CLAHE recipe.
    augmentation : {"basic", "solar_v1"}, optional
        Training recipe. Evaluation always uses unaugmented observations.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        repository: FilamentRepository,
        image_size: int = 1536,
        training: bool = True,
        preprocessing_config: Config | None = None,
        augmentation: str = "basic",
    ) -> None:
        _validate_image_size(image_size)
        if augmentation not in AUGMENTATION_RECIPES:
            raise ValueError(f"Unknown augmentation recipe: {augmentation}")
        self.augmentation = augmentation
        self.groups = list(
            frame.groupby("filename").image_id.apply(list).items()
        )
        if not self.groups:
            raise ValueError(
                "Instance training requires at least one observation"
            )
        self.repository = repository
        self.image_size, self.training = image_size, training
        self.preprocessing_config = preprocessing_config or Config()

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        filename, image_ids = self.groups[index]
        image_id = random.choice(image_ids) if self.training else image_ids[0]
        image = normalize_gray(
            self.repository.image(filename), self.preprocessing_config
        )
        masks = self.repository.masks(image_id)
        if self.training and self.augmentation == "basic":
            rotation, reflected = random.randrange(4), random.random() < 0.5

            def transform(array: NDArray) -> NDArray:
                rotated = np.rot90(array, rotation)
                return np.fliplr(rotated) if reflected else rotated

            image = transform(image)
            masks = [transform(mask) for mask in masks]
            if random.random() < 0.8:
                image = np.clip(
                    image * random.uniform(0.85, 1.15)
                    + random.uniform(-0.05, 0.05),
                    0,
                    1,
                )
                image = image ** random.uniform(0.85, 1.15)
        shape = _resized_shape(image.shape, self.image_size)
        image = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
        if self.training and self.augmentation == "solar_v1":
            masks = [
                cv2.resize(
                    mask.astype(np.uint8),
                    shape[::-1],
                    interpolation=cv2.INTER_NEAREST,
                )
                for mask in masks
            ]
            image, masks = augment_geometry(image, masks)
            image = augment_intensity(image)
            shape = image.shape
        target = _mask_targets(masks, shape)
        target["image_id"] = torch.tensor(index, dtype=torch.int64)
        return torch.from_numpy(
            np.ascontiguousarray(image[None], dtype=np.float32)
        ), target


def collate_instances(
    batch: Sequence[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[list[Tensor], list[dict[str, Tensor]]]:
    """Retain variable instance counts and image sizes in detection minibatches."""
    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)


@torch.inference_mode()
def predict_instances(
    model: nn.Module,
    raw_image: NDArray[np.uint8],
    device: torch.device | str,
    image_size: int = 1536,
    preprocessing_config: Config | None = None,
) -> list[InstancePrediction]:
    """Predict local instance probabilities mapped back to native coordinates.

    Parameters
    ----------
    model : torch.nn.Module
        Evaluation-mode grayscale instance detector.
    raw_image : numpy.ndarray
        Original two-dimensional grayscale observation.
    device : torch.device or str
        Device already containing the detector.
    image_size : int, optional
        Maximum source side passed to the detector.
    preprocessing_config : Config, optional
        Same full-observation normalization used during training.

    Returns
    -------
    list of InstancePrediction
        Float32 local probability maps, integer exclusive boxes, and scores.
        A mask may contain several disconnected pieces of one physical instance.
    """
    _validate_image_size(image_size)
    if raw_image.ndim != 2:
        raise ValueError("Instance detection requires a grayscale image")
    height, width = raw_image.shape
    shape = _resized_shape(raw_image.shape, image_size)
    image = normalize_gray(raw_image, preprocessing_config or Config())
    image = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(
        np.ascontiguousarray(image[None], dtype=np.float32)
    ).to(device)
    model.eval()
    result = model([tensor])[0]
    scale_x, scale_y = width / shape[1], height / shape[0]
    predictions: list[InstancePrediction] = []
    for index, score_tensor in enumerate(result["scores"]):
        score = float(score_tensor)
        if score < 0.05:
            continue
        box = result["boxes"][index].detach().cpu().numpy()
        mask_resolution = 2 * MASK_ROI_POOL_SIZE
        margin_x = math.ceil(float(box[2] - box[0]) / mask_resolution) + 1
        margin_y = math.ceil(float(box[3] - box[1]) / mask_resolution) + 1
        sx0 = max(0, int(math.floor(float(box[0]))) - margin_x)
        sy0 = max(0, int(math.floor(float(box[1]))) - margin_y)
        sx1 = min(shape[1], int(math.ceil(float(box[2]))) + margin_x)
        sy1 = min(shape[0], int(math.ceil(float(box[3]))) + margin_y)
        x0, y0 = (
            max(0, math.floor(sx0 * scale_x)),
            max(0, math.floor(sy0 * scale_y)),
        )
        x1, y1 = (
            min(width, math.ceil(sx1 * scale_x)),
            min(height, math.ceil(sy1 * scale_y)),
        )
        if x1 <= x0 or y1 <= y0 or sx1 <= sx0 or sy1 <= sy0:
            continue
        local = (
            result["masks"][index, 0, sy0:sy1, sx0:sx1].float().cpu().numpy()
        )
        local = cv2.resize(
            local, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR
        )
        predictions.append(
            {"mask": local, "box": (x0, y0, x1, y1), "score": score}
        )
    return predictions
