"""Image-balanced stochastic patch sampling and augmentations."""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from .preprocessing import instance_targets, normalize_gray, solar_support


def choose_crop_center(labels, support, config):
    """Balance instances rather than letting large masks dominate positive crops."""
    regions = ndi.find_objects(labels)
    instance_ids = [
        i for i, region in enumerate(regions, 1) if region is not None
    ]
    if instance_ids and random.random() < config.positive_crop_probability:
        if getattr(config, "positive_sampling", "pixels") == "instances":
            instance_id = random.choice(instance_ids)
            region = regions[instance_id - 1]
            yy, xx = np.nonzero(labels[region] == instance_id)
            chosen = random.randrange(len(yy))
            return int(yy[chosen] + region[0].start), int(
                xx[chosen] + region[1].start
            )
        yy, xx = np.nonzero(labels)
        chosen = random.randrange(len(yy))
        return int(yy[chosen]), int(xx[chosen])
    # Rejection sampling avoids allocating all disk pixel coordinates per crop.
    # Retain some full-frame negatives to expose the limb and acquisition artifacts.
    on_disk = random.random() < getattr(config, "disk_crop_probability", 0.0)
    for _ in range(64 if on_disk else 1):
        cy, cx = (
            random.randrange(labels.shape[0]),
            random.randrange(labels.shape[1]),
        )
        if not on_disk or support[cy, cx]:
            return cy, cx
    return cy, cx


class FilamentPatchDataset(Dataset):
    """Draw stochastic, image-balanced training samples from mask-only labels.

    Parameters
    ----------
    frame : pandas.DataFrame
        Training annotator records from one fold.
    repository : FilamentRepository
        Image/mask access and bounded memory caching.
    config : Config
        Sampling and augmentation parameters.
    """

    def __init__(self, frame, repository, config):
        self.repo, self.cfg = repository, config
        self.groups = list(
            frame.groupby("filename").image_id.apply(list).items()
        )

    def __len__(self):
        return self.cfg.steps_per_epoch * self.cfg.batch_size

    def __getitem__(self, index):
        filename, annotator_ids = random.choice(self.groups)
        image_id = random.choice(annotator_ids)
        raw_image = self.repo.image(filename)
        image = normalize_gray(raw_image, self.cfg)
        labels = self.repo.labels(image_id)
        size, halo = self.cfg.tile_size, 24
        context = random.random() < self.cfg.context_probability
        if context:
            image = cv2.resize(
                image, (size + 2 * halo,) * 2, interpolation=cv2.INTER_AREA
            )
            labels = cv2.resize(
                labels, (size + 2 * halo,) * 2, interpolation=cv2.INTER_NEAREST
            )
        else:
            scale = random.uniform(0.85, 1.2)
            crop_size = int(round((size + 2 * halo) * scale))
            cy, cx = choose_crop_center(
                labels, solar_support(raw_image), self.cfg
            )
            cy += random.randint(-size // 4, size // 4)
            cx += random.randint(-size // 4, size // 4)
            y = int(
                np.clip(cy - crop_size // 2, 0, image.shape[0] - crop_size)
            )
            x = int(
                np.clip(cx - crop_size // 2, 0, image.shape[1] - crop_size)
            )
            image = cv2.resize(
                image[y : y + crop_size, x : x + crop_size],
                (size + 2 * halo,) * 2,
            )
            labels = cv2.resize(
                labels[y : y + crop_size, x : x + crop_size],
                (size + 2 * halo,) * 2,
                interpolation=cv2.INTER_NEAREST,
            )
        rotation = random.randrange(4)
        image, labels = np.rot90(image, rotation), np.rot90(labels, rotation)
        if random.random() < 0.5:
            image, labels = np.fliplr(image), np.fliplr(labels)
        if random.random() < 0.5:
            image, labels = np.flipud(image), np.flipud(labels)
        image = np.ascontiguousarray(image)
        if random.random() < 0.8:
            image = np.clip(
                image * random.uniform(0.85, 1.15)
                + random.uniform(-0.06, 0.06),
                0,
                1,
            )
            image = image ** random.uniform(0.85, 1.15)
        if random.random() < 0.15:
            image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.2, 0.7))
        if random.random() < 0.25:
            image = np.clip(
                image
                + np.random.normal(
                    0, random.uniform(0.002, 0.015), image.shape
                ),
                0,
                1,
            )
        target = instance_targets(np.ascontiguousarray(labels))[
            :, halo:-halo, halo:-halo
        ]
        image = image[halo:-halo, halo:-halo]
        return torch.from_numpy(
            np.ascontiguousarray((image[None] - 0.5) / 0.25)
        ).float(), torch.from_numpy(target.copy())
