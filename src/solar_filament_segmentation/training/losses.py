"""Foreground, boundary, distance, and continuity supervision."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice_loss(probability, target, eps=1.0):
    """Compute a smoothed soft Dice loss.

    Parameters
    ----------
    probability, target : torch.Tensor
        Foreground probabilities and targets of shape (B, 1, H, W).
    eps : float, optional
        Smoothing constant for empty masks.

    Returns
    -------
    torch.Tensor
        Scalar batch-mean soft Dice loss.
    """
    axes = (1, 2, 3)
    score = (2 * (probability * target).sum(axes) + eps) / (
        probability.sum(axes) + target.sum(axes) + eps
    )
    return 1 - score.mean()


def soft_erode(image):
    """Approximate mask erosion using differentiable pooling.

    Parameters
    ----------
    image : torch.Tensor
        Differentiable mask of shape (B, 1, H, W).

    Returns
    -------
    torch.Tensor
        Soft erosion using vertical and horizontal minimum filters.
    """
    vertical = -F.max_pool2d(-image, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-image, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def soft_skeleton(image, iterations=5):
    """Approximate a differentiable skeleton with iterative soft erosion.

    Parameters
    ----------
    image : torch.Tensor
        Soft mask of shape (B, 1, H, W).
    iterations : int, optional
        Number of erosion/opening iterations.

    Returns
    -------
    torch.Tensor
        Differentiable approximate skeleton with the same shape.
    """
    opened = F.max_pool2d(soft_erode(image), 3, 1, 1)
    skeleton = F.relu(image - opened)
    for _ in range(iterations):
        image = soft_erode(image)
        opened = F.max_pool2d(soft_erode(image), 3, 1, 1)
        delta = F.relu(image - opened)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


class FilamentLoss(nn.Module):
    """Combine region accuracy, boundary separation, and soft continuity losses."""

    def __init__(self, config=None):
        super().__init__()
        self.name = getattr(config, "loss", "structural")
        self.weights = getattr(config, "loss_weights", (1, 1, 0.35, 0.3, 0.15))
        self.gamma = getattr(config, "focal_gamma", 2.0)
        self.alpha = getattr(config, "tversky_alpha", 0.3)
        self.beta = getattr(config, "tversky_beta", 0.7)

    def forward(self, logits, target):
        """Compute the three-head segmentation objective.

        Parameters
        ----------
        logits : torch.Tensor
            Raw three-head model output, shape (B, 3, H, W).
        target : torch.Tensor
            Foreground, boundary, and interior-distance supervision.

        Returns
        -------
        torch.Tensor
            Scalar weighted region, boundary, distance, and continuity loss.
        """
        return self.weighted_total(self.components(logits, target))

    def weighted_total(self, components):
        """Weight named components; zero-weight auxiliary heads remain connected."""
        return sum(
            weight * value
            for weight, value in zip(
                self.weights, components.values(), strict=True
            )
        )

    def components(self, logits, target):
        """Return unweighted, differentiable terms for loss ablation figures."""
        logits, target = logits.float(), target.float()
        fg, boundary, distance = target.split(1, dim=1)
        p_fg, p_boundary, p_distance = logits.sigmoid().split(1, dim=1)
        weights = 1 + 3 * boundary
        region_bce = (
            F.binary_cross_entropy_with_logits(
                logits[:, :1], fg, reduction="none"
            )
            * weights
        ).mean()
        region_dice = soft_dice_loss(p_fg, fg)
        if self.name == "focal_tversky":
            bce = F.binary_cross_entropy_with_logits(
                logits[:, :1], fg, reduction="none"
            )
            pt = p_fg * fg + (1 - p_fg) * (1 - fg)
            region_bce = ((1 - pt).pow(self.gamma) * bce * weights).mean()
            axes = (1, 2, 3)
            tp = (p_fg * fg).sum(axes)
            fp = (p_fg * (1 - fg)).sum(axes)
            fn = ((1 - p_fg) * fg).sum(axes)
            region_dice = (
                1 - (tp + 1) / (tp + self.alpha * fp + self.beta * fn + 1)
            ).mean()
        boundary_bce = F.binary_cross_entropy_with_logits(
            logits[:, 1:2], boundary, pos_weight=logits.new_tensor(4.0)
        )
        boundary_loss = boundary_bce + soft_dice_loss(p_boundary, boundary)
        distance_loss = (
            F.smooth_l1_loss(p_distance, distance, reduction="none") * fg
        ).sum() / fg.sum().clamp_min(1)
        skel_pred, skel_true = soft_skeleton(p_fg), soft_skeleton(fg)
        precision = ((skel_pred * fg).sum((1, 2, 3)) + 1) / (
            skel_pred.sum((1, 2, 3)) + 1
        )
        recall = ((skel_true * p_fg).sum((1, 2, 3)) + 1) / (
            skel_true.sum((1, 2, 3)) + 1
        )
        continuity = (
            1 - 2 * precision * recall / (precision + recall).clamp_min(1e-6)
        ).mean()
        if self.name == "dice_bce":
            # Keep boundary/distance supervision: reconstruction consumes all heads.
            continuity = logits.sum() * 0
        return dict(
            region_bce=region_bce,
            region_overlap=region_dice,
            boundary=boundary_loss,
            distance=distance_loss,
            continuity=continuity,
        )
