"""Mask R-CNN construction with the original box and mask head configuration."""

from .config import CFG

# %% [markdown] — notebook cell 13
# ## 2. Model — Mask R-CNN (ResNet-50-FPN v2)
#
# `torchvision.models.detection.maskrcnn_resnet50_fpn_v2` with these modifications:
# * 2 classes (background, *filament*) in the box and mask predictors;
# * `min_size = max_size = crop` – crops are used **as they are** (no internal resizing);
# * mask RoIAlign output raised to **28×28** (predicted masks become 56×56);
# * up to 100 detections per tile.
#
# The input is a 3-channel replication of the normalised grayscale image. Loss = RPN objectness + RPN box regression + box classification + box regression + **per-pixel BCE mask loss** (computed only for the ground-truth class of positive RoIs).

# %% Notebook cell 14
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

def build_model(cfg=CFG):
    kw = dict(min_size=cfg.crop, max_size=cfg.crop, box_detections_per_img=cfg.detections_per_img, box_score_thresh=0.05)
    model = None
    if cfg.pretrained:
        try:
            model = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT, **kw)
            print("loaded COCO-pretrained weights")
        except Exception as e:
            print("could not download pretrained weights ->", type(e).__name__, "-> random initialisation")
    if model is None:
        model = maskrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, **kw)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, 2)
    in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, 2)
    model.roi_heads.mask_roi_pool = MultiScaleRoIAlign(["0", "1", "2", "3"], output_size=cfg.mask_res, sampling_ratio=2)
    return model
