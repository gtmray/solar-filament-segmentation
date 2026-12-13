"""Mask-derived YOLO training and candidate-guided segmentation inference."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from ..data import fold_records, normalize_gray
from ..metrics import ground_truth_rles


def yolo_class():
    """Keep the detector dependency optional for ordinary segmentation runs."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "YOLO candidates require 'uv sync --extra detection'."
        ) from error
    return YOLO


def detector_checkpoint(segmentation_checkpoint):
    """Each segmenter's fold has its own detector trained on the same split."""
    return Path(segmentation_checkpoint).parent / "detector/weights/best.pt"


def mask_boxes(rles):
    """Derive boxes from segmentation masks, never the annotation bbox field."""
    return [mask_utils.toBbox(rle).astype(float) for rle in rles]


def export_detector_data(experiment, fold):
    """Export independent expert sets with grouped, embargoed train/val splits."""
    e = experiment
    directory = e.run_dir / f"detector_data_fold{fold}"
    train, val = fold_records(e.records, fold, e.config)
    for split, frame in (("train", train), ("val", val)):
        images, labels = (
            directory / "images" / split,
            directory / "labels" / split,
        )
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        sources = {}
        for row in frame.itertuples():
            # The repository's IDs are also used for mask caches. Reject path escapes.
            image_id = str(row.image_id)
            if Path(image_id).name != image_id or image_id in {".", ".."}:
                raise ValueError("Unsafe annotation image identifier")
            image_path = images / f"{image_id}.png"
            if not image_path.exists():
                if row.filename in sources:
                    os.link(sources[row.filename], image_path)
                else:
                    normalized = normalize_gray(
                        e.repository.image(row.filename), e.config
                    )
                    if not cv2.imwrite(
                        str(image_path),
                        np.uint8(np.clip(normalized * 255, 0, 255)),
                    ):
                        raise OSError(
                            f"Could not export detector image {image_path}"
                        )
            sources[row.filename] = image_path
            height, width = e.repository.image(row.filename).shape
            lines = []
            for x, y, box_width, box_height in mask_boxes(
                ground_truth_rles(e.repository, image_id)
            ):
                lines.append(
                    f"0 {(x + box_width / 2) / width:.8f} {(y + box_height / 2) / height:.8f} {box_width / width:.8f} {box_height / height:.8f}"
                )
            (labels / f"{image_id}.txt").write_text("\n".join(lines))
    config_path = directory / "dataset.yaml"
    config_path.write_text(
        f"path: {json.dumps(str(directory.resolve()))}\n"
        "train: images/train\nval: images/val\nchannels: 1\nnames:\n  0: filament\n"
    )
    return config_path


def train_detector(experiment, fold, segmentation_checkpoint):
    """Fine-tune a grayscale YOLO detector; resume its own last checkpoint."""
    e = experiment
    best = detector_checkpoint(segmentation_checkpoint)
    completion = best.parent.parent / "completed.json"
    if e.config.resume and best.is_file() and completion.is_file():
        return best
    completion.unlink(missing_ok=True)
    factory = yolo_class()
    dataset = export_detector_data(e, fold)
    last = best.with_name("last.pt")
    resume = e.config.resume and last.is_file()
    source = str(last) if resume else e.config.detector_model
    if not resume and not e.config.pretrained and source.endswith(".pt"):
        source = source[:-3] + ".yaml"
    detector = factory(source)
    detector.train(
        data=str(dataset),
        epochs=e.config.detector_epochs,
        imgsz=e.config.detector_image_size,
        batch=e.config.batch_size,
        device=str(e.runtime.device),
        workers=e.config.workers,
        project=str(best.parent.parent.parent),
        name="detector",
        exist_ok=True,
        resume=resume,
        seed=e.config.seed + fold,
        pretrained=e.config.pretrained,
        hsv_h=0.0,
        hsv_s=0.0,
        fliplr=0.5,
        flipud=0.5,
        mosaic=0.0,
        amp=e.runtime.state["amp_enabled"],
        plots=True,
    )
    if not best.is_file():
        raise RuntimeError(f"YOLO training did not produce {best}")
    completion.write_text(
        json.dumps({"fold": fold, "model": e.config.detector_model})
    )
    del detector
    e.runtime.release_device_cache()
    return best


class CandidatePredictor:
    """Segment padded proposals and average overlapping crops at native scale."""

    def __init__(self, segmenter, detector, config, runtime):
        self.segmenter, self.detector = segmenter, detector
        self.cfg, self.runtime = config, runtime

    def __call__(self, image):
        normalized = normalize_gray(image, self.cfg)
        detection_image = np.uint8(np.clip(normalized * 255, 0, 255))[
            ..., None
        ]
        results = self.detector.predict(
            source=detection_image,
            conf=self.cfg.detector_confidence,
            imgsz=self.cfg.detector_image_size,
            device=str(self.runtime.device),
            verbose=False,
            max_det=1000,
        )
        boxes = results[0].boxes.xyxy.detach().cpu().numpy()
        if not len(boxes) and self.cfg.candidate_fallback:
            return self.segmenter(image)
        height, width = image.shape
        output = np.zeros((3, height, width), np.float32)
        coverage = np.zeros((height, width), np.float32)
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half_w = (
                max(
                    self.cfg.tile_size,
                    (x2 - x1) * (1 + 2 * self.cfg.candidate_padding),
                )
                / 2
            )
            half_h = (
                max(
                    self.cfg.tile_size,
                    (y2 - y1) * (1 + 2 * self.cfg.candidate_padding),
                )
                / 2
            )
            left, right = (
                max(0, int(cx - half_w)),
                min(width, int(np.ceil(cx + half_w))),
            )
            top, bottom = (
                max(0, int(cy - half_h)),
                min(height, int(np.ceil(cy + half_h))),
            )
            if right <= left or bottom <= top:
                continue
            prediction = self.segmenter(
                normalized[top:bottom, left:right], normalized=True
            )
            output[:, top:bottom, left:right] += prediction
            coverage[top:bottom, left:right] += 1
        return output / np.maximum(coverage, 1)[None]
