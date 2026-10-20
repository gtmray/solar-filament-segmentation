"""Native image access, independent annotation masks, and dataset auditing."""

from __future__ import annotations

import json
from collections import OrderedDict, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils


class FilamentRepository:
    """Read observations and independent annotator sets without auxiliary labels.

    Parameters
    ----------
    root : pathlib.Path
        Extracted competition dataset root.
    cache_dir : pathlib.Path
        On-disk cache for rasterized segmentation labels.
    """

    def __init__(self, root, cache_dir):
        self.root, self.cache_dir = Path(root), Path(cache_dir)
        self._image_cache = OrderedDict()
        self._label_cache = OrderedDict()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = json.loads(
            (
                self.root
                / "train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"
            ).read_text()
        )
        self.images = {str(item["id"]): item for item in payload["images"]}
        self.annotations = defaultdict(list)
        for item in payload["annotations"]:
            # Deliberately retain segmentation only, excluding forbidden metadata.
            self.annotations[str(item["image_id"])].append(
                item["segmentation"]
            )
        self.by_file = defaultdict(list)
        for image_id, item in self.images.items():
            self.by_file[Path(item["file_name"]).name].append(image_id)

    def image(self, filename):
        """Read a native grayscale image, retaining at most four observations.

        Parameters
        ----------
        filename : str
            Basename inside the training image directory.

        Returns
        -------
        numpy.ndarray
            Native 2048 by 2048 grayscale image.
        """
        if filename in self._image_cache:
            self._image_cache.move_to_end(filename)
            return self._image_cache[filename]
        image = cv2.imread(
            str(self.root / "train/train_images" / filename),
            cv2.IMREAD_GRAYSCALE,
        )
        if image is None:
            raise FileNotFoundError(filename)
        if not (image.shape == (2048, 2048)):
            raise ValueError((filename, image.shape))
        self._remember(self._image_cache, filename, image)
        return image

    @staticmethod
    def _remember(cache, key, value):
        cache[key] = value
        if len(cache) > 4:
            cache.popitem(last=False)

    def masks(self, image_id):
        """Decode one annotator's instances, retaining overlaps for evaluation.

        Parameters
        ----------
        image_id : str
            COCO image ID, including the annotator batch prefix.

        Returns
        -------
        list of numpy.ndarray
            Independent boolean masks, each of shape (2048, 2048).
        """
        item = self.images[str(image_id)]
        h, w = int(item["height"]), int(item["width"])
        decoded = []
        for segmentation in self.annotations[str(image_id)]:
            if isinstance(segmentation, list):
                rle = mask_utils.merge(
                    mask_utils.frPyObjects(segmentation, h, w)
                )
            elif isinstance(segmentation["counts"], list):
                rle = mask_utils.frPyObjects(segmentation, h, w)
            else:
                rle = dict(segmentation)
                if isinstance(rle["counts"], str):
                    rle["counts"] = rle["counts"].encode("ascii")
            mask = mask_utils.decode(rle)
            if mask.ndim == 3:
                mask = mask.any(axis=-1)
            if mask.any():
                decoded.append(mask.astype(bool))
        return decoded

    def labels(self, image_id):
        """Rasterize one annotator set for training; small masks win overlaps.

        Parameters
        ----------
        image_id : str
            Annotator-prefixed COCO image identifier.

        Returns
        -------
        numpy.ndarray
            Uint16 instance map, zero for background; smaller masks win overlaps.
        """
        if image_id in self._label_cache:
            self._label_cache.move_to_end(image_id)
            return self._label_cache[image_id]
        path = self.cache_dir / f"{image_id}.npz"
        if path.exists():
            with np.load(path) as saved:
                labels = saved["labels"]
            self._remember(self._label_cache, image_id, labels)
            return labels
        labels = np.zeros((2048, 2048), dtype=np.uint16)
        for index, mask in enumerate(
            sorted(self.masks(image_id), key=np.sum, reverse=True), 1
        ):
            labels[mask] = index
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, labels=labels)
        temp.replace(path)
        self._remember(self._label_cache, image_id, labels)
        return labels


def audit_dataset(repo):
    """Build annotator and observation tables; verify files and test separation.

    Parameters
    ----------
    repo : FilamentRepository
        Dataset repository containing image metadata and mask-only annotations.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame, list of pathlib.Path
        Annotator records, physical observations, and sorted test image paths.
    """
    rows = []
    for image_id, item in repo.images.items():
        filename = Path(item["file_name"]).name
        stamp = Path(filename).stem
        rows.append(
            {
                "image_id": image_id,
                "filename": filename,
                "timestamp": pd.to_datetime(stamp[:14], format="%Y%m%d%H%M%S"),
                "site": stamp[14:],
                "n_instances": len(repo.annotations[image_id]),
            }
        )
    records = pd.DataFrame(rows)
    observations = records.groupby("filename", as_index=False).agg(
        timestamp=("timestamp", "first"),
        site=("site", "first"),
        annotation_sets=("image_id", "size"),
        n_instances=("n_instances", "mean"),
    )
    test_paths = sorted(
        p
        for p in (repo.root / "test/test_images").iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    missing_files = [
        name
        for name in observations.filename
        if not (repo.root / "train/train_images" / name).is_file()
    ]
    if missing_files:
        raise ValueError(missing_files[:5])
    if not (
        set(observations.filename.map(lambda s: Path(s).stem)).isdisjoint(
            (p.stem for p in test_paths)
        )
    ):
        raise ValueError("Training and test image stems overlap")
    if not (records.image_id.is_unique and len(test_paths) > 0):
        raise ValueError(
            "Annotation image IDs must be unique and the test set must be nonempty"
        )
    return records, observations, test_paths
