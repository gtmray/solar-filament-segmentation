# Training-free filament baselines

Three CPU detectors provide reference scores without labels, saved weights, or
a training loop. They detect dark structures inside an estimated solar disk
and convert connected foreground components into filament instances. Light
Gaussian smoothing suppresses fine image texture. Components must pass area,
length, and elongation filters before they become predicted filaments; there
is no per-image instance cap.

| Model | Foreground rule |
| --- | --- |
| `local_contrast` | Otsu threshold on darkness relative to a Gaussian background |
| `blackhat` | Otsu threshold on morphological black-hat response, gated by local contrast |
| `kmeans` | Highest-darkness cluster from per-image histogram k-means |

K-means fits clusters separately for each input image. It uses no training set
or annotations, but does perform unsupervised fitting during inference.

Generate a submission for all test images from the project root:

```sh
uv pip install -r requirements-baseline.txt
PYTHONPATH=src .venv/bin/python -m solar_filament_segmentation.models.baseline.submit \
  --model kmeans --output artifacts/baseline_kmeans/submission.csv
```

This writes competition columns `filament_id,segmentation_rle` with compressed
COCO RLE counts at 2048 x 2048 and a sibling `submission.manifest.json` recording
settings and instance counts for every test image. Images with no detections
appear in the manifest and contribute no CSV rows. Use `--model local_contrast`
or `--model blackhat` and a different output path to compare other detectors.
An existing file at the selected output path is replaced after successful inference.

Install with `uv pip install -r requirements-baseline.txt` from the project root.
Use `PYTHONPATH=src` when running scripts from this source checkout:

```python
import cv2
from solar_filament_segmentation.models.baseline import make_baselines

image = cv2.imread("observation.jpeg", cv2.IMREAD_GRAYSCALE)
labels = make_baselines()["local_contrast"].predict(image)
foreground = labels > 0
# Each positive integer identifies one predicted filament.
```

Input must be a 2-D uint8 image or finite float image in [0, 1]. Predictions
preserve native resolution. `BaselineConfig` exposes scale-adjusted area,
length, smoothing, background, morphology, and disk-margin settings, plus
elongation and contrast thresholds. At 2048 x 2048, defaults require area >= 160
pixels, equivalent-ellipse major-axis length >= 32 pixels, and major/minor axis
ratio >= 2. The contrast floor is 0.08. Thresholds are fixed rather than
calibrated to labels.

Evaluate a reproducible 20-image sample:

```sh
PYTHONPATH=src .venv/bin/python -m solar_filament_segmentation.models.baseline.evaluate
```

For comparison on an existing notebook validation fold:

```sh
PYTHONPATH=src .venv/bin/python -m solar_filament_segmentation.models.baseline.evaluate \
  --folds artifacts/competition_d76716328d/fold_assignments.csv --fold 0 \
  --limit 0 --output artifacts/baselines_fold0
```

Omit `--folds` and use `--limit 0` to evaluate every annotated training image.
Use `--data-root`, `--seed`, and `--output` for other runs. Select models with
repeated options, for example `--models kmeans --models blackhat`.

Outputs are `per_annotation.csv`, `summary.csv`, and `manifest.json` containing
the exact image list and settings. Scoring uses class-agnostic instance PQ with
one-to-one matching at strict IoU > 0.5, aggregate PQ, and foreground Dice.
Independent annotators are scored separately and averaged within each physical
image before macro averaging, as in the training notebook. These are local
reference metrics; exact competition parity has not been established.

No good score is guaranteed: sunspots can resemble filaments, connected filaments
can merge, and the disk margin can remove near-limb targets. Compare methods on
the same held-out image set. Any label-based tuning needs a separate calibration
split. The default 20-image result is a smoke benchmark, not a full validation
estimate. Geometry filters can also reject short or round true filaments.

A fixed-seed sample of 20 unique fold-0 images (30 annotation sets) with the
component filters is saved in `artifacts/baselines_fold0_filtered/`. These
remain modest instance baselines:

| Model | Macro PQ | Foreground Dice |
| --- | ---: | ---: |
| `kmeans` | 0.057056 | 0.330844 |
| `local_contrast` | 0.055501 | 0.334767 |
| `blackhat` | 0.048884 | 0.283755 |

Earlier unfiltered results remain in `artifacts/baselines_fold0_sample/` for
comparison. The earlier test submission is archived under
`artifacts/baseline_kmeans/before_component_filtering/`.

Check synthetic detection, deterministic output, input validation, and PQ edge
cases with:

```sh
PYTHONPATH=src .venv/bin/python tools/check_baseline_contracts.py
```
