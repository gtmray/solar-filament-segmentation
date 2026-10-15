# Solar filament instance segmentation

PyTorch residual attention U-Nets, grouped temporal folds, resumable EMA training,
OOF calibration, tiled inference, and verified COCO RLE submission export.
Derived from `notebooks/solar_filament_training.ipynb`.

```bash
uv sync --extra dev
uv run pre-commit install
uv run solar-filament --help
uv run solar-filament --profile smoke --device cpu --data-root ./MAGFiLO_1.0_Kaggle_2026 run
uv run solar-filament --profile balanced --data-root ./MAGFiLO_1.0_Kaggle_2026 run
```

Use `train`, `evaluate`, or `submit` instead of `run` for individual stages, in
that order. Keep the same configuration across stages. Shared options go before
the command; `--config settings.json` accepts `Config` fields, with CLI flags
taking precedence over JSON and profile defaults. Use `--no-pretrained` for offline
training. `balanced` trains five ResNet-34 models; `competition` trains ten models.
Smoke outputs only check the workflow and must not be submitted.

Outputs: `checkpoints/<run>/` for best/last weights, `diagrams/<run>/` for PNGs,
`artifacts/<run>/` for reports, calibration, caches and CSVs, and `logs/` for
Loguru logs. Output roots are configurable. Checkpoint resume is enabled by default.

```bash
uv run python -m unittest discover -s tests
```
