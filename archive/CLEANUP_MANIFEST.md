# Cleanup Manifest

Cleanup date: April 30, 2026

The main project folder was trimmed to keep the current dashboard, report figures, data exports, and reproducible build path easy to inspect. Valuable but nonessential material was moved into `archive/`; regenerated junk was removed.

## Archived

Optional Python modules moved to `archive/optional_python_modules/`:

- `autogluon_forecast.py`
- `tuned_structural_forecast.py`
- `htm_forecast.py`
- `viz.py`
- `proxy_validate_2025.py`
- `build_gdelt_annual_features.py`

Generated artifacts moved to `archive/generated_artifacts/`:

- `data/weekly_gdelt_snapshots/`
- duplicate/non-report PNGs from `figures/`

## Removed

Regenerated local artifacts:

- `.venv/`
- `data/.venv/`
- `war_impact/__pycache__/`
- `scripts/__pycache__/`

## Kept In Main Project

The active source path remains in `war_impact/`, the dashboard remains in `frontend/`, current dashboard JSON remains in `data/dashboard/`, report figures remain in `figures/`, and final plot-gallery assets remain in `plots/final/`.
