# Submission Files

This file describes the final project structure for submission.

## Final Core Files

| Path | Purpose |
|---|---|
| `FULL_PROJECT_DOCUMENTATION.md` | Comprehensive technical and methodological documentation. |
| `PROJECT_SUMMARY.md` | Concise presentation-friendly project summary. |
| `SUBMISSION_FILES.md` | Final structure and reproducibility guide. |
| `Dockerfile` | Container definition for serving the final dashboard and files. |
| `compose.yaml` | Docker Compose definition for the dashboard service and optional pipeline jobs. |
| `requirements.txt` | Python dependencies for reproducible pipeline and plot generation. |
| `.dockerignore` | Excludes local environments, archives, caches, and temporary files from Docker builds. |
| `.gitignore` | Keeps local environments, caches, logs, and temporary files out of version control. |

## Code

| Path | Purpose |
|---|---|
| `war_impact/` | Main Python package for data loading, feature engineering, modeling, evaluation, dashboard export, and final asset generation. |
| `war_impact/main.py` | End-to-end pipeline runner. |
| `war_impact/build_dashboard_data.py` | Builds dashboard JSON, attacker predictions, spillovers, MDG values, recent event lists, and data quality outputs. |
| `war_impact/final_submission_assets.py` | Builds final evaluation tables, feature importance files, risk rankings, publication plots, and plot gallery. |

## Dashboard

| Path | Purpose |
|---|---|
| `frontend/index_enhanced.html` | Main landing page and simplified overview dashboard. |
| `frontend/app_enhanced.js` | Main dashboard interactivity, map selection, country search, and overview rendering. |
| `frontend/country.html` | Dedicated country insight page with country/year query parameters. |
| `frontend/country.js` | Country insight tabs, charts, attacker logic, spillovers, MDG scenarios, news, and confidence notes. |
| `frontend/styles_enhanced.css` | Shared frontend styling. |
| `frontend/rankings.html` | Separate page for yearly most-dangerous and safest country rankings. |
| `frontend/rankings.js` | Rankings-page data loading and rendering. |
| `frontend/mdgs.html` | Separate methodology page explaining all MDGs, proxy indicators, and interpretation. |
| `background.png` | Main landing-page background image. |
| `background0.png` | Upper dashboard/header background image. |
| `index.html` | Root landing page linking to dashboard, country insights, rankings, MDG guide, plots, and documentation. |

## Helper Scripts

| Path | Purpose |
|---|---|
| `scripts/start_dashboard.sh` | Prints startup URLs and serves the project root inside the container. |
| `scripts/run_dashboard.sh` | Host-side helper that starts Docker Compose and opens the browser on macOS. |
| `scripts/update_recent_events.py` | Rebuilds recent GDELT outputs, live warning files, and dashboard JSON. |

## Data and Outputs

| Path | Purpose |
|---|---|
| `data/` | Raw inputs, engineered features, model outputs, final metrics, and dashboard JSON. |
| `data/dashboard/country_year.json` | Main dashboard country-year forecast records. |
| `data/dashboard/country_attack_predictions.json` | Attacker predictions and conflict issue explanations. |
| `data/dashboard/country_contagion_effects.json` | Regional spillover outputs above the significance threshold. |
| `data/dashboard/risk_rankings.json` | Annual most-dangerous and safest country rankings. |
| `data/dashboard/fatality_validation.csv` | Model-vs-reported fatality overlay validation. |
| `data/final_classification_metrics.csv` | Final precision, recall, F1, and confusion matrix counts. |
| `data/final_feature_importance.csv` | Final feature importance values. |
| `data/final_model_metrics.csv` | Final model comparison metrics. |

## Final Plots

| Path | Purpose |
|---|---|
| `plots/final/index.html` | Plot gallery. |
| `plots/final/model_metrics_comparison.png` | Regression metric comparison across forecast models. |
| `plots/final/classification_performance.png` | Precision, recall, and F1 performance. |
| `plots/final/classification_confusion_matrices.png` | Confusion matrices for classification targets. |
| `plots/final/feature_importance_*.png` | Feature importance plots for conflict, severity, and risk interpretation. |
| `plots/final/risk_rankings_2026.png` | Most-dangerous and safest 2026 country ranking plot. |
| `plots/final/risk_map_2026.html` | Interactive 2026 risk map. |
| `plots/final/risk_map_2031.html` | Interactive 2031 risk map. |
| `plots/final/mdg_impacts_top_cumulative.png` | Top projected cumulative MDG harm. |
| `plots/final/fatalities_forecast_top_countries.png` | Fatality forecasts for top cumulative countries. |
| `plots/final/model_vs_reality_recent_overlays.png` | Model baseline vs recent fatality overlays. |
| `figures/roc_curves.pdf` | ROC curves for any-conflict, armed-conflict, and high-intensity classifiers with AUC annotations. |
| `figures/corr_heatmap.pdf` | Conflict-development correlation heatmap. |
| `figures/conflict_development_correlation_structure.pdf` | Correlation structure between conflict intensity and broader development indicators. |
| `figures/regional_income_pressure.pdf` | Side-by-side regional and income-group conflict pressure charts. |
| `figures/regional_conflict.pdf` | Regional conflict burden chart. |
| `figures/income_conflict.pdf` | Income-group conflict burden chart. |
| `figures/broader_harms.pdf` | Broader-development harm deltas beyond MDGs. |
| `figures/counterfactual_trajectories.pdf` | War vs no-war counterfactual trajectory small multiples. |

## Archived Non-Submission Material

| Path | Purpose |
|---|---|
| `archive/` | Old notebooks, proposal files, literature files, legacy frontend files, older plots, optional model artifacts, and other material not required for final execution. |

The archive is retained for traceability but is excluded from Docker builds.

## Run Instructions

Local:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

.venv/bin/python -m war_impact.main
python3 -m http.server 8000
```

Dashboard:

```text
http://localhost:8000
```

Docker:

```bash
docker compose up --build
docker compose port dashboard 8000
```

Open the URL returned by `docker compose port dashboard 8000`. Compose uses an automatically available localhost port to avoid host-port conflicts.
