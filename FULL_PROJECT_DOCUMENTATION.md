# Full Project Documentation

Last updated: April 25, 2026

## 1. Project Overview

This project is a conflict forecasting and human impact dashboard. It forecasts country-level armed conflict risk, expected fatalities, likely attacker countries, regional spillovers, and possible harm to Millennium Development Goal (MDG) indicators.

The system has two connected layers:

1. A backend data and model pipeline in `war_impact/`.
2. An interactive frontend dashboard in `frontend/index_enhanced.html`, with country-specific detail pages in `frontend/country.html`.

The dashboard is not only a death forecast. It is designed to explain how conflict risk connects to human development outcomes, regional contagion, likely attacker-target relationships, and recent conflict-related news. The latest frontend revision separates the main overview dashboard from detailed country analysis so users can scan global risk first and then open a focused country page when they need deeper evidence.

Current dashboard data covers:

- Historical training data: mainly 1989-2024.
- Generated forecast rows: 2025-2031.
- User-facing forecast selector: 2026-2031.
- Countries in dashboard metadata: 199.
- Selected dashboard model: `boosting`.
- Recent fatality overlay country currently present: Iran, 2026.

## 2. Problem Statement

Conflict forecasting often fails in three ways:

1. It predicts deaths but does not explain broader humanitarian consequences.
2. It treats countries as independent even though conflict spreads through regions and attacker-target relationships.
3. It returns missing or generic values when exact data is unavailable.

This project addresses those gaps by combining:

- UCDP historical conflict and fatality records.
- UCDP issue and dyad information.
- GDELT recent event and news signals.
- World Bank and related development indicators used as MDG proxies.
- Recent fatality overlays for current-year events not yet present in UCDP.
- Machine learning forecasts with lagged, regional, and contextual features.
- Dashboard logic that exposes assumptions, sources, and fallback rules.

## 3. Motivation

The central motivation is that war damage is larger than direct battle deaths. Conflict also affects poverty, hunger, schooling, public health, maternal health, disease control, water access, infrastructure, trade, aid flows, and long-run institutional capacity.

The MDG layer is included because it translates conflict predictions into human-development consequences. The attacker and spillover layers are included because conflict risk is often relational: the identity of likely attackers and regional exposure changes interpretation.

## 4. Repository Structure

Important directories and files:

| Path | Purpose |
|---|---|
| `war_impact/` | Python package for data loading, feature engineering, model training, risk scoring, impact forecasting, and dashboard export. |
| `data/` | Raw inputs, engineered features, model outputs, dashboard JSON, GDELT snapshots, and fatality overlays. |
| `data/dashboard/` | Final dashboard-ready JSON files. |
| `frontend/` | HTML, CSS, and JavaScript for the interactive dashboard, country insight page, rankings, and MDG guide. |
| `plots/final/` | Final submission plots, interactive risk maps, and plot gallery. |
| `figures/` | Paper-ready PDF figures for report replacement slots. |
| `Dockerfile`, `requirements.txt`, `.dockerignore`, `.gitignore` | Reproducible container setup and local-artifact exclusion. |
| `FULL_PROJECT_DOCUMENTATION.md` | This master documentation file. |
| `PROJECT_SUMMARY.md` | Short presentation-friendly project summary. |
| `SUBMISSION_FILES.md` | Final submission structure and file guide. |

### 4.1 Frontend Page Structure

The user-facing frontend now has a consistent navigation header:

```text
Home | Dashboard | Country Insights | Rankings | MDGs | Plots | Documentation
```

Main frontend pages:

| Path | Purpose |
|---|---|
| `frontend/index_enhanced.html` | Landing page and simplified global dashboard overview. |
| `frontend/country.html?country=Azerbaijan&year=2026` | Detailed country-specific insight page driven by query parameters. |
| `frontend/rankings.html` | Annual high-risk and low-risk country rankings, with country links into the insight page. |
| `frontend/mdgs.html` | Human-development and MDG methodology guide. |
| `plots/final/index.html` | Static plot gallery and exported interactive risk maps. |

The first dashboard section uses `background.png` as the landing background, while the upper dashboard header uses `background0.png`. The images are used directly without gradient overlays. Readability is handled through text contrast, spacing, and restrained translucent panels where needed.

The landing page also includes a short "What this dashboard does" section with cards for conflict risk forecasting, attacker likelihood, regional spillovers, MDG impact, and recent conflict signals.

## 5. Data Sources

### 5.1 UCDP Conflict Sources

The core conflict data comes from UCDP-style files stored in `data/`:

| File | Role |
|---|---|
| `organizedviolencecy_v25_1.csv` | Main country-year source for state-based, non-state, and one-sided deaths. |
| `yearly_conflict_data_1946-2024.csv` | Conflict-level historical data used to aggregate conflict counts, intensity, incompatibility, type, and region features. |
| `ucdp_issues_dataset_dyadissueyear_232.csv` | Issue-level conflict grievances and goals used for root issue profiles and MDG pathway features. |
| `BattleDeaths_v25_1.csv` | Dyadic battle-death records used to infer attacker-target histories. |
| `NonState_1989-2024.csv` and `OneSided_v25_1.csv` | Supporting raw UCDP files present in the repository. |

The main historical feature panel ends in 2024. That matters because 2025 and 2026 events are not fully covered by UCDP yet, so recent overlays are used for current-year information.

### 5.2 GDELT Event and News Sources

GDELT is used in two ways:

1. Annual GDELT features for model covariates, when available.
2. Recent event/news snapshots for dashboard recent events and live warning signals.

Important files:

| File | Role |
|---|---|
| `gdelt_country_year_features.csv` | Annual country-year GDELT features merged into `conflict_unified.csv` when present. |
| `gdelt_recent_events_raw.csv` | Recent raw country-mapped GDELT event rows with source URLs. |
| `gdelt_country_recent_snapshot.csv` | Recent country-level aggregates for live warning scoring. |
| `live_warning_risk_snapshot.csv` | Final live warning score by country. |

The current `data_quality_report.json` shows the recent raw GDELT snapshot spans `2016-04-10` to `2026-04-15`. The recent-events dashboard component filters the raw file to the latest 45 days before ranking country-specific URLs.

### 5.3 MDG Proxy Data

`data/mdg_proxies.csv` stores country-year human-development indicators. These are downloaded or assembled through `war_impact/build_mdg_proxies.py`, mostly from World Bank indicators.

The current dashboard coverage report shows:

- Source year range: 1989-2024.
- Filled MDG values: 27,923.
- Missing MDG values: 5,509.
- Missing MDG values are not silently converted to zero.

### 5.4 Context Data

`war_impact/build_context_features.py` can build additional non-conflict context features:

- World Governance Indicators.
- UNHCR displacement and hosting indicators.
- World Bank climate indicators.
- ISO3 lookup information for mapping.

Important output files:

- `context_features.csv`
- `country_iso_lookup.csv`
- `context_feature_coverage.csv`

### 5.5 Recent Fatality Overlay Data

`data/recent_conflict_fatalities.csv` is an explicit overlay table for current events that are not yet represented in UCDP. It is intentionally auditable. It includes country, year, event type, deaths, casualties, source names, URLs, source dates, confidence, and notes.

Current overlay entries:

- Iran 2026 protest crackdown: 7,005 deaths, sourced to AP/HRANA reporting.
- Iran 2026 armed conflict: 3,375 deaths and 32,314 casualties/injuries, sourced to WHO Situation Report No. 5 and UN OCHA humanitarian update.

These values are used as a reported nowcast overlay, not as model-learned historical truth.

## 6. Data Cleaning and Normalization

### 6.1 Country Name Normalization

Country names are normalized because data sources use different labels. The main normalization function is `normalize_country_name()` in `war_impact/data_load.py`. Dashboard-specific actor parsing also uses `clean_country_name()` in `war_impact/build_dashboard_data.py`.

Examples of mappings:

| Source label | Panel label |
|---|---|
| `United States` | `United States of America` |
| `Iran, Islamic Rep.` | `Iran` |
| `Russian Federation` | `Russia (Soviet Union)` in some historical data paths |
| `Congo, Dem. Rep.` | `DR Congo (Zaire)` |
| `Czechia` | `Czech Republic` |
| `Korea, Rep.` | `South Korea` |
| `Korea, Dem. People's Rep.` | `North Korea` |
| `Syrian Arab Republic` | `Syria` |
| `Viet Nam` | `Vietnam` or `Vietnam (North Vietnam)` depending on source panel |
| `Timor-Leste` | `East Timor` |

The dashboard attacker parser additionally strips actor names like `Government of Azerbaijan` into `Azerbaijan` when the resulting country is known in the panel.

### 6.2 Time Filtering

The project uses `START_YEAR = 1989` and `END_YEAR = 2024` for historical conflict training. Future forecasts are generated recursively beyond the historical period.

### 6.3 Missing Values

The pipeline distinguishes between structural zeros and genuinely missing values:

- Non-MDG numeric model features are generally filled with zero after merge.
- MDG outcome indicators are protected from automatic zero fill.
- The dashboard uses nearest-year MDG fallback, then displays `Insufficient Data` only if no usable historical value exists.

### 6.4 Conflict Aggregation

The main total fatality measure is:

```text
deaths_best = state_based_deaths + non_state_deaths + onesided_deaths
```

Country-year conflict data is aggregated by country and year. Multi-location conflict rows are split into countries where possible.

Additional aggregated fields include:

- `conflict_count`
- `record_count`
- `max_conflict_intensity`
- `avg_conflict_intensity`
- `cumulative_intensity_flag`
- conflict type counts
- incompatibility counts
- region counts
- UCDP issue counts
- active issue counts
- MDG issue pathway mention counts

## 7. Feature Engineering

Feature engineering is implemented in `war_impact/feature_engineering.py`.

### 7.1 Base Conflict Features

Examples:

- `war_presence`: 1 if `deaths_best > 0`.
- `war_onset`: 1 if current deaths are positive and previous-year deaths were zero.
- `war_termination`: 1 if current deaths are zero and previous-year deaths were positive.
- `conflict_diversity`: number of conflict death categories active in a year.
- `armed_conflict_deaths`: state-based plus one-sided deaths when available.
- `armed_conflict_presence`: 1 if armed conflict deaths are positive.
- `high_intensity_conflict`: 1 if deaths exceed 1,000 or max conflict intensity is high.

### 7.2 Lag and Rolling Features

The model uses lagged and rolling values to capture country-specific history:

- Lags: 1, 2, and 3 years.
- Rolling windows: 3, 5, and 10 years.

Examples:

- `deaths_best_lag_1`
- `deaths_best_3y_sum`
- `armed_conflict_deaths_5y_sum`
- `war_presence_3y_sum`
- `high_intensity_conflict_5y_sum`
- `regional_conflict_deaths_excl_self_3y_sum`

### 7.3 Regional Features

Regional totals are computed by `primary_region_name` and year. Self values are subtracted to produce exposure features:

- `regional_conflict_deaths_excl_self`
- `regional_conflict_count_excl_self`
- `regional_issue_count_excl_self`
- `regional_war_country_count_excl_self`
- `regional_gdelt_conflict_event_count_excl_self`, if GDELT annual features are present.

Derived regional pressure:

```text
regional_conflict_pressure_log = log1p(regional_conflict_deaths_excl_self)
regional_war_pressure_score = regional_conflict_pressure_log + regional_war_country_count_excl_self
armed_regional_pressure = armed_conflict_relevance_score * regional_conflict_pressure_log
```

### 7.4 Context Features

When present, the model uses governance, humanitarian, and climate context:

- `gov_wgi_mean_est`
- `gov_fragility_score`
- `hum_displacement_pressure`
- `hum_hosting_pressure`
- `humanitarian_stress_score`
- `climate_stress_score`
- `context_fragility_score`

Important formulas:

```text
gov_fragility_score = max(-gov_wgi_mean_est, 0)
humanitarian_stress_score = hum_displacement_pressure + 0.5 * hum_hosting_pressure
climate_stress_score = abs(clim_tas_anomaly_10y) + abs(clim_pr_anomaly_10y) + 1.5 * clim_dry_shock_flag
context_fragility_score = gov_fragility_score + 0.35 * humanitarian_stress_score + 0.25 * climate_stress_score
```

### 7.5 Composite Conflict Features

Important composite formulas:

```text
conflict_exposure_score =
    deaths_best
    + 0.25 * deaths_best_lag_1
    + 0.10 * deaths_best_3y_sum
    + war_presence_3y_sum

conflict_inertia_score =
    log1p(deaths_best_lag_1)
    + 0.45 * war_presence_3y_sum
    + 0.25 * log1p(armed_conflict_deaths_3y_sum)

recent_conflict_activity_score =
    log1p(deaths_best_lag_1)
    + 0.60 * log1p(deaths_best_lag_2)
    + 0.30 * log1p(deaths_best_lag_3)
    + 0.50 * war_presence_3y_sum
    + 0.35 * high_intensity_conflict_3y_sum

regional_instability_trend =
    log1p(regional_conflict_deaths_excl_self_lag_1)
    - log1p(regional_conflict_deaths_excl_self_lag_3)
    + 0.30 * regional_war_pressure_score

war_context_stress = war_presence * context_fragility_score

escalation_pressure_score =
    armed_conflict_relevance_score * (1 + regional_war_pressure_score)
    + 0.5 * context_fragility_score
    + 0.3 * high_intensity_conflict_3y_sum

escalation_momentum_score =
    max(log1p(deaths_best) - log1p(deaths_best_lag_1), 0)
    + 0.45 * recent_conflict_activity_score
    + 0.25 * max(regional_instability_trend, 0)
```

## 8. Forecasting Approach

The current dashboard selects the `boosting` forecast outputs because they cover the required horizon through 2031.

The forecast model is implemented in `war_impact/boosting_forecast.py`.

### 8.1 Model Components

The boosting system is a staged model:

1. Classifier for any conflict.
2. Classifier for armed conflict.
3. Classifier for high-intensity conflict.
4. Severity regressor for fatalities.

Classifier targets:

```text
target_any_conflict = next_year_deaths_best > 0
target_armed_conflict = next_year_state_based_deaths + next_year_onesided_deaths >= 25
target_high_intensity = next_year_deaths_best >= 1000 OR next_year_max_conflict_intensity >= 2
```

The severity regressor predicts log fatalities:

```text
y = log1p(target_value)
prediction = expm1(model_prediction)
```

Future forecasts are recursive. Each predicted year is appended into the country history and used to build features for the next forecast year.

### 8.2 Candidate Model Families

The training code compares several scikit-learn families:

- `HistGradientBoostingClassifier`
- `HistGradientBoostingRegressor`
- `RandomForestClassifier`
- `RandomForestRegressor`
- `ExtraTreesClassifier`
- `ExtraTreesRegressor`

The current saved best models include:

- Any-conflict classifier: HistGradientBoosting.
- Armed-conflict classifier: HistGradientBoosting.
- High-intensity classifier: Random Forest.
- Severity regressor: Random Forest.

### 8.3 Sample Weighting

Classifier weights increase for positive cases and more severe outcomes:

```text
classifier_weight = 1 + positive * (1 + 0.35 * log1p(target_value))
```

Regressor weights increase with severity:

```text
regressor_weight = 1 + 0.5 * log1p(target_value)
```

This reduces the tendency to overfit peaceful country-years and understate severe conflicts.

### 8.4 Evaluation

The forecast suite compares:

- `autogluon`
- `boosting`
- `tuned_structural`
- optional experimental models when enabled

The dashboard model selector requires forecast coverage through 2031 and then sorts valid models by MASE, RMSE, and model name.

Current comparison highlights from `data/forecast_model_comparison.csv`:

| Model | MAE | RMSE | WAPE | sMAPE | MASE | Future coverage note |
|---|---:|---:|---:|---:|---:|---|
| `autogluon` | 914.62 | 8270.50 | 0.9217 | 1.7147 | 13.2842 | Does not cover the full current dashboard horizon. |
| `tuned_structural` | 939.40 | 8299.11 | 0.9483 | 1.7073 | 13.0802 | Does not cover the full current dashboard horizon. |
| `boosting` | 758.65 | 7057.66 | 0.9144 | 1.6753 | 15.3739 | Covers 2025-2031 and is selected for dashboard use; latest run uses 120 features. |

Boosting classifier metrics:

| Target | Brier | AUC |
|---|---:|---:|
| Any conflict | 0.1736 | 0.9273 |
| Armed conflict | 0.0553 | 0.9700 |
| High intensity | 0.0424 | 0.9530 |

These metrics are useful for model comparison but should not be interpreted as perfect real-world prediction quality. Conflict forecasting remains highly uncertain.

### 8.5 Final Classification Evaluation

The final submission also reports threshold-based classification metrics from `data/final_classification_metrics.csv`. These are calculated on the boosting holdout forecast rows using a probability threshold of `0.50`.

Metric meanings:

- Precision: among cases predicted positive, the share that were truly positive. Low precision means more false alarms.
- Recall: among truly positive cases, the share the model detected. Low recall means missed conflicts.
- F1 score: harmonic mean of precision and recall.
- Confusion matrix: counts of true negatives, false positives, false negatives, and true positives.

Final threshold metrics:

| Target | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Any conflict | 0.512 | 0.933 | 0.661 | 552 | 386 | 29 | 405 |
| Armed conflict | 0.811 | 0.829 | 0.820 | 1044 | 53 | 47 | 228 |
| High intensity | 0.626 | 0.564 | 0.594 | 1237 | 34 | 44 | 57 |

Interpretation:

- The any-conflict classifier has high recall but lower precision. It is intentionally sensitive and catches most conflict cases, but it produces false positives.
- The armed-conflict classifier is the strongest threshold classifier by F1, with a better precision-recall balance.
- High-intensity conflict is harder because severe events are rare. The model has strong AUC but moderate threshold F1, so high-intensity probabilities should be read as risk indicators rather than binary certainty.

### 8.6 Feature Importance and Predictive Indicators

Final feature importance outputs are stored in `data/final_feature_importance.csv` and plotted in `plots/final/feature_importance_*.png`.

The importance plots are produced from interpretation models trained on the same supervised feature frame:

- Random Forest classifiers for any conflict, armed conflict, and high intensity.
- Extra Trees regressor for fatality severity.
- A weighted risk-score proxy that combines conflict, armed-conflict, high-intensity, and severity importance.

These interpretation models answer the research question: which indicators are predictive of conflict?

Main findings:

- Any-conflict prediction is driven by peace/conflict persistence, current and logged deaths, escalation pressure, conflict diversity, conflict exposure, and armed regional pressure.
- Armed-conflict prediction is driven by armed conflict deaths, logged armed deaths, armed conflict relevance, armed conflict share, escalation pressure, and armed regional pressure.
- High-intensity prediction is driven by logged deaths, escalation momentum, deaths, conflict exposure, logged armed deaths, and escalation pressure.
- Fatality severity is driven by recent armed-conflict persistence, one-sided death share, high-intensity lag indicators, regional war-country count, and refugee outflow.
- The combined risk proxy is driven most by armed-conflict deaths, logged deaths, logged armed deaths, raw deaths, escalation pressure, armed conflict relevance, conflict exposure, escalation momentum, and armed regional pressure.

This means the model is not relying on one generic global pattern. It is learning from temporal conflict persistence, recent fatality history, armed-conflict structure, regional pressure, and contextual fragility.

## 9. Risk Score Logic

The dashboard risk score is computed in `war_impact/risk_scoring_model.py`.

Formula:

```text
structural_signal =
    0.30 * armed_conflict_probability
    + 0.18 * high_intensity_probability
    + 0.10 * conflict_probability

state_scaler = 0.60 + 0.35 * state_relevance_score

structural_component = structural_signal * state_scaler
regional_component = 0.12 * (regional_pressure_score / 100)
live_component = 0.12 * live_signal
persistence_component = 0.07 * war_presence

severity_bonus = 0.05 if armed_conflict_probability >= 0.60 and high_intensity_probability >= 0.50
severity_bonus += 0.04 if live_signal >= 0.55 and regional_pressure_score >= 45

risk_score = clip(
    100 * (
        structural_component
        + regional_component
        + live_component
        + persistence_component
        + severity_bonus
    ),
    0,
    100,
)
```

`live_signal` is the GDELT live warning score normalized to 0-1 if needed.

The important change is that `state_relevance_score` is now explicitly used. This makes the dashboard less likely to over-rank countries whose violence profile is dominated by non-state or criminalized violence when the user is asking about armed conflict escalation.

Interpretation:

| Score | Interpretation |
|---:|---|
| 0-40 | Lower risk |
| 40-60 | Moderate risk |
| 60-75 | High risk |
| 75-100 | Very high or critical risk |

## 10. Recent Fatality Overlay Logic

Recent fatality overlays are handled in `war_impact/recent_fatalities.py` and applied in `build_dashboard_data.py`.

The overlay is not a silent fill. It is labeled with:

- `reported_fatalities`
- `reported_casualties`
- `death_data_status = reported_recent_overlay`
- `fatality_sources`
- `fatality_source_urls`
- `fatality_notes`

Dashboard display deaths are:

```text
display_deaths = max(model_predicted_deaths, reported_fatalities)
```

Observed risk nowcast is:

```text
observed_risk = min(100, 30 + 70 * log1p(display_deaths) / log1p(10000))
risk_score = max(model_risk_score, observed_risk)
```

If an overlay is used:

- conflict probability is raised to at least 0.99.
- armed conflict probability is raised to at least 0.95.
- high-intensity probability is raised to at least 0.95.
- verified fatality sources are prepended to the recent events list.

Example: Iran 2026 currently shows 10,380 reported/display deaths and 32,314 casualties/injuries, while also preserving the pure model baseline for auditability.

## 11. Attacker-Country Prediction Logic

Attacker prediction is implemented in `build_attacker_profiles()` in `war_impact/build_dashboard_data.py`.

### 11.1 Historical UCDP Dyad Signals

For each row in `BattleDeaths_v25_1.csv`:

1. Extract target countries from both `location_inc` and `battle_location`.
2. Parse `side_a` and `side_b` into countries only when the actor resolves to a sovereign-state label such as `Government of X`, `Republic of X`, `State of X`, or an exact country alias.
3. Exclude self-attacks.
4. Weight each attacker-target signal by fatality severity and recency.

Weight:

```text
severity_weight = 1 + log1p(bd_best)
recency_weight =
    0.18 if year < 2000
    0.55 if 2000 <= year < 2010
    0.85 if 2010 <= year < 2020
    1.25 if year >= 2020
weight = severity_weight * recency_weight
```

This fix is important for Armenia-Azerbaijan cases. Many rows contain `location_inc = Azerbaijan` but `battle_location = Armenia, Azerbaijan`, and some rows name a de facto entity such as `Republic of Artsakh` rather than a fully recognized sovereign counterpart. The current logic therefore does two things:

- it parses sovereign-state actor prefixes more broadly than before, including forms such as `Republic of Armenia`;
- it uses a reduced-weight sovereign-counterpart inference from the multi-country battlefield geography when one side is a recognized state and the other side is an unresolved or de facto entity label.

This is why the latest dashboard now treats Armenia as the country-specific historical counterpart for Azerbaijan instead of falling back to unrelated regional attackers.

The stricter parser also prevents reversed or absurd dyads. It no longer treats every string containing a country name as a valid country attacker; the label must resolve to a plausible sovereign actor.

### 11.2 GDELT Attacker Signals

Recent GDELT hostile/coercive roots are also used:

```text
hostile_roots = {13, 14, 15, 16, 17, 18, 19, 20}
```

GDELT attacker weight:

```text
raw_weight = max(1, log1p(num_mentions))
if avg_tone < -2:
    raw_weight *= 1.25
if goldstein_scale < -5:
    raw_weight *= 1.15
gdelt_weight = 0.35 * raw_weight
```

GDELT actor country codes are mapped through `country_iso_lookup.csv`.

GDELT is deliberately treated as a weak recent signal. It can refine an attacker ranking when historical UCDP dyad support exists, but it is not allowed to create a country-specific attacker prediction by itself. Regional and global fallbacks are based on UCDP-backed patterns rather than GDELT-only media co-mentions.

### 11.3 Power and Plausibility Constraints

The attacker layer now applies a dynamic power/scale sanity check before publishing candidates.

Power tiers are inferred from:

- global attacker role weight.
- total country involvement weight.
- curated major-power overrides for obvious global and regional powers.

The plausibility filter rejects candidates when:

- the target is a major power and the attacker has too little inferred capacity.
- the attacker-target pair has a large power asymmetry and too few direct signals.
- the only available signal is old and asymmetric.
- a small-state/major-target case lacks enough direct, very recent evidence.

This is a dynamic rule based on `attacker_tier`, `target_tier`, `direct_signal_count`, and `latest_signal_year`; it is not a named-country blocklist.

Earlier incorrect cases such as `Armenia -> Russia` occurred because a non-state actor label containing a country name was parsed too broadly and an old, low-context dyad received 100% of the available signal. The fix now has four parts:

1. stricter sovereign-state actor parsing;
2. recency and signal-strength weighting;
3. a power-plausibility filter that blocks weak small-state / major-target claims unless there is enough direct and recent evidence;
4. suppression of weak fallback attackers, so low-signal countries now show `No clear dominant attacker` instead of implausible cross-region claims.

If the top confidence is high but the signal count or weight is weak, confidence is capped. The dashboard exports `data_strength`, `signal_count`, and `latest_signal_year` so users can see whether the result is strong, limited, weak, fallback-based, or insufficient.

### 11.4 Fallback Order

Attacker fallback order:

1. Country-specific attacker history.
2. Regional attacker pattern.
3. Global attacker pattern.
4. Regional major-power fallback when no direct pattern survives plausibility checks.
5. `No clear dominant attacker` only if no usable plausible signal exists.

The dashboard shows:

- top predicted attackers, up to 3.
- confidence share, capped when evidence is weak.
- historical weight.
- data strength and signal count.
- basis.
- explanation.
- `why_this_attacker`.
- `why_others_are_not_selected`.
- explanation categories:
  - historical dominance
  - military capacity
  - recent activity
  - political direction
  - regional dynamics

Confidence is:

```text
raw_confidence = attacker_weight / filtered_usable_attacker_weight
confidence = raw_confidence capped by signal strength and fallback source
```

Current example:

- Armenia 2026 top attacker: Azerbaijan.
- Confidence: high in the latest rebuilt dashboard data because recent, directional attacker-target evidence is concentrated on Azerbaijan.
- Basis: country-specific UCDP/GDELT attacker-target pattern after recency and plausibility filtering.

## 12. Root Issue Logic

Root issues are built in `build_issue_profiles()` in `war_impact/build_dashboard_data.py`.

The source is `ucdp_issues_dataset_dyadissueyear_232.csv`.

The system classifies raw issue text into readable themes such as:

- `Artsakh/Nagorno-Karabakh status and recognition`
- `Armenian-Azerbaijani identity and minority rights`
- `governance and security administration in Artsakh`
- `territorial status, autonomy, and recognition`
- `identity, minority rights, and civil liberties`
- `governance, regime authority, and rule of law`
- `foreign intervention and external support`
- `economic stress, services, and resource access`
- `civilian protection, reprisals, and detention issues`
- `armed movement ideology and state structure`

Root issue fallback order:

1. Country-specific UCDP issue history.
2. Regional UCDP issue fallback.
3. Global UCDP issue fallback.
4. Insufficient data.

The issue profile is weighted by recency and active-year status:

```text
weight = 1 + 1.25 * active_year + recency
recency = max(0, (year - 1989) / (latest_issue_year - 1989))
```

Conflict targets are mapped through UCDP issue locations and BattleDeaths dyad/location support. Direct `location_inc` appearances are weighted more heavily than one-off supplemental battle locations to reduce false country issue inheritance.

## 13. Regional Spillover Logic

Spillover logic is implemented in `build_spillover_outputs()`.

The current implementation uses a reusable bilateral spillover graph built in `war_impact/build_spillover_graph.py`. It downloads:

- COW Direct Contiguity v3.2
- COW State Membership 2024

and writes:

- `data/spillover_edges.csv`
- `data/spillover_state_mapping.csv`
- `data/spillover_edge_coverage.csv`

Those dyads are mapped into the project’s panel countries and then used as the geographic backbone of spillover scoring. The spillover screen now combines:

- direct land-border adjacency
- short-water geographic adjacency
- maritime proximity, but only as a weak supporting signal
- historical attacker-target linkages.
- reverse attacker linkage where the source country is a known threat in the target's attacker profile.
- humanitarian/displacement pressure using refugee inflow, hosting pressure, displacement pressure, and source refugee outflow.
- shared security pressure using live warning, regional war pressure, and elevated target/source conflict exposure.
- same-region background through `primary_region_name`, but only as a weak context signal.

Candidate target countries are included if:

- they have at least one hard trigger beyond broad region alone, and
- the combined evidence score reaches a minimum threshold for adjustment.

Hard triggers are:

- direct land border
- short-water crossing
- attacker-target linkage
- edge-supported humanitarian pressure
- edge-supported security exposure

Source pressure:

```text
source_pressure =
    0.45 * source_risk
    + 35 * min(log1p(source_deaths) / log1p(max_deaths_in_year), 1)
```

Evidence score components:

```text
0.42 direct land-border spillover
0.34 short-water geographic spillover
0.16 + 0.10 * geographic_weight for maritime context edges
0.28 historical attacker-target linkage
0.18 humanitarian/displacement connection
0.13 shared security pressure
0.04 same-region background
0.08 very high source conflict burden
```

Candidate risk increase:

```text
if hard geographic edge and attacker link:
    link_multiplier = 1.24
elif hard geographic edge:
    link_multiplier = 1.02 + 0.15 * geographic_weight
elif attacker link:
    link_multiplier = 0.86
elif edge and humanitarian link:
    link_multiplier = 0.64
elif edge and shared security pressure:
    link_multiplier = 0.58
elif same region and shared security pressure:
    link_multiplier = 0.28
else:
    link_multiplier = 0.16

increase = min(10, source_pressure * link_multiplier * 0.018 * max(evidence_score, 0.15))
```

Display threshold:

```text
SPILLOVER_OUTPUT_THRESHOLD = 1.0 risk point
SPILLOVER_MIN_EVIDENCE_SCORE = 0.55
```

Spillover strength labels:

- `Weak`
- `Moderate`
- `Strong`

Same-region alone is no longer enough to create an adjusted spillover. Weak same-region-only background links may still exist in the exported JSON for optional inspection, but they are hidden by default in the dashboard and are not counted in the adjusted risk.

Inbound spillover aggregation uses the three strongest inbound increases:

```text
retained_risk = product(1 - min(increase, 95) / 100 for strongest three increases)
inbound_increase = min(22, 100 * (1 - retained_risk))
adjusted_risk_score = min(100, base_risk + inbound_increase)
adjusted_predicted_deaths = base_deaths * (1 + inbound_increase / 100)
```

The dashboard can toggle spillover on/off. When off, it shows baseline model risk and deaths. It can also toggle weak spillovers on/off for inspection, but only moderate/strong spillovers are used by default.

Current correction example:

- Ukraine no longer pushes Albania or Andorra simply because they are both in Europe.
- Ukraine still produces visible spillover for Poland, Romania, and Moldova because those countries now pass through direct land-border evidence rather than broad regional membership.

Current remaining limitation:

- The adjacency graph is static and based on the latest COW contiguity coverage, not a fully time-varying geospatial border model.
- Bilateral refugee corridors and alliance ties are still approximated through aggregate pressure features rather than explicit dyadic datasets.

## 14. MDG Framework

The MDG layer is defined in `war_impact/mdg_schema.py`.

### 14.1 MDG Goals and Indicators

| MDG | Goal | Indicators |
|---|---|---|
| 1 | Poverty and Hunger | `poverty_headcount_ratio`, `undernourishment_rate`, `youth_unemployment_rate` |
| 2 | Education | `primary_completion_rate`, `primary_school_enrollment_rate`, `adult_literacy_rate` |
| 3 | Gender Equality | `gender_parity_gap_primary`, `female_labor_force_participation`, `women_in_parliament_pct` |
| 4 | Child Survival | `under_5_mortality_rate`, `infant_mortality_rate`, `measles_immunization_rate` |
| 5 | Maternal Health | `maternal_mortality_ratio`, `skilled_birth_attendance_rate`, `adolescent_birth_rate` |
| 6 | Disease Burden | `hiv_prevalence_rate`, `tb_incidence_rate`, `malaria_incidence_rate` |
| 7 | Environment | `access_to_basic_drinking_water_rate`, `access_to_basic_sanitation_rate`, `forest_area_pct` |
| 8 | Global Partnership | `net_oda_received_pct_gni`, `trade_openness_pct_gdp`, `internet_users_pct` |

Each indicator includes a `higher_is_worse` flag. For example, mortality rates are worse when higher, while school completion and water access are worse when lower.

### 14.2 MDG Impact Forecasting

`war_impact/impact_forecast.py` trains indicator-level models for available MDG indicators.

For each indicator:

1. Build a safe training frame with conflict features and `indicator_lag_1`.
2. Train an indicator model.
3. Forecast two scenarios:
   - `war_forecast`: uses predicted conflict fatalities.
   - `no_new_war`: sets future conflict deaths to zero.
4. Compare scenario values.
5. Convert the difference into `forecast_harm_delta`, respecting the indicator's direction.

If higher is worse:

```text
forecast_harm_delta = war_forecast_value - no_war_value
```

If lower is worse:

```text
forecast_harm_delta = no_war_value - war_forecast_value
```

Dashboard MDG harm is grouped by country, year, and goal.

The MDG impact forecast selector now requires the conflict forecast source to cover the full dashboard horizon through 2031. This prevents the dashboard from reusing 2029 MDG harm values for 2030 and 2031.

After the recursive war-vs-no-war forecast is loaded, `build_dashboard_data.py` keeps an explicit scenario pair for the strongest harmful indicator inside each goal:

- `no_war_value`
- `war_forecast_value`
- `scenario_difference`
- `model_harm_delta`

It then scales the displayed war-vs-no-war gap by the selected-year exposure used in the dashboard:

```text
death_pressure = min(log1p(display_deaths) / log1p(10000), 1)
risk_pressure = clamp(risk_score / 100, 0, 1)
duration_pressure = 1 + 0.04 * max(0, forecast_year - 2026)
exposure_multiplier =
    clamp((0.70 + 0.40 * risk_pressure + 0.35 * death_pressure) * duration_pressure, 0.65, 2.35)
dashboard_mdg_harm = max(model_harm_delta, 0) * exposure_multiplier
display_difference = raw_difference * exposure_multiplier
display_war_value = no_war_value + display_difference
```

This scaling makes projected MDG impacts respond to predicted fatalities, risk, and multi-year exposure while preserving the underlying recursive MDG model as the source of the harm delta. The dashboard now exports:

- `war_vs_no_war_summary`
- `why_affected`
- `impact_drivers`
- `goal_description`

The frontend uses these fields so each MDG card explains both the scenario gap and the reason the goal is affected.

### 14.3 MDG Current-Value Fallback

Dashboard records receive current MDG values through `apply_mdg_values()`.

Fallback logic:

1. Try exact country and year.
2. Use latest available year less than or equal to forecast year.
3. If no prior year exists, use nearest available year.
4. If no usable value exists, display `Insufficient Data`.

The dashboard also stores `mdg_source_years` so users can see which year was used.

### 14.4 MDG Impact Significance Thresholds

The frontend uses goal-specific significance thresholds:

| MDG | Threshold | Unit label |
|---|---:|---|
| MDG 1 | 0.5 | poverty/food stress points |
| MDG 2 | 1.0 | education disruption points |
| MDG 3 | 0.25 | gender-equity stress points |
| MDG 4 | 1.0 | child-health stress points |
| MDG 5 | 0.75 | maternal-health stress points |
| MDG 6 | 0.75 | disease-control stress points |
| MDG 7 | 0.1 | water/environment stress points |
| MDG 8 | 1.2 | partnership/trade stress points |

Labels:

- Below threshold: `Not significant`.
- Threshold to 2.5x threshold: `Low impact`.
- 2.5x to 5x threshold: `Moderate impact`.
- At least 5x threshold: `High impact`.

If backend MDG harm is unavailable, the frontend uses a clearly labeled risk/death fallback estimate.

## 15. Recent Events and News Logic

Recent events are built by `build_article_index()` in `build_dashboard_data.py`.

Logic:

1. Load `gdelt_recent_events_raw.csv`.
2. Restrict to the latest 45 days in the raw GDELT event file.
3. Mark conflict-like root codes:

```text
{13, 14, 15, 16, 17, 18, 19, 20}
```

4. Keep only URLs whose slug contains core conflict language such as war, conflict, military, protest, riot, clash, fighting, ceasefire, invasion, border, hostage, coercion, sanction, casualties, displacement, refugee, evacuation, or humanitarian crisis.
5. Remove generic local crime, legal, historical, or non-conflict political contexts when the URL pattern indicates they are not conflict-relevant.
6. Compute a conflict-intensity signal from mentions, quad class, negative Goldstein score, and negative tone.
7. Group by country and source URL.
8. Categorize each item as one of:
   - escalation
   - peace
   - military activity
   - protests
   - humanitarian impact
9. Rank by conflict intensity, conflict event count, mentions, article count, and last event date.
10. Keep top URLs per country.

The backend also builds a country-level analytical summary:

- category counts
- weighted category counts
- average tone
- direction label: `increasing`, `mixed`, or `decreasing`
- a short summary sentence explaining why the recent signal points up, down, or remains mixed

If a recent fatality overlay exists, verified source URLs from the overlay are prepended to the recent-events list.

If no recent country-specific events exist, the dashboard displays a meaningful empty-state message instead of leaving the section blank.

### 15.1 Weekly Refresh / Recent-Event Update

Recent-event refresh is handled by:

- `war_impact/weekly_refresh.py`
- `scripts/update_recent_events.py`

The refresh now:

1. rebuilds recent GDELT event files from a rolling time window;
2. rebuilds the live warning snapshot;
3. rebuilds dashboard JSON so news and live-warning sections do not remain stale;
4. archives both file outputs and the regenerated dashboard directory under `data/weekly_gdelt_snapshots/<date>/`;
5. records the actual UTC window used in `data/weekly_refresh_status.json`.

Manual weekly refresh command:

```bash
.venv/bin/python scripts/update_recent_events.py --data-dir data --hours-back 168
```

The command also accepts shorter windows for testing, for example `--hours-back 6`.

## 16. Dashboard Structure

Main frontend files:

- `frontend/index_enhanced.html`
- `frontend/country.html`
- `frontend/app_enhanced.js`
- `frontend/country.js`
- `frontend/styles_enhanced.css`

Dashboard data files:

- `data/dashboard/country_year.json`
- `data/dashboard/metadata.json`
- `data/dashboard/country_attack_predictions.json`
- `data/dashboard/country_contagion_effects.json`
- `data/dashboard/articles.json`
- `data/dashboard/data_quality_report.json`
- `data/dashboard/fatality_validation.csv`

### 16.1 Intro Page

The first page section explains:

- project title and purpose.
- conflict forecasting and human impact analysis.
- the dashboard's major analytical layers.
- where to go for dashboard exploration, country insight, and methodology documentation.

It uses the full-width background image `background.png` with a serious analytical tone and three primary calls to action. The upper dashboard header uses `background0.png`. Both images are used without gradient overlays:

- Explore Dashboard.
- View Country Insights.
- Read Methodology / Documentation.

The landing page also includes a short "What this dashboard does" card section covering conflict risk forecasting, attacker likelihood, regional spillovers, MDG impact, and recent conflict signals.

### 16.2 Header Metrics

The header shows:

- selected model label.
- selected period.
- visible country count.
- spillover toggle state.

### 16.3 Forecast Controls

Controls:

- spillover checkbox.
- weak spillover checkbox.
- forecast year buttons.
- full horizon button.
- country search.

The selector is a multi-year horizon system. It uses `forecastYears()` to show 2026-2031 when available.

### 16.4 World Risk Map

The map is a Plotly choropleth. It uses ISO3 country codes from `country_iso_lookup.csv`.

The frontend now makes the map visually dominant: it spans the full dashboard width, uses a taller dark analytical layout, includes a clearer risk legend, and shows a selected-country summary card directly in the map area. This reduces crowding and keeps country selection central to the workflow.

Hover information includes:

- country.
- risk score.
- fatalities used in risk.
- death data status.
- a click prompt.

Clicking a country updates all overview panels and exposes an `Open full country insight` button.

### 16.5 Attack Prediction Panel

Shows:

- likely attacker countries.
- confidence percentage.
- attacker risk score.
- attacker predicted deaths.
- basis and explanation.
- explicit `Why this attacker` reasoning.
- explicit `Why others are not selected` reasoning.
- predicted conflict type.
- intensity.
- root issues.

### 16.6 Regional Spillover Panel

Shows material spillover rows above the `+1.0` risk point threshold.

For each row:

- affected country.
- current risk.
- risk increase.
- adjusted risk.
- reason.
- explanation.
- evidence strength.

Weak rows are hidden by default. Users can enable them through the `Show weak spillovers` control.

### 16.7 Country Overview Panel

Shows:

- risk score.
- fatalities used in risk.
- model baseline.
- live warning score.
- short visible summary.
- expandable `Why this prediction?` section.
- expandable data quality and context notes section.
- most likely attacker explanation.
- spillover explanation.
- country context summary.
- top risk-driver breakdown.
- confidence explanation.
- validation / reality-check note.
- analytical news summary.
- full country insight link.

Reported overlays are clearly labeled separately from model baselines.

The main dashboard is intentionally an overview page. Short summaries remain visible, while long explanations are behind expandable sections or moved to the country insight page.

### 16.8 MDG Impact Cards

Eight MDG cards show:

- current indicator value.
- source year or nearest-year note.
- projected impact significance.
- a collapsible explanation section.
- explicit war-vs-no-war scenario text.
- why the selected goal is affected.
- short explanation of how conflict harms that goal.

### 16.9 Risk Trajectory

Shows country risk over the forecast period. Selected years are highlighted.

### 16.10 Recent Events

Shows recent conflict-related GDELT source URLs and verified fatality sources when available. GDELT URLs are filtered through conflict root codes, core conflict keywords, conflict-intensity ranking, and non-conflict URL exclusions.

### 16.11 Country Insight Page

`frontend/country.html` provides a dedicated country-specific analysis page. It accepts query parameters:

```text
frontend/country.html?country=Azerbaijan&year=2026
```

The page includes:

- country name and selected year.
- overall risk summary.
- risk trajectory chart.
- predicted fatalities.
- attacker likelihood and explanation.
- why selected attackers are selected and why alternatives are excluded.
- regional spillover section.
- MDG war-vs-no-war scenario comparison.
- recent conflict-related news and verified fatality sources.
- data quality, confidence, validation, and source-year notes.

The page uses tabs:

- Overview.
- Attacker Logic.
- Spillovers.
- MDG Impact.
- News.
- Methodology Notes.

This keeps the main dashboard usable as a triage surface while preserving detailed country-specific analysis for review.

### 16.12 Country Rankings Page

`frontend/rankings.html` is a separate page linked from the dashboard. It loads `data/dashboard/risk_rankings.json` and shows, for each forecast year from 2026 to 2031:

- the 20 most dangerous countries by risk score and fatality pressure.
- the 20 safest countries by lowest risk and fatalities.
- likely attacker context when available.
- spillover increase.

Country names link directly to `frontend/country.html` with the matching country and active forecast year. This keeps the main dashboard focused while still allowing users to inspect annual global rankings with one click.

### 16.13 MDG Guide Page

`frontend/mdgs.html` explains all eight MDG categories, their proxy indicators, why each category was selected, and what each score shows. It is intended for users who need methodological context before interpreting the MDG cards on the dashboard.

## 17. Timeline and Forecast Horizon Logic

The generated data contains 2025-2031. The user-facing selector filters to 2026-2031:

```javascript
const years = metadata.years.filter((year) => year >= 2026 && year <= 2031);
```

Users can:

- select one year.
- select multiple years.
- select the full horizon.

When multiple years are selected:

- risk is aggregated with the maximum value across selected years.
- model deaths and display deaths are summed.
- spillover increase uses the maximum selected increase.
- reported fatalities and casualties are summed.
- MDG impacts use the strongest selected-year impact per MDG.

This lets the dashboard answer both single-year and multi-year horizon questions.

## 18. Main Pipeline Execution

The end-to-end package entry point is `war_impact/main.py`.

Current sequence:

1. Build context features if missing.
2. Load and merge conflict data.
3. Build engineered features.
4. Run forecast suite.
5. Forecast future MDG impacts.
6. Run impact analysis.
7. Run visualization if dependencies are available.
8. Build dashboard JSON data.
9. Build final submission plots, tables, risk rankings, and plot gallery.

Recommended current commands from project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

.venv/bin/python -m war_impact.main
.venv/bin/python -m war_impact.build_dashboard_data --data-dir data
.venv/bin/python -m war_impact.final_submission_assets
python3 -m http.server 8000
```

Then open:

```text
http://localhost:8000
```

For a lighter dashboard-only refresh after model outputs already exist:

```bash
.venv/bin/python -m war_impact.build_dashboard_data --data-dir data
.venv/bin/python -m war_impact.final_submission_assets
python3 -m http.server 8000
```

For weekly recent-event refresh:

```bash
.venv/bin/python scripts/update_recent_events.py --data-dir data --hours-back 168
```

Docker run:

```bash
docker build -t conflict-dashboard .
docker run --rm -p 8000:8000 conflict-dashboard
```

Docker Compose:

```bash
docker compose up --build
docker compose port dashboard 8000
```

Optional one-shot pipeline jobs through Compose:

```bash
docker compose run --rm pipeline
docker compose run --rm dashboard-data
```

Then open the URL returned by `docker compose port dashboard 8000`. Compose publishes the dashboard on an automatically available localhost port so a local process already using `8000` will not block container startup.

Host-side helper script:

```bash
./scripts/run_dashboard.sh
```

The helper script builds or refreshes the Compose service, starts the dashboard in the background, and opens the root landing page on macOS.

The Docker container serves the dashboard, documentation, final plots, and data outputs. The `.dockerignore` excludes local virtual environments, IDE files, temporary files, and archived/non-submission material.

## 19. Main Files and Responsibilities

| File | Responsibility |
|---|---|
| `war_impact/main.py` | End-to-end pipeline driver. |
| `war_impact/data_load.py` | Normalize and merge UCDP, issue, MDG, context, and GDELT annual data into `conflict_unified.csv`. |
| `war_impact/feature_engineering.py` | Build lagged, rolling, regional, context, and composite model features into `conflict_features.csv`. |
| `war_impact/build_context_features.py` | Download/build governance, humanitarian, climate, and ISO lookup features. |
| `war_impact/build_mdg_proxies.py` | Download World Bank indicator proxies for MDG outcomes. |
| `war_impact/build_gdelt_features.py` | Build recent GDELT event snapshots. |
| `war_impact/live_warning_model.py` | Convert recent GDELT snapshot into live warning risk score. |
| `war_impact/boosting_forecast.py` | Train staged classifier/regressor conflict model and produce recursive forecasts. |
| `war_impact/forecast_compare.py` | Runs the selected boosting forecast and loads archived baseline metrics when present. |
| `war_impact/forecast_common.py` | Shared forecast utilities, feature selection, metrics, saving functions. |
| `war_impact/risk_scoring_model.py` | Risk score formula and optional calibrated classifier utilities. |
| `war_impact/impact_forecast.py` | Forecasts MDG indicators under war and no-new-war scenarios. |
| `war_impact/impact_analysis.py` | Retrospective conflict-to-MDG impact analysis. |
| `war_impact/recent_fatalities.py` | Loads and aggregates recent fatality overlay records. |
| `war_impact/build_dashboard_data.py` | Builds final dashboard JSON, attackers, spillovers, MDG values, fatality overlays, quality report. |
| `war_impact/final_submission_assets.py` | Builds final evaluation tables, feature importance files, plots, risk rankings, and plot gallery. |
| `war_impact/mdg_schema.py` | Defines MDG goals, indicators, directionality, and pathway keywords. |
| `archive/optional_python_modules/` | Archived optional model experiments and older visualization helpers not required for the final dashboard path. |
| `frontend/index_enhanced.html` | Enhanced landing page and simplified overview dashboard. |
| `frontend/country.html` | Dedicated country insight page driven by `country` and `year` query parameters. |
| `frontend/rankings.html` | Separate annual safest/most-dangerous country rankings page. |
| `frontend/mdgs.html` | Separate MDG methodology and interpretation guide page. |
| `frontend/app_enhanced.js` | Dashboard interactivity, map selection, top-risk triage, MDG significance, and overview rendering. |
| `frontend/country.js` | Country insight page rendering, tabs, charts, attacker logic, spillovers, MDG scenarios, news, and confidence notes. |
| `frontend/styles_enhanced.css` | Shared frontend visual styling for landing, dashboard, country page, rankings, and MDG guide. |

## 20. Important Outputs

| Output | Meaning |
|---|---|
| `data/conflict_unified.csv` | Clean merged historical country-year panel. |
| `data/conflict_features.csv` | Engineered model features. |
| `data/forecast_model_comparison.csv` | Model comparison metrics. |
| `data/boosting_future_forecast.csv` | Selected long-horizon future forecast source. |
| `data/mdg_impact_forecast_detail.csv` | Indicator-level future MDG impact forecasts. |
| `data/live_warning_risk_snapshot.csv` | Recent GDELT warning score. |
| `data/dashboard/country_year.json` | Main dashboard rows. |
| `data/dashboard/country_attack_predictions.json` | Attacker predictions and root issue details. |
| `data/dashboard/country_contagion_effects.json` | Spillover rows above threshold. |
| `data/dashboard/fatality_validation.csv` | Model vs reported overlay validation table. |
| `data/dashboard/data_quality_report.json` | Coverage and warning metadata. |
| `data/dashboard/risk_rankings.json` | Annual most-dangerous and safest country rankings for the rankings page. |
| `data/final_classification_metrics.csv` | Precision, recall, F1, and confusion matrix counts for final classification evaluation. |
| `data/final_feature_importance.csv` | Final feature importance values by target. |
| `plots/final/` | Publication-style final plots and interactive risk maps. |
| `figures/*.pdf` | Paper-ready replacement figures: ROC curves, correlation heatmap, regional/income pressure, conflict burden, broader harms, and counterfactual trajectories. |

## 21. Known Limitations

1. Historical conflict data ends in 2024. Current-year events require overlays or live data.
2. Recent fatality overlays are manually curated and must remain auditable.
3. Spillover is region/link based, not true physical border adjacency, because a complete border-neighbor dataset is not currently included.
4. GDELT is media-driven and may contain coverage bias, duplicate stories, irrelevant URLs, and uneven country coverage.
5. The model forecasts annual country-level risk, not exact dates, battles, or tactical events.
6. Sudden coups, policy shifts, peace deals, invasions, and external interventions remain hard to predict.
7. MDG forecasts depend on proxy availability and historical relationships; they are not causal proof.
8. Some historical country labels reflect UCDP panel conventions and may differ from modern political naming.
9. The dashboard is a decision-support and research tool, not an official casualty database or policy authority.
10. Attacker prediction remains a historical-pattern estimate, not a diplomatic or intelligence assessment. The plausibility filter removes many unrealistic outputs, but it cannot fully encode alliances, intent, deterrence, or classified capabilities.
11. The MDG proxy layer simplifies complex development systems into available country-year indicators. Missing data and nearest-year fallbacks are labeled, but proxy quality varies by country and indicator.
12. Strong AUC values do not mean exact fatality magnitudes are solved. Extreme shocks remain difficult, especially when they occur after the historical data cutoff.

## 22. Assumptions

- Past conflict patterns contain useful information for future risk.
- Historical attacker-target frequencies are informative when a target country is forecast to face conflict.
- Same-region exposure and attacker-target links are reasonable spillover proxies when border adjacency is unavailable.
- Recent reported fatalities should override model death estimates when sources are explicit and auditable.
- MDG harm can be approximated by comparing forecasted war and no-new-war development indicator trajectories.
- Missing MDG data should not be filled with fake values; nearest available year is acceptable only when labeled.

## 23. Future Improvements

High-priority improvements:

1. Add a real border adjacency dataset and replace or supplement same-region spillover.
2. Automate recent fatality ingestion from trusted APIs or curated feeds.
3. Add source credibility scoring for recent news and fatality records.
4. Add subannual forecasts for monthly or weekly escalation monitoring.
5. Add uncertainty intervals to dashboard death and risk forecasts.
6. Improve model calibration for extreme fatality events.
7. Add richer political risk features: elections, coups, sanctions, alliances, peace agreements.
8. Add model explainability per country-year, such as feature contribution summaries.
9. Add automated tests for dashboard JSON schema and key country regressions.
10. Add country-pair geopolitical features: alliances, sanctions, border disputes, military expenditure, distance, and trade dependency.
11. Add uncertainty intervals and scenario controls for optimistic, baseline, and escalation cases.
12. Add automated real-time fatality ingestion with source credibility scoring and human review.

## 24. Current Validation and Quality Checks

Current generated quality report:

- Forecast years: 2025-2031.
- Countries: 199.
- Historical conflict years: 1989-2024.
- GDELT recent event range in current raw file: 2016-04-10 to 2026-04-15.
- Recent fatality records: 2.
- Recent fatality total deaths: 10,380.
- Observed overlay rows: 1.
- Largest reported-minus-model gap: about 10,213 deaths.

The fatality validation file is especially important because it exposes when the model baseline is far below a recent reported overlay.

## 25. Results Interpretation

### 25.1 High-Risk Countries

For 2026, the highest-risk countries are dominated by countries with active or recent severe conflict, high modeled armed-conflict probability, high fatality forecasts, or recent reported overlays. The top group includes Iran, Ukraine, Sudan, Ethiopia, DR Congo (Zaire), Syria, Nigeria, Burkina Faso, Somalia, Pakistan, Mali, and Brazil.

What drives these predictions:

- Iran is elevated by the 2026 reported fatality overlay and high recent conflict-event pressure.
- Ukraine remains elevated because of recent high-intensity war history and strong persistence features.
- Sudan, Ethiopia, DR Congo (Zaire), Syria, Somalia, Mali, and Burkina Faso are elevated by repeated conflict deaths, regional instability, armed-conflict relevance, and high-intensity lags.
- Nigeria and Pakistan are elevated by conflict persistence, regional pressure, and modeled armed-conflict probabilities.

### 25.2 Regional Patterns

The highest risks concentrate in regions with repeated recent conflict exposure: the Middle East, Eastern Europe, the Horn of Africa, the Sahel, Central Africa, and parts of South Asia. The feature importance results support this interpretation because recent conflict activity, armed regional pressure, escalation momentum, and regional war pressure are among the key predictive indicators.

### 25.3 Model vs Reality: Iran 2026

Iran 2026 is the clearest example of why recent overlays are necessary. The pure model baseline was far below reported 2026 fatalities because the historical UCDP panel ends in 2024 and cannot fully include current-year protest crackdown and military-conflict reports. The dashboard therefore uses `data/recent_conflict_fatalities.csv` as an auditable overlay.

Current Iran 2026 dashboard value:

- Reported fatality overlay: 10,380 deaths.
- Reported casualties/injuries: 32,314.
- Dashboard status: `reported_recent_overlay`.

This is not a manual patch to the chart. It is a pipeline rule: when explicit reported-fatality records exceed the model baseline for the same country-year, the dashboard labels and uses the reported overlay while preserving the model baseline for auditability.

## 26. Practical Interpretation Guide

### Risk Score

Read as a relative annual conflict exposure score from 0 to 100. It combines probability, severity, regional pressure, and recent news signal.

### Fatalities Used in Risk

This is the death value currently used for dashboard risk interpretation. It may be model-only, spillover-adjusted, or reported-overlay based.

### Model Baseline

This preserves the pure model forecast before recent reported overlays. It is useful for auditability.

### Attacker Likelihood

This means: if the target country experiences conflict, which historical attacker country is most likely according to usable dyad and event patterns.

It does not mean a precise attack date or certainty of attack.

### Regional Spillover

This means extra risk transferred from conflict pressure in a related country. It is currently based on region and attacker-target links, not exact borders.

### MDG Impact

This means projected development stress relative to a no-new-war scenario. A `Not significant` label means the model-estimated goal harm is below that MDG's threshold.

### Recent Events

These are recent media event signals and verified overlay sources. GDELT URLs are filtered for conflict relevance and ranked by intensity, but they still provide context rather than ground truth by themselves.
