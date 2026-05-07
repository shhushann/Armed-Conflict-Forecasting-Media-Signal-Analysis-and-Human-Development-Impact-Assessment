# Project Summary

Last updated: April 26, 2026

## What This Project Does

This project builds a conflict forecasting dashboard that estimates country-level armed conflict risk, expected fatalities, likely attacker countries, regional spillover effects, and possible harm to human-development indicators.

The final user-facing dashboard can now be opened from the root landing page. With the helper script, the browser opens automatically. With Docker Compose, discover the host URL with `docker compose port dashboard 8000`.

```text
<base-url>/
```

The main enhanced dashboard is:

```text
<base-url>/frontend/index_enhanced.html
```

Country-specific analysis is available through query parameters, for example:

```text
<base-url>/frontend/country.html?country=Azerbaijan&year=2026
```

The backend pipeline prepares country-year data, trains forecast models, builds MDG impact estimates, applies recent fatality overlays, and exports dashboard-ready JSON.

## Why It Matters

War is not only measured by direct deaths. Conflict also damages poverty reduction, education, health, disease control, water access, trade, aid, and institutional capacity. This project connects conflict forecasting with MDG-style development outcomes so that risk is easier to interpret in humanitarian and policy terms.

## Main Data Used

- UCDP organized violence country-year data for state-based, non-state, and one-sided fatalities.
- UCDP yearly conflict data for conflict counts, intensity, type, incompatibility, and region features.
- UCDP issue data for root conflict issues and MDG pathway signals.
- UCDP BattleDeaths dyads for attacker-target history.
- GDELT event and news data for recent warning signals and recent country-specific events.
- World Bank and related development indicators used as MDG proxies.
- Recent fatality overlays, currently including Iran 2026, for current events not yet covered by historical UCDP data.

## What the Dashboard Shows

The dashboard includes:

- A redesigned first landing section using `background.png`, plus a dashboard header using `background0.png`, with clean readable text, clear project title, concise subtitle, and calls to explore the dashboard, country insights, or methodology documentation.
- A short "What this dashboard does" section covering conflict risk forecasting, attacker likelihood, regional spillovers, MDG impact, and recent conflict signals.
- World risk map as the visual center of the main dashboard.
- Root landing page with links to dashboard, rankings, MDG guide, plots, and documentation.
- Dedicated country insight page with Overview, Attacker Logic, Spillovers, MDG Impact, News, and Methodology Notes tabs.
- Separate annual country rankings page for most dangerous and safest countries.
- Separate MDG guide page explaining all eight MDG categories and proxy indicators.
- Forecast year and full-horizon selector for 2026-2031.
- Country search.
- Weak-spillover toggle.
- Country overview with risk score, fatalities used in risk, model baseline, and live warning score.
- Top high-risk country list for quick triage.
- Short selected-country summary with a button to open the full country insight.
- Attacker likelihood and root issue explanations kept behind expandable panels on the main dashboard and expanded in detail on the country page.
- Regional spillover overview on the main dashboard, with detailed evidence on the country page.
- MDG impact cards with short visible labels and expandable scenario logic.
- Risk trajectory chart.
- Recent events and verified fatality sources, filtered to conflict/coercion/protest/military GDELT roots and ranked by conflict-intensity signals.

The shared frontend navigation is:

```text
Home | Dashboard | Country Insights | Rankings | MDGs | Plots | Documentation
```

## What the Models Predict

The selected dashboard model is currently the `boosting` model because it covers the full 2025-2031 generated forecast horizon.

It predicts:

- probability of any conflict.
- probability of armed conflict.
- probability of high-intensity conflict.
- expected conflict fatalities.
- annual risk score from 0 to 100.

The risk score combines:

```text
30% armed-conflict probability
18% high-intensity probability
10% any-conflict probability
state-relevance scaler
12% regional pressure
12% recent live warning signal
7% conflict persistence
small escalation bonus when structural and live escalation align
```

## Key Findings

- The strongest conflict predictors are recent fatalities, logged deaths, armed-conflict deaths, conflict exposure, escalation momentum, escalation pressure, armed regional pressure, and conflict persistence.
- The 2026 high-risk group includes Iran, Ukraine, Sudan, Ethiopia, DR Congo (Zaire), Syria, Nigeria, Burkina Faso, Somalia, Pakistan, Mali, and Brazil.
- Iran 2026 demonstrates why current-event overlays are necessary: the model baseline alone underestimates reported fatalities because historical UCDP training data ends before current events.
- Attacker prediction is most reliable when country-specific UCDP dyadic history exists. GDELT now refines signals but cannot create direct country-specific attacker claims by itself.

## How MDGs Are Used

The project uses 8 MDG categories:

1. Poverty and Hunger
2. Education
3. Gender Equality
4. Child Survival
5. Maternal Health
6. Disease Burden
7. Environment
8. Global Partnership

Each MDG has proxy indicators, such as poverty rate, school completion, child mortality, maternal mortality, water access, trade openness, and internet access.

The MDG model compares two scenarios:

- a forecasted conflict path.
- a no-new-war path.

The difference is shown as projected MDG harm. The dashboard requires the MDG impact source to cover 2025-2031, scales harm by selected-year fatalities, risk, and duration, and applies goal-specific thresholds so small estimated effects are shown as `Not significant` instead of exaggerated.

## How Attacker Likelihood Works

Attacker likelihood is based on historical attacker-target frequency, recent hostile event signals, recency weighting, and dynamic power-plausibility checks.

The logic rejects implausible small-state-to-major-power cases when there is not enough direct, recent evidence, and it caps confidence when the signal count is weak.

Fallback order:

1. Country-specific attacker history.
2. Regional attacker patterns.
3. Global attacker patterns.
4. Regional major-power fallback if no direct pattern survives plausibility checks.
5. `No clear dominant attacker` only when no usable plausible pattern exists.

Example: Armenia now correctly shows Azerbaijan as the main likely attacker because BattleDeaths records include Armenia in `battle_location` for Azerbaijan-Armenia conflict rows.

## How Spillovers Are Interpreted

Spillover means extra conflict risk transferred from one country to another through:

- direct border adjacency or short-water contiguity from an official dyad graph.
- softer maritime proximity, but only as a supporting signal.
- historical attacker-target relationships.
- reverse attacker linkage.
- humanitarian/displacement connection.
- shared security pressure.
- same-region background context, but only as a weak supporting signal.
- source-country risk and fatalities.

The dashboard now builds a reusable spillover graph in [spillover_edges.csv](/Users/user/Desktop/Capstone/data/spillover_edges.csv) from the official COW Direct Contiguity dataset, mapped into the project’s panel countries through [spillover_state_mapping.csv](/Users/user/Desktop/Capstone/data/spillover_state_mapping.csv). This means spillover is no longer driven primarily by broad region membership.

Important change:

- same-region alone is not enough
- direct land borders and short-water crossings are the main geographic triggers
- maritime links are treated as weak context unless reinforced by attacker, humanitarian, or security evidence
- visible spillovers require a minimum combined evidence score
- weak spillovers are hidden by default
- only moderate/strong spillovers are used in the adjusted risk by default

This correction removes earlier implausible cases such as Albania or Andorra being shown as affected by Ukraine simply because they were also in Europe.

## Main Limitations

- Historical UCDP data currently ends in 2024.
- Current-year events require recent fatality overlays or live news signals.
- GDELT is media-based and can be noisy or biased.
- Spillovers now use a bilateral adjacency graph, but the geographic layer is still static and based on the latest COW contiguity coverage rather than a fully time-varying geospatial border model.
- Bilateral refugee corridors, alliance ties, and trade exposure are still approximated through aggregate pressure features rather than explicit pairwise edges.
- MDG forecasts are scenario estimates, not causal proof.
- The model forecasts annual country-level risk, not exact attack dates.
- Sudden interventions, coups, peace deals, and policy shifts remain difficult to predict.
- Attacker likelihood is a historical-pattern estimate, not an intelligence assessment.
- Feature importance supports interpretation but does not prove causality.

## Short Run Instructions

From the project root:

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

If model outputs already exist and only the dashboard JSON needs refreshing:

```bash
.venv/bin/python -m war_impact.build_dashboard_data --data-dir data
.venv/bin/python -m war_impact.final_submission_assets
python3 -m http.server 8000
```

Docker:

```bash
docker build -t conflict-dashboard .
docker run --rm -p 8000:8000 conflict-dashboard
```

Open:

```text
http://localhost:8000
```

Recommended run options:

```bash
docker compose up --build
docker compose port dashboard 8000
```

or

```bash
./scripts/run_dashboard.sh
```

The helper opens the correct host URL automatically. When running Compose manually, open the URL returned by `docker compose port dashboard 8000`. Compose publishes the container on an automatically available localhost port to avoid collisions with local servers on port `8000`.

Weekly recent-event refresh:

```bash
.venv/bin/python scripts/update_recent_events.py --data-dir data --hours-back 168
```
