# Conflict Forecast Dashboard

This repository serves an armed-conflict forecasting dashboard with:

- country risk scores
- attacker plausibility and explanation
- adjacency-based spillover analysis
- MDG war-vs-no-war impact scenarios
- recent conflict-relevant news signals
- polished landing/header imagery using both `background.png` and `background0.png`
- a dedicated country insight page for deeper country-specific review

## Easiest Run Options

### Option 1: Docker Compose

```bash
docker compose up --build
docker compose port dashboard 8000
```

Open the URL printed by `docker compose port`. Docker Compose publishes the container on an automatically available localhost port so it will not fail if host port `8000` is already in use.

Example output `127.0.0.1:54321` means open `http://127.0.0.1:54321`.

### Option 2: Helper Script

```bash
./scripts/run_dashboard.sh
```

This starts the Docker Compose dashboard service and opens the root landing page on macOS.

### Option 3: Plain Docker

```bash
docker build -t conflict-dashboard .
docker run --rm -p 8000:8000 conflict-dashboard
```

Open:

```text
http://localhost:8000
```

### Option 4: Deploy on Netlify for a public URL

1. Push this repository to GitHub.
2. Sign in to https://app.netlify.com/ and click **New site → Import from Git**.
3. Select the repository and set:
   - build command: leave blank
   - publish directory: `.`
4. Deploy the site.

After deployment, Netlify will serve the root landing page and static dashboard pages from a public URL.

## Main URLs

Replace `<base-url>` with the URL opened by `./scripts/run_dashboard.sh`, the URL from `docker compose port dashboard 8000`, or `http://localhost:8000` when using plain Docker/local HTTP serving.

- Root landing page: `<base-url>/`
- Main dashboard: `<base-url>/frontend/index_enhanced.html`
- Country insight page: `<base-url>/frontend/country.html?country=Azerbaijan&year=2026`
- Rankings: `<base-url>/frontend/rankings.html`
- MDG guide: `<base-url>/frontend/mdgs.html`
- Final plots: `<base-url>/plots/final/index.html`
- Paper figure PDFs: `figures/*.pdf`
- Full documentation: `<base-url>/FULL_PROJECT_DOCUMENTATION.md`
- Project summary: `<base-url>/PROJECT_SUMMARY.md`

## Frontend Navigation and Pages

The frontend uses a consistent header across the dashboard, country insights, rankings, and MDG pages:

```text
Home | Dashboard | Country Insights | Rankings | MDGs | Plots | Documentation
```

The main dashboard is now an overview surface. It prioritizes the large risk map, forecast-year controls, country search, top high-risk countries, and a short selected-country summary. Longer explanations are kept behind expandable panels or moved to the country insight page.

The country insight page accepts query parameters:

```text
frontend/country.html?country=Azerbaijan&year=2026
```

It includes tabs for Overview, Attacker Logic, Spillovers, MDG Impact, News, and Methodology Notes. This keeps detailed attacker selection/exclusion logic, spillover evidence, MDG war-vs-no-war comparisons, and confidence notes available without crowding the main dashboard.

## Weekly Recent-Event Refresh

Use this to rebuild recent GDELT outputs, the live warning snapshot, and dashboard JSON:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/update_recent_events.py --data-dir data --hours-back 168
```

For a shorter test refresh:

```bash
python scripts/update_recent_events.py --data-dir data --hours-back 6
```

## Full Pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

.venv/bin/python -m war_impact.main
.venv/bin/python -m war_impact.build_dashboard_data --data-dir data
.venv/bin/python -m war_impact.final_submission_assets
python3 -m http.server 8000
```

## Main Documentation

- [FULL_PROJECT_DOCUMENTATION.md](/Users/user/Desktop/Capstone/FULL_PROJECT_DOCUMENTATION.md)
- [PROJECT_SUMMARY.md](/Users/user/Desktop/Capstone/PROJECT_SUMMARY.md)
