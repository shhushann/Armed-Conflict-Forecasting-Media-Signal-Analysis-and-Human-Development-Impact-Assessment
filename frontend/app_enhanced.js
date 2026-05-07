const DATA_BASE = "../data/dashboard";

let dashboardRows = [];
let attackPredictions = {};
let contagionData = {};
let metadata = { years: [], countries: [], selected_model: "Enhanced v3" };
let selectedYear = 2025;
let selectedYears = [];
let selectedCountry = null;
let useContagion = true;
let showWeakSpillovers = false;

const SPILLOVER_DISPLAY_THRESHOLD = 1.0;
const MAIN_RANKING_LIMIT = 3;
const MAIN_ATTACKER_LIMIT = 2;
const MAIN_SPILLOVER_LIMIT = 3;
const MDG_IMPACT_CONFIG = {
  mdg1: { threshold: 0.5, unit: "poverty/food stress points" },
  mdg2: { threshold: 1.0, unit: "education disruption points" },
  mdg3: { threshold: 0.25, unit: "gender-equity stress points" },
  mdg4: { threshold: 1.0, unit: "child-health stress points" },
  mdg5: { threshold: 0.75, unit: "maternal-health stress points" },
  mdg6: { threshold: 0.75, unit: "disease-control stress points" },
  mdg7: { threshold: 0.1, unit: "water/environment stress points" },
  mdg8: { threshold: 1.2, unit: "partnership/trade stress points" },
};

const DEVELOPMENT_LABELS = {
  dev_hdi: "HDI",
  dev_inequality_adjusted_hdi: "IHDI",
  dev_hdi_loss_pct: "HDI loss due to inequality",
  dev_life_expectancy_years: "Life expectancy",
  dev_expected_years_schooling: "Expected schooling years",
  dev_mean_years_schooling: "Mean schooling years",
  dev_gni_per_capita_ppp: "GNI per capita (PPP)",
  dev_gender_inequality_index: "Gender inequality index",
  dev_inequality_coefficient: "Human-development inequality coefficient",
  dev_gdp_per_capita_usd: "GDP per capita",
  dev_gdp_per_capita_growth_pct: "GDP per capita growth",
  dev_unemployment_total_pct: "Unemployment",
  dev_gini_index: "Gini index",
};

// MDG Metadata
const MDG_METADATA = {
  mdg1: {
    indicators: [
      { key: 'poverty_headcount_ratio', unit: '%', label: 'Poverty headcount' },
      { key: 'undernourishment_rate', unit: '%', label: 'Undernourishment' },
      { key: 'youth_unemployment_rate', unit: '%', label: 'Youth unemployment' },
    ],
  },
  mdg2: {
    indicators: [
      { key: 'primary_completion_rate', unit: '%', label: 'Primary completion' },
      { key: 'primary_school_enrollment_rate', unit: '%', label: 'Primary enrollment' },
      { key: 'adult_literacy_rate', unit: '%', label: 'Adult literacy' },
    ],
  },
  mdg3: {
    indicators: [
      { key: 'female_labor_force_participation', unit: '%', label: 'Female workforce' },
      { key: 'women_in_parliament_pct', unit: '%', label: 'Women in parliament' },
      { key: 'gender_parity_gap_primary', unit: '', label: 'Primary gender gap' },
    ],
  },
  mdg4: {
    indicators: [
      { key: 'under_5_mortality_rate', unit: '/1000', label: 'Under-5 mortality' },
      { key: 'infant_mortality_rate', unit: '/1000', label: 'Infant mortality' },
      { key: 'measles_immunization_rate', unit: '%', label: 'Measles immunization' },
    ],
  },
  mdg5: {
    indicators: [
      { key: 'maternal_mortality_ratio', unit: '/100k', label: 'Maternal mortality' },
      { key: 'skilled_birth_attendance_rate', unit: '%', label: 'Skilled birth attendance' },
      { key: 'adolescent_birth_rate', unit: '/1000', label: 'Adolescent birth rate' },
    ],
  },
  mdg6: {
    indicators: [
      { key: 'hiv_prevalence_rate', unit: '%', label: 'HIV prevalence' },
      { key: 'tb_incidence_rate', unit: '/100k', label: 'TB incidence' },
      { key: 'malaria_incidence_rate', unit: '', label: 'Malaria incidence' },
    ],
  },
  mdg7: {
    indicators: [
      { key: 'access_to_basic_drinking_water_rate', unit: '%', label: 'Water access' },
      { key: 'access_to_basic_sanitation_rate', unit: '%', label: 'Sanitation access' },
      { key: 'forest_area_pct', unit: '%', label: 'Forest area' },
    ],
  },
  mdg8: {
    indicators: [
      { key: 'net_oda_received_pct_gni', unit: '% GNI', label: 'ODA received' },
      { key: 'trade_openness_pct_gdp', unit: '% GDP', label: 'Trade openness' },
      { key: 'internet_users_pct', unit: '%', label: 'Internet users' },
    ],
  },
};

const yearButtonsContainer = document.getElementById("year-buttons");
const fullHorizonButton = document.getElementById("full-horizon-button");
const yearLabel = document.getElementById("selected-year-label");
const modelLabel = document.getElementById("selected-model");
const countryCountLabel = document.getElementById("country-count");
const countrySearch = document.getElementById("country-search");
const contagionCheckbox = document.getElementById("contagion-checkbox");
const weakSpilloverCheckbox = document.getElementById("weak-spillover-checkbox");
const contagionToggle = document.getElementById("contagion-toggle");

async function loadJson(path) {
  try {
    const response = await fetch(path);
    if (!response.ok) {
      console.warn(`Failed to load ${path}`);
      return null;
    }
    return response.json();
  } catch (error) {
    console.warn(`Error loading ${path}:`, error);
    return null;
  }
}

function rowsForYear(year) {
  return dashboardRows.filter((row) => row.year === year);
}

function rowsForCountry(country) {
  return dashboardRows.filter((row) => row.country === country).sort((a, b) => a.year - b.year);
}

function forecastYears() {
  const years = (metadata.years || []).filter((year) => year >= 2026 && year <= 2031);
  return years.length > 0 ? years : (metadata.years || []);
}

function periodLabel() {
  if (selectedYears.length === 0) return "-";
  if (selectedYears.length === 1) return String(selectedYears[0]);
  return `${Math.min(...selectedYears)}-${Math.max(...selectedYears)}`;
}

function numeric(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function developmentLabel(key) {
  return DEVELOPMENT_LABELS[key] || String(key || "")
    .replace(/^dev_/, "")
    .replace(/_/g, " ");
}

function joinUnique(values) {
  return Array.from(new Set(
    values
      .flatMap((value) => String(value || "").split(";"))
      .map((value) => value.trim())
      .filter(Boolean)
  )).join("; ");
}

function displayDeathValue(row) {
  if (row.death_data_status === "reported_recent_overlay" && row.display_deaths != null) {
    return numeric(row.display_deaths);
  }
  if (useContagion && row.adjusted_predicted_deaths != null) {
    return numeric(row.adjusted_predicted_deaths);
  }
  if (row.display_deaths != null) {
    return numeric(row.display_deaths);
  }
  return numeric(row.predicted_deaths);
}

function buildVisibleSummary(row) {
  const riskScore = useContagion && row.adjusted_risk_score ? row.adjusted_risk_score : row.risk_score;
  const attacker = row.most_likely_attacker || "no clear dominant attacker";
  const topGoal = row.top_goals?.[0]?.goal;
  const newsDirection = row.news_direction || "mixed";
  let summary = `Risk score ${numeric(riskScore).toFixed(1)} for ${periodLabel()}.`;
  summary += ` Most likely attacker: ${attacker}.`;
  if (topGoal) {
    summary += ` Highest projected human-development pressure: ${topGoal}.`;
  }
  summary += ` Recent news signal: ${newsDirection}.`;
  return summary;
}

function countryInsightUrl(country = selectedCountry, year = selectedYear) {
  const insightYear = Number.isFinite(Number(year)) ? Number(year) : selectedYears[0];
  const params = new URLSearchParams();
  if (country) params.set("country", country);
  if (insightYear) params.set("year", String(insightYear));
  const query = params.toString();
  return `./country.html${query ? `?${query}` : ""}`;
}

function selectedRisk(row) {
  return useContagion && row.adjusted_risk_score ? numeric(row.adjusted_risk_score) : numeric(row.risk_score);
}

function renderCountryOptions() {
  const options = document.getElementById("country-options");
  if (!options) return;
  const countries = Array.from(new Set(dashboardRows.map((row) => row.country))).sort();
  options.innerHTML = countries.map((country) => `<option value="${country}"></option>`).join("");
}

function renderMapSummary(row) {
  const title = document.getElementById("map-summary-title");
  const body = document.getElementById("map-summary-body");
  const risk = document.getElementById("map-summary-risk");
  const deaths = document.getElementById("map-summary-deaths");
  const link = document.getElementById("map-open-country-insight");
  if (!title || !body || !risk || !deaths || !link) return;

  if (!row) {
    title.textContent = "No country selected";
    body.textContent = "Click a country on the map to inspect the forecast.";
    risk.textContent = "-";
    deaths.textContent = "-";
    link.href = "./country.html";
    return;
  }

  title.textContent = `${row.country} - ${periodLabel()}`;
  body.textContent = buildVisibleSummary(row);
  risk.textContent = selectedRisk(row).toFixed(1);
  deaths.textContent = Math.round(displayDeathValue(row)).toLocaleString();
  link.href = countryInsightUrl(row.country, selectedYear);
}

function renderTopRiskCountries() {
  const list = document.getElementById("risk-ranking-list");
  if (!list) return;
  const rows = rowsForSelection()
    .slice()
    .sort((a, b) => selectedRisk(b) - selectedRisk(a))
    .slice(0, MAIN_RANKING_LIMIT);

  list.innerHTML = rows.map((row, index) => `
    <button class="ranking-row ${row.country === selectedCountry ? "active" : ""}" type="button" data-country="${row.country}">
      <span class="rank-index">${index + 1}</span>
      <span>
        <strong>${row.country}</strong>
        <small>${row.most_likely_attacker || "No clear dominant attacker"} | ${Math.round(displayDeathValue(row)).toLocaleString()} fatalities</small>
      </span>
      <span class="risk-chip">${selectedRisk(row).toFixed(1)}</span>
    </button>
  `).join("");

  list.querySelectorAll(".ranking-row").forEach((button) => {
    button.addEventListener("click", () => {
      selectedCountry = button.dataset.country;
      renderDetail();
      renderAttackPredictions();
      renderSpillover();
      renderMDGImpact();
      renderTimeline();
      renderTopRiskCountries();
    });
  });
}

function renderAnalyticsHighlights() {
  const correlationList = document.getElementById("analytics-correlation-list");
  const regionList = document.getElementById("analytics-region-list");
  const balanceList = document.getElementById("analytics-balance-list");
  const impactList = document.getElementById("analytics-impact-list");
  if (!correlationList || !regionList || !balanceList || !impactList) {
    return;
  }

  const highlights = metadata.analytics_highlights;
  if (!highlights) {
    correlationList.innerHTML = '<p class="placeholder">No analytics highlights were exported.</p>';
    regionList.innerHTML = '<p class="placeholder">No analytics highlights were exported.</p>';
    balanceList.innerHTML = '<p class="placeholder">No analytics highlights were exported.</p>';
    impactList.innerHTML = '<p class="placeholder">No analytics highlights were exported.</p>';
    return;
  }

  const strongestNegative = (highlights.strongest_negative_development_correlations || []).slice(0, 5);
  correlationList.innerHTML = strongestNegative.length ? strongestNegative.map((item) => `
    <div class="analytics-row">
      <strong>${developmentLabel(item.development_metric)}</strong>
      <span>Correlation with conflict deaths: ${numeric(item.pearson).toFixed(3)}</span>
    </div>
  `).join("") : '<p class="placeholder">No correlation rows available.</p>';

  const regions = (highlights.highest_conflict_regions_recent || []).slice(0, 5);
  regionList.innerHTML = regions.length ? regions.map((item) => `
    <div class="analytics-row">
      <strong>${item.wb_region_name}</strong>
      <span>Avg log deaths ${numeric(item.log_deaths_best).toFixed(2)} | war presence ${(numeric(item.war_presence) * 100).toFixed(0)}%</span>
    </div>
  `).join("") : '<p class="placeholder">No region summary available.</p>';

  const worstBalance = (highlights.worst_balanced_countries_recent || []).slice(0, 5);
  balanceList.innerHTML = worstBalance.length ? worstBalance.map((item) => `
    <div class="analytics-row">
      <strong>${item.country}</strong>
      <span>Balance score ${numeric(item.stability_development_balance).toFixed(2)}</span>
    </div>
  `).join("") : '<p class="placeholder">No country-balance summary available.</p>';

  const impactRows = (highlights.largest_beyond_mdg_harms || []).slice(0, 5);
  impactList.innerHTML = impactRows.length ? impactRows.map((item) => `
    <div class="analytics-row">
      <strong>${item.country}</strong>
      <span>${developmentLabel(item.indicator)} harm delta ${numeric(item.latest_harm_delta).toFixed(2)}</span>
    </div>
  `).join("") : '<p class="placeholder">No broader-development impact rows available.</p>';
}

function rowsForSelection() {
  const years = selectedYears.length ? selectedYears : [selectedYear];
  const selected = dashboardRows.filter((row) => years.includes(row.year));
  if (years.length <= 1) {
    return selected;
  }

  const grouped = new Map();
  for (const row of selected) {
    if (!grouped.has(row.country)) grouped.set(row.country, []);
    grouped.get(row.country).push(row);
  }

  return Array.from(grouped.entries()).map(([country, rows]) => {
    const sorted = rows.slice().sort((a, b) => a.year - b.year);
    const latest = { ...sorted[sorted.length - 1] };
    latest.country = country;
    latest.period_label = periodLabel();
    latest.risk_score = Math.max(...sorted.map((row) => numeric(row.risk_score)));
    latest.adjusted_risk_score = Math.max(...sorted.map((row) => numeric(row.adjusted_risk_score, numeric(row.risk_score))));
    latest.model_predicted_deaths = sorted.reduce((sum, row) => sum + numeric(row.model_predicted_deaths, numeric(row.predicted_deaths)), 0);
    latest.predicted_deaths = sorted.reduce((sum, row) => sum + numeric(row.predicted_deaths), 0);
    latest.adjusted_predicted_deaths = sorted.reduce((sum, row) => sum + numeric(row.adjusted_predicted_deaths, displayDeathValue(row)), 0);
    latest.display_deaths = sorted.reduce((sum, row) => sum + displayDeathValue(row), 0);
    latest.spillover_risk_increase = Math.max(...sorted.map((row) => numeric(row.spillover_risk_increase)));
    latest.reported_fatalities = sorted.reduce((sum, row) => sum + numeric(row.reported_fatalities), 0) || null;
    latest.reported_casualties = sorted.reduce((sum, row) => sum + numeric(row.reported_casualties), 0) || null;
    latest.fatality_sources = joinUnique(sorted.map((row) => row.fatality_sources));
    latest.fatality_source_urls = joinUnique(sorted.map((row) => row.fatality_source_urls));
    latest.fatality_notes = joinUnique(sorted.map((row) => row.fatality_notes));
    latest.mdg_impacts = {};
    for (const key of Object.keys(MDG_METADATA)) {
      const strongestImpact = sorted
        .map((row) => row.mdg_impacts?.[key])
        .filter(Boolean)
        .sort((a, b) => numeric(b.harm) - numeric(a.harm))[0];
      if (strongestImpact) {
        latest.mdg_impacts[key] = strongestImpact;
      }
    }
    latest.death_data_status = sorted.some((row) => row.death_data_status === "reported_recent_overlay")
      ? "reported_recent_overlay"
      : "model_forecast";
    return latest;
  });
}

function rowForSelectedCountry() {
  return rowsForSelection().find((item) => item.country === selectedCountry);
}

function firstAvailableIndicator(row, mdg) {
  for (const indicator of mdg.indicators) {
    const value = numeric(row[indicator.key], NaN);
    if (Number.isFinite(value)) {
      return { ...indicator, value };
    }
  }
  return null;
}

function mdgImpactAssessment(row, key) {
  const config = MDG_IMPACT_CONFIG[key] || { threshold: 1.0, unit: "impact points" };
  const backendImpact = row.mdg_impacts?.[key];
  let score = backendImpact ? Math.max(0, numeric(backendImpact.harm, 0)) : NaN;
  let basis = backendImpact
    ? `${backendImpact.basis || "model impact estimate"}${backendImpact.source_year ? `, source ${backendImpact.source_year}` : ""}`
    : "";
  let explanation = backendImpact?.explanation || "";

  if (!Number.isFinite(score)) {
    const riskScore = useContagion && row.adjusted_risk_score ? row.adjusted_risk_score : row.risk_score;
    const deathPressure = Math.min(Math.log1p(displayDeathValue(row)) / Math.log1p(10000), 1);
    score = (numeric(riskScore) / 100) * config.threshold + deathPressure * config.threshold;
    basis = "risk/death fallback estimate";
    explanation = "No recursive MDG impact row was available, so this uses the selected risk score and fatality pressure as a transparent fallback.";
  }

  const threshold = config.threshold;
  if (score < threshold) {
    return {
      label: "Not significant",
      className: "impact-none",
      score,
      threshold,
      basis,
      explanation: explanation || `The estimated harm is below the ${threshold} ${config.unit} significance threshold.`,
      unit: config.unit,
      scenarioSummary: backendImpact?.war_vs_no_war_summary || "",
      whyAffected: backendImpact?.why_affected || "",
    };
  }

  let label = "Low impact";
  let className = "impact-low";
  if (score >= threshold * 5) {
    label = "High impact";
    className = "impact-high";
  } else if (score >= threshold * 2.5) {
    label = "Moderate impact";
    className = "impact-medium";
  }

  return {
    label,
    className,
    score,
    threshold,
    basis,
    explanation: explanation || `Impact is driven by forecast fatalities, conflict risk, and cumulative exposure for ${periodLabel()}.`,
    unit: config.unit,
    scenarioSummary: backendImpact?.war_vs_no_war_summary || "",
    whyAffected: backendImpact?.why_affected || "",
  };
}

function updateControls() {
  yearLabel.textContent = periodLabel();
  modelLabel.textContent = metadata.dashboard_version || `${metadata.selected_model || "Model"} + Explanation Layer`;
  countryCountLabel.textContent = String(rowsForSelection().length);
  contagionToggle.textContent = useContagion ? "ON" : "OFF";
  if (weakSpilloverCheckbox) {
    weakSpilloverCheckbox.checked = showWeakSpillovers;
  }
  document.querySelectorAll(".year-button").forEach((button) => {
    button.classList.toggle("active", selectedYears.includes(Number(button.dataset.year)));
  });
  fullHorizonButton?.classList.toggle("active", selectedYears.length === forecastYears().length);
}

function renderMap() {
  const yearRows = rowsForSelection().filter((row) => row.iso3_code);
  
  const zValues = yearRows.map((row) => selectedRisk(row));

  const choropleth = {
    type: "choropleth",
    locations: yearRows.map((row) => row.iso3_code),
    z: zValues,
    text: yearRows.map((row) => row.country),
    customdata: yearRows.map((row) => ({
      country: row.country,
      risk_score: row.risk_score,
      adjusted_risk_score: row.adjusted_risk_score || row.risk_score,
      predicted_deaths: displayDeathValue(row),
      death_data_status: row.death_data_status || "model_forecast",
    })),
    colorscale: [
      [0, "#2f7d32"],
      [0.35, "#c6a944"],
      [0.7, "#d96a3a"],
      [1, "#b91c1c"],
    ],
    marker: { line: { color: "rgba(255,255,255,0.34)", width: 0.35 } },
    colorbar: {
      title: { text: "Risk Score", font: { color: "#e9f0f8", size: 13 } },
      tickfont: { color: "#aab8c7", size: 12 },
      bgcolor: "rgba(8,13,19,0.78)",
      bordercolor: "rgba(255,255,255,0.18)",
      borderwidth: 1,
    },
    zmin: 0,
    zmax: 100,
    hovertemplate: "<b>%{customdata.country}</b><br>Risk score: %{z:.1f}/100<br>Fatalities used: %{customdata.predicted_deaths:.0f}<br>Status: %{customdata.death_data_status}<br><span style='color:#f6a25b'>Click for country summary</span><extra></extra>",
  };

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 0, r: 0, t: 10, b: 0 },
    hoverlabel: {
      bgcolor: "#0b1118",
      bordercolor: "#ffffff",
      font: { color: "#ffffff", size: 14 },
    },
    geo: {
      projection: { type: "natural earth" },
      showframe: false,
      showcoastlines: true,
      coastlinecolor: "rgba(255,255,255,0.16)",
      coastlinewidth: 0.5,
      showocean: true,
      oceancolor: "#101010",
      bgcolor: "#101010",
      landcolor: "#2a2a2a",
      lakecolor: "#101010",
    },
  };

  Plotly.newPlot("world-map", [choropleth], layout, { displayModeBar: false, responsive: true });
  document.getElementById("world-map").on("plotly_click", (event) => {
    const point = event.points?.[0];
    if (!point) {
      return;
    }
    selectedCountry = point.customdata.country;
    renderDetail();
    renderAttackPredictions();
    renderSpillover();
    renderMDGImpact();
    renderTimeline();
    renderTopRiskCountries();
  });
}

function renderAttackPredictions() {
  const attackDiv = document.getElementById("attack-predictions");
  
  if (!selectedCountry) {
    attackDiv.innerHTML = '<p class="placeholder">Select a country to see attack predictions</p>';
    return;
  }
  
  const row = rowForSelectedCountry();
  const countryAttackData = attackPredictions[selectedCountry] || {};
  const candidates = row?.attacker_candidates?.length
    ? row.attacker_candidates
    : (countryAttackData.predicted_attackers || []);
  
  if (!candidates || candidates.length === 0) {
    attackDiv.innerHTML = '<p class="placeholder">No clear dominant attacker survived the historical signal, recency, and power-plausibility checks.</p>';
    return;
  }
  
  let html = '';
  for (const attacker of candidates.slice(0, MAIN_ATTACKER_LIMIT)) {
    const confidence = numeric(attacker.confidence);
    const confidenceClass = confidence > 0.75 ? 'high-confidence' : (confidence < 0.45 ? 'low-confidence' : 'medium-confidence');
    const confidencePct = Math.round(confidence * 100);
    const strength = attacker.data_strength ? String(attacker.data_strength).replace(/^\w/, (letter) => letter.toUpperCase()) : "Unknown";
    
    html += `
      <div class="attack-item ${confidenceClass}">
        <div class="attack-header">
          <strong>${attacker.country}</strong>
          <span class="confidence-badge">${confidencePct}% Likely</span>
        </div>
        <div class="attack-details">
          <div class="attack-detail-row">
            <span class="attack-detail-label">Risk in ${attacker.country}:</span>
            <span>${numeric(attacker.risk_score).toFixed(1)} / 100</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Predicted deaths:</span>
            <span>${Math.round(numeric(attacker.predicted_deaths)).toLocaleString()}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Basis:</span>
            <span>${attacker.basis || row?.attacker_prediction_source || countryAttackData.fallback_source || 'Historical pattern'}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Data strength:</span>
            <span>${strength}${attacker.signal_count != null ? ` (${attacker.signal_count} signals)` : ''}</span>
          </div>
          <details class="expandable-card">
            <summary>Show explanation</summary>
            <p class="item-explanation"><strong>Why this attacker:</strong> ${attacker.why_this_attacker || attacker.explanation || ''}</p>
            <p class="item-explanation"><strong>Why others are not selected:</strong> ${attacker.why_others_not_selected || 'No alternative rival produced enough weighted signal.'}</p>
            <p class="item-explanation"><strong>Reasoning categories:</strong> ${[
              attacker.categories?.historical_dominance,
              attacker.categories?.military_capacity,
              attacker.categories?.recent_activity,
            ].filter(Boolean).join(' ')}</p>
          </details>
        </div>
      </div>
    `;
  }
  
  html += `<a class="inline-action secondary-action panel-link" href="${countryInsightUrl(selectedCountry, selectedYear)}">Open full attacker analysis</a>`;
  attackDiv.innerHTML = html;
  
  // Show conflict details if available
  const conflictDetails = document.getElementById("conflict-details");
  if (countryAttackData.conflict_details && countryAttackData.conflict_details.length > 0) {
    const details = countryAttackData.conflict_details[0];
    document.getElementById("conflict-type").textContent = details.predicted_conflict_type || '-';
    const intensity = numeric(details.intensity, NaN);
    document.getElementById("conflict-intensity").textContent = Number.isFinite(intensity)
      ? (intensity >= 0.7 ? 'High' : (intensity >= 0.35 ? 'Moderate' : 'Low'))
      : '-';
    document.getElementById("conflict-issues").textContent = details.top_issues || 'Insufficient issue data';
    document.getElementById("conflict-issues").title = details.issue_source
      ? `Issue source: ${details.issue_source}`
      : "";
    conflictDetails.classList.remove("hidden");
  } else {
    conflictDetails.classList.add("hidden");
  }
}

function renderSpillover() {
  const spilloverDiv = document.getElementById("spillover-list");
  
  if (!selectedCountry || !contagionData[selectedCountry]) {
    spilloverDiv.innerHTML = '<p class="placeholder">No spillover data for this country</p>';
    return;
  }
  
  const spilloverRows = (contagionData[selectedCountry] || []).filter((item) => selectedYears.includes(item.year));
  const strengthRank = { Weak: 1, Moderate: 2, Strong: 3 };
  const grouped = new Map();
  for (const item of spilloverRows) {
    const existing = grouped.get(item.neighbor) || { ...item, spillover_risk_increase: 0 };
    existing.spillover_risk_increase += numeric(item.spillover_risk_increase);
    existing.adjusted_risk = Math.max(numeric(existing.adjusted_risk), numeric(item.adjusted_risk));
    existing.base_risk = Math.max(numeric(existing.base_risk), numeric(item.base_risk));
    existing.relationship = existing.relationship || item.relationship;
    existing.explanation = existing.explanation || item.explanation;
    existing.included_in_adjustment = existing.included_in_adjustment || item.included_in_adjustment;
    const currentStrength = existing.evidence_strength || "Weak";
    const incomingStrength = item.evidence_strength || "Weak";
    existing.evidence_strength = strengthRank[incomingStrength] > strengthRank[currentStrength]
      ? incomingStrength
      : currentStrength;
    grouped.set(item.neighbor, existing);
  }
  const spillovers = Array.from(grouped.values())
    .filter((item) => numeric(item.spillover_risk_increase) >= SPILLOVER_DISPLAY_THRESHOLD)
    .filter((item) => showWeakSpillovers || String(item.evidence_strength || "").toLowerCase() !== "weak")
    .sort((a, b) => numeric(b.spillover_risk_increase) - numeric(a.spillover_risk_increase));
  
  if (!spillovers || spillovers.length === 0) {
    spilloverDiv.innerHTML = `<p class="placeholder">No moderate or strong spillover above +${SPILLOVER_DISPLAY_THRESHOLD.toFixed(1)} risk point is visible for this forecast horizon${showWeakSpillovers ? '' : '. Enable “Show weak spillovers” to inspect low-evidence background links.'}</p>`;
    return;
  }
  
  let html = '';
  for (const spillover of spillovers.slice(0, MAIN_SPILLOVER_LIMIT)) {
    const riskIncrease = spillover.spillover_risk_increase || 0;
    const strength = spillover.evidence_strength || "Weak";
    
    html += `
      <div class="spillover-item strength-${String(strength).toLowerCase()}">
        <div class="spillover-header">${spillover.neighbor}</div>
        <div class="spillover-info">
          <div class="attack-detail-row">
            <span class="attack-detail-label">Current risk:</span>
            <span>${spillover.base_risk.toFixed(1)}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Risk increase:</span>
            <span style="color: #c53030; font-weight: 600;">+${riskIncrease.toFixed(1)}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Adjusted risk:</span>
            <span>${spillover.adjusted_risk.toFixed(1)}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Reason:</span>
            <span>${spillover.relationship || 'Regional pressure'}</span>
          </div>
          <div class="attack-detail-row">
            <span class="attack-detail-label">Evidence strength:</span>
            <span>${strength}</span>
          </div>
          <details class="expandable-card">
            <summary>Show explanation</summary>
            <p class="item-explanation">${spillover.explanation || ''}</p>
          </details>
        </div>
      </div>
    `;
  }
  
  html += `<a class="inline-action secondary-action panel-link" href="${countryInsightUrl(selectedCountry, selectedYear)}">Open full spillover analysis</a>`;
  spilloverDiv.innerHTML = html;
}

function renderMDGImpact() {
  if (!selectedCountry) return;
  
  const row = rowForSelectedCountry();
  if (!row) return;
  
  for (const [key, mdg] of Object.entries(MDG_METADATA)) {
    const currentIndicator = firstAvailableIndicator(row, mdg);
    const currentElement = document.getElementById(`${key}-current`);
    const rangeElement = currentElement?.nextElementSibling;
    
    if (currentIndicator) {
      currentElement.textContent = currentIndicator.value.toFixed(1) + currentIndicator.unit;
      const sourceYear = row.mdg_source_years?.[currentIndicator.key];
      currentElement.title = sourceYear ? `Nearest available MDG year: ${sourceYear}` : "";
      if (rangeElement) {
        rangeElement.textContent = `${currentIndicator.label}${sourceYear ? `, source ${sourceYear}` : ''}`;
      }
    } else {
      currentElement.textContent = 'Insufficient Data';
      currentElement.title = "No usable MDG value found for this country.";
      if (rangeElement) {
        rangeElement.textContent = 'No usable historical value';
      }
    }
    
    const impactElement = document.getElementById(`${key}-impact`);
    const assessment = mdgImpactAssessment(row, key);
    impactElement.className = `metric-value forecast ${assessment.className}`;
    impactElement.textContent = assessment.label === "Not significant"
      ? "Not significant"
      : `${assessment.label} (${assessment.score.toFixed(1)})`;
    impactElement.title = `Threshold: ${assessment.threshold} ${assessment.unit}. Basis: ${assessment.basis}.`;
    const reasonElement = document.getElementById(`${key}-reason`);
    if (reasonElement) {
      const scenarioLine = assessment.scenarioSummary ? ` War vs no-war: ${assessment.scenarioSummary}` : "";
      const whyLine = assessment.whyAffected ? ` Why affected: ${assessment.whyAffected}` : "";
      reasonElement.innerHTML = `
        <details class="expandable-card">
          <summary>Show explanation</summary>
          <div>${assessment.explanation}${scenarioLine}${whyLine}</div>
        </details>
      `;
    }
  }
}

function renderTimeline() {
  const countryRows = rowsForCountry(selectedCountry);
  
  if (countryRows.length === 0) return;
  
  const trace = {
    type: "scatter",
    mode: "lines+markers",
    x: countryRows.map((row) => row.year),
    y: countryRows.map((row) => useContagion && row.adjusted_risk_score ? row.adjusted_risk_score : row.risk_score),
    line: { color: "#f4f4f4", width: 3 },
    marker: { size: 8, color: "#c8c8c8" },
    hovertemplate: "Year %{x}<br>Risk %{y:.1f}<extra></extra>",
    name: useContagion ? "Risk (w/ spillover)" : "Risk (baseline)",
  };

  const selectedTrace = {
    type: "scatter",
    mode: "markers",
    x: countryRows.filter((row) => selectedYears.includes(row.year)).map((row) => row.year),
    y: countryRows
      .filter((row) => selectedYears.includes(row.year))
      .map((row) => useContagion && row.adjusted_risk_score ? row.adjusted_risk_score : row.risk_score),
    marker: { size: 13, color: "#ffffff", line: { color: "#111111", width: 2 } },
    hovertemplate: "Selected %{x}<br>Risk %{y:.1f}<extra></extra>",
    name: "Selected period",
  };

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 40, r: 12, t: 14, b: 34 },
    font: { color: "#aab8c7" },
    xaxis: { title: "Year", gridcolor: "rgba(226,232,240,0.08)", zerolinecolor: "rgba(226,232,240,0.14)" },
    yaxis: { title: "Risk score", range: [0, 100], gridcolor: "rgba(226,232,240,0.08)", zerolinecolor: "rgba(226,232,240,0.14)" },
    legend: { orientation: "h", font: { color: "#aab8c7" } },
  };

  Plotly.newPlot("timeline-chart", [trace, selectedTrace], layout, { displayModeBar: false, responsive: true });
}

function renderArticleList(articles) {
  const list = document.getElementById("article-list");
  if (!list) {
    return;
  }
  if (!articles || articles.length === 0) {
    list.innerHTML = '<li>No recent country-specific conflict events matched the GDELT root-code and keyword filters in the current snapshot.</li>';
    return;
  }
  list.innerHTML = articles.slice(0, 6).map((article) => `
    <li>
      <a class="article-link" href="${article.url}" target="_blank" rel="noreferrer">${article.host || article.url}</a>
      <span class="article-meta">${
        article.conflict_events == null
          ? "Verified reported-fatality source"
          : `Category: ${article.category || 'conflict'} | Conflict events: ${article.conflict_events ?? 0} | Intensity: ${numeric(article.conflict_intensity).toFixed(1)} | Mentions: ${article.mentions ?? 0} | Articles: ${article.articles ?? 0}`
      } | Last seen: ${article.last_event_date || 'Unknown'}</span>
    </li>
  `).join("");
}

function renderRiskDrivers(row) {
  const list = document.getElementById("risk-drivers-list");
  if (!list) {
    return;
  }
  const drivers = row.risk_drivers || [];
  if (!drivers.length) {
    list.innerHTML = '<p class="placeholder">No driver breakdown available.</p>';
    return;
  }
  list.innerHTML = drivers.map((driver) => `
    <div class="spillover-item">
      <div class="spillover-header">${driver.label}</div>
      <div class="spillover-info">
        <div class="attack-detail-row">
          <span class="attack-detail-label">Contribution:</span>
          <span>${numeric(driver.score).toFixed(1)} points</span>
        </div>
        <p class="item-explanation">${driver.explanation || ""}</p>
      </div>
    </div>
  `).join("");
}

function renderDetail() {
  const row = rowForSelectedCountry();
  if (!row) {
    renderMapSummary(null);
    return;
  }

  const riskScore = selectedRisk(row);
  const modelDeaths = numeric(row.model_predicted_deaths, numeric(row.predicted_deaths));
  const displayDeaths = displayDeathValue(row);
  const insightUrl = countryInsightUrl(row.country, selectedYear);
  
  document.getElementById("selected-country-title").textContent = `${row.country} - ${periodLabel()}`;
  document.getElementById("selected-country-subtitle").textContent = 
    `Forecast view with ${useContagion ? 'regional spillover enabled' : 'baseline model only'}. Reported overlays are labeled separately from model forecasts.`;
  document.getElementById("country-subtitle").textContent =
    `${row.primary_region_name || "Regional context"} | ${row.prediction_confidence_label || "Unknown"} confidence | ${periodLabel()}`;
  
  document.getElementById("risk-score-value").textContent = riskScore.toFixed(1);
  
  const riskChange = (row.adjusted_risk_score || row.risk_score) - row.risk_score;
  const riskChangeElement = document.getElementById("risk-score-change");
  if (riskChange > 0) {
    riskChangeElement.textContent = `+${riskChange.toFixed(1)} from spillover`;
    riskChangeElement.style.color = '#c53030';
  } else if (riskChange < 0) {
    riskChangeElement.textContent = `${riskChange.toFixed(1)} from spillover`;
    riskChangeElement.style.color = '#48bb78';
  } else {
    riskChangeElement.textContent = '';
  }
  
  document.getElementById("predicted-deaths-value").textContent = Math.round(displayDeaths).toLocaleString();
  document.getElementById("death-model-note").textContent = row.death_data_status === "reported_recent_overlay"
    ? `Reported overlay${row.reported_casualties ? `; casualties/injuries ${Math.round(row.reported_casualties).toLocaleString()}` : ""}`
    : (useContagion ? "Spillover-adjusted model estimate" : "Model forecast");
  
  document.getElementById("predicted-deaths-spillover").textContent = Math.round(modelDeaths).toLocaleString();
  document.getElementById("death-data-basis").textContent = row.death_data_status === "reported_recent_overlay"
    ? `Historical model baseline before overlay; sources: ${row.fatality_sources || 'recent fatality source'}`
    : (useContagion ? "Baseline before spillover adjustment" : "Model baseline");
  
  document.getElementById("live-warning-value").textContent = row.live_warning_risk_score == null ? "Insufficient Data" : Number(row.live_warning_risk_score).toFixed(1);
  document.getElementById("narrative-summary-text").textContent = buildVisibleSummary(row);
  document.getElementById("narrative-text").textContent = row.narrative || "Analyzing conflict risk for this country...";
  const attackerName = row.most_likely_attacker || 'No clear dominant attacker';
  const attackerConfidence = numeric(row.attacker_confidence);
  const attackerConfidenceText = attackerConfidence > 0 ? ` (${Math.round(attackerConfidence * 100)}%)` : "";
  document.getElementById("attacker-explanation-text").textContent =
    `Most likely attacker: ${attackerName}${attackerConfidenceText}. Data strength: ${row.attacker_data_strength || 'insufficient'}. ${row.attacker_explanation || ''} ${row.attacker_non_selection_explanation || ''}`;
  document.getElementById("spillover-explanation-text").textContent =
    `Spillover increase: ${(row.spillover_risk_increase || 0).toFixed(1)} risk points. ${row.spillover_explanation || ''}`;
  document.getElementById("country-context-text").textContent =
    `Country context: ${row.country_context_summary || row.historical_conflict_pattern || 'No country-specific context summary available.'}`;
  document.getElementById("confidence-text").textContent =
    `Confidence: ${row.prediction_confidence_label || 'Unknown'}. ${row.prediction_confidence_explanation || ''}`;
  document.getElementById("validation-note-text").textContent =
    row.validation_note || '';
  document.getElementById("news-summary-text").textContent =
    `Recent analytical news signal: ${row.news_signal_summary || 'No conflict-relevant recent article summary available.'}`;
  document.getElementById("open-country-insight")?.setAttribute("href", insightUrl);
  document.getElementById("map-open-country-insight")?.setAttribute("href", insightUrl);
  renderMapSummary(row);
  renderRiskDrivers(row);
  renderArticleList(row.articles);
}

function bindEvents() {
  yearButtonsContainer.addEventListener("click", (event) => {
    const button = event.target.closest(".year-button");
    if (!button) return;
    const year = Number(button.dataset.year);
    if (selectedYears.includes(year)) {
      if (selectedYears.length > 1) {
        selectedYears = selectedYears.filter((item) => item !== year);
      }
    } else {
      selectedYears = [...selectedYears, year].sort((a, b) => a - b);
    }
    selectedYear = Math.max(...selectedYears);
    refreshAll();
  });

  fullHorizonButton.addEventListener("click", () => {
    selectedYears = forecastYears();
    selectedYear = Math.max(...selectedYears);
    refreshAll();
  });

  contagionCheckbox.addEventListener("change", () => {
    useContagion = contagionCheckbox.checked;
    refreshAll();
  });

  weakSpilloverCheckbox?.addEventListener("change", () => {
    showWeakSpillovers = weakSpilloverCheckbox.checked;
    renderSpillover();
  });

  countrySearch.addEventListener("input", (e) => {
    const searchTerm = e.target.value.trim().toLowerCase();
    if (!searchTerm) return;
    const yearRows = rowsForSelection();
    const exact = yearRows.find((row) => row.country.toLowerCase() === searchTerm);
    const matches = exact ? [exact] : yearRows.filter((row) => row.country.toLowerCase().includes(searchTerm));
    
    if (matches.length > 0) {
      selectedCountry = matches[0].country;
      renderDetail();
      renderAttackPredictions();
      renderSpillover();
      renderMDGImpact();
      renderTimeline();
      renderTopRiskCountries();
    }
  });
}

function refreshAll() {
  const selectedRows = rowsForSelection().sort((a, b) => (
    selectedRisk(b) - selectedRisk(a)
  ));
  if (!selectedRows.some((row) => row.country === selectedCountry)) {
    selectedCountry = selectedRows[0]?.country ?? selectedCountry;
  }
  updateControls();
  renderMap();
  renderDetail();
  renderAttackPredictions();
  renderSpillover();
  renderMDGImpact();
  renderTimeline();
  renderTopRiskCountries();
}

function renderYearButtons() {
  const years = forecastYears();
  yearButtonsContainer.innerHTML = years.map((year) => (
    `<button class="horizon-button year-button" type="button" data-year="${year}">${year}</button>`
  )).join("");
}

async function boot() {
  try {
    const results = await Promise.all([
      loadJson(`${DATA_BASE}/country_year.json`),
      loadJson(`${DATA_BASE}/metadata.json`),
      loadJson(`${DATA_BASE}/country_attack_predictions.json`),
      loadJson(`${DATA_BASE}/country_contagion_effects.json`),
    ]);
    
    dashboardRows = results[0] || [];
    metadata = results[1] || { years: [], countries: [], selected_model: "Enhanced v3" };
    attackPredictions = results[2] || {};
    contagionData = results[3] || {};
    
  } catch (error) {
    console.error('Data load error:', error);
    document.body.innerHTML = `
      <pre style="padding:24px;font-family:IBM Plex Sans,sans-serif;">
Failed to load dashboard data.
${error.message}

Make sure to:
1. Run: jupyter notebook 7_regional_contagion_analysis.ipynb
2. Run: jupyter notebook 5_viz.ipynb
3. Serve project root with: python3 -m http.server 8000
      </pre>`;
    return;
  }

  if (dashboardRows.length === 0) {
    document.body.innerHTML = `
      <pre style="padding:24px;font-family:IBM Plex Sans,sans-serif;">
No dashboard data found.

Run these notebooks first:
1. jupyter notebook 2b_enhanced_feature_engineering.ipynb
2. jupyter notebook 3b_regime_switching_forecast.ipynb
3. jupyter notebook 7_regional_contagion_analysis.ipynb
4. jupyter notebook 5_viz.ipynb
      </pre>`;
    return;
  }

  renderYearButtons();
  renderCountryOptions();
  selectedYears = [forecastYears()[0] ?? Math.min(...metadata.years)];
  selectedYear = selectedYears[0];
  const yearRows = rowsForSelection().sort((a, b) => (
    selectedRisk(b) - selectedRisk(a)
  ));
  selectedCountry = yearRows[0]?.country ?? metadata.countries[0];
  
  bindEvents();
  renderAnalyticsHighlights();
  refreshAll();
}

boot();
