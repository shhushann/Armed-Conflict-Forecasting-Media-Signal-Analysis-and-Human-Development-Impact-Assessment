const DATA_BASE = "../data/dashboard";
const SPILLOVER_DISPLAY_THRESHOLD = 1.0;

let dashboardRows = [];
let metadata = { years: [], countries: [] };
let contagionData = {};
let attackPredictions = {};
let dataQuality = {};
let currentCountry = "";
let currentYear = 2026;
let activeTab = "overview";

const MDG_LABELS = {
  mdg1: "Poverty and Hunger",
  mdg2: "Education",
  mdg3: "Gender Equality",
  mdg4: "Child Survival",
  mdg5: "Maternal Health",
  mdg6: "Disease Burden",
  mdg7: "Environment",
  mdg8: "Global Partnership",
};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  }[char]));
}

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`Failed to load ${path}`);
  }
  return response.json();
}

function numeric(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function fmt(value, digits = 1) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "-";
  return parsed.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function forecastYears() {
  const years = (metadata.years || []).filter((year) => year >= 2026);
  return years.length ? years : Array.from(new Set(dashboardRows.map((row) => row.year))).sort((a, b) => a - b);
}

function countries() {
  return Array.from(new Set(dashboardRows.map((row) => row.country))).sort();
}

function rowsForCountry(country = currentCountry) {
  return dashboardRows.filter((row) => row.country === country).sort((a, b) => a.year - b.year);
}

function rowForSelection() {
  const exact = dashboardRows.find((row) => row.country === currentCountry && row.year === currentYear);
  if (exact) return exact;
  const countryRows = rowsForCountry(currentCountry);
  return countryRows.find((row) => row.year >= 2026) || countryRows[0] || dashboardRows[0];
}

function riskValue(row) {
  return numeric(row?.adjusted_risk_score, numeric(row?.risk_score));
}

function displayDeathValue(row) {
  if (!row) return 0;
  if (row.death_data_status === "reported_recent_overlay" && row.display_deaths != null) {
    return numeric(row.display_deaths);
  }
  if (row.adjusted_predicted_deaths != null) {
    return numeric(row.adjusted_predicted_deaths);
  }
  if (row.display_deaths != null) {
    return numeric(row.display_deaths);
  }
  return numeric(row.predicted_deaths);
}

function confidencePct(value) {
  const parsed = numeric(value, NaN);
  return Number.isFinite(parsed) ? `${Math.round(parsed * 100)}%` : "-";
}

function insightUrl(country = currentCountry, year = currentYear) {
  const params = new URLSearchParams({ country, year: String(year) });
  return `./country.html?${params.toString()}`;
}

function setFromQuery() {
  const params = new URLSearchParams(window.location.search);
  const requestedCountry = params.get("country");
  const requestedYear = Number(params.get("year"));
  const availableYears = forecastYears();
  const defaultYear = availableYears.includes(2026) ? 2026 : availableYears[0];

  if (requestedCountry && countries().includes(requestedCountry)) {
    currentCountry = requestedCountry;
  }

  if (Number.isFinite(requestedYear) && availableYears.includes(requestedYear)) {
    currentYear = requestedYear;
  } else {
    currentYear = defaultYear;
  }

  if (!currentCountry) {
    const defaultRows = dashboardRows
      .filter((row) => row.year === currentYear)
      .sort((a, b) => riskValue(b) - riskValue(a));
    currentCountry = defaultRows[0]?.country || countries()[0];
  }
}

function syncSelectors() {
  const countrySelect = document.getElementById("country-select");
  const yearSelect = document.getElementById("year-select");
  countrySelect.innerHTML = countries()
    .map((country) => `<option value="${escapeHtml(country)}">${escapeHtml(country)}</option>`)
    .join("");
  yearSelect.innerHTML = forecastYears()
    .map((year) => `<option value="${year}">${year}</option>`)
    .join("");
  countrySelect.value = currentCountry;
  yearSelect.value = String(currentYear);
}

function updateUrl() {
  window.history.replaceState({}, "", insightUrl(currentCountry, currentYear));
}

function renderHero(row) {
  const attacker = row.most_likely_attacker || "No clear dominant attacker";
  document.getElementById("country-heading").textContent = `${row.country} ${row.year}`;
  document.getElementById("country-hero-copy").textContent =
    row.narrative || row.country_context_summary || "Country-specific forecast detail is available for the selected year.";
  document.getElementById("kpi-risk").textContent = riskValue(row).toFixed(1);
  document.getElementById("kpi-risk-note").textContent =
    `${fmt(numeric(row.risk_score))} baseline${row.spillover_risk_increase ? `, +${fmt(row.spillover_risk_increase)} spillover` : ""}`;
  document.getElementById("kpi-fatalities").textContent = fmt(displayDeathValue(row), 0);
  document.getElementById("kpi-fatality-note").textContent =
    row.death_data_status === "reported_recent_overlay"
      ? "Reported-fatality overlay is used in the dashboard view."
      : "Model-based fatality forecast for the selected year.";
  document.getElementById("kpi-attacker").textContent = attacker;
  document.getElementById("kpi-attacker-note").textContent =
    `${confidencePct(row.attacker_confidence)} confidence; ${row.attacker_data_strength || "unknown"} data strength`;
  document.getElementById("kpi-confidence").textContent = row.prediction_confidence_label || "Unknown";
  document.getElementById("kpi-confidence-note").textContent = row.prediction_confidence_explanation || "No confidence explanation available.";
  document.getElementById("dashboard-return-link").href = `./index_enhanced.html#dashboard`;
}

function renderOverview(row) {
  document.getElementById("overview-summary").textContent =
    row.narrative || "No generated narrative is available for this country-year.";
  document.getElementById("fatality-summary").textContent =
    `The dashboard uses ${fmt(displayDeathValue(row), 0)} fatalities for this country-year. ` +
    `The structural model baseline is ${fmt(numeric(row.model_predicted_deaths, row.predicted_deaths), 0)}. ` +
    `${row.fatality_notes || row.validation_note || ""}`;
  document.getElementById("context-summary").textContent =
    row.country_context_summary || row.historical_conflict_pattern || "No country-specific context summary is available.";

  const drivers = row.risk_drivers || [];
  document.getElementById("risk-driver-list").innerHTML = drivers.length
    ? drivers.map((driver) => `
      <div class="driver-row">
        <header>
          <strong>${escapeHtml(driver.label || "Risk driver")}</strong>
          <span>${fmt(driver.score)} pts</span>
        </header>
        <div class="driver-bar"><span style="width:${Math.max(4, Math.min(100, numeric(driver.score) * 6))}%"></span></div>
        <p>${escapeHtml(driver.explanation || "")}</p>
      </div>
    `).join("")
    : '<p class="empty-state">No risk driver breakdown is available.</p>';
}

function renderRiskTrajectory() {
  const rows = rowsForCountry();
  if (!rows.length || !document.getElementById("tab-overview").classList.contains("active")) return;

  const trace = {
    type: "scatter",
    mode: "lines+markers",
    x: rows.map((row) => row.year),
    y: rows.map((row) => riskValue(row)),
    line: { color: "#f4f4f4", width: 3 },
    marker: { color: "#c8c8c8", size: 8 },
    hovertemplate: "Year %{x}<br>Risk %{y:.1f}<extra></extra>",
    name: "Risk score",
  };
  const selected = {
    type: "scatter",
    mode: "markers",
    x: [currentYear],
    y: [riskValue(rowForSelection())],
    marker: { color: "#ffffff", size: 14, line: { color: "#111111", width: 2 } },
    hovertemplate: "Selected year %{x}<br>Risk %{y:.1f}<extra></extra>",
    name: "Selected year",
  };
  Plotly.newPlot("risk-trajectory-chart", [trace, selected], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#aab8c7" },
    margin: { l: 44, r: 12, t: 10, b: 36 },
    xaxis: { title: "Year", gridcolor: "rgba(226,232,240,0.08)" },
    yaxis: { title: "Risk score", range: [0, 100], gridcolor: "rgba(226,232,240,0.08)" },
    legend: { orientation: "h" },
  }, { displayModeBar: false, responsive: true });
}

function renderAttacker(row) {
  const attacker = row.most_likely_attacker || "No clear dominant attacker";
  const fallback = attackPredictions[row.country] || {};
  const candidates = row.attacker_candidates?.length ? row.attacker_candidates : (fallback.predicted_attackers || []);
  document.getElementById("attacker-summary").textContent =
    `Most likely attacker: ${attacker}. Confidence is ${confidencePct(row.attacker_confidence)} and data strength is ${row.attacker_data_strength || "unknown"}. ` +
    `${row.attacker_explanation || ""}`;

  document.getElementById("attacker-cards").innerHTML = candidates.length
    ? `<h2>Selected Attacker Candidates</h2><div class="scenario-grid">${candidates.map((candidate) => `
      <article class="scenario-card">
        <strong>${escapeHtml(candidate.country || "Unknown attacker")}</strong>
        <div class="scenario-values">
          <span>Confidence <b>${confidencePct(candidate.confidence)}</b></span>
          <span>Signals <b>${fmt(candidate.signal_count, 0)}</b></span>
          <span>Latest <b>${candidate.latest_signal_year || "-"}</b></span>
        </div>
        <p>${escapeHtml(candidate.why_this_attacker || candidate.explanation || "No explanation available.")}</p>
        <details class="expandable-card">
          <summary>Why others are excluded</summary>
          <p>${escapeHtml(candidate.why_others_not_selected || row.attacker_non_selection_explanation || "No alternative rival produced enough weighted signal.")}</p>
        </details>
      </article>
    `).join("")}</div>`
    : '<p class="empty-state">No attacker survived the historical signal, recency, and plausibility filters.</p>';

  const excluded = row.non_selected_attackers || fallback.non_selected_attackers || [];
  document.getElementById("excluded-attacker-list").innerHTML = excluded.length
    ? excluded.slice(0, 8).map((candidate) => `
      <li>
        <strong>${escapeHtml(candidate.country || "Unknown")}</strong>
        <p>${escapeHtml(candidate.reason || "Lower-ranked or insufficient evidence.")}</p>
        <small>Signals: ${fmt(candidate.signal_count, 0)} | Latest signal: ${candidate.latest_signal_year || "-"} | Type: ${escapeHtml(candidate.rejection_type || "not selected")}</small>
      </li>
    `).join("")
    : `<p class="empty-state">${escapeHtml(row.attacker_non_selection_explanation || "No lower-ranked attacker list is available for this country-year.")}</p>`;
}

function renderSpillovers(row) {
  document.getElementById("spillover-summary").textContent =
    `Selected-country spillover adjustment: +${fmt(row.spillover_risk_increase || 0)} risk points. ` +
    `${row.spillover_explanation || "No detailed spillover explanation is available."}`;

  const outgoing = (contagionData[row.country] || [])
    .filter((item) => numeric(item.year) === numeric(row.year))
    .filter((item) => numeric(item.spillover_risk_increase) >= SPILLOVER_DISPLAY_THRESHOLD)
    .sort((a, b) => numeric(b.spillover_risk_increase) - numeric(a.spillover_risk_increase));

  document.getElementById("spillover-cards").innerHTML = outgoing.length
    ? `<h2>Countries Receiving Spillover Pressure from ${escapeHtml(row.country)}</h2><div class="scenario-grid">${outgoing.map((item) => `
      <article class="scenario-card">
        <strong>${escapeHtml(item.neighbor)}</strong>
        <div class="scenario-values">
          <span>Base risk <b>${fmt(item.base_risk)}</b></span>
          <span>Increase <b>+${fmt(item.spillover_risk_increase)}</b></span>
          <span>Adjusted <b>${fmt(item.adjusted_risk)}</b></span>
        </div>
        <p>${escapeHtml(item.relationship || "Regional pressure")}</p>
        <details class="expandable-card">
          <summary>Evidence notes</summary>
          <p>${escapeHtml(item.explanation || "No detailed explanation available.")}</p>
          <p>Evidence strength: ${escapeHtml(item.evidence_strength || "Unknown")} | Channel: ${escapeHtml(item.primary_channel || "Unknown")}</p>
        </details>
      </article>
    `).join("")}</div>`
    : `<p class="empty-state">No moderate or strong outgoing spillover above +${SPILLOVER_DISPLAY_THRESHOLD.toFixed(1)} risk point is visible for ${escapeHtml(row.country)} in ${row.year}.</p>`;
}

function sortedMdgImpacts(row) {
  return Object.entries(row.mdg_impacts || {})
    .map(([key, impact]) => ({ key, ...impact, displayGoal: impact.goal || MDG_LABELS[key] || key }))
    .sort((a, b) => numeric(b.harm) - numeric(a.harm));
}

function renderMdg(row) {
  const impacts = sortedMdgImpacts(row);
  document.getElementById("mdg-summary").textContent =
    row.mdg_harm_description || "No strong MDG harm signal is visible from the projected conflict path.";

  document.getElementById("mdg-scenario-list").innerHTML = impacts.length
    ? `<div class="scenario-grid">${impacts.map((impact) => `
      <article class="scenario-card">
        <strong>${escapeHtml(impact.displayGoal)}</strong>
        <p>${escapeHtml(impact.indicator_label || impact.indicator || "Scenario indicator")}</p>
        <div class="scenario-values">
          <span>No war <b>${fmt(impact.display_no_war_value ?? impact.no_war_value)}</b></span>
          <span>War <b>${fmt(impact.display_war_value ?? impact.war_forecast_value)}</b></span>
          <span>Gap <b>${fmt(impact.display_difference ?? impact.harm)}</b></span>
        </div>
        <details class="expandable-card">
          <summary>Read scenario logic</summary>
          <p>${escapeHtml(impact.war_vs_no_war_summary || impact.explanation || "No scenario summary available.")}</p>
          <p>${escapeHtml(impact.why_affected || "")}</p>
        </details>
      </article>
    `).join("")}</div>`
    : '<p class="empty-state">No MDG impact rows are available for this country-year.</p>';
}

function renderMdgChart() {
  const row = rowForSelection();
  const impacts = sortedMdgImpacts(row).slice(0, 8);
  const chart = document.getElementById("mdg-impact-chart");
  if (!chart || !document.getElementById("tab-mdg").classList.contains("active")) return;
  if (!impacts.length) {
    chart.innerHTML = '<p class="empty-state">No MDG chart data is available.</p>';
    return;
  }
  Plotly.newPlot("mdg-impact-chart", [{
    type: "bar",
    orientation: "h",
    y: impacts.map((impact) => impact.displayGoal).reverse(),
    x: impacts.map((impact) => numeric(impact.harm)).reverse(),
    marker: { color: "#d8d8d8" },
    hovertemplate: "%{y}<br>Harm %{x:.2f}<extra></extra>",
  }], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#aab8c7" },
    margin: { l: 150, r: 20, t: 10, b: 36 },
    xaxis: { title: "Projected harm", gridcolor: "rgba(226,232,240,0.08)" },
    yaxis: { gridcolor: "rgba(226,232,240,0.04)" },
  }, { displayModeBar: false, responsive: true });
}

function splitSemicolon(value) {
  return String(value || "").split(";").map((item) => item.trim()).filter(Boolean);
}

function renderNews(row) {
  const articles = row.articles || [];
  document.getElementById("news-summary").textContent =
    row.news_signal_summary || "No recent conflict-relevant GDELT article bundle was available for this country in the current snapshot.";

  const sources = splitSemicolon(row.fatality_source_urls).map((url, index) => ({
    url,
    label: splitSemicolon(row.fatality_sources)[index] || url,
  }));
  const sourceHtml = sources.map((source) => `
    <article class="source-card">
      <a class="article-link" href="${escapeHtml(source.url)}" target="_blank" rel="noreferrer">${escapeHtml(source.label)}</a>
      <p>${escapeHtml(row.fatality_notes || "Verified fatality or casualty source used by the dashboard overlay.")}</p>
    </article>
  `).join("");

  const articleHtml = articles.slice(0, 10).map((article) => `
    <article class="source-card">
      <a class="article-link" href="${escapeHtml(article.url)}" target="_blank" rel="noreferrer">${escapeHtml(article.host || article.url)}</a>
      <p>${escapeHtml(article.category || "conflict")} | Conflict events: ${fmt(article.conflict_events, 0)} | Intensity: ${fmt(article.conflict_intensity)} | Last seen: ${escapeHtml(article.last_event_date || "Unknown")}</p>
    </article>
  `).join("");

  document.getElementById("news-list").innerHTML =
    `${sourceHtml}${articleHtml}` || '<p class="empty-state">No recent articles or verified fatality sources are listed for this country-year.</p>';
}

function renderMethodology(row) {
  document.getElementById("quality-notes").innerHTML = [
    `<li><strong>Prediction confidence:</strong><p>${escapeHtml(row.prediction_confidence_label || "Unknown")}. ${escapeHtml(row.prediction_confidence_explanation || "")}</p></li>`,
    `<li><strong>Validation note:</strong><p>${escapeHtml(row.validation_note || "No validation note is available for this row.")}</p></li>`,
    `<li><strong>Data status:</strong><p>MDG data status: ${escapeHtml(row.mdg_data_status || "unknown")}. Death data status: ${escapeHtml(row.death_data_status || "unknown")}.</p></li>`,
  ].join("");

  document.getElementById("methodology-notes").innerHTML = [
    `<li><strong>Forecast model:</strong><p>${escapeHtml(row.model || metadata.selected_model || "Unknown model")} with dashboard explanation layer ${escapeHtml(metadata.dashboard_version || "")}.</p></li>`,
    `<li><strong>Root issue source:</strong><p>${escapeHtml(row.root_issue_source || "No root issue source listed.")}</p><p>${escapeHtml(row.root_issue_summary || "")}</p></li>`,
    `<li><strong>Data quality warnings:</strong><p>${escapeHtml((dataQuality.warnings || []).join(" ") || "No dashboard-level warning is listed.")}</p></li>`,
  ].join("");

  const sourceYears = Object.entries(row.mdg_source_years || {});
  document.getElementById("mdg-source-notes").innerHTML = sourceYears.length
    ? sourceYears.map(([indicator, year]) => `
      <li><strong>${escapeHtml(indicator.replaceAll("_", " "))}</strong><p>Nearest available source year: ${escapeHtml(year)}</p></li>
    `).join("")
    : '<p class="empty-state">No MDG source-year metadata is available.</p>';
}

function renderAll({ replaceUrl = false } = {}) {
  const row = rowForSelection();
  if (!row) return;
  currentCountry = row.country;
  currentYear = row.year;
  syncSelectors();
  renderHero(row);
  renderOverview(row);
  renderAttacker(row);
  renderSpillovers(row);
  renderMdg(row);
  renderNews(row);
  renderMethodology(row);
  renderRiskTrajectory();
  renderMdgChart();
  if (replaceUrl) updateUrl();
}

function activateTab(tab) {
  activeTab = tab;
  document.querySelectorAll(".tab-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tab}`);
  });
  if (tab === "overview") renderRiskTrajectory();
  if (tab === "mdg") renderMdgChart();
  setTimeout(() => {
    window.dispatchEvent(new Event("resize"));
  }, 0);
}

function bindEvents() {
  document.getElementById("country-select").addEventListener("change", (event) => {
    currentCountry = event.target.value;
    const countryYears = rowsForCountry().map((row) => row.year);
    if (!countryYears.includes(currentYear)) {
      currentYear = countryYears.find((year) => year >= 2026) || countryYears[0];
    }
    renderAll({ replaceUrl: true });
  });

  document.getElementById("year-select").addEventListener("change", (event) => {
    currentYear = Number(event.target.value);
    renderAll({ replaceUrl: true });
  });

  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => activateTab(button.dataset.tab));
  });
}

async function boot() {
  try {
    const [rows, meta, contagion, attackers, quality] = await Promise.all([
      loadJson(`${DATA_BASE}/country_year.json`),
      loadJson(`${DATA_BASE}/metadata.json`),
      loadJson(`${DATA_BASE}/country_contagion_effects.json`),
      loadJson(`${DATA_BASE}/country_attack_predictions.json`),
      loadJson(`${DATA_BASE}/data_quality_report.json`),
    ]);
    dashboardRows = rows || [];
    metadata = meta || metadata;
    contagionData = contagion || {};
    attackPredictions = attackers || {};
    dataQuality = quality || {};
    setFromQuery();
    syncSelectors();
    bindEvents();
    renderAll({ replaceUrl: true });
  } catch (error) {
    document.body.innerHTML = `<pre style="padding:24px;color:white;background:#0b1118;min-height:100vh">Failed to load country insight data: ${escapeHtml(error.message)}</pre>`;
  }
}

boot();
