const DATA_BASE = "../data/dashboard";

let dashboardRows = [];
let metadata = { years: [], countries: [], selected_model: "-" };
let selectedYear = null;
let selectedCountry = null;

const yearSlider = document.getElementById("year-slider");
const yearLabel = document.getElementById("selected-year-label");
const modelLabel = document.getElementById("selected-model");
const countryCountLabel = document.getElementById("country-count");
const countrySelect = document.getElementById("country-select");

async function loadJson(path) {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`Failed to load ${path}`);
  }
  return response.json();
}

function rowsForYear(year) {
  return dashboardRows.filter((row) => row.year === year);
}

function rowsForCountry(country) {
  return dashboardRows.filter((row) => row.country === country).sort((a, b) => a.year - b.year);
}

function updateControls() {
  yearSlider.min = 0;
  yearSlider.max = Math.max(metadata.years.length - 1, 0);
  yearSlider.value = metadata.years.indexOf(selectedYear);
  yearLabel.textContent = String(selectedYear ?? "-");
  modelLabel.textContent = metadata.selected_model ?? "-";
  countryCountLabel.textContent = String(rowsForYear(selectedYear).length);

  countrySelect.innerHTML = "";
  for (const country of metadata.countries) {
    const option = document.createElement("option");
    option.value = country;
    option.textContent = country;
    option.selected = country === selectedCountry;
    countrySelect.appendChild(option);
  }
}

function renderMap() {
  const yearRows = rowsForYear(selectedYear).filter((row) => row.iso3_code);
  const choropleth = {
    type: "choropleth",
    locations: yearRows.map((row) => row.iso3_code),
    z: yearRows.map((row) => row.risk_score),
    text: yearRows.map((row) => row.country),
    customdata: yearRows.map((row) => row.country),
    colorscale: [
      [0, "#f3d9c8"],
      [0.35, "#e7b07a"],
      [0.7, "#cf6b2b"],
      [1, "#7f1d1d"],
    ],
    marker: { line: { color: "rgba(255,255,255,0.4)", width: 0.4 } },
    colorbar: { title: "Risk" },
    zmin: 0,
    zmax: 100,
    hovertemplate: "<b>%{text}</b><br>Risk score: %{z:.1f}<extra></extra>",
  };

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 0, r: 0, t: 10, b: 0 },
    geo: {
      projection: { type: "natural earth" },
      showframe: false,
      showcoastlines: false,
      bgcolor: "rgba(0,0,0,0)",
      landcolor: "#f8f4eb",
    },
  };

  Plotly.newPlot("world-map", [choropleth], layout, { displayModeBar: false, responsive: true });
  document.getElementById("world-map").on("plotly_click", (event) => {
    const point = event.points?.[0];
    if (!point) {
      return;
    }
    selectedCountry = point.customdata;
    updateControls();
    renderDetail();
    renderTimeline();
  });
}

function renderTimeline() {
  const countryRows = rowsForCountry(selectedCountry);
  const trace = {
    type: "scatter",
    mode: "lines+markers",
    x: countryRows.map((row) => row.year),
    y: countryRows.map((row) => row.risk_score),
    line: { color: "#8f2d17", width: 3 },
    marker: { size: 8, color: "#cf6b2b" },
    hovertemplate: "Year %{x}<br>Risk %{y:.1f}<extra></extra>",
  };

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 40, r: 12, t: 14, b: 34 },
    xaxis: { title: "Year", gridcolor: "rgba(31,41,51,0.08)" },
    yaxis: { title: "Risk score", range: [0, 100], gridcolor: "rgba(31,41,51,0.08)" },
  };

  Plotly.newPlot("timeline-chart", [trace], layout, { displayModeBar: false, responsive: true });
}

function renderGoalList(goals) {
  const list = document.getElementById("mdg-list");
  list.innerHTML = "";
  if (!goals || goals.length === 0) {
    list.innerHTML = "<li>No strong MDG harm signal is available for this country-year.</li>";
    return;
  }
  for (const goal of goals) {
    const item = document.createElement("li");
    item.innerHTML = `
      <span class="goal-pill">${goal.goal}</span>
      <div>Projected harm score: ${Number(goal.harm).toFixed(2)}</div>
    `;
    list.appendChild(item);
  }
}

function renderArticleList(articles) {
  const list = document.getElementById("article-list");
  list.innerHTML = "";
  if (!articles || articles.length === 0) {
    list.innerHTML = "<li>No recent article links are available for this country.</li>";
    return;
  }
  for (const article of articles) {
    const item = document.createElement("li");
    item.innerHTML = `
      <a class="article-link" href="${article.url}" target="_blank" rel="noreferrer">${article.host}</a>
      <span class="article-meta">Mentions: ${article.mentions} | Articles: ${article.articles} | Last seen: ${article.last_event_date}</span>
    `;
    list.appendChild(item);
  }
}

function renderDetail() {
  const row = rowsForYear(selectedYear).find((item) => item.country === selectedCountry);
  if (!row) {
    return;
  }

  document.getElementById("country-title").textContent = row.country;
  document.getElementById("country-subtitle").textContent = `Forecast year ${row.year}`;
  document.getElementById("risk-score-value").textContent = row.risk_score.toFixed(1);
  document.getElementById("predicted-deaths-value").textContent = Math.round(row.predicted_deaths).toLocaleString();
  document.getElementById("live-warning-value").textContent = row.live_warning_risk_score == null ? "n/a" : Number(row.live_warning_risk_score).toFixed(1);
  document.getElementById("article-count-value").textContent = row.article_count || 0;
  document.getElementById("narrative-text").textContent = row.narrative;
  document.getElementById("mdg-harm-description").textContent = row.mdg_harm_description || "No MDG harm description available.";
  renderGoalList(row.top_goals);
  renderArticleList(row.articles);
}

function bindEvents() {
  yearSlider.addEventListener("input", () => {
    const index = Number(yearSlider.value);
    selectedYear = metadata.years[index];
    const yearRows = rowsForYear(selectedYear).sort((a, b) => b.risk_score - a.risk_score);
    if (!yearRows.some((row) => row.country === selectedCountry)) {
      selectedCountry = yearRows[0]?.country ?? selectedCountry;
    }
    updateControls();
    renderMap();
    renderDetail();
    renderTimeline();
  });

  countrySelect.addEventListener("change", () => {
    selectedCountry = countrySelect.value;
    renderDetail();
    renderTimeline();
  });
}

async function boot() {
  try {
    [dashboardRows, metadata] = await Promise.all([
      loadJson(`${DATA_BASE}/country_year.json`),
      loadJson(`${DATA_BASE}/metadata.json`),
    ]);
  } catch (error) {
    document.body.innerHTML = `<pre style="padding:24px;font-family:IBM Plex Sans,sans-serif;">Failed to load dashboard data.\n${error.message}\n\nRun the pipeline first and serve the project root with a local web server.</pre>`;
    return;
  }

  selectedYear = metadata.years[0];
  selectedCountry = rowsForYear(selectedYear).sort((a, b) => b.risk_score - a.risk_score)[0]?.country ?? metadata.countries[0];
  updateControls();
  bindEvents();
  renderMap();
  renderDetail();
  renderTimeline();
}

boot();
