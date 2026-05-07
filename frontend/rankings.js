const RANKINGS_BASE = "../data/dashboard";

let rankings = {};
let activeYear = "2026";

function fmtNumber(value, digits = 1) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "0";
  return parsed.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function renderYearButtons() {
  const container = document.getElementById("ranking-year-buttons");
  const years = Object.keys(rankings).filter((year) => Number(year) >= 2026 && Number(year) <= 2031);
  activeYear = years.includes(activeYear) ? activeYear : years[0];
  container.innerHTML = years.map((year) => (
    `<button class="horizon-button ${year === activeYear ? "active" : ""}" data-year="${year}" type="button">${year}</button>`
  )).join("");
  container.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      activeYear = button.dataset.year;
      renderYearButtons();
      renderRankings();
    });
  });
}

function rowHtml(row, index) {
  const attacker = row.most_likely_attacker && row.most_likely_attacker !== "No clear dominant attacker"
    ? `${row.most_likely_attacker}${row.attacker_confidence ? ` (${Math.round(row.attacker_confidence * 100)}%)` : ""}`
    : "No clear dominant attacker";
  const countryUrl = `./country.html?country=${encodeURIComponent(row.country)}&year=${encodeURIComponent(activeYear)}`;
  return `
    <tr>
      <td>${index + 1}</td>
      <td><a href="${countryUrl}">${row.country}</a></td>
      <td>${fmtNumber(row.risk_score)}</td>
      <td>${fmtNumber(row.fatalities, 0)}</td>
      <td>${attacker}</td>
      <td>${fmtNumber(row.spillover_risk_increase || 0)}</td>
    </tr>
  `;
}

function renderRankings() {
  const yearData = rankings[activeYear] || { most_dangerous: [], safest: [] };
  document.getElementById("dangerous-ranking-body").innerHTML =
    yearData.most_dangerous.map(rowHtml).join("") || '<tr><td colspan="6">No rankings available.</td></tr>';
  document.getElementById("safest-ranking-body").innerHTML =
    yearData.safest.map(rowHtml).join("") || '<tr><td colspan="6">No rankings available.</td></tr>';
}

async function boot() {
  const response = await fetch(`${RANKINGS_BASE}/risk_rankings.json`);
  rankings = await response.json();
  renderYearButtons();
  renderRankings();
}

boot().catch((error) => {
  document.body.innerHTML = `<pre style="padding:24px">Failed to load rankings: ${error.message}</pre>`;
});
