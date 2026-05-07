# Armed Conflict Forecasting, Media Signal Analysis, and Human Development Impact Assessment

## Abstract

This project develops an interpretable country-level armed conflict forecasting system that combines historical conflict structure, recent media-event signals, contextual fragility features, and broader human-development indicators. The system is designed not only to estimate where conflict risk is likely to intensify, but also to explain what that risk implies for human development. The implemented pipeline integrates UCDP historical conflict data, GDELT recent event and tone signals, governance and humanitarian context, climate stress indicators, MDG proxies, and a newly added broader development panel covering HDI, schooling, life expectancy, income, inequality, and unemployment. The current operational forecasting model is a staged boosting architecture that performs strongly as a classifier of conflict risk states while remaining weaker on exact annual fatality magnitude, which is the hardest target in the system.

The analytical layer now extends beyond MDGs into a broader development framework. In the current historical panel, conflict pressure is negatively associated with Human Development Index (`r = -0.166`), GDP per capita (`r = -0.208`), GNI per capita in PPP terms (`r = -0.247`), expected years of schooling (`r = -0.197`), and mean years of schooling (`r = -0.220`), while it is positively associated with gender inequality (`r = 0.192`), HDI loss due to inequality (`r = 0.154`), and the human-development inequality coefficient (`r = 0.156`). Region and income-group summaries show that recent conflict burden is concentrated in the Middle East and North Africa, Sub-Saharan Africa, and low-income settings. A guarded broader-development counterfactual module shows the largest long-run harms in war-affected countries such as Libya, Syria, Ukraine, and Burkina Faso, especially in income, schooling, life expectancy, and HDI. The project therefore contributes a system that combines forecasting with development interpretation and explanation, rather than treating war prediction as a purely military or event-counting exercise.

## 1. Introduction

Armed conflict is typically measured in deaths, offensives, and territorial contests, but those measures capture only one layer of the phenomenon. Conflict also changes schooling attainment, healthcare access, life expectancy, gender inequality, economic opportunity, displacement pressure, and institutional fragility. A system that predicts only future fatalities is therefore analytically incomplete if the intended use is policy analysis, humanitarian planning, or strategic risk assessment.

This project addresses that gap by linking conflict forecasting to human-development interpretation. The system forecasts future conflict risk and then translates those forecasts into substantive impact pathways through MDG and broader development indicators. In this repository, the closest implemented analogue to a “sentiment” layer is the GDELT event and tone stream: conflict-event counts, event-root categories, article volume, mention volume, and average tone. These signals are not treated as ground truth; they are treated as a high-frequency context layer that complements the slower UCDP structural panel.

The project is organized around four research questions. First, what predicts conflict escalation at the country-year level? Second, who is the most plausible attacker when directional conflict logic is considered? Third, how does conflict propagate to connected countries? Fourth, what are the short-run and longer-run development consequences of conflict exposure? The broader-development extension implemented in this phase strengthens the fourth question by moving beyond MDG proxies into HDI, schooling, life expectancy, income, unemployment, and inequality.

## 2. Data Collection

The system is built on a layered data architecture in which each source serves a distinct role. UCDP provides the historical conflict skeleton, GDELT provides recent event and tone signals, World Bank and UNDP provide development context, and supplemental context builders provide governance, humanitarian, and climate indicators.

The structural conflict layer is drawn from UCDP files already used elsewhere in the project: `organizedviolencecy_v25_1.csv`, `yearly_conflict_data_1946-2024.csv`, `BattleDeaths_v25_1.csv`, and `ucdp_issues_dataset_dyadissueyear_232.csv`. These sources support country-year fatalities, conflict intensity, conflict type, incompatibility, battle-death directionality, and issue-level context.

The media-event layer is built from GDELT. Recent GDELT event snapshots are used for live warning, country-level article selection, event categorization, and narrative interpretation. When historical annual coverage is available, the same source also contributes aggregated structural media features.

The broader-development layer is newly expanded in this phase. A new builder, [`build_development_features.py`](/Users/user/Desktop/Capstone/war_impact/build_development_features.py), downloads official UNDP Human Development Report time-series data and World Bank development indicators, harmonizes them to the country-year panel, and writes [`development_indicators.csv`](/Users/user/Desktop/Capstone/data/development_indicators.csv). The current broader-development panel covers `6,936` country-year rows and includes:

| Indicator family | Examples | Source |
|---|---|---|
| Human development | HDI, inequality-adjusted HDI, HDI loss due to inequality | UNDP HDR |
| Health | Life expectancy at birth | UNDP HDR |
| Education | Expected years of schooling, mean years of schooling | UNDP HDR |
| Income | GNI per capita (PPP), GDP per capita (current USD), GDP per capita growth | UNDP HDR, World Bank |
| Inequality | Gender Inequality Index, human-development inequality coefficient, Gini index | UNDP HDR, World Bank |
| Labour market | Total unemployment rate | World Bank |

Coverage is materially better than the earlier MDG-only layer. HDI currently covers `5,715` country-year rows across `179` countries, life expectancy covers `6,252` rows across `181` countries, expected years of schooling covers `6,038` rows across `181` countries, GDP per capita covers `6,332` rows across `181` countries, and unemployment covers `5,654` rows across `168` countries. The sparsest broader-development series is Gini, which still covers `2,840` rows across `161` countries and remains analytically usable but thinner than the others.

The project also retains the previously built context layer in [`context_features.csv`](/Users/user/Desktop/Capstone/data/context_features.csv). These variables provide governance, humanitarian, and climate stress measures that help explain why some countries remain conflict-prone even when recent deaths are low.

## 3. Data Cleaning and Preprocessing

The preprocessing layer solves three recurring problems: country-name inconsistency, mixed temporal resolution, and uneven indicator coverage. Country names are normalized centrally so that UCDP, World Bank, UNDP, and GDELT records can be merged into a consistent country-year panel. The broader-development builder uses an ISO3 lookup and retains World Bank region and income groups together with UNDP HDI-group metadata to support grouped analytics later in the pipeline.

Temporal harmonization is explicit. The main structural panel is annual, which is appropriate for long-run conflict and development interpretation. GDELT is available at much finer resolution, but when it enters the structural model it is aggregated upward. The consequence of this design is that the system is good at structural trend analysis and weaker at seasonal analysis; the advanced analytics module therefore reports structural long-run trends rather than short-run seasonal cycles.

Missing-value handling is conservative. Structural absence variables can be zero-filled after merge when zero genuinely means “no observed event”. Development indicators are not treated that way, because zero would be analytically misleading for quantities such as HDI or life expectancy. Instead, broader development indicators remain missing unless a limited forward-fill is justified. The new development builder uses a within-country forward fill with a limit of one year and marks those cases using a `dev_forward_filled_flag`, which makes the interpolation auditable rather than silent.

The current unified dataset, [`conflict_unified.csv`](/Users/user/Desktop/Capstone/data/conflict_unified.csv), contains `6,936` country-year rows and `136` columns. The engineered modeling frame, [`conflict_features.csv`](/Users/user/Desktop/Capstone/data/conflict_features.csv), contains the same `6,936` rows and `493` columns after feature engineering and recursive forecasting support variables are added.

## 4. Methodology

The forecasting system uses a staged boosting architecture as its operational annual model. The model is not a single unstructured regressor. It first estimates conflict-state probabilities such as any-conflict presence, armed-conflict presence, and high-intensity conflict, and then uses those probabilities together with structural features to estimate fatality magnitude. This design improves interpretability because it separates “is conflict likely?” from “if conflict occurs, how severe might it be?”

The current boosting model is trained on `120` forecast features after recursive feature selection and tuning. It is evaluated using both regression and classification metrics. In the latest run, it achieves `MAE = 920.64`, `RMSE = 8252.16`, `WAPE = 0.929`, `sMAPE = 1.590`, and `MASE = 11.697` on annual fatality magnitude. Those fatality metrics remain relatively weak, which is expected for a noisy annual deaths target. On the classification side, performance is much stronger: `conflict_auc = 0.962`, `armed_conflict_auc = 0.975`, and `high_intensity_auc = 0.934`. This confirms that the model is more reliable as a risk-state engine than as a precise annual-deaths forecaster.

Validation is multi-layered. Historical holdout evaluation is used for the annual structural model. Because official UCDP annual truth currently ends in 2024, a second layer of proxy validation compares 2025 forecast outputs against aggregated 2025 GDELT conflict-event intensity. In the latest proxy validation, the model reaches a Pearson correlation of `0.418` with logged 2025 conflict-event intensity, `0.445` with logged 2025 material-conflict events, and `0.496` with logged 2025 mass-violence events. These are not substitutes for finalized UCDP truth, but they provide a defensible interim reality check.

The broader impact layer uses guarded counterfactual logic. For each selected development indicator, a pre-war trend is estimated using only pre-war observations. The system then compares observed values with the estimated no-war counterfactual and records the difference as a harm delta. To avoid implausible extrapolation, the counterfactual module uses guardrails: it requires at least five pre-war observations, at least five conflict years, at least `1,000` cumulative conflict deaths, log scaling for income variables, and indicator-specific plausibility bounds. This makes the broader-development counterfactual output conservative by design.

## 5. Extended Analytics Layer

The new analytics module, [`advanced_analytics.py`](/Users/user/Desktop/Capstone/war_impact/advanced_analytics.py), extends the project from forecasting into structured comparative analysis. It reads the engineered panel and exports a dedicated analytics package to [`data/analytics/`](/Users/user/Desktop/Capstone/data/analytics). The current outputs are:

| Export | Purpose | Current size |
|---|---|---|
| `conflict_development_correlations.csv` | Pairwise conflict-development correlations | `182` rows |
| `regional_summary_recent.csv` | Recent regional averages | `7` rows |
| `income_group_summary_recent.csv` | Recent income-group averages | `5` rows |
| `global_trend_comparison.csv` | Global yearly structural trends | `36` rows |
| `regional_trend_comparison.csv` | Region-by-year trends | `252` rows |
| `income_group_trend_comparison.csv` | Income-group-by-year trends | `180` rows |
| `country_development_conflict_profiles.csv` | Country balance/resilience scores | `196` rows |
| `conflict_development_outliers.csv` | Conflict outliers relative to context and development | `6,936` rows |
| `media_conflict_anomalies.csv` | Tone anomalies relative to conflict history | `6,936` rows |
| `broader_development_counterfactual_detail.csv` | Indicator-level no-war vs observed series | `1,602` rows |
| `broader_development_counterfactual_summary.csv` | Country-indicator broader harm summaries | `33` rows after zero-effect filtering |

The analytics layer is deliberately descriptive rather than causally overclaimed. Correlations are treated as structured associations, not proof of causation. The system is trying to answer what patterns exist, where those patterns are strongest, and whether those patterns remain substantively plausible when compared across countries, regions, and income groups.

The strongest conflict-development associations in the current panel show a coherent pattern. Higher conflict burden is associated with worse gender inequality, higher inequality-based HDI loss, lower GDP per capita, lower GNI per capita, lower schooling attainment, and lower HDI. The sign and direction of these relationships are substantively consistent with expectations from the development and conflict literature.

The grouped summaries also produce a clear structural picture. The highest recent average conflict burden appears in the World Bank regions “Middle East, North Africa, Afghanistan & Pakistan” and “Sub-Saharan Africa”. By income group, conflict burden declines sharply with development level: low-income countries are substantially more conflict-exposed than high-income countries. These results strengthen the project’s claim that armed conflict is embedded in wider development asymmetries rather than being randomly distributed across the international system.

The country-profile layer synthesizes development resilience and conflict pressure into a single comparative balance score. In the latest export, the strongest recent balances are seen in San Marino, Liechtenstein, Andorra, Iceland, and Singapore, while the weakest balances are seen in DR Congo, Central African Republic, Syria, Sudan, Ethiopia, Afghanistan, South Sudan, Myanmar, Somalia, and Yemen. This output is not intended as a ranking of national virtue; it is a compact way to compare development resilience against sustained conflict pressure.

## 6. System Design and Architecture

The full system is a staged pipeline rather than a single script. The current main entry point, [`main.py`](/Users/user/Desktop/Capstone/war_impact/main.py), runs a ten-step workflow:

1. build context features  
2. build broader development indicators  
3. load and harmonize conflict data  
4. engineer modeling features  
5. train and compare forecast models  
6. forecast future MDG impacts  
7. run historical impact analysis  
8. run advanced analytics  
9. build plots and dashboard data  
10. generate final submission assets

At the data layer, the pipeline produces country-year tables such as [`development_indicators.csv`](/Users/user/Desktop/Capstone/data/development_indicators.csv), [`conflict_unified.csv`](/Users/user/Desktop/Capstone/data/conflict_unified.csv), and [`conflict_features.csv`](/Users/user/Desktop/Capstone/data/conflict_features.csv). At the modeling layer, it produces forecast tables, counterfactual impact tables, and proxy-validation outputs. At the analytics layer, it produces the comparative exports listed above. At the presentation layer, it writes JSON files consumed by the dashboard.

The architecture is deliberately modular. Development building is isolated from conflict loading; feature engineering is isolated from model training; analytics are isolated from the dashboard export. This matters because it keeps the system auditable. If a country’s development story changes after new data are ingested, the reason can be traced to a particular builder or module rather than buried inside an opaque monolith.

## 7. User Interface and Explainability

The frontend is designed as an analytical dashboard rather than a report page. The world map is the entry point, the country summary gives the short answer, and expandable sections hold deeper explanation. This prevents the interface from overwhelming the user with text while still exposing the reasoning layer when needed.

The broader-development work is now surfaced in two ways. First, per-country MDG and broader-impact interpretation remains available in the country-detail views and dashboard summaries. Second, the main dashboard now includes a compact “Broader Development Findings” panel that highlights the strongest conflict-development correlations, the highest-pressure regions, the weakest balance countries, and the largest beyond-MDG harms. This makes the new analytics layer visible to users without forcing them to inspect raw CSV files.

Interpretability remains central throughout the interface. Risk drivers are exposed, attacker predictions include structured reasoning, spillovers carry evidence strength, and the broader-development layer distinguishes clearly between observed war trajectories and no-war counterfactual baselines. The system therefore explains why it thinks a country is risky and what that risk means in human terms, rather than presenting unsupported scores.

## 8. Results

The current results can be divided into predictive performance, structural analytical findings, and broader development impacts.

The predictive results show a split outcome. Exact annual fatality magnitude is still hard to predict well, but conflict-state discrimination is strong. This suggests that the system is already useful as a risk triage and explanation tool even where fatality precision remains limited.

The structural analytical findings are clearer. Conflict burden is negatively associated with HDI, income, and schooling, and positively associated with gender inequality and inequality-related HDI loss. The strongest negative Pearson correlations with logged conflict deaths are:

| Development metric | Pearson correlation with `log_deaths_best` |
|---|---:|
| `dev_gni_per_capita_ppp` | `-0.247` |
| `dev_mean_years_schooling` | `-0.220` |
| `dev_gdp_per_capita_usd` | `-0.208` |
| `dev_expected_years_schooling` | `-0.197` |
| `dev_hdi` | `-0.166` |

The strongest positive associations are:

| Development metric | Pearson correlation with `log_deaths_best` |
|---|---:|
| `dev_gender_inequality_index` | `0.192` |
| `dev_inequality_coefficient` | `0.156` |
| `dev_hdi_loss_pct` | `0.154` |

Grouped results reinforce this pattern. The highest recent average conflict burden appears in the Middle East and North Africa / Afghanistan and Pakistan grouping, followed closely by Sub-Saharan Africa. By income, low-income countries are far more conflict-exposed than high-income countries and also record lower HDI and lower GDP per capita in the same summary tables.

The outlier tables add an important nuance. Some country-years experience much more conflict than their observed development profile would predict. In the current export, the strongest positive outliers include Israel 2023 and 2024, Yemen 2015, 2020, and 2021, Rwanda 1994, Ukraine 2022 and 2023, and Kuwait 1990. These cases are analytically useful because they show where standard structural covariates under-explain sharp violent shocks.

The broader-development counterfactual module provides the first implemented beyond-MDG impact view. After conservative filtering, the strongest measured harms appear in Libya, Syria, Ukraine, and Burkina Faso. The largest current harm deltas are concentrated in GNI per capita (PPP), GDP per capita, life expectancy, expected years of schooling, mean years of schooling, and HDI. For example, the latest summary shows large income and life-expectancy gaps in Libya and Syria, and substantial schooling and income harms in Ukraine. These results should be read as conservative counterfactual estimates rather than causal proof, but they are far more informative than a conflict forecast that ends with deaths alone.

## 9. Discussion

Several analytical choices clearly improved the project. Integrating broader development indicators made the development story more credible because the system no longer relies solely on MDG proxies. The new analytics module also forced the project to become more explicit about what it can and cannot infer. Correlation tables, grouped summaries, and outlier tables provide interpretable evidence that can be discussed openly, rather than leaving the reader with only model scores.

The most consistent pattern in the new analytics layer is that conflict burden clusters with development weakness. Lower income, lower schooling, lower HDI, and greater inequality are all associated with higher conflict burden. That does not justify claiming that any single one of those variables mechanically causes conflict. It does justify the more cautious statement that conflict is embedded in broader human-development fragility and that forecasting systems should treat development context as part of the explanatory problem rather than as an afterthought.

The broader-development counterfactual results are also informative, but they need disciplined interpretation. They work best in countries with sustained conflict exposure and enough pre-war observations to support a guarded trend estimate. That is why the current summary is intentionally narrow and conservative. It is better to produce a smaller set of defensible broader-impact cases than to generate inflated estimates for every country.

There are also limits that remain important. The panel is annual, so it captures structural change better than seasonal variation. GDELT is media-derived and therefore sensitive to reporting intensity and geopolitical salience. The spillover graph is much improved but still not a full dynamic bilateral contagion model. The broader-development layer is real and implemented, but it is still strongest on historical interpretation rather than on long-horizon direct forecasting of HDI or GDP trajectories.

## 10. Future Work

The next logical step is to turn the broader-development layer from an analytical overlay into a forecast branch of its own. The current system already explains how conflict relates to HDI, income, schooling, life expectancy, and inequality, and it already generates guarded no-war counterfactuals. The next stage should model forward trajectories for selected broader development indicators under alternative conflict scenarios.

A second priority is to enrich grouped analysis with explicit income-transition and HDI-group transition logic. The current pipeline already stores World Bank income groups and UNDP HDI groups, so the necessary metadata are present. What is missing is a dedicated transition model that asks how conflict exposure affects movement between development strata over time.

A third priority is to strengthen the high-frequency layer. The broader-development analytics now work well at the annual structural level, but the project would benefit from a parallel monthly or quarterly branch for live warning and trend-change detection. That would make it easier to connect short-run escalation signals with longer-run development consequences.

Finally, a stronger causal-design stage remains open. The current analytics are honest about being correlational and counterfactual-style rather than causally identified. If the research objective shifts toward stronger causal claims, the next stage should consider panel difference-in-differences, matched panel methods, or synthetic control designs for selected countries and indicators.

## 11. Conclusion

This project now does more than forecast armed conflict. It links conflict risk to a broader development framework and explains how conflict pressure is associated with HDI, schooling, life expectancy, income, inequality, and humanitarian stress. The new data builder and analytics module materially improve the analytical depth of the system and make the human-development interpretation more defensible.

The core empirical message is consistent across the current outputs. Conflict burden is higher where development resilience is weaker, and sustained conflict leaves measurable scars not only in deaths but also in education, health, and income. The project therefore supports a stronger final claim than it could before this extension: armed conflict forecasting is most useful when it is treated as a human-development problem as well as a security problem.

## 12. Reproducibility Note

The broader-development extension introduced in this phase is reproducible through the project package. The main commands are:

```bash
cd /Users/user/Desktop/Capstone
.venv/bin/python -m war_impact.build_development_features --data-dir data
.venv/bin/python -m war_impact.data_load
.venv/bin/python -m war_impact.feature_engineering
.venv/bin/python -m war_impact.advanced_analytics --data-dir data
.venv/bin/python -m war_impact.build_dashboard_data --data-dir data
```

plea
