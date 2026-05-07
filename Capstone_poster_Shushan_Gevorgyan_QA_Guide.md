# Poster Presentation and Q&A Guide

**Poster title:** Armed Conflict Forecasting, Media Signal Analysis, and Human Development Impact Assessment  
**Author:** Shushan Gevorgyan  
**Institution:** American University of Armenia, College of Science and Engineering  
**Supervisor:** Gagik Khalafyan  
**Presentation context:** Capstone / Data Science Project, May 2026

This document explains the poster and prepares answers for common and difficult questions. The goal is not to memorize every line. The goal is to understand the research story clearly enough to answer questions naturally.

## 1. Core Message

The project is a country-year conflict forecasting and interpretation system. It estimates future armed conflict risk, explains why a country is flagged, checks attacker plausibility, models spillover context, and connects conflict exposure to human-development and MDG-style outcomes.

The main contribution is that the project does not stop at a risk score. It asks:

- Where might conflict risk intensify?
- What signals drive that risk?
- Which attacker scenarios are plausible?
- How might instability affect connected countries?
- What does conflict risk mean for development outcomes such as HDI, schooling, income, health, and inequality?

## 2. Short Presentation Scripts

### 30-second version

My project builds an interpretable country-level conflict forecasting system. It combines UCDP conflict history, GDELT media-event signals, World Bank and UNDP development indicators, and engineered country-year features. The model performs strongest as a risk-state classifier, with AUC values from 0.934 to 0.975 across conflict tasks. The dashboard then explains risk through country narratives, attacker plausibility, spillover evidence, and projected human-development impacts. The main idea is to treat armed conflict forecasting as both a security problem and a development problem.

### 1-minute version

This capstone addresses a gap in conflict forecasting. Many systems either describe historical violence or output risk scores, but they do not always explain what the risk means for human development. I built a modular pipeline that harmonizes UCDP conflict data, GDELT event and tone signals, World Bank and UNDP indicators, and contextual features into a country-year panel. A staged boosting architecture predicts any conflict, armed conflict, high-intensity conflict, and expected fatality magnitude. Classification performance is strong, with AUC values of 0.962, 0.975, and 0.934, while exact fatality prediction remains much harder. The dashboard translates model output into maps, rankings, attacker plausibility, spillover logic, recent signals, and development-impact estimates. The conclusion is that the system is useful as a decision-support and risk-monitoring tool, not as a deterministic prediction engine.

### 3-minute poster walkthrough

Start with the introduction. The motivation is that conflict produces damage beyond direct deaths. It affects schooling, health, income, inequality, displacement, and institutional capacity. Therefore, the project links conflict forecasting with human-development interpretation.

Then move to the objective and research questions. The system is designed to forecast country-year risk, identify important drivers, check attacker plausibility, model spillover pathways, and estimate development consequences.

Next, explain the data architecture. UCDP provides the historical conflict structure. GDELT provides recent media-event signals and tone. World Bank and UNDP provide development indicators such as HDI, schooling, income, life expectancy, inequality, and unemployment. These are harmonized into a country-year panel with 136 columns, and the forecasting model uses 120 selected features.

Then explain the methods. The pipeline normalizes country names, engineers lagged conflict and development features, trains staged boosting models, validates forecasts, runs guarded no-war counterfactuals, and exports dashboard-ready data. The system is modular and dockerized.

For model results, emphasize the difference between classification and fatality regression. Classification performance is strong: any-conflict AUC is 0.962, armed-conflict AUC is 0.975, and high-intensity AUC is 0.934. However, predicting exact annual deaths is much harder, so the system should be read as a risk-state and triage tool.

For the human-development section, explain that the project estimates development gaps between conflict and no-war pathways. The strongest associations show that higher conflict burden is linked with lower HDI, lower schooling, lower income, and higher inequality.

For the dashboard section, explain that the frontend makes the model interpretable. Users can explore maps, country pages, attacker logic, spillovers, rankings, news, and MDG impacts.

End with the conclusion. The project contributes an integrated forecasting and development-impact framework. It is not a deterministic predictor, but it provides structured risk signals, explanations, and development interpretation for monitoring and policy analysis.

## 3. Poster Section Explanation

### Header

The header identifies the project as an AUA Data Science capstone by Shushan Gevorgyan, supervised by Gagik Khalafyan. The subtitle emphasizes that the system links conflict-risk forecasting with broader human-development outcomes.

### Introduction

The introduction frames armed conflict as more than a fatality-counting problem. It motivates the need to connect conflict risk with development outcomes such as health, education, income, inequality, displacement, and institutional fragility.

### Objective and Research Questions

The objective is to build a reproducible country-year forecasting system that estimates risk, explains drivers, checks attacker plausibility, models spillovers, and estimates development consequences.

The four research questions are:

1. What predicts country-year escalation?
2. Who is the most plausible attacker?
3. How can conflict propagate to connected countries?
4. What are the development consequences?

### Data Architecture

The poster summarizes the data sources in layers:

- UCDP conflict layer: organized violence, battle deaths, conflict type, intensity, incompatibility, issue context.
- GDELT media layer: recent event categories, article volume, mention volume, tone, live-warning context.
- World Bank / UNDP: HDI, schooling, life expectancy, income, inequality, unemployment, MDG proxy indicators.
- Context builders: governance, humanitarian, climate stress, regional pressure, country metadata.
- Unified panel: country-year modelling frame with 136 columns and 120 selected forecast features.
- Development panel: 6,936 country-year rows across 13 indicator families.

### Methods and System Architecture

The system is staged and modular:

1. Normalize country names and merge annual country-year records.
2. Engineer lagged fatalities, persistence, escalation, media, and regional-pressure features.
3. Train staged boosting models for any conflict, armed conflict, and high intensity.
4. Use classification probabilities and structure to estimate fatality magnitude.
5. Validate 2025 forecasts against GDELT proxy conflict-event intensity.
6. Run guarded no-war counterfactuals for broader development impacts.

The pipeline is dockerized to support reproducible execution and dashboard deployment.

### Models and Evaluation

The final poster reports:

- Any-conflict AUC: 0.962
- Armed-conflict AUC: 0.975
- High-intensity AUC: 0.934
- Mean F1 score: 0.778

The interpretation is that the model separates conflict and non-conflict risk states well. However, exact annual fatality magnitude remains difficult because fatalities are noisy, rare, and affected by sudden shocks.

### Proxy Validation for 2025

Official UCDP annual truth currently ends in 2024. To check whether 2025 forecasts are reasonable, the project compares 2025 forecast outputs with aggregated GDELT conflict-event intensity. The poster reports:

- Pearson r = 0.418 with logged conflict-event intensity.
- Pearson r = 0.445 with logged material-conflict events.
- Pearson r = 0.496 with logged mass-violence events.

These are interim checks, not replacements for final UCDP truth.

### Key Findings

The key findings are:

- Staged boosting achieved strong conflict-state discrimination.
- Fatality regression remained weak, so the system is better for risk-state triage than exact death prediction.
- Higher conflict burden is associated with lower HDI, lower schooling, lower income, and higher inequality.
- Guarded counterfactuals identify large development harms in Libya, Syria, Ukraine, and Burkina Faso.
- The dashboard exposes maps, country narratives, attacker plausibility, spillovers, and development-impact explanations.

### Dashboard and Explainability

The dashboard is the user-facing interpretation layer. It includes:

- Global risk map.
- Country-level insights.
- Attacker logic and confidence notes.
- Spillover evidence.
- MDG and development impact panels.
- Rankings and recent news signals.

The dashboard is not just a visualization. It is part of the system's interpretability design.

### Human Development Impact

The impact layer compares conflict and no-war pathways. It estimates how conflict exposure is associated with development gaps across income, life expectancy, schooling, HDI, inequality, and MDG-style indicators.

Poster correlations include:

- GNI per capita PPP vs. conflict intensity: r = -0.247
- Mean years of schooling vs. conflict intensity: r = -0.220
- GDP per capita vs. conflict intensity: r = -0.208
- HDI vs. conflict intensity: r = -0.166
- Gender inequality vs. conflict intensity: r = +0.192
- HDI loss due to inequality vs. conflict intensity: r = +0.154

These correlations are interpreted as structured associations, not causal proof.

### Interpretability

The system is designed to explain its outputs:

- Risk drivers are decomposed.
- Attacker estimates use dyadic and regional plausibility.
- Spillovers use connected-country evidence, not broad region alone.
- War and no-war pathways are conceptually separated.

### Limitations

Main limitations:

- Forecasts are probabilistic signals, not certain predictions.
- GDELT is media-derived and can reflect reporting bias.
- Counterfactual development impacts are scenario estimates, not causal proof.
- The annual panel captures structural trends better than sudden seasonal shocks.
- Historical UCDP data end in 2024, so current-year events require overlays or proxy checks.

## 4. Risk Score Formulation

The dashboard risk score is not a pure probability and not a pure fatality prediction. It is a structured risk signal on a 0 to 100 scale.

Let:

- \(p_{any}\) = probability of any conflict.
- \(p_{armed}\) = probability of armed/state-based conflict.
- \(p_{high}\) = probability of high-intensity conflict.
- \(S\) = state-relevance score in \([0,1]\).
- \(R\) = regional pressure score, normalized to \([0,1]\).
- \(L\) = live warning score from GDELT, normalized to \([0,1]\).
- \(P\) = conflict persistence or war-presence score in \([0,1]\).
- \(B\) = escalation bonus.

The implemented structure is:

```text
structural_signal = 0.30*p_armed + 0.18*p_high + 0.10*p_any
state_scaler = 0.60 + 0.35*S
structural_component = structural_signal * state_scaler
regional_component = 0.12*R
live_component = 0.12*L
persistence_component = 0.07*P
risk_score = 100 * clip(structural_component
                        + regional_component
                        + live_component
                        + persistence_component
                        + B, 0, 1)
```

The escalation bonus is:

```text
B += 0.05 if p_armed >= 0.60 and p_high >= 0.50
B += 0.04 if L >= 0.55 and R >= 0.45
```

Why these weights exist:

- Armed-conflict probability receives the largest weight because the dashboard focuses on serious political violence, not generic unrest.
- High-intensity probability receives a large but smaller weight because severity matters, but it is rarer and noisier.
- Any-conflict probability receives a smaller weight because it captures broad instability but is less specific.
- The state-relevance scaler reduces overreaction to weak or ambiguous conflict signals.
- Regional pressure matters because conflict risk can be reinforced by neighboring or connected instability.
- Live warning matters because historical annual data lag behind current events.
- Persistence matters because ongoing or recently repeated conflict is more likely to continue than an isolated clean baseline.
- The escalation bonus activates only when structural and current signals align.

How to explain it in simple language:

The risk score is a weighted combination of model probabilities, regional pressure, current media signals, and persistence. It is designed to rank countries for monitoring and dashboard interpretation. It should not be read as "there is exactly a 72 percent chance of war."

## 5. Timeline Logic

Use this timeline consistently:

- Historical UCDP conflict data: up to 2024.
- Forecast generation horizon: 2025-2031.
- Dashboard user-facing years: 2026-2031.
- 2025 is used partly as a bridge and proxy-validation year because finalized UCDP truth is not yet available beyond 2024.
- Recent GDELT/news signals are overlays and live-warning inputs, not a full replacement for historical ground truth.

Short answer if asked:

The model learns from historical annual data ending in 2024. It generates forecasts through 2031. The dashboard focuses on 2026-2031 for user-facing future exploration, while 2025 is useful for proxy validation against GDELT event intensity.

## 6. Common Questions and Strong Answers

### A. General Project Questions

**Q1. What is the project about?**  
It is an interpretable country-level conflict forecasting and development-impact assessment system. It predicts conflict-risk states, estimates severity, explains risk drivers, checks attacker plausibility, models spillovers, and connects conflict exposure to development outcomes.

**Q2. What problem are you solving?**  
Conflict forecasting often stops at risk scores or fatality predictions. This project adds interpretation: why risk is high, whether attacker scenarios are plausible, and what the risk means for human development.

**Q3. What is the main novelty?**  
The novelty is the integrated system. It combines conflict forecasting, GDELT media signals, attacker plausibility, spillover reasoning, no-war counterfactual impact estimates, and an interactive dashboard.

**Q4. Is this a dashboard project or a machine learning project?**  
It is both. The machine learning pipeline produces the forecasts and risk signals. The dashboard is the interpretability and decision-support layer that makes those outputs usable.

**Q5. What is the final output?**  
The output is a dashboard-ready data package and frontend interface showing risk maps, rankings, country insights, attacker logic, spillovers, news signals, and development-impact estimates.

**Q6. Who is the intended user?**  
The intended users are researchers, policy analysts, humanitarian planners, and decision-support audiences who need structured risk monitoring rather than exact event prediction.

**Q7. What should users not do with it?**  
They should not treat it as an intelligence assessment, a deterministic prediction, or a justification for punitive policy. It is a decision-support and monitoring tool.

### B. Motivation Questions

**Q8. Why connect conflict forecasting with human development?**  
Because conflict affects development beyond direct deaths. It disrupts schooling, health, income, inequality, infrastructure, displacement, and institutions.

**Q9. Why not only predict fatalities?**  
Fatalities are important but incomplete. A conflict with fewer battle deaths can still produce severe social and economic damage.

**Q10. Why use MDG-style categories?**  
The MDG categories provide an interpretable human-development structure: poverty, education, gender equality, child survival, maternal health, disease burden, environment, and partnership.

**Q11. Why not use SDGs instead?**  
SDGs would be a strong future extension. This project uses MDG-style categories because they are compact, interpretable, and easier to map to available proxy indicators.

**Q12. What does "development in reverse" mean here?**  
It means conflict can undo progress in income, health, education, infrastructure, and institutional capacity.

### C. Data Questions

**Q13. What data sources did you use?**  
The main sources are UCDP conflict data, GDELT event and tone data, World Bank indicators, UNDP human-development indicators, and derived country-year context features.

**Q14. What does UCDP contribute?**  
UCDP provides historical conflict structure: organized violence, battle deaths, conflict type, intensity, incompatibility, dyads, and issue context.

**Q15. What does GDELT contribute?**  
GDELT contributes recent media-event signals: event categories, tone, mentions, articles, sources, and conflict-relevant activity.

**Q16. What do World Bank and UNDP contribute?**  
They provide development indicators such as HDI, life expectancy, schooling, GDP per capita, GNI, inequality, unemployment, and MDG proxy variables.

**Q17. Why use country-year data?**  
Country-year data match the annual structure of UCDP and many development indicators. It is appropriate for structural risk and development interpretation.

**Q18. What are the limitations of annual data?**  
Annual data are weaker for short-term escalation timing. They capture structural conditions better than weekly or monthly dynamics.

**Q19. How did you handle country-name inconsistency?**  
The pipeline normalizes country names and maps them into a consistent country-year panel before merging sources.

**Q20. How did you handle missing data?**  
Zero is used only when absence genuinely means no observed event. Development indicators are handled more conservatively because zero would be misleading for variables like HDI or life expectancy.

**Q21. What does the 6,936 country-year figure mean?**  
It is the size of the broader development panel after harmonizing country-year rows across 13 indicator families.

**Q22. What are the 120 selected features?**  
They include lagged conflict variables, fatalities, persistence, escalation pressure, regional pressure, media-event signals, development context, and other engineered country-year predictors.

**Q23. Is GDELT reliable?**  
GDELT is useful but noisy. It is media-derived, so it can reflect reporting intensity and geopolitical attention. That is why it is used as a signal layer, not as perfect ground truth.

**Q24. Why not rely only on GDELT?**  
GDELT is high frequency but media-based. UCDP is slower but more curated. The system uses both because they answer different parts of the problem.

**Q25. Why not rely only on UCDP?**  
UCDP has strong historical quality but lags current events. Recent GDELT signals help identify emerging escalation before annual datasets are finalized.

### D. Methodology Questions

**Q26. What model did you use?**  
The operational system uses a staged boosting architecture. It estimates conflict-state probabilities and then uses those signals with structural features to estimate fatality magnitude.

**Q27. Why boosting?**  
Boosting performs well on tabular data, captures nonlinear interactions, handles mixed feature types, and remains easier to interpret than many deep learning alternatives.

**Q28. Why not use a neural network or LSTM?**  
The panel is annual and tabular, with limited historical observations compared with typical deep learning settings. Boosting is more appropriate and more interpretable for this data structure.

**Q29. What are the classification targets?**  
The main classification targets are any conflict, armed conflict, and high-intensity conflict.

**Q30. What is high-intensity conflict?**  
In the operational model, high intensity represents severe conflict based on fatality and/or UCDP intensity thresholds, such as major conflict levels.

**Q31. Why separate classification from fatality regression?**  
Because "will conflict occur?" and "how many people will die?" are related but different tasks. The second is much noisier and more sensitive to sudden shocks.

**Q32. What does staged architecture mean?**  
It means the model first estimates conflict states and then uses those outputs and structural features for severity estimation and dashboard risk scoring.

**Q33. What is feature engineering doing?**  
It transforms raw country-year records into usable predictors such as lagged deaths, conflict persistence, escalation momentum, regional pressure, media signals, and development context.

**Q34. What are lagged features?**  
Lagged features use previous-year information to predict future risk. For example, last year's fatalities or the number of recent conflict years.

**Q35. What is persistence?**  
Persistence captures the fact that ongoing or recently repeated conflict is more likely to continue than a country with no recent conflict history.

**Q36. What is regional pressure?**  
Regional pressure summarizes nearby or connected conflict burden and instability that may increase risk through spillover channels.

**Q37. What is live warning?**  
Live warning is a recent GDELT-based signal built from current conflict-relevant events, tone, articles, mentions, and categories.

**Q38. Is the model causal?**  
No. It is predictive and interpretive. It identifies associations and risk signals, not definitive causal effects.

### E. Evaluation Questions

**Q39. What is AUC?**  
AUC measures how well the model ranks positive cases above negative cases across thresholds. A value near 1 is strong discrimination.

**Q40. What does an AUC of 0.975 mean?**  
It means the armed-conflict classifier has very strong ability to separate armed-conflict cases from non-armed-conflict cases in the evaluation setting.

**Q41. Does high AUC mean the model is perfect?**  
No. AUC measures ranking discrimination, not perfect calibration, causality, or exact event timing.

**Q42. What is F1 score?**  
F1 balances precision and recall. It is useful when classes are imbalanced, as conflict events are relatively rare.

**Q43. Why is fatality regression weak?**  
Annual deaths are extremely noisy. They depend on sudden offensives, interventions, collapses, reporting lags, and rare extreme events.

**Q44. Why keep fatality prediction if it is weak?**  
Because severity still matters for dashboard interpretation and MDG impact scaling. It is used cautiously and supplemented with overlays and confidence notes.

**Q45. What is proxy validation?**  
Because official UCDP truth ends in 2024, the project compares 2025 forecasts with GDELT conflict-event intensity as an interim check.

**Q46. Is GDELT proxy validation the same as true validation?**  
No. It is only a reality check until finalized UCDP data are available.

**Q47. Are the proxy correlations strong?**  
They are moderate and useful as interim evidence. They show that the forecast ranking aligns meaningfully with 2025 media-event intensity, but they are not definitive truth.

**Q48. What is the most important evaluation result?**  
The most important result is that classification is strong, while exact fatality magnitude remains difficult. This defines how the system should be used.

### F. Risk Score Questions

**Q49. Is the risk score a probability?**  
No. It is a 0 to 100 composite dashboard signal. It combines probabilities, regional pressure, live warning, persistence, and bonuses.

**Q50. Why not show only model probability?**  
A single probability would ignore regional pressure, live event signals, persistence, and severity context. The dashboard needs a richer decision-support signal.

**Q51. Why does armed-conflict probability have the largest weight?**  
Because the dashboard is focused on serious political violence and state-based armed conflict, not generic instability.

**Q52. Why include any-conflict probability at only 10 percent?**  
It captures broad instability but is less specific than armed conflict or high-intensity conflict.

**Q53. Why include regional pressure?**  
Conflict often has cross-border and regional dynamics. Neighboring or connected instability can raise risk.

**Q54. Why include live GDELT signals?**  
Historical annual data lag behind current events. GDELT helps capture recent escalation and media-event pressure.

**Q55. Why include persistence?**  
Conflicts often continue over multiple years. Persistence prevents the model from treating ongoing conflict as a clean baseline.

**Q56. Why include a severity bonus?**  
The bonus activates only when several escalation signals align. It captures situations where structural probability, high-intensity risk, live warning, and regional pressure reinforce each other.

**Q57. Can the weights be changed?**  
Yes. They are interpretable design weights. Future work could tune them formally, calibrate them with expert feedback, or compare alternative weighting schemes.

**Q58. Is there uncertainty around the risk score?**  
Yes. The dashboard should be interpreted with uncertainty in mind. A rank or score is a structured signal, not a certainty.

### G. Human Development and MDG Questions

**Q59. What is the human-development impact layer?**  
It estimates how conflict exposure relates to changes in development outcomes such as income, schooling, life expectancy, HDI, and inequality.

**Q60. What is a no-war counterfactual?**  
It is an estimated baseline path for a development indicator if new or sustained conflict exposure had not occurred.

**Q61. Are counterfactual impacts causal?**  
No. They are conservative scenario estimates. The poster explicitly treats them as estimates, not causal proof.

**Q62. Why use guardrails in the counterfactual module?**  
Guardrails prevent exaggerated estimates. They require enough pre-war observations, sustained conflict exposure, and plausible indicator bounds.

**Q63. Why do Libya, Syria, Ukraine, and Burkina Faso appear as large harm cases?**  
They combine sustained or severe conflict exposure with measurable development deviations in the available panel.

**Q64. Why are some correlations small?**  
Conflict-development relationships are complex and affected by many factors. Small to moderate correlations can still be meaningful in a global country-year panel.

**Q65. Do negative correlations prove conflict causes lower HDI?**  
No. They show an association consistent with theory and literature, but not definitive causality.

**Q66. Why include inequality indicators?**  
Inequality can reflect social fragility and can also worsen under conflict. It is part of the broader development story.

**Q67. Why include income indicators?**  
Conflict affects production, trade, investment, employment, and fiscal capacity, so income indicators are important development outcomes.

**Q68. Why include schooling?**  
Conflict disrupts schools, displacement affects attendance, and long-run education loss can last beyond the conflict year.

**Q69. Why use both MDG proxies and broader HDI indicators?**  
MDG proxies give a structured human-development framework, while broader HDI indicators strengthen the analysis beyond the original MDG categories.

### H. Attacker Plausibility Questions

**Q70. What is attacker plausibility?**  
It is a layer that estimates plausible attacker countries using historical dyads, regional patterns, recent signals, and power-plausibility checks.

**Q71. Why is attacker plausibility needed?**  
Without plausibility checks, a model might produce unrealistic attacker labels based only on weak patterns or broad regional associations.

**Q72. Does GDELT directly identify attackers?**  
Not reliably by itself. GDELT refines signals but cannot create strong country-specific attacker claims without historical and contextual support.

**Q73. How does the system avoid unrealistic attacker labels?**  
It filters weak or implausible small-state-to-major-power cases unless there is enough direct, recent evidence.

**Q74. What happens when no attacker is clear?**  
The dashboard reports "No clear dominant attacker" rather than forcing a misleading label.

**Q75. Is attacker prediction an intelligence assessment?**  
No. It is a historical-pattern and plausibility estimate for interpretation.

**Q76. How should users read attacker confidence?**  
High confidence means stronger country-specific and recent evidence. Low confidence means fallback logic or sparse directional signals.

### I. Spillover Questions

**Q77. What is spillover?**  
Spillover is extra risk transmitted from one country to another through geography, historical conflict ties, humanitarian pressure, security links, or other connected evidence.

**Q78. How is spillover different from region membership?**  
The system does not treat same-region membership alone as enough. It requires stronger evidence such as borders, water adjacency, attacker links, humanitarian links, or security pressure.

**Q79. Why was this important?**  
It avoids unrealistic results such as distant or weakly connected countries being affected only because they are in the same broad region.

**Q80. What data supports geographic spillover?**  
The dashboard uses a spillover graph built from COW Direct Contiguity data mapped into the project's country panel.

**Q81. Are spillovers fully dynamic?**  
No. The current graph is improved but still not a full time-varying geospatial or bilateral contagion model.

### J. Dashboard Questions

**Q82. Why build a dashboard?**  
Because model output alone is hard to interpret. The dashboard makes risk scores, maps, rankings, country explanations, and development impacts accessible.

**Q83. What can users do in the dashboard?**  
They can choose forecast years, inspect country-level risk, compare rankings, view maps, open country insights, read attacker logic, review spillovers, and inspect MDG impacts.

**Q84. Why include country narratives?**  
Narratives summarize model reasoning and prevent users from seeing only unexplained numbers.

**Q85. Why include recent news?**  
Recent news helps users see whether current events support or contradict the structural annual forecast.

**Q86. What if there is no recent news for a country?**  
The dashboard should show a meaningful empty state and lower confidence rather than pretending the signal exists.

**Q87. Why use a serious minimal visual style?**  
Conflict and development risk are serious topics. A minimal academic design supports readability and avoids sensationalism.

### K. Limitations and Uncertainty Questions

**Q88. What is the biggest limitation?**  
The biggest limitation is uncertainty in future conflict events, especially exact annual fatalities and sudden shocks.

**Q89. What data limitation matters most?**  
Historical UCDP data currently end in 2024, while current events require overlays or proxy validation.

**Q90. What model limitation matters most?**  
The model is stronger at classifying risk states than predicting exact fatality magnitude.

**Q91. What uncertainty is not shown enough?**  
Future work should show confidence intervals, prediction intervals, or uncertainty bands more explicitly in the dashboard.

**Q92. Could reporting bias affect the results?**  
Yes. GDELT and other media-derived signals can reflect uneven reporting intensity across countries and languages.

**Q93. Could the model miss sudden events?**  
Yes. Sudden coups, interventions, peace deals, escalations, and external shocks are difficult to predict from annual historical data.

**Q94. Could the model overfit?**  
That risk exists in any predictive model. The project reduces it through feature selection, evaluation, and careful interpretation, but further validation is still useful.

**Q95. Could high-risk countries be stigmatized?**  
Yes. That is why the system should be framed as a support tool with uncertainty and not as a label of national blame.

### L. Ethics Questions

**Q96. What are the ethical risks?**  
Conflict forecasting has dual-use risk. It could be misused for political justification, securitization, discrimination, or military planning.

**Q97. How does the project reduce ethical risk?**  
It uses country-level aggregate data, avoids individual-level targeting, exposes uncertainty, emphasizes decision support, and explains limitations.

**Q98. Should policymakers act directly on the score?**  
No. The score should trigger further analysis, monitoring, and humanitarian planning, not automatic policy action.

**Q99. Could the dashboard cause panic?**  
It could if presented without context. That is why the dashboard uses confidence notes, explanations, and limitations.

**Q100. Is it ethical to predict war?**  
It can be ethical if the purpose is prevention, humanitarian readiness, transparency, and evidence-based monitoring, and if uncertainty and misuse risks are clearly stated.

### M. Reproducibility and Deployment Questions

**Q101. Is the system reproducible?**  
Yes. The project has a modular Python pipeline and Docker support for reproducible local execution and deployment.

**Q102. What does Docker add?**  
Docker reduces dependency conflicts and makes it easier to run the same pipeline and dashboard across systems.

**Q103. What is rebuilt by the refresh script?**  
The refresh rebuilds recent GDELT outputs, live warning snapshots, and dashboard JSON.

**Q104. Does the news refresh happen automatically?**  
In the current local setup, it is a manual command unless a scheduler is added. The command is:

```bash
.venv/bin/python scripts/update_recent_events.py --data-dir data --hours-back 168
```

**Q105. What should be refreshed before a live demo?**  
Recent GDELT events, live warning outputs, dashboard JSON, and final dashboard assets should be refreshed.

**Q106. What are the dashboard years?**  
The user-facing dashboard focuses on 2026-2031. Forecast generation covers 2025-2031.

### N. Poster Design Questions

**Q107. Why use a large header?**  
It follows academic poster convention and makes the title, author, institution, and project identity readable from a distance.

**Q108. Why use few visuals?**  
Too many visuals would make the poster crowded. The selected visuals show the model, dashboard, and development impact clearly.

**Q109. Why use muted colors?**  
Muted colors fit the conflict-risk theme and avoid distracting from the data.

**Q110. Why are there section boxes?**  
Section boxes create a clear reading path and make the poster understandable without the presenter.

**Q111. Why include references on the poster?**  
References show the academic foundation: conflict-development consequences, GDELT event data, and World Bank development indicators.

### O. Difficult Challenge Questions

**Q112. Your AUC is high. Why should we trust it?**  
The AUC values are strong for classification, but I do not claim the model is perfect. AUC measures discrimination, not exact event timing or causality. That is why the poster emphasizes decision-support interpretation and limitations.

**Q113. If fatality regression is weak, does the project fail?**  
No. The main operational value is conflict-state classification, risk ranking, and interpretation. Fatality magnitude is the hardest target and is treated cautiously.

**Q114. Are the development impacts causal?**  
No. They are guarded counterfactual scenario estimates. The system is designed to avoid overstating causality.

**Q115. Why should a policymaker use this?**  
A policymaker should use it for triage, monitoring, and structured discussion, not for automatic decisions. It helps identify where to look more closely and why risk matters.

**Q116. What would you improve first?**  
I would add explicit uncertainty intervals and a scheduled weekly refresh for GDELT/live-warning data. I would also strengthen the development impact layer with more causal designs.

**Q117. What is the strongest part of the project?**  
The strongest part is the integrated system design: model outputs are connected to explanations, dashboard views, attacker plausibility, spillovers, and development interpretation.

**Q118. What is the weakest part?**  
The weakest part is exact fatality magnitude prediction and the uncertainty around long-horizon development outcomes.

**Q119. Why not present only the dashboard instead of the model?**  
The dashboard is valuable because it is backed by the pipeline. The poster shows both the analytical engine and the user-facing interpretation layer.

**Q120. How do you avoid overclaiming?**  
I describe outputs as risk signals, associations, and scenario estimates. I avoid claiming deterministic forecasts or causal proof.

**Q121. How would you validate future years?**  
When UCDP releases newer annual data, I would compare forecasts against finalized conflict records. I would also continue using GDELT as an interim signal.

**Q122. Could a country with low historical conflict still become high risk suddenly?**  
Yes. That is one reason live-warning signals and recent overlays matter. Historical structure alone can miss sudden shocks.

**Q123. Why include attacker logic if it is uncertain?**  
Because users often ask what kind of conflict scenario the risk implies. The attacker layer makes assumptions explicit and refuses to force a label when evidence is weak.

**Q124. Why include spillovers if they are approximate?**  
Because conflict risk is not isolated within borders. The improved spillover graph gives a more realistic structure than broad regional assumptions alone.

**Q125. Is the system suitable for operational deployment?**  
It is suitable as a research prototype and decision-support dashboard. Operational deployment would require stronger validation, automated refreshes, monitoring, governance, and expert review.

## 7. Very Short Answers to Memorize

- Main idea: Conflict forecasting should explain both risk and development consequences.
- Best result: Strong conflict-state classification, AUC 0.934 to 0.975.
- Weakest result: Exact annual fatality magnitude prediction.
- Key data: UCDP, GDELT, World Bank, UNDP.
- Model: Staged boosting on country-year features.
- Dashboard value: Makes forecasts interpretable and usable.
- Human-development value: Connects conflict exposure to HDI, income, schooling, health, and inequality.
- Risk score: Composite signal, not a pure probability.
- Biggest limitation: uncertainty, data lag, and weak fatality precision.
- Ethical framing: decision support, not deterministic prediction or intelligence assessment.

## 8. Recommended Answer Style During Defense

Use this structure for hard questions:

1. Acknowledge the limitation.
2. Explain what the system does to handle it.
3. State how the output should be interpreted.
4. Mention a future improvement.

Example:

"That is a real limitation. Exact fatalities are noisy and difficult to forecast. The system handles this by treating classification as the main reliable task, using fatality estimates cautiously, and adding live-event overlays. So I would interpret the output as a structured risk signal rather than a precise annual death forecast. A future improvement would be explicit prediction intervals and stronger high-frequency validation."

## 9. Closing Statement

The poster should end with this message:

This capstone demonstrates that conflict forecasting becomes more useful when it is connected to interpretation and human development. The model provides strong risk-state classification, the dashboard exposes the reasoning, and the development layer shows why conflict risk matters beyond battlefield fatalities. The system is not a deterministic predictor, but it is a structured, reproducible, and interpretable decision-support tool.

