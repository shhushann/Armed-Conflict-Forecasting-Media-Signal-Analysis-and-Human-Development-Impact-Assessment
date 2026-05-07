from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from war_impact.forecast_common import (
    build_static_feature_lookup,
    compute_error_metrics,
    load_panel_features,
    recursive_conflict_feature_columns,
    save_forecast_outputs,
    save_future_forecast,
    split_supervised_train_holdout,
)
from war_impact.recent_fatalities import aggregate_recent_fatalities


def positive_streak(values: list[float], positive: bool) -> int:
    streak = 0
    for value in reversed(values):
        is_positive = value > 0
        if is_positive == positive:
            streak += 1
        else:
            break
    return streak


def years_since_last_positive(values: list[float]) -> float:
    for offset, value in enumerate(reversed(values)):
        if value > 0:
            return float(offset)
    return np.nan


def years_since_last_onset(values: list[float]) -> float:
    onset_history: list[int] = []
    previous_positive = False
    for value in values:
        current_positive = value > 0
        onset_history.append(int(current_positive and not previous_positive))
        previous_positive = current_positive
    for offset, value in enumerate(reversed(onset_history)):
        if value == 1:
            return float(offset)
    return np.nan


def rolling_sum(values: list[float], window: int, exclude_current: bool = True) -> float:
    relevant = values[:-1] if exclude_current else values
    if not relevant:
        return 0.0
    return float(sum(relevant[-window:]))


def safe_float(value: object, default: float = 0.0) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(numeric):
        return default
    return numeric


def current_region_totals(
    histories: dict[str, list[float]],
    region_lookup: dict[str, str],
) -> tuple[dict[str, float], dict[str, int]]:
    region_deaths: dict[str, float] = defaultdict(float)
    region_war_countries: dict[str, int] = defaultdict(int)
    for country, values in histories.items():
        if not values:
            continue
        region = region_lookup[country]
        current_deaths = float(values[-1])
        region_deaths[region] += current_deaths
        if current_deaths > 0:
            region_war_countries[region] += 1
    return dict(region_deaths), dict(region_war_countries)


def classifier_candidate_params() -> list[dict[str, object]]:
    return [
        {"family": "hist_gradient_boosting", "learning_rate": 0.03, "max_depth": 4, "max_iter": 600, "min_samples_leaf": 20, "l2_regularization": 0.0},
        {"family": "hist_gradient_boosting", "learning_rate": 0.05, "max_depth": 5, "max_iter": 500, "min_samples_leaf": 16, "l2_regularization": 0.1},
        {"family": "hist_gradient_boosting", "learning_rate": 0.03, "max_depth": 6, "max_iter": 800, "min_samples_leaf": 12, "l2_regularization": 0.0},
        {"family": "hist_gradient_boosting", "learning_rate": 0.07, "max_depth": 4, "max_iter": 450, "min_samples_leaf": 24, "l2_regularization": 0.2},
        {"family": "hist_gradient_boosting", "learning_rate": 0.02, "max_depth": 8, "max_iter": 900, "min_samples_leaf": 10, "l2_regularization": 0.3},
        {"family": "random_forest", "n_estimators": 600, "max_depth": 18, "min_samples_leaf": 4, "max_features": "sqrt"},
        {"family": "extra_trees", "n_estimators": 700, "max_depth": 22, "min_samples_leaf": 3, "max_features": "sqrt"},
    ]


def regressor_candidate_params() -> list[dict[str, object]]:
    return [
        {"family": "hist_gradient_boosting", "learning_rate": 0.03, "max_depth": 4, "max_iter": 700, "min_samples_leaf": 16, "l2_regularization": 0.0},
        {"family": "hist_gradient_boosting", "learning_rate": 0.05, "max_depth": 6, "max_iter": 600, "min_samples_leaf": 14, "l2_regularization": 0.1},
        {"family": "hist_gradient_boosting", "learning_rate": 0.02, "max_depth": 8, "max_iter": 900, "min_samples_leaf": 10, "l2_regularization": 0.2},
        {"family": "hist_gradient_boosting", "learning_rate": 0.08, "max_depth": 4, "max_iter": 500, "min_samples_leaf": 22, "l2_regularization": 0.3},
        {"family": "hist_gradient_boosting", "learning_rate": 0.04, "max_depth": 5, "max_iter": 800, "min_samples_leaf": 12, "l2_regularization": 0.05},
        {"family": "random_forest", "n_estimators": 700, "max_depth": 20, "min_samples_leaf": 3, "max_features": "sqrt"},
        {"family": "extra_trees", "n_estimators": 800, "max_depth": 24, "min_samples_leaf": 2, "max_features": "sqrt"},
    ]


def build_recursive_feature_frame(
    countries: list[str],
    histories: dict[str, list[float]],
    region_lookup: dict[str, str],
    current_year: int,
    feature_columns: list[str],
    profile_lookup: dict[str, dict[str, float]] | None = None,
) -> pd.DataFrame:
    region_deaths, region_war_countries = current_region_totals(histories, region_lookup)
    rows: list[dict[str, float | str]] = []
    for country in countries:
        history = histories[country]
        region = region_lookup[country]
        profile = dict(profile_lookup.get(country, {})) if profile_lookup else {}

        current_deaths = float(history[-1])
        previous_deaths = float(history[-2]) if len(history) >= 2 else 0.0
        presence_history = [int(value > 0) for value in history]
        current_presence = presence_history[-1]
        previous_presence = presence_history[-2] if len(presence_history) >= 2 else 0

        state_share = safe_float(profile.get("state_death_share"))
        non_state_share = safe_float(profile.get("non_state_death_share"))
        onesided_share = safe_float(profile.get("onesided_death_share"))
        armed_share = safe_float(
            profile.get("armed_conflict_share"),
            default=max(0.0, min(1.0, state_share + onesided_share)),
        )
        armed_relevance = safe_float(
            profile.get("armed_conflict_relevance_score"),
            default=max(0.0, min(1.0, 0.65 * state_share + 0.25 * onesided_share + 0.10 * non_state_share)),
        )
        current_armed_deaths = current_deaths * armed_relevance
        armed_history = [float(value) * armed_relevance for value in history]
        armed_presence_history = [int(value > 0) for value in armed_history]
        high_intensity_history = [int(value >= 1000) for value in history]

        gov_fragility = safe_float(
            profile.get("gov_fragility_score"),
            default=max(-safe_float(profile.get("gov_wgi_mean_est")), 0.0),
        )
        humanitarian_stress = safe_float(
            profile.get("humanitarian_stress_score"),
            default=safe_float(profile.get("hum_displacement_pressure")) + 0.5 * safe_float(profile.get("hum_hosting_pressure")),
        )
        climate_stress = safe_float(
            profile.get("climate_stress_score"),
            default=abs(safe_float(profile.get("clim_tas_anomaly_10y")))
            + abs(safe_float(profile.get("clim_pr_anomaly_10y")))
            + 1.5 * safe_float(profile.get("clim_dry_shock_flag")),
        )
        context_fragility = safe_float(
            profile.get("context_fragility_score"),
            default=gov_fragility + 0.35 * humanitarian_stress + 0.25 * climate_stress,
        )

        row: dict[str, float | str] = {
            "country": country,
            "primary_region_name": region,
            "year_num": current_year,
            "deaths_best": current_deaths,
            "log_deaths_best": float(np.log1p(max(current_deaths, 0.0))),
            "armed_conflict_deaths": current_armed_deaths,
            "log_armed_conflict_deaths": float(np.log1p(max(current_armed_deaths, 0.0))),
            "armed_conflict_presence": int(current_armed_deaths > 0),
            "high_intensity_conflict": int(current_deaths >= 1000),
            "war_presence": current_presence,
            "war_onset": int(current_presence == 1 and previous_presence == 0),
            "war_termination": int(current_presence == 0 and previous_presence == 1),
            "deaths_change_1y": current_deaths - previous_deaths,
            "deaths_pct_change_1y": float((current_deaths - previous_deaths) / previous_deaths) if previous_deaths > 0 else 0.0,
            "cumulative_conflict_years": float(sum(1 for value in history[:-1] if value > 0)),
            "consecutive_conflict_years": float(positive_streak(history, positive=True)),
            "consecutive_peace_years": float(positive_streak(history, positive=False)),
            "years_since_last_conflict": years_since_last_positive(history),
            "years_since_last_onset": years_since_last_onset(history),
            "regional_conflict_deaths_excl_self": float(region_deaths.get(region, 0.0) - current_deaths),
            "regional_war_country_count_excl_self": float(region_war_countries.get(region, 0) - int(current_deaths > 0)),
        }
        for column, value in profile.items():
            row[column] = safe_float(value)

        row["state_death_share"] = state_share
        row["non_state_death_share"] = non_state_share
        row["onesided_death_share"] = onesided_share
        row["armed_conflict_share"] = armed_share
        row["armed_conflict_relevance_score"] = armed_relevance
        row["non_state_pressure_score"] = float(np.log1p(max(current_deaths * non_state_share, 0.0)))
        row["gov_fragility_score"] = gov_fragility
        row["humanitarian_stress_score"] = humanitarian_stress
        row["climate_stress_score"] = climate_stress
        row["context_fragility_score"] = context_fragility
        row["regional_conflict_pressure_log"] = float(np.log1p(max(safe_float(row["regional_conflict_deaths_excl_self"]), 0.0)))
        row["regional_war_pressure_score"] = row["regional_conflict_pressure_log"] + safe_float(
            row["regional_war_country_count_excl_self"]
        )
        row["armed_regional_pressure"] = armed_relevance * safe_float(row["regional_conflict_pressure_log"])
        row["war_context_stress"] = float(current_presence) * context_fragility

        for lag in (1, 2, 3):
            row[f"deaths_best_lag_{lag}"] = float(history[-(lag + 1)]) if len(history) >= lag + 1 else 0.0
            row[f"armed_conflict_deaths_lag_{lag}"] = float(armed_history[-(lag + 1)]) if len(armed_history) >= lag + 1 else 0.0
            row[f"armed_conflict_presence_lag_{lag}"] = float(armed_presence_history[-(lag + 1)]) if len(armed_presence_history) >= lag + 1 else 0.0
            row[f"high_intensity_conflict_lag_{lag}"] = float(high_intensity_history[-(lag + 1)]) if len(high_intensity_history) >= lag + 1 else 0.0

        for window in (3, 5, 10):
            row[f"deaths_best_{window}y_sum"] = rolling_sum(history, window=window, exclude_current=True)
            row[f"armed_conflict_deaths_{window}y_sum"] = rolling_sum(armed_history, window=window, exclude_current=True)
        row["war_presence_3y_sum"] = float(sum(presence_history[:-1][-3:])) if len(presence_history) > 1 else 0.0
        row["war_presence_5y_sum"] = float(sum(presence_history[:-1][-5:])) if len(presence_history) > 1 else 0.0
        row["armed_conflict_presence_3y_sum"] = float(sum(armed_presence_history[:-1][-3:])) if len(armed_presence_history) > 1 else 0.0
        row["armed_conflict_presence_5y_sum"] = float(sum(armed_presence_history[:-1][-5:])) if len(armed_presence_history) > 1 else 0.0
        row["high_intensity_conflict_3y_sum"] = float(sum(high_intensity_history[:-1][-3:])) if len(high_intensity_history) > 1 else 0.0
        row["high_intensity_conflict_5y_sum"] = float(sum(high_intensity_history[:-1][-5:])) if len(high_intensity_history) > 1 else 0.0
        row["conflict_exposure_score"] = float(
            row["deaths_best"]
            + 0.25 * safe_float(row["deaths_best_lag_1"])
            + 0.1 * safe_float(row["deaths_best_3y_sum"])
            + safe_float(row["war_presence_3y_sum"])
        )
        row["conflict_inertia_score"] = float(
            np.log1p(safe_float(row["deaths_best_lag_1"]))
            + 0.45 * safe_float(row["war_presence_3y_sum"])
            + 0.25 * np.log1p(safe_float(row["armed_conflict_deaths_3y_sum"]))
        )
        row["recent_conflict_activity_score"] = float(
            np.log1p(safe_float(row["deaths_best_lag_1"]))
            + 0.60 * np.log1p(safe_float(row["deaths_best_lag_2"]))
            + 0.30 * np.log1p(safe_float(row["deaths_best_lag_3"]))
            + 0.50 * safe_float(row["war_presence_3y_sum"])
            + 0.35 * safe_float(row["high_intensity_conflict_3y_sum"])
        )
        row["regional_instability_trend"] = float(
            safe_float(row["regional_conflict_pressure_log"])
            + 0.30 * safe_float(row["regional_war_pressure_score"])
        )
        row["escalation_pressure_score"] = float(
            armed_relevance * (1.0 + safe_float(row["regional_war_pressure_score"]))
            + 0.5 * context_fragility
            + 0.3 * safe_float(row["high_intensity_conflict_3y_sum"])
        )
        row["escalation_momentum_score"] = float(
            max(
                0.0,
                np.log1p(max(current_deaths, 0.0)) - np.log1p(max(safe_float(row["deaths_best_lag_1"]), 0.0)),
            )
            + 0.45 * safe_float(row["recent_conflict_activity_score"])
            + 0.25 * max(safe_float(row["regional_instability_trend"]), 0.0)
        )
        rows.append({column: row.get(column, np.nan) for column in feature_columns})
    return pd.DataFrame(rows)


def build_model(feature_columns: list[str], estimator=None) -> Pipeline:
    categorical_columns = [column for column in ["country", "primary_region_name"] if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if estimator is None:
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_depth=6,
            max_iter=500,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=42,
        )
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def build_classifier_model(feature_columns: list[str], params: dict[str, object]) -> Pipeline:
    family = str(params.get("family", "hist_gradient_boosting"))
    estimator_params = {key: value for key, value in params.items() if key != "family"}
    if family == "random_forest":
        estimator = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight="balanced_subsample", **estimator_params)
    elif family == "extra_trees":
        estimator = ExtraTreesClassifier(random_state=42, n_jobs=-1, class_weight="balanced", **estimator_params)
    else:
        estimator = HistGradientBoostingClassifier(random_state=42, **estimator_params)
    return build_model(feature_columns, estimator=estimator)


def build_regressor_model(feature_columns: list[str], params: dict[str, object]) -> Pipeline:
    family = str(params.get("family", "hist_gradient_boosting"))
    estimator_params = {key: value for key, value in params.items() if key != "family"}
    if family == "random_forest":
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1, **estimator_params)
    elif family == "extra_trees":
        estimator = ExtraTreesRegressor(random_state=42, n_jobs=-1, **estimator_params)
    else:
        estimator = HistGradientBoostingRegressor(random_state=42, **estimator_params)
    return build_model(feature_columns, estimator=estimator)


def build_boosting_supervised_frame(
    data_dir: str = "data",
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    panel = load_panel_features(data_dir)
    if feature_columns is None:
        feature_columns = recursive_conflict_feature_columns(panel)

    required_columns = [
        "country",
        "year",
        "year_num",
        "deaths_best",
        "state_based_deaths",
        "onesided_deaths",
        "max_conflict_intensity",
    ]
    selected_columns: list[str] = []
    for column in required_columns + [column for column in feature_columns if column in panel.columns]:
        if column in panel.columns and column not in selected_columns:
            selected_columns.append(column)

    working = panel[selected_columns].copy().sort_values(["country", "year_num"]).reset_index(drop=True)
    grouped = working.groupby("country")
    next_total = grouped["deaths_best"].shift(-1)
    next_state = grouped["state_based_deaths"].shift(-1) if "state_based_deaths" in working.columns else 0.0
    next_onesided = grouped["onesided_deaths"].shift(-1) if "onesided_deaths" in working.columns else 0.0
    next_intensity = grouped["max_conflict_intensity"].shift(-1) if "max_conflict_intensity" in working.columns else 0.0

    working["forecast_year"] = working["year_num"] + 1
    working["target_value"] = next_total
    working["target_any_conflict"] = (next_total.fillna(0) > 0).astype(int)
    working["target_armed_conflict"] = ((next_state.fillna(0) + next_onesided.fillna(0)) >= 25).astype(int)
    working["target_high_intensity"] = ((next_total.fillna(0) >= 1000) | (next_intensity.fillna(0) >= 2)).astype(int)
    working = working.dropna(subset=["target_value"]).reset_index(drop=True)
    return working


def classifier_sample_weight(train_df: pd.DataFrame, target_column: str) -> np.ndarray:
    positives = train_df[target_column].astype(float).to_numpy()
    severity = np.log1p(train_df["target_value"].clip(lower=0).to_numpy())
    return 1.0 + positives * (1.0 + 0.35 * severity)


def regressor_sample_weight(train_df: pd.DataFrame) -> np.ndarray:
    severity = np.log1p(train_df["target_value"].clip(lower=0).to_numpy())
    return 1.0 + 0.5 * severity


def fit_classifier_model(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    params: dict[str, object],
) -> Pipeline:
    model = build_classifier_model(feature_columns, params)
    X_train = train_df[feature_columns].copy()
    y_train = train_df[target_column].astype(int)
    weights = classifier_sample_weight(train_df, target_column)
    model.fit(X_train, y_train, model__sample_weight=weights)
    return model


def fit_regressor_model(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    params: dict[str, object],
) -> Pipeline:
    model = build_regressor_model(feature_columns, params)
    X_train = train_df[feature_columns].copy()
    y_train = np.log1p(train_df["target_value"].clip(lower=0))
    weights = regressor_sample_weight(train_df)
    model.fit(X_train, y_train, model__sample_weight=weights)
    return model


def validation_reference_frame(train_df: pd.DataFrame) -> pd.DataFrame:
    reference = train_df[["country", "forecast_year", "target_value"]].copy()
    reference["year"] = pd.to_datetime(reference["forecast_year"].astype(int).astype(str) + "-12-31")
    reference = reference.rename(columns={"target_value": "deaths_best"})
    return reference[["country", "year", "deaths_best"]]


def evaluate_classifier_candidate(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    params: dict[str, object],
) -> tuple[dict[str, object], np.ndarray]:
    model = fit_classifier_model(train_df, feature_columns, target_column, params)
    probabilities = model.predict_proba(validation_df[feature_columns])[:, 1]
    actual = validation_df[target_column].astype(int)
    auc = float(roc_auc_score(actual, probabilities)) if actual.nunique() > 1 else np.nan
    row = {
        "component": target_column,
        "params_json": json.dumps(params, sort_keys=True),
        "brier": float(brier_score_loss(actual, probabilities)),
        "auc": auc,
        "mean_probability": float(np.mean(probabilities)),
    }
    return row, probabilities


def evaluate_regressor_candidate(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    feature_columns: list[str],
    params: dict[str, object],
) -> tuple[dict[str, object], np.ndarray]:
    model = fit_regressor_model(train_df, feature_columns, params)
    direct_deaths = np.expm1(model.predict(validation_df[feature_columns])).clip(min=0.0)
    preds_df = validation_df[["country", "forecast_year"]].copy()
    preds_df["year"] = pd.to_datetime(preds_df["forecast_year"].astype(int).astype(str) + "-12-31")
    preds_df["prediction"] = direct_deaths
    preds_df["deaths_best"] = validation_df["target_value"].to_numpy()
    metrics = compute_error_metrics(preds_df[["country", "year", "prediction", "deaths_best"]], validation_reference_frame(train_df))
    row = {
        "component": "severity_regressor",
        "params_json": json.dumps(params, sort_keys=True),
        **metrics,
        "mean_predicted_deaths": float(np.mean(direct_deaths)),
    }
    return row, direct_deaths


def binary_metrics(actual: pd.Series, probabilities: pd.Series, prefix: str) -> dict[str, float]:
    actual_values = actual.astype(int)
    probability_values = pd.to_numeric(probabilities, errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
    metrics = {
        f"{prefix}_brier": float(brier_score_loss(actual_values, probability_values)),
    }
    metrics[f"{prefix}_auc"] = (
        float(roc_auc_score(actual_values, probability_values)) if actual_values.nunique() > 1 else float("nan")
    )
    return metrics


def actuals_for_years(panel: pd.DataFrame, countries: list[str], years: list[int]) -> pd.DataFrame:
    actuals = panel[panel["country"].isin(countries) & panel["year_num"].isin(years)][["country", "year", "deaths_best"]].copy()
    actuals["year"] = pd.to_datetime(actuals["year"])
    return actuals


def actual_outcomes_for_years(panel: pd.DataFrame, countries: list[str], years: list[int]) -> pd.DataFrame:
    actuals = panel[panel["country"].isin(countries) & panel["year_num"].isin(years)].copy()
    actuals["year"] = pd.to_datetime(actuals["year"])
    state_deaths = pd.to_numeric(actuals["state_based_deaths"], errors="coerce").fillna(0) if "state_based_deaths" in actuals.columns else 0.0
    onesided_deaths = pd.to_numeric(actuals["onesided_deaths"], errors="coerce").fillna(0) if "onesided_deaths" in actuals.columns else 0.0
    intensity = pd.to_numeric(actuals["max_conflict_intensity"], errors="coerce").fillna(0) if "max_conflict_intensity" in actuals.columns else 0.0
    actuals["any_conflict_actual"] = (pd.to_numeric(actuals["deaths_best"], errors="coerce").fillna(0) > 0).astype(int)
    actuals["armed_conflict_actual"] = ((state_deaths + onesided_deaths) >= 25).astype(int)
    actuals["high_intensity_actual"] = (
        (pd.to_numeric(actuals["deaths_best"], errors="coerce").fillna(0) >= 1000)
        | (intensity >= 2)
    ).astype(int)
    keep = [
        "country",
        "year",
        "deaths_best",
        "any_conflict_actual",
        "armed_conflict_actual",
        "high_intensity_actual",
    ]
    return actuals[keep]


def recursive_forecast(
    model: Pipeline,
    panel: pd.DataFrame,
    countries: list[str],
    feature_columns: list[str],
    start_year: int,
    horizon: int,
) -> pd.DataFrame:
    histories: dict[str, list[float]] = {}
    region_lookup: dict[str, str] = {}
    for country in countries:
        country_history = panel[(panel["country"] == country) & (panel["year_num"] <= start_year)].sort_values("year_num")
        if country_history.empty:
            continue
        histories[country] = country_history["deaths_best"].astype(float).tolist()
        region_lookup[country] = str(country_history["primary_region_name"].iloc[-1])

    predictions: list[dict[str, object]] = []
    active_countries = sorted(histories)
    profile_lookup = build_static_feature_lookup(panel, feature_columns, up_to_year=start_year)
    for offset in range(1, horizon + 1):
        current_year = start_year + offset - 1
        forecast_year = current_year + 1
        feature_frame = build_recursive_feature_frame(
            countries=active_countries,
            histories=histories,
            region_lookup=region_lookup,
            current_year=current_year,
            feature_columns=feature_columns,
            profile_lookup=profile_lookup,
        )
        predicted_log = model.predict(feature_frame)
        predicted_deaths = np.expm1(predicted_log).clip(min=0.0)

        for country, prediction in zip(active_countries, predicted_deaths):
            histories[country].append(float(prediction))
            predictions.append(
                {
                    "country": country,
                    "year": pd.Timestamp(f"{forecast_year}-12-31"),
                    "prediction": float(prediction),
                }
            )

    return pd.DataFrame(predictions)


def recursive_two_stage_forecast(
    models: dict[str, Pipeline],
    panel: pd.DataFrame,
    countries: list[str],
    feature_columns: list[str],
    start_year: int,
    horizon: int,
    fatality_overrides: dict[tuple[str, int], dict] | None = None,
) -> pd.DataFrame:
    histories: dict[str, list[float]] = {}
    region_lookup: dict[str, str] = {}
    for country in countries:
        country_history = panel[(panel["country"] == country) & (panel["year_num"] <= start_year)].sort_values("year_num")
        if country_history.empty:
            continue
        histories[country] = country_history["deaths_best"].astype(float).tolist()
        region_lookup[country] = str(country_history["primary_region_name"].iloc[-1])

    predictions: list[dict[str, object]] = []
    active_countries = sorted(histories)
    profile_lookup = build_static_feature_lookup(panel, feature_columns, up_to_year=start_year)

    for offset in range(1, horizon + 1):
        current_year = start_year + offset - 1
        forecast_year = current_year + 1
        feature_frame = build_recursive_feature_frame(
            countries=active_countries,
            histories=histories,
            region_lookup=region_lookup,
            current_year=current_year,
            feature_columns=feature_columns,
            profile_lookup=profile_lookup,
        )
        X_frame = feature_frame[feature_columns]
        conflict_probability = models["conflict"].predict_proba(X_frame)[:, 1]
        armed_probability = models["armed"].predict_proba(X_frame)[:, 1]
        high_intensity_probability = models["high"].predict_proba(X_frame)[:, 1]
        direct_deaths = np.expm1(models["severity"].predict(X_frame)).clip(min=0.0)
        expected_deaths = conflict_probability * direct_deaths

        for index, country in enumerate(active_countries):
            override = (fatality_overrides or {}).get((country, forecast_year))
            prediction_source = "model_forecast"
            reported_fatalities = np.nan
            reported_casualties = np.nan
            output_deaths = float(direct_deaths[index])
            if override:
                reported_fatalities = float(override.get("reported_fatalities", 0.0))
                reported_casualties = float(override.get("reported_casualties", 0.0))
                output_deaths = max(output_deaths, reported_fatalities)
                conflict_probability[index] = max(float(conflict_probability[index]), 0.99)
                armed_probability[index] = max(float(armed_probability[index]), 0.95 if reported_fatalities >= 25 else 0.5)
                high_intensity_probability[index] = max(
                    float(high_intensity_probability[index]),
                    0.95 if reported_fatalities >= 1000 else 0.5,
                )
                expected_deaths[index] = conflict_probability[index] * output_deaths
                prediction_source = "reported_recent_overlay"

            histories[country].append(output_deaths)
            predictions.append(
                {
                    "country": country,
                    "year": pd.Timestamp(f"{forecast_year}-12-31"),
                    "prediction": output_deaths,
                    "model_prediction": float(direct_deaths[index]),
                    "expected_conflict_deaths": float(expected_deaths[index]),
                    "predicted_positive_deaths": output_deaths,
                    "conflict_probability": float(conflict_probability[index]),
                    "armed_conflict_probability": float(armed_probability[index]),
                    "high_intensity_probability": float(high_intensity_probability[index]),
                    "reported_fatalities": reported_fatalities,
                    "reported_casualties": reported_casualties,
                    "prediction_source": prediction_source,
                }
            )

    return pd.DataFrame(predictions)


def run_boosting_forecast(data_dir: str = "data", prediction_length: int = 7):
    data_path = Path(data_dir)
    panel = load_panel_features(data_dir)
    feature_columns = recursive_conflict_feature_columns(panel)
    supervised = build_boosting_supervised_frame(data_dir=data_dir, feature_columns=feature_columns)
    train_df, holdout_df = split_supervised_train_holdout(supervised, prediction_length=prediction_length)
    search_train, validation_df = split_supervised_train_holdout(train_df, prediction_length=prediction_length)

    search_rows: list[dict[str, object]] = []
    best_probabilities: dict[str, np.ndarray] = {}
    best_params: dict[str, dict[str, object]] = {}

    for component in ("target_any_conflict", "target_armed_conflict", "target_high_intensity"):
        candidate_rows: list[dict[str, object]] = []
        best_row: dict[str, object] | None = None
        best_probs: np.ndarray | None = None
        best_score: tuple[float, float] | None = None
        for params in classifier_candidate_params():
            row, probabilities = evaluate_classifier_candidate(
                train_df=search_train,
                validation_df=validation_df,
                feature_columns=feature_columns,
                target_column=component,
                params=params,
            )
            candidate_rows.append(row)
            score = (safe_float(row["brier"], default=np.inf), -safe_float(row["auc"], default=0.0))
            if best_score is None or score < best_score:
                best_score = score
                best_row = row
                best_probs = probabilities
        search_rows.extend(candidate_rows)
        if best_row is None or best_probs is None:
            raise ValueError(f"No classifier candidates were evaluated for {component}")
        best_probabilities[component] = best_probs
        best_params[component] = json.loads(str(best_row["params_json"]))

    best_regression_row: dict[str, object] | None = None
    best_regression_expected: np.ndarray | None = None
    best_regression_score: tuple[float, float] | None = None
    for params in regressor_candidate_params():
        row, expected_deaths = evaluate_regressor_candidate(
            train_df=search_train,
            validation_df=validation_df,
            feature_columns=feature_columns,
            params=params,
        )
        search_rows.append(row)
        score = (safe_float(row["MASE"], default=np.inf), safe_float(row["RMSE"], default=np.inf))
        if best_regression_score is None or score < best_regression_score:
            best_regression_score = score
            best_regression_row = row
            best_regression_expected = expected_deaths
    if best_regression_row is None or best_regression_expected is None:
        raise ValueError("No regressor candidates were evaluated")
    best_params["severity_regressor"] = json.loads(str(best_regression_row["params_json"]))

    search_df = pd.DataFrame(search_rows)
    search_df.to_csv(data_path / "boosting_search_results.csv", index=False)

    eligible_countries = sorted(set(train_df["country"]).intersection(holdout_df["country"]))
    train_subset = train_df[train_df["country"].isin(eligible_countries)].copy()
    holdout_years = sorted(holdout_df["forecast_year"].unique().tolist())
    start_year = min(holdout_years) - 1

    models = {
        "conflict": fit_classifier_model(train_subset, feature_columns, "target_any_conflict", best_params["target_any_conflict"]),
        "armed": fit_classifier_model(train_subset, feature_columns, "target_armed_conflict", best_params["target_armed_conflict"]),
        "high": fit_classifier_model(train_subset, feature_columns, "target_high_intensity", best_params["target_high_intensity"]),
        "severity": fit_regressor_model(train_subset, feature_columns, best_params["severity_regressor"]),
    }

    holdout_predictions = recursive_two_stage_forecast(
        models=models,
        panel=panel,
        countries=eligible_countries,
        feature_columns=feature_columns,
        start_year=start_year,
        horizon=prediction_length,
    )
    holdout_actuals = actual_outcomes_for_years(panel, eligible_countries, holdout_years)
    preds_df = holdout_predictions.merge(holdout_actuals, how="left", on=["country", "year"])
    metric_train = panel[(panel["country"].isin(eligible_countries)) & (panel["year_num"] <= start_year)][["country", "year", "deaths_best"]].copy()
    metrics = compute_error_metrics(preds_df, metric_train)
    metrics.update(binary_metrics(preds_df["any_conflict_actual"], preds_df["conflict_probability"], prefix="conflict"))
    metrics.update(binary_metrics(preds_df["armed_conflict_actual"], preds_df["armed_conflict_probability"], prefix="armed_conflict"))
    metrics.update(binary_metrics(preds_df["high_intensity_actual"], preds_df["high_intensity_probability"], prefix="high_intensity"))
    metrics["target_transform"] = "direct_deaths_with_staged_risk_boosting"
    metrics["feature_count"] = len(feature_columns)
    metrics["search_window"] = f"{int(validation_df['forecast_year'].min())}-{int(validation_df['forecast_year'].max())}"
    metrics["best_conflict_params"] = json.dumps(best_params["target_any_conflict"], sort_keys=True)
    metrics["best_armed_conflict_params"] = json.dumps(best_params["target_armed_conflict"], sort_keys=True)
    metrics["best_high_intensity_params"] = json.dumps(best_params["target_high_intensity"], sort_keys=True)
    metrics["best_severity_params"] = json.dumps(best_params["severity_regressor"], sort_keys=True)
    save_forecast_outputs(preds_df, metrics, data_dir, prefix="boosting")

    full_models = {
        "conflict": fit_classifier_model(supervised, feature_columns, "target_any_conflict", best_params["target_any_conflict"]),
        "armed": fit_classifier_model(supervised, feature_columns, "target_armed_conflict", best_params["target_armed_conflict"]),
        "high": fit_classifier_model(supervised, feature_columns, "target_high_intensity", best_params["target_high_intensity"]),
        "severity": fit_regressor_model(supervised, feature_columns, best_params["severity_regressor"]),
    }
    full_panel_max_year = int(panel["year_num"].max())
    fatality_overrides, _ = aggregate_recent_fatalities(data_dir)
    future_predictions = recursive_two_stage_forecast(
        models=full_models,
        panel=panel,
        countries=sorted(panel["country"].unique().tolist()),
        feature_columns=feature_columns,
        start_year=full_panel_max_year,
        horizon=prediction_length,
        fatality_overrides=fatality_overrides,
    )
    save_future_forecast(future_predictions, data_dir, prefix="boosting")
    return preds_df, metrics


if __name__ == "__main__":
    preds, metrics = run_boosting_forecast()
    print(metrics)
