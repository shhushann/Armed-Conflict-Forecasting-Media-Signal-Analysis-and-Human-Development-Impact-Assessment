from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from war_impact.boosting_forecast import build_model, build_recursive_feature_frame
from war_impact.forecast_common import (
    DEFAULT_FORECAST_HORIZON,
    build_static_context_lookup,
    load_panel_features,
    recursive_conflict_feature_columns,
)
from war_impact.mdg_schema import MDG_GOALS


FORECAST_HORIZON = DEFAULT_FORECAST_HORIZON


def indicator_specs() -> list[dict]:
    specs: list[dict] = []
    for goal in MDG_GOALS:
        for indicator in goal.outcome_indicators:
            specs.append(
                {
                    "goal_id": goal.goal_id,
                    "goal_short_name": goal.short_name,
                    "goal_title": goal.title,
                    "indicator": indicator.column,
                    "indicator_label": indicator.label,
                    "higher_is_worse": indicator.higher_is_worse,
                }
            )
    return specs


def safe_indicator_training_frame(panel: pd.DataFrame, indicator: str, feature_columns: list[str]) -> pd.DataFrame:
    selected_columns: list[str] = []
    for column in ["country", "year", "year_num", "primary_region_name", indicator] + [
        column for column in feature_columns if column in panel.columns
    ]:
        if column not in selected_columns:
            selected_columns.append(column)
    df = panel[selected_columns].copy()
    df["indicator_lag_1"] = df.groupby("country")[indicator].shift(1)
    df = df.dropna(subset=[indicator, "indicator_lag_1"]).reset_index(drop=True)
    return df


def metric_frame(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    abs_error = np.abs(predicted - actual.to_numpy())
    sq_error = (predicted - actual.to_numpy()) ** 2
    return {
        "MAE": float(abs_error.mean()),
        "RMSE": float(np.sqrt(sq_error.mean())),
        "observations": int(len(actual)),
    }


def select_best_conflict_model(data_dir: str) -> str:
    required_future_year = 2031
    comparison_path = Path(data_dir) / "forecast_model_comparison.csv"
    if not comparison_path.exists():
        return "boosting"
    comparison = pd.read_csv(comparison_path)
    valid = comparison[pd.to_numeric(comparison.get("MASE"), errors="coerce").notna()].copy()
    if valid.empty:
        return "boosting"
    valid["MASE"] = pd.to_numeric(valid["MASE"], errors="coerce")
    valid["RMSE"] = pd.to_numeric(valid["RMSE"], errors="coerce")
    coverage = []
    for model in valid["model"].astype(str):
        future_path = Path(data_dir) / f"{model}_future_forecast.csv"
        if not future_path.exists():
            coverage.append(0)
            continue
        years = pd.to_datetime(pd.read_csv(future_path, usecols=["year"])["year"], errors="coerce").dt.year
        coverage.append(int(years.max()) if years.notna().any() else 0)
    valid["future_max_year"] = coverage
    full_horizon = valid[valid["future_max_year"] >= required_future_year]
    if not full_horizon.empty:
        valid = full_horizon
    valid = valid.sort_values(["MASE", "RMSE", "model"], na_position="last")
    return str(valid.iloc[0]["model"])


def load_future_conflict_forecast(data_dir: str, model_name: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{model_name}_future_forecast.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Future conflict forecast file not found for model '{model_name}': {path}"
        )
    df = pd.read_csv(path)
    df["year"] = pd.to_datetime(df["year"])
    df["forecast_year"] = df["year"].dt.year
    return df


def initial_conflict_histories(panel: pd.DataFrame) -> tuple[dict[str, list[float]], dict[str, str]]:
    histories: dict[str, list[float]] = {}
    region_lookup: dict[str, str] = {}
    for country, country_df in panel.groupby("country"):
        country_df = country_df.sort_values("year_num")
        histories[country] = country_df["deaths_best"].astype(float).tolist()
        region_lookup[country] = str(country_df["primary_region_name"].iloc[-1])
    return histories, region_lookup


def initial_indicator_state(panel: pd.DataFrame, indicator: str) -> dict[str, float]:
    state: dict[str, float] = {}
    for country, country_df in panel.groupby("country"):
        country_df = country_df.sort_values("year_num").copy()
        country_df[indicator] = country_df[indicator].ffill()
        if country_df[indicator].notna().any():
            state[country] = float(country_df[indicator].dropna().iloc[-1])
    return state


def future_years_from_forecast(conflict_forecast: pd.DataFrame) -> list[int]:
    years = sorted(conflict_forecast["forecast_year"].unique().tolist())
    return [int(year) for year in years]


def scenario_conflict_path(
    conflict_forecast: pd.DataFrame,
    countries: list[str],
    future_years: list[int],
    scenario: str,
) -> dict[tuple[str, int], float]:
    if scenario == "war_forecast":
        mapping = {
            (str(row.country), int(row.forecast_year)): float(row.prediction)
            for row in conflict_forecast.itertuples(index=False)
        }
        return {
            (country, year): mapping.get((country, year), 0.0)
            for country in countries
            for year in future_years
        }
    if scenario == "no_new_war":
        return {(country, year): 0.0 for country in countries for year in future_years}
    raise ValueError(f"Unknown scenario: {scenario}")


def forecast_indicator_scenario(
    model,
    panel: pd.DataFrame,
    indicator: str,
    feature_columns: list[str],
    conflict_path: dict[tuple[str, int], float],
    future_years: list[int],
) -> pd.DataFrame:
    countries = sorted(panel["country"].unique().tolist())
    conflict_histories, region_lookup = initial_conflict_histories(panel)
    indicator_state = initial_indicator_state(panel, indicator)
    active_countries = [country for country in countries if country in indicator_state]
    context_lookup = build_static_context_lookup(panel, feature_columns, up_to_year=int(panel["year_num"].max()))

    rows: list[dict] = []
    for forecast_year in future_years:
        for country in active_countries:
            conflict_histories[country].append(float(conflict_path.get((country, forecast_year), 0.0)))

        conflict_features = build_recursive_feature_frame(
            countries=active_countries,
            histories=conflict_histories,
            region_lookup=region_lookup,
            current_year=forecast_year,
            feature_columns=feature_columns,
            profile_lookup=context_lookup,
        )
        conflict_features["indicator_lag_1"] = conflict_features["country"].map(indicator_state)
        predicted_indicator = model.predict(conflict_features[feature_columns + ["indicator_lag_1"]])

        for country, prediction in zip(conflict_features["country"], predicted_indicator):
            indicator_state[str(country)] = float(prediction)
            rows.append(
                {
                    "country": str(country),
                    "year": int(forecast_year),
                    "indicator": indicator,
                    "predicted_value": float(prediction),
                }
            )

    return pd.DataFrame(rows)


def summarize_impact_forecast(detail: pd.DataFrame, spec_lookup: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict] = []
    group_columns = ["country", "goal_id", "goal_short_name", "goal_title", "indicator", "indicator_label"]
    for keys, group in detail.groupby(group_columns):
        group = group.sort_values("year")
        latest = group.iloc[-1]
        short_term = group[group["year"].isin(sorted(group["year"].unique())[:2])]
        summary_rows.append(
            {
                "country": keys[0],
                "goal_id": keys[1],
                "goal_short_name": keys[2],
                "goal_title": keys[3],
                "indicator": keys[4],
                "indicator_label": keys[5],
                "conflict_model": latest["conflict_model"],
                "latest_forecast_year": int(latest["year"]),
                "latest_war_value": float(latest["war_forecast_value"]),
                "latest_no_war_value": float(latest["no_war_value"]),
                "latest_delta": float(latest["forecast_delta"]),
                "latest_harm_delta": float(latest["forecast_harm_delta"]),
                "short_term_harm_delta_mean": float(short_term["forecast_harm_delta"].mean()),
                "long_term_harm_delta_end": float(latest["forecast_harm_delta"]),
                "cumulative_harm_delta": float(group["forecast_harm_delta"].sum()),
            }
        )

    indicator_summary = pd.DataFrame(summary_rows)
    country_summary = (
        indicator_summary.groupby(["country", "goal_id", "goal_short_name", "goal_title"], as_index=False)
        .agg(
            indicators_used=("indicator", "nunique"),
            latest_harm_delta_mean=("latest_harm_delta", "mean"),
            short_term_harm_delta_mean=("short_term_harm_delta_mean", "mean"),
            long_term_harm_delta_end_mean=("long_term_harm_delta_end", "mean"),
            cumulative_harm_delta_mean=("cumulative_harm_delta", "mean"),
        )
    )
    return indicator_summary, country_summary


def run_impact_forecast(data_dir: str = "data", conflict_model_name: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    panel = load_panel_features(data_dir)
    base_feature_columns = recursive_conflict_feature_columns(panel)
    if conflict_model_name is None:
        conflict_model_name = select_best_conflict_model(data_dir)

    conflict_forecast = load_future_conflict_forecast(data_dir, conflict_model_name)
    forecast_years = future_years_from_forecast(conflict_forecast)

    detail_frames: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    spec_lookup = {spec["indicator"]: spec for spec in indicator_specs()}

    for spec in indicator_specs():
        indicator = spec["indicator"]
        if indicator not in panel.columns:
            continue

        training = safe_indicator_training_frame(panel, indicator, base_feature_columns)
        if training.empty or training["country"].nunique() < 10 or len(training) < 100:
            continue

        feature_columns = [column for column in base_feature_columns if column in training.columns] + ["indicator_lag_1"]
        holdout_cutoff = int(panel["year_num"].max()) - 4
        train_df = training[training["year_num"] < holdout_cutoff].copy()
        test_df = training[training["year_num"] >= holdout_cutoff].copy()
        if train_df.empty or test_df.empty:
            continue

        model = build_model(feature_columns)
        model.fit(train_df[feature_columns], train_df[indicator])
        test_predictions = model.predict(test_df[feature_columns])
        metric = metric_frame(test_df[indicator], test_predictions)
        metric_rows.append(
            {
                "indicator": indicator,
                "indicator_label": spec["indicator_label"],
                "goal_id": spec["goal_id"],
                "goal_short_name": spec["goal_short_name"],
                **metric,
            }
        )

        final_model = build_model(feature_columns)
        final_model.fit(training[feature_columns], training[indicator])

        war_path = scenario_conflict_path(conflict_forecast, sorted(panel["country"].unique().tolist()), forecast_years, "war_forecast")
        no_war_path = scenario_conflict_path(conflict_forecast, sorted(panel["country"].unique().tolist()), forecast_years, "no_new_war")

        war_forecast = forecast_indicator_scenario(
            model=final_model,
            panel=panel,
            indicator=indicator,
            feature_columns=[column for column in base_feature_columns if column in training.columns],
            conflict_path=war_path,
            future_years=forecast_years,
        ).rename(columns={"predicted_value": "war_forecast_value"})
        no_war_forecast = forecast_indicator_scenario(
            model=final_model,
            panel=panel,
            indicator=indicator,
            feature_columns=[column for column in base_feature_columns if column in training.columns],
            conflict_path=no_war_path,
            future_years=forecast_years,
        ).rename(columns={"predicted_value": "no_war_value"})

        detail = war_forecast.merge(no_war_forecast, how="inner", on=["country", "year", "indicator"])
        detail["goal_id"] = spec["goal_id"]
        detail["goal_short_name"] = spec["goal_short_name"]
        detail["goal_title"] = spec["goal_title"]
        detail["indicator_label"] = spec["indicator_label"]
        detail["conflict_model"] = conflict_model_name
        detail["forecast_delta"] = detail["war_forecast_value"] - detail["no_war_value"]
        detail["forecast_harm_delta"] = (
            detail["forecast_delta"] if spec["higher_is_worse"] else -detail["forecast_delta"]
        )
        detail_frames.append(detail)

    if not detail_frames:
        raise ValueError("No forecastable MDG indicators had enough historical coverage for future impact forecasting")

    detail_df = pd.concat(detail_frames, ignore_index=True)
    indicator_summary, country_summary = summarize_impact_forecast(detail_df, spec_lookup)
    metric_df = pd.DataFrame(metric_rows).sort_values(["goal_id", "indicator"])

    detail_df.to_csv(data_path / "mdg_impact_forecast_detail.csv", index=False)
    indicator_summary.to_csv(data_path / "mdg_impact_forecast_summary.csv", index=False)
    country_summary.to_csv(data_path / "mdg_impact_forecast_country_summary.csv", index=False)
    metric_df.to_csv(data_path / "mdg_impact_forecast_metrics.csv", index=False)
    return detail_df, indicator_summary, country_summary


if __name__ == "__main__":
    detail, indicator_summary, country_summary = run_impact_forecast()
    print("Built future MDG impact forecast files")
    print(indicator_summary.head())
