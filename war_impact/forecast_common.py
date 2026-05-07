from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from war_impact.mdg_schema import outcome_indicator_columns


DEFAULT_FORECAST_HORIZON = 7
CONTEXT_PREFIXES = ("gov_", "hum_", "clim_")
STATIC_PROFILE_COLUMNS = (
    "state_death_share",
    "non_state_death_share",
    "onesided_death_share",
    "armed_conflict_share",
    "armed_conflict_relevance_score",
    "conflict_diversity",
    "max_conflict_intensity",
    "avg_conflict_intensity",
    "conflict_count",
    "issue_count",
    "active_issue_count",
    "issue_tier1_diversity",
    "non_state_pressure_score",
    "gov_fragility_score",
    "humanitarian_stress_score",
    "climate_stress_score",
    "context_fragility_score",
)


def normalize_metric_value(metric_name: str, value: float) -> float:
    numeric_value = float(value)
    if metric_name.upper() == "MASE" and numeric_value < 0:
        return abs(numeric_value)
    return numeric_value


def load_panel_features(data_dir: str = "data") -> pd.DataFrame:
    input_path = Path(data_dir) / "conflict_features.csv"
    df = pd.read_csv(input_path)
    df["year"] = pd.to_datetime(df["year"])
    df["year_num"] = df["year"].dt.year
    df = df.sort_values(["country", "year"]).reset_index(drop=True)
    return df


def load_univariate_forecast_frame(data_dir: str = "data") -> pd.DataFrame:
    df = load_panel_features(data_dir)[["country", "year", "deaths_best"]].copy()
    return df.sort_values(["country", "year"]).reset_index(drop=True)


def recursive_conflict_feature_columns(df: pd.DataFrame) -> list[str]:
    base_columns = [
        "country",
        "primary_region_name",
        "year_num",
        "deaths_best",
        "log_deaths_best",
        "armed_conflict_deaths",
        "log_armed_conflict_deaths",
        "armed_conflict_presence",
        "high_intensity_conflict",
        "war_presence",
        "war_onset",
        "war_termination",
        "deaths_change_1y",
        "deaths_pct_change_1y",
        "cumulative_conflict_years",
        "consecutive_conflict_years",
        "consecutive_peace_years",
        "years_since_last_conflict",
        "years_since_last_onset",
        "regional_conflict_deaths_excl_self",
        "regional_war_country_count_excl_self",
        "conflict_exposure_score",
        "conflict_inertia_score",
        "recent_conflict_activity_score",
        "regional_conflict_pressure_log",
        "regional_war_pressure_score",
        "regional_instability_trend",
        "armed_regional_pressure",
        "war_context_stress",
        "escalation_pressure_score",
        "escalation_momentum_score",
    ]
    dynamic_columns = [
        column
        for column in df.columns
        if column.startswith("deaths_best_lag_")
        or column.startswith("deaths_best_")
        or column.startswith("armed_conflict_deaths_")
        or column.startswith("armed_conflict_presence_")
        or column.startswith("high_intensity_conflict_")
        or column.startswith("war_presence_")
        or column.startswith("regional_conflict_deaths_excl_self_")
        or column.startswith("regional_conflict_count_excl_self_")
        or column.startswith("regional_war_country_count_excl_self_")
    ]
    static_columns = [
        column
        for column in df.columns
        if (
            (column.startswith(CONTEXT_PREFIXES) or column in STATIC_PROFILE_COLUMNS)
            and pd.api.types.is_numeric_dtype(df[column])
        )
    ]
    selected: list[str] = []
    for column in base_columns + dynamic_columns + static_columns:
        if column in df.columns and column not in selected:
            selected.append(column)
    return selected


def static_feature_columns(df: pd.DataFrame, feature_columns: list[str] | None = None) -> list[str]:
    columns = feature_columns if feature_columns is not None else df.columns.tolist()
    selected: list[str] = []
    for column in columns:
        if (
            column in df.columns
            and pd.api.types.is_numeric_dtype(df[column])
            and (column.startswith(CONTEXT_PREFIXES) or column in STATIC_PROFILE_COLUMNS)
        ):
            selected.append(column)
    return selected


def build_static_feature_lookup(
    panel: pd.DataFrame,
    feature_columns: list[str],
    up_to_year: int,
) -> dict[str, dict[str, float]]:
    selected_columns = static_feature_columns(panel, feature_columns)
    if not selected_columns:
        return {}

    subset = panel[panel["year_num"] <= up_to_year].copy()
    lookup: dict[str, dict[str, float]] = {}
    for country, country_df in subset.groupby("country"):
        latest = country_df.sort_values("year_num").iloc[-1]
        lookup[str(country)] = {
            column: float(pd.to_numeric(latest[column], errors="coerce")) if pd.notna(latest[column]) else 0.0
            for column in selected_columns
        }
    return lookup


def context_feature_columns(df: pd.DataFrame, feature_columns: list[str] | None = None) -> list[str]:
    return [column for column in static_feature_columns(df, feature_columns) if column.startswith(CONTEXT_PREFIXES)]


def build_static_context_lookup(
    panel: pd.DataFrame,
    feature_columns: list[str],
    up_to_year: int,
) -> dict[str, dict[str, float]]:
    return build_static_feature_lookup(panel, feature_columns, up_to_year)


def build_next_year_supervised_frame(
    data_dir: str = "data",
    target_column: str = "deaths_best",
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    panel = load_panel_features(data_dir)
    if feature_columns is None:
        feature_columns = recursive_conflict_feature_columns(panel)

    required_columns = ["country", "year", "year_num", target_column]
    available_feature_columns = [column for column in feature_columns if column in panel.columns]
    selected_columns: list[str] = []
    for column in required_columns + available_feature_columns:
        if column not in selected_columns:
            selected_columns.append(column)
    working = panel[selected_columns].copy()
    working["forecast_year"] = working["year_num"] + 1
    working["target_value"] = working.groupby("country")[target_column].shift(-1)
    working = working.dropna(subset=["target_value"]).reset_index(drop=True)
    return working


def split_train_test(
    df: pd.DataFrame,
    prediction_length: int = DEFAULT_FORECAST_HORIZON,
    min_history_multiplier: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    min_series_length = (min_history_multiplier * prediction_length) + 1
    series_lengths = df.groupby("country").size()
    eligible_countries = series_lengths[series_lengths >= min_series_length].index
    excluded_countries = series_lengths[series_lengths < min_series_length]

    eligible_df = df[df["country"].isin(eligible_countries)].copy()
    if eligible_df.empty:
        raise ValueError(
            f"No time series have at least {min_series_length} observations. "
            "Reduce prediction_length or provide longer country histories."
        )

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, country_df in eligible_df.groupby("country"):
        country_df = country_df.sort_values("year").reset_index(drop=True)
        train_parts.append(country_df.iloc[:-prediction_length].copy())
        test_parts.append(country_df.iloc[-prediction_length:].copy())

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return eligible_df, train_df, test_df, excluded_countries


def split_supervised_train_holdout(
    supervised: pd.DataFrame,
    prediction_length: int = DEFAULT_FORECAST_HORIZON,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    max_forecast_year = int(supervised["forecast_year"].max())
    holdout_start = max_forecast_year - prediction_length + 1
    train_df = supervised[supervised["forecast_year"] < holdout_start].copy()
    holdout_df = supervised[supervised["forecast_year"] >= holdout_start].copy()
    if train_df.empty or holdout_df.empty:
        raise ValueError("Not enough historical rows to build supervised train/holdout splits")
    return train_df, holdout_df


def compute_error_metrics(predictions: pd.DataFrame, train_df: pd.DataFrame) -> dict[str, float]:
    preds = pd.DataFrame(predictions).copy()
    preds["prediction"] = pd.to_numeric(preds["prediction"], errors="coerce")
    preds["deaths_best"] = pd.to_numeric(preds["deaths_best"], errors="coerce")
    preds = preds.dropna(subset=["prediction", "deaths_best"])
    if preds.empty:
        raise ValueError("No valid predictions were available for metric computation")

    abs_error = (preds["prediction"] - preds["deaths_best"]).abs()
    sq_error = (preds["prediction"] - preds["deaths_best"]) ** 2

    denominator = (
        train_df.sort_values(["country", "year"])
        .groupby("country")["deaths_best"]
        .apply(lambda series: series.diff().abs().dropna().mean())
        .replace(0, np.nan)
    )
    preds = preds.merge(denominator.rename("mase_denom"), how="left", left_on="country", right_index=True)

    smape_denom = preds["prediction"].abs() + preds["deaths_best"].abs()
    smape = np.where(smape_denom == 0, np.nan, 2 * abs_error / smape_denom)

    metrics = {
        "MAE": float(abs_error.mean()),
        "RMSE": float(np.sqrt(sq_error.mean())),
        "WAPE": float(abs_error.sum() / max(preds["deaths_best"].abs().sum(), 1.0)),
        "sMAPE": float(np.nanmean(smape)),
        "MASE": float(np.nanmean(abs_error / preds["mase_denom"])),
        "n_forecasts": int(len(preds)),
        "n_countries": int(preds["country"].nunique()),
    }
    return metrics


def outcome_free_columns(df: pd.DataFrame) -> list[str]:
    excluded_columns = set(outcome_indicator_columns())
    return [column for column in df.columns if column not in excluded_columns]


def filter_covariates(df: pd.DataFrame, min_nonzero_ratio: float = 0.05) -> pd.DataFrame:
    kept_columns = ["country", "year", "deaths_best"]
    row_count = len(df)
    for column in df.columns:
        if column in kept_columns:
            continue

        series = df[column]
        if not pd.api.types.is_numeric_dtype(series):
            continue
        if series.nunique(dropna=True) <= 1:
            continue

        nonzero_ratio = float((series.fillna(0) != 0).mean()) if row_count else 0.0
        if column.startswith("gdelt_") and nonzero_ratio < min_nonzero_ratio:
            continue

        kept_columns.append(column)
    return df[kept_columns].copy()


def save_forecast_outputs(
    preds_df: pd.DataFrame,
    metrics: dict[str, float],
    data_dir: str,
    prefix: str,
) -> tuple[str, str]:
    data_path = Path(data_dir)
    result_path = data_path / f"{prefix}_forecast_results.csv"
    metric_path = data_path / f"{prefix}_forecast_metrics.json"

    preds_df.to_csv(result_path, index=False)
    with metric_path.open("w") as handle:
        json.dump(metrics, handle, indent=2)

    return str(result_path), str(metric_path)


def save_future_forecast(preds_df: pd.DataFrame, data_dir: str, prefix: str) -> str:
    output_path = Path(data_dir) / f"{prefix}_future_forecast.csv"
    preds_df.to_csv(output_path, index=False)
    return str(output_path)


def build_comparison_row(model_name: str, metrics: dict[str, float]) -> dict[str, float | str]:
    row = {"model": model_name}
    row.update(metrics)
    return row
