from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from war_impact.mdg_schema import outcome_indicator_columns, pathway_feature_columns


LAG_WINDOWS = (1, 2, 3)
ROLLING_WINDOWS = (3, 5, 10)


def consecutive_run_lengths(values: pd.Series, active_value: int) -> pd.Series:
    counts: list[int] = []
    streak = 0
    for value in values.astype(int).tolist():
        if value == active_value:
            streak += 1
        else:
            streak = 0
        counts.append(streak)
    return pd.Series(counts, index=values.index)


def years_since_last_event(values: pd.Series) -> pd.Series:
    result: list[float] = []
    years = np.nan
    for value in values.astype(int).tolist():
        if value == 1:
            years = 0
        elif np.isnan(years):
            years = np.nan
        else:
            years += 1
        result.append(years)
    return pd.Series(result, index=values.index)


def build_features(data_dir: str = "data") -> str:
    path = Path(data_dir) / "conflict_unified.csv"
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df["year"] = pd.to_datetime(df["year"].astype(str) + "-12-31")
    df = df.sort_values(["country", "year"]).reset_index(drop=True)

    death_columns = [column for column in ["deaths_best", "state_based_deaths", "non_state_deaths", "onesided_deaths"] if column in df.columns]
    if "deaths_best" not in df.columns and death_columns:
        df["deaths_best"] = df[death_columns].sum(axis=1)

    if "deaths_best" not in df.columns:
        raise ValueError("conflict_unified.csv must include deaths_best or death component columns")

    df["war_presence"] = (df["deaths_best"] > 0).astype(int)
    previous_deaths = df.groupby("country")["deaths_best"].shift(1).fillna(0)
    df["war_onset"] = ((df["deaths_best"] > 0) & (previous_deaths == 0)).astype(int)
    df["war_termination"] = ((df["deaths_best"] == 0) & (previous_deaths > 0)).astype(int)
    df["conflict_diversity"] = (
        (df.get("state_based_deaths", 0) > 0).astype(int)
        + (df.get("non_state_deaths", 0) > 0).astype(int)
        + (df.get("onesided_deaths", 0) > 0).astype(int)
    )
    if "primary_region_name" in df.columns:
        df["primary_region_name"] = df["primary_region_name"].fillna("").astype(str).str.strip()
        regional_agg = {
            "region_total_deaths": ("deaths_best", "sum"),
            "region_total_conflict_count": ("conflict_count", "sum"),
            "region_total_issue_count": ("issue_count", "sum"),
            "region_total_war_countries": ("war_presence", "sum"),
        }
        if "gdelt_conflict_event_count" in df.columns:
            regional_agg["region_total_gdelt_conflict_event_count"] = ("gdelt_conflict_event_count", "sum")
        regional_totals = df.groupby(["primary_region_name", "year"], dropna=False).agg(**regional_agg).reset_index()
        df = df.merge(regional_totals, how="left", on=["primary_region_name", "year"])
        df["regional_conflict_deaths_excl_self"] = df["region_total_deaths"] - df["deaths_best"]
        df["regional_conflict_count_excl_self"] = df["region_total_conflict_count"] - df.get("conflict_count", 0)
        df["regional_issue_count_excl_self"] = df["region_total_issue_count"] - df.get("issue_count", 0)
        df["regional_war_country_count_excl_self"] = df["region_total_war_countries"] - df["war_presence"]
        if "gdelt_conflict_event_count" in df.columns:
            df["regional_gdelt_conflict_event_count_excl_self"] = (
                df["region_total_gdelt_conflict_event_count"] - df["gdelt_conflict_event_count"]
            )
        df = df.drop(
            columns=[
                "region_total_deaths",
                "region_total_conflict_count",
                "region_total_issue_count",
                "region_total_war_countries",
                "region_total_gdelt_conflict_event_count",
            ],
            errors="ignore",
        )

    total_deaths = df["deaths_best"].replace(0, np.nan)

    def series_or_zero(column: str) -> pd.Series:
        if column in df.columns:
            return pd.to_numeric(df[column], errors="coerce").fillna(0)
        return pd.Series(np.zeros(len(df)), index=df.index, dtype=float)

    for column, alias in (
        ("state_based_deaths", "state"),
        ("non_state_deaths", "non_state"),
        ("onesided_deaths", "onesided"),
    ):
        if column in df.columns:
            df[f"{alias}_death_share"] = df[column] / total_deaths
    if {"state_based_deaths", "onesided_deaths"}.issubset(df.columns):
        df["armed_conflict_deaths"] = df["state_based_deaths"].fillna(0) + df["onesided_deaths"].fillna(0)
    else:
        df["armed_conflict_deaths"] = df["deaths_best"].fillna(0)
    df["armed_conflict_presence"] = (df["armed_conflict_deaths"] > 0).astype(int)
    df["armed_conflict_share"] = df["armed_conflict_deaths"] / total_deaths
    df["armed_conflict_relevance_score"] = (
        0.65 * series_or_zero("state_death_share")
        + 0.25 * series_or_zero("onesided_death_share")
        + 0.10 * series_or_zero("non_state_death_share")
    )
    df["non_state_pressure_score"] = np.log1p(series_or_zero("non_state_deaths"))
    if "max_conflict_intensity" in df.columns:
        df["high_intensity_conflict"] = ((df["deaths_best"] >= 1000) | (df["max_conflict_intensity"] >= 2)).astype(int)
    else:
        df["high_intensity_conflict"] = (df["deaths_best"] >= 1000).astype(int)

    issue_tier_columns = [column for column in df.columns if column.startswith("issue_tier1_")]
    if issue_tier_columns:
        df["issue_tier1_diversity"] = (df[issue_tier_columns].fillna(0) > 0).sum(axis=1)

    governance_columns = [column for column in df.columns if column.startswith("gov_wgi_") and column.endswith("_est")]
    if governance_columns:
        df["gov_wgi_mean_est"] = df[governance_columns].mean(axis=1, skipna=True)
        df["gov_fragility_score"] = (-df["gov_wgi_mean_est"]).clip(lower=0)

    humanitarian_outflow_columns = [column for column in ["hum_refugee_outflow", "hum_asylum_outflow", "hum_idps"] if column in df.columns]
    if humanitarian_outflow_columns:
        df["hum_displacement_pressure"] = np.log1p(df[humanitarian_outflow_columns].fillna(0).sum(axis=1))

    humanitarian_inflow_columns = [column for column in ["hum_refugee_inflow", "hum_asylum_inflow"] if column in df.columns]
    if humanitarian_inflow_columns:
        df["hum_hosting_pressure"] = np.log1p(df[humanitarian_inflow_columns].fillna(0).sum(axis=1))
    df["humanitarian_stress_score"] = (
        series_or_zero("hum_displacement_pressure")
        + 0.5 * series_or_zero("hum_hosting_pressure")
    )
    df["climate_stress_score"] = (
        series_or_zero("clim_tas_anomaly_10y").abs()
        + series_or_zero("clim_pr_anomaly_10y").abs()
        + 1.5 * series_or_zero("clim_dry_shock_flag")
    )
    df["context_fragility_score"] = (
        series_or_zero("gov_fragility_score")
        + 0.35 * df["humanitarian_stress_score"].fillna(0)
        + 0.25 * df["climate_stress_score"].fillna(0)
    )

    lag_columns = [
        column
        for column in (
            [
                "deaths_best",
                "armed_conflict_deaths",
                "armed_conflict_presence",
                "state_based_deaths",
                "non_state_deaths",
                "onesided_deaths",
                "conflict_count",
                "record_count",
                "max_conflict_intensity",
                "avg_conflict_intensity",
                "issue_count",
                "issue_record_count",
                "active_issue_count",
                "conflict_diversity",
                "armed_conflict_share",
                "armed_conflict_relevance_score",
                "non_state_pressure_score",
                "gov_fragility_score",
                "humanitarian_stress_score",
                "climate_stress_score",
                "context_fragility_score",
                "high_intensity_conflict",
                "regional_conflict_deaths_excl_self",
                "regional_conflict_count_excl_self",
                "regional_issue_count_excl_self",
                "regional_war_country_count_excl_self",
                "regional_gdelt_conflict_event_count_excl_self",
            ]
            + pathway_feature_columns()
            + [column for column in df.columns if column.startswith("gdelt_")]
        )
        if column in df.columns
    ]

    generated_features: dict[str, pd.Series] = {}
    group = df.groupby("country", group_keys=False)
    for column in lag_columns:
        for lag in LAG_WINDOWS:
            generated_features[f"{column}_lag_{lag}"] = group[column].shift(lag)

    rolling_sum_columns = [
        column
        for column in (
            [
                "deaths_best",
                "armed_conflict_deaths",
                "armed_conflict_presence",
                "high_intensity_conflict",
                "state_based_deaths",
                "non_state_deaths",
                "onesided_deaths",
                "conflict_count",
                "issue_count",
                "active_issue_count",
                "regional_conflict_deaths_excl_self",
                "regional_conflict_count_excl_self",
                "regional_issue_count_excl_self",
                "regional_war_country_count_excl_self",
            ]
            + pathway_feature_columns()
            + [
                column
                for column in df.columns
                if column.startswith("gdelt_")
                and (
                    column.endswith("_count")
                    or column.endswith("_sum")
                    or column.endswith("_days")
                )
            ]
        )
        if column in df.columns
    ]

    for column in rolling_sum_columns:
        for window in ROLLING_WINDOWS:
            generated_features[f"{column}_{window}y_sum"] = group[column].transform(
                lambda series, rolling_window=window: series.rolling(rolling_window, min_periods=1).sum().shift(1)
            )

    for window in (3, 5):
        generated_features[f"war_presence_{window}y_sum"] = group["war_presence"].transform(
            lambda series, rolling_window=window: series.rolling(rolling_window, min_periods=1).sum().shift(1)
        )
        generated_features[f"armed_conflict_presence_{window}y_sum"] = group["armed_conflict_presence"].transform(
            lambda series, rolling_window=window: series.rolling(rolling_window, min_periods=1).sum().shift(1)
        )
        generated_features[f"high_intensity_conflict_{window}y_sum"] = group["high_intensity_conflict"].transform(
            lambda series, rolling_window=window: series.rolling(rolling_window, min_periods=1).sum().shift(1)
        )

    generated_features["conflict_exposure_score"] = (
        df["deaths_best"].fillna(0.0)
        + 0.25 * generated_features["deaths_best_lag_1"].fillna(0.0)
        + 0.1 * generated_features["deaths_best_3y_sum"].fillna(0.0)
        + 1.0 * generated_features["war_presence_3y_sum"].fillna(0.0)
    )
    generated_features["conflict_inertia_score"] = (
        np.log1p(generated_features["deaths_best_lag_1"].fillna(0.0))
        + 0.45 * generated_features["war_presence_3y_sum"].fillna(0.0)
        + 0.25 * np.log1p(generated_features["armed_conflict_deaths_3y_sum"].fillna(0.0))
    )
    generated_features["recent_conflict_activity_score"] = (
        np.log1p(generated_features["deaths_best_lag_1"].fillna(0.0))
        + 0.60 * np.log1p(generated_features["deaths_best_lag_2"].fillna(0.0))
        + 0.30 * np.log1p(generated_features["deaths_best_lag_3"].fillna(0.0))
        + 0.50 * generated_features["war_presence_3y_sum"].fillna(0.0)
        + 0.35 * generated_features["high_intensity_conflict_3y_sum"].fillna(0.0)
    )
    generated_features["regional_conflict_pressure_log"] = np.log1p(
        series_or_zero("regional_conflict_deaths_excl_self").clip(lower=0.0)
    )
    generated_features["regional_war_pressure_score"] = (
        generated_features["regional_conflict_pressure_log"]
        + series_or_zero("regional_war_country_count_excl_self")
    )
    regional_lag_1 = generated_features.get(
        "regional_conflict_deaths_excl_self_lag_1",
        pd.Series(0.0, index=df.index),
    ).fillna(0.0)
    regional_lag_3 = generated_features.get(
        "regional_conflict_deaths_excl_self_lag_3",
        pd.Series(0.0, index=df.index),
    ).fillna(0.0)
    generated_features["regional_instability_trend"] = (
        np.log1p(regional_lag_1.clip(lower=0.0))
        - np.log1p(regional_lag_3.clip(lower=0.0))
        + 0.30 * generated_features["regional_war_pressure_score"].fillna(0.0)
    )
    generated_features["armed_regional_pressure"] = (
        series_or_zero("armed_conflict_relevance_score")
        * generated_features["regional_conflict_pressure_log"].fillna(0.0)
    )
    generated_features["war_context_stress"] = (
        df["war_presence"].fillna(0.0)
        * series_or_zero("context_fragility_score")
    )
    generated_features["escalation_pressure_score"] = (
        series_or_zero("armed_conflict_relevance_score")
        * (1.0 + generated_features["regional_war_pressure_score"].fillna(0.0))
        + 0.5 * series_or_zero("context_fragility_score")
        + 0.3 * generated_features["high_intensity_conflict_3y_sum"].fillna(0.0)
    )
    generated_features["escalation_momentum_score"] = (
        (
            np.log1p(df["deaths_best"].fillna(0.0).clip(lower=0.0))
            - np.log1p(generated_features["deaths_best_lag_1"].fillna(0.0).clip(lower=0.0))
        ).clip(lower=0.0)
        + 0.45 * generated_features["recent_conflict_activity_score"].fillna(0.0)
        + 0.25 * generated_features["regional_instability_trend"].fillna(0.0).clip(lower=0.0)
    )

    generated_features["deaths_change_1y"] = df["deaths_best"] - df.groupby("country")["deaths_best"].shift(1)
    generated_features["deaths_pct_change_1y"] = group["deaths_best"].pct_change().replace([np.inf, -np.inf], np.nan)
    if "issue_count" in df.columns:
        generated_features["issue_count_change_1y"] = df["issue_count"] - df.groupby("country")["issue_count"].shift(1)

    generated_features["cumulative_conflict_years"] = group["war_presence"].cumsum().shift(1)
    generated_features["consecutive_conflict_years"] = group["war_presence"].transform(consecutive_run_lengths, active_value=1)
    generated_features["consecutive_peace_years"] = group["war_presence"].transform(consecutive_run_lengths, active_value=0)
    generated_features["years_since_last_conflict"] = group["war_presence"].transform(years_since_last_event)
    generated_features["years_since_last_onset"] = group["war_onset"].transform(years_since_last_event)
    generated_features["log_deaths_best"] = np.log1p(df["deaths_best"])
    generated_features["log_armed_conflict_deaths"] = np.log1p(df["armed_conflict_deaths"])

    df = pd.concat([df, pd.DataFrame(generated_features, index=df.index)], axis=1)

    protected_columns = set(outcome_indicator_columns())
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    fill_columns = [column for column in numeric_columns if column not in protected_columns]
    df[fill_columns] = df[fill_columns].fillna(0)

    output_path = Path(data_dir) / "conflict_features.csv"
    df.to_csv(output_path, index=False)
    return str(output_path)


if __name__ == "__main__":
    print("Running feature engineering")
    path = build_features()
    print("Wrote", path)
