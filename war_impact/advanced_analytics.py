from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from war_impact.development_schema import (
    DEVELOPMENT_GROUPING_COLUMNS,
    DEVELOPMENT_INDICATORS,
    development_indicator_columns,
    development_indicator_lookup,
)
from war_impact.impact_analysis import horizon_delta


CONFLICT_ANALYSIS_COLUMNS = [
    "log_deaths_best",
    "deaths_best",
    "war_presence",
    "armed_conflict_presence",
    "high_intensity_conflict",
    "context_fragility_score",
    "humanitarian_stress_score",
    "gov_fragility_score",
    "climate_stress_score",
    "regional_war_pressure_score",
    "gdelt_avg_tone_mean",
    "gdelt_negative_tone_event_count",
    "gdelt_conflict_event_count",
    "gdelt_material_conflict_count",
]

GROUP_SUMMARY_COLUMNS = [
    "log_deaths_best",
    "war_presence",
    "context_fragility_score",
    "humanitarian_stress_score",
    "gdelt_avg_tone_mean",
    "gdelt_conflict_event_count",
    "dev_hdi",
    "dev_life_expectancy_years",
    "dev_mean_years_schooling",
    "dev_expected_years_schooling",
    "dev_gdp_per_capita_usd",
    "dev_unemployment_total_pct",
    "dev_gini_index",
]

BROADER_IMPACT_COLUMNS = [
    "dev_hdi",
    "dev_inequality_adjusted_hdi",
    "dev_life_expectancy_years",
    "dev_mean_years_schooling",
    "dev_expected_years_schooling",
    "dev_gdp_per_capita_usd",
    "dev_gni_per_capita_ppp",
    "dev_unemployment_total_pct",
    "dev_gini_index",
]

LOG_COUNTERFACTUAL_COLUMNS = {
    "dev_gdp_per_capita_usd",
    "dev_gni_per_capita_ppp",
}

PLAUSIBILITY_BOUNDS = {
    "dev_hdi": (0.0, 1.0),
    "dev_inequality_adjusted_hdi": (0.0, 1.0),
    "dev_hdi_loss_pct": (0.0, 100.0),
    "dev_life_expectancy_years": (0.0, 100.0),
    "dev_expected_years_schooling": (0.0, 25.0),
    "dev_mean_years_schooling": (0.0, 20.0),
    "dev_gni_per_capita_ppp": (0.0, None),
    "dev_gender_inequality_index": (0.0, 1.0),
    "dev_inequality_coefficient": (0.0, 100.0),
    "dev_gdp_per_capita_usd": (0.0, None),
    "dev_unemployment_total_pct": (0.0, 100.0),
    "dev_gini_index": (0.0, 100.0),
}


def load_analysis_frame(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "conflict_features.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["year_num"] = pd.to_numeric(df["year"], errors="coerce")
    if df["year_num"].isna().all():
        df["year"] = pd.to_datetime(df["year"])
        df["year_num"] = df["year"].dt.year
    else:
        df["year_num"] = df["year_num"].astype(int)
        df["year"] = pd.to_datetime(df["year_num"].astype(str) + "-12-31")
    return df.sort_values(["country", "year_num"]).reset_index(drop=True)


def compute_correlation_table(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    development_columns = [column for column in development_indicator_columns() if column in df.columns]
    for conflict_col in [column for column in CONFLICT_ANALYSIS_COLUMNS if column in df.columns]:
        for development_col in development_columns:
            subset = df[[conflict_col, development_col]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(subset) < 100:
                continue
            rows.append(
                {
                    "conflict_metric": conflict_col,
                    "development_metric": development_col,
                    "pearson": float(subset[conflict_col].corr(subset[development_col], method="pearson")),
                    "spearman": float(subset[conflict_col].corr(subset[development_col], method="spearman")),
                    "observations": int(len(subset)),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["conflict_metric", "pearson"], ascending=[True, False]).reset_index(drop=True)


def compute_group_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    recent = df[df["year_num"] >= max(int(df["year_num"].max()) - 4, int(df["year_num"].min()))].copy()
    available_columns = [column for column in GROUP_SUMMARY_COLUMNS if column in recent.columns]
    country_recent = (
        recent.groupby("country", as_index=False)
        .agg({column: "mean" for column in available_columns} | {column: "last" for column in DEVELOPMENT_GROUPING_COLUMNS if column in recent.columns})
    )

    region_summary = pd.DataFrame()
    income_summary = pd.DataFrame()
    if "wb_region_name" in country_recent.columns:
        region_summary = (
            country_recent.dropna(subset=["wb_region_name"])
            .groupby("wb_region_name", as_index=False)
            .agg({"country": "nunique", **{column: "mean" for column in available_columns}})
            .rename(columns={"country": "country_count"})
            .sort_values("log_deaths_best", ascending=False, na_position="last")
        )
    if "wb_income_group_name" in country_recent.columns:
        income_summary = (
            country_recent.dropna(subset=["wb_income_group_name"])
            .groupby("wb_income_group_name", as_index=False)
            .agg({"country": "nunique", **{column: "mean" for column in available_columns}})
            .rename(columns={"country": "country_count"})
            .sort_values("log_deaths_best", ascending=False, na_position="last")
        )
    return country_recent, region_summary, income_summary


def compute_trend_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trend_columns = [column for column in GROUP_SUMMARY_COLUMNS if column in df.columns]
    global_trend = df.groupby("year_num", as_index=False).agg({column: "mean" for column in trend_columns})
    regional_trend = pd.DataFrame()
    income_trend = pd.DataFrame()
    if "wb_region_name" in df.columns:
        regional_trend = (
            df.dropna(subset=["wb_region_name"])
            .groupby(["wb_region_name", "year_num"], as_index=False)
            .agg({column: "mean" for column in trend_columns})
        )
    if "wb_income_group_name" in df.columns:
        income_trend = (
            df.dropna(subset=["wb_income_group_name"])
            .groupby(["wb_income_group_name", "year_num"], as_index=False)
            .agg({column: "mean" for column in trend_columns})
        )
    return global_trend, regional_trend, income_trend


def zscore(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def compute_country_profiles(country_recent: pd.DataFrame) -> pd.DataFrame:
    frame = country_recent.copy()
    if frame.empty:
        return frame
    if "dev_gdp_per_capita_usd" in frame.columns:
        frame["log_dev_gdp_per_capita_usd"] = np.log1p(frame["dev_gdp_per_capita_usd"].clip(lower=0))
    if "log_deaths_best" not in frame.columns and "deaths_best" in frame.columns:
        frame["log_deaths_best"] = np.log1p(frame["deaths_best"].clip(lower=0))

    resilience = (
        0.35 * zscore(frame.get("dev_hdi", pd.Series(0.0, index=frame.index)).fillna(frame.get("dev_hdi", pd.Series(index=frame.index)).median()))
        + 0.20 * zscore(frame.get("dev_life_expectancy_years", pd.Series(0.0, index=frame.index)).fillna(frame.get("dev_life_expectancy_years", pd.Series(index=frame.index)).median()))
        + 0.15 * zscore(frame.get("dev_mean_years_schooling", pd.Series(0.0, index=frame.index)).fillna(frame.get("dev_mean_years_schooling", pd.Series(index=frame.index)).median()))
        + 0.15 * zscore(frame.get("log_dev_gdp_per_capita_usd", pd.Series(0.0, index=frame.index)).fillna(frame.get("log_dev_gdp_per_capita_usd", pd.Series(index=frame.index)).median()))
        - 0.15 * zscore(frame.get("dev_unemployment_total_pct", pd.Series(0.0, index=frame.index)).fillna(frame.get("dev_unemployment_total_pct", pd.Series(index=frame.index)).median()))
    )
    pressure = (
        0.45 * zscore(frame.get("log_deaths_best", pd.Series(0.0, index=frame.index)).fillna(frame.get("log_deaths_best", pd.Series(index=frame.index)).median()))
        + 0.30 * zscore(frame.get("war_presence", pd.Series(0.0, index=frame.index)).fillna(frame.get("war_presence", pd.Series(index=frame.index)).median()))
        + 0.25 * zscore(frame.get("context_fragility_score", pd.Series(0.0, index=frame.index)).fillna(frame.get("context_fragility_score", pd.Series(index=frame.index)).median()))
    )
    frame["development_resilience_score"] = resilience
    frame["conflict_pressure_score"] = pressure
    frame["stability_development_balance"] = frame["development_resilience_score"] - frame["conflict_pressure_score"]
    return frame.sort_values("stability_development_balance", ascending=False).reset_index(drop=True)


def compute_outlier_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_columns = [
        "context_fragility_score",
        "humanitarian_stress_score",
        "dev_hdi",
        "dev_unemployment_total_pct",
        "dev_gdp_per_capita_usd",
    ]
    available_model_columns = [column for column in model_columns if column in df.columns]
    outliers = pd.DataFrame()
    if {"log_deaths_best", *available_model_columns}.issubset(df.columns):
        regression_df = df[["country", "year_num", "log_deaths_best", *available_model_columns]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(regression_df) >= 200:
            X = regression_df[available_model_columns].copy()
            if "dev_gdp_per_capita_usd" in X.columns:
                X["dev_gdp_per_capita_usd"] = np.log1p(X["dev_gdp_per_capita_usd"].clip(lower=0))
            model = LinearRegression().fit(X, regression_df["log_deaths_best"])
            predicted = model.predict(X)
            outliers = regression_df[["country", "year_num", "log_deaths_best"]].copy()
            outliers["predicted_log_deaths_best"] = predicted
            outliers["residual"] = outliers["log_deaths_best"] - outliers["predicted_log_deaths_best"]
            outliers["residual_zscore"] = zscore(outliers["residual"])
            outliers["outlier_direction"] = np.where(outliers["residual"] >= 0, "higher conflict than expected", "lower conflict than expected")
            outliers = outliers.sort_values("residual_zscore", ascending=False).reset_index(drop=True)

    media_anomalies = pd.DataFrame()
    if {"log_deaths_best", "gdelt_avg_tone_mean"}.issubset(df.columns):
        tone_df = df[["country", "year_num", "log_deaths_best", "gdelt_avg_tone_mean"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(tone_df) >= 150:
            X = tone_df[["log_deaths_best"]]
            model = LinearRegression().fit(X, tone_df["gdelt_avg_tone_mean"])
            predicted = model.predict(X)
            media_anomalies = tone_df.copy()
            media_anomalies["predicted_gdelt_avg_tone_mean"] = predicted
            media_anomalies["tone_residual"] = media_anomalies["gdelt_avg_tone_mean"] - media_anomalies["predicted_gdelt_avg_tone_mean"]
            media_anomalies["tone_residual_zscore"] = zscore(media_anomalies["tone_residual"])
            media_anomalies["anomaly_direction"] = np.where(
                media_anomalies["tone_residual"] < 0,
                "more negative media tone than conflict history predicts",
                "less negative media tone than conflict history predicts",
            )
            media_anomalies = media_anomalies.sort_values("tone_residual_zscore").reset_index(drop=True)

    return outliers, media_anomalies


def compute_development_counterfactuals(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def estimate_broader_counterfactual(country_df: pd.DataFrame, indicator: str, war_start_year: pd.Timestamp) -> pd.DataFrame:
        observed = country_df[["country", "year", indicator]].dropna().copy()
        observed = observed.sort_values("year")
        train_df = observed[observed["year"] < war_start_year]
        if len(train_df) < 5:
            return pd.DataFrame()

        X = train_df["year"].dt.year.to_numpy().reshape(-1, 1)
        y = train_df[indicator].astype(float).to_numpy()
        if indicator in LOG_COUNTERFACTUAL_COLUMNS:
            y = np.log1p(np.clip(y, a_min=0.0, a_max=None))

        model = LinearRegression().fit(X, y)
        predicted = model.predict(observed["year"].dt.year.to_numpy().reshape(-1, 1))
        if indicator in LOG_COUNTERFACTUAL_COLUMNS:
            predicted = np.expm1(predicted)
            last_train_year = int(train_df["year"].dt.year.iloc[-1])
            last_train_value = float(train_df[indicator].iloc[-1])
            years_ahead = np.maximum(observed["year"].dt.year.to_numpy() - last_train_year, 0)
            max_allowed = last_train_value * np.power(1.05, years_ahead)
            predicted = np.minimum(predicted, max_allowed)

        lower, upper = PLAUSIBILITY_BOUNDS.get(indicator, (None, None))
        if lower is not None:
            predicted = np.maximum(predicted, lower)
        if upper is not None:
            predicted = np.minimum(predicted, upper)

        observed["counterfactual"] = predicted
        observed["counterfactual_method"] = "guarded_linear_trend"
        return observed

    spec_lookup = development_indicator_lookup()
    detail_frames: list[pd.DataFrame] = []

    for country, country_df in df.groupby("country"):
        country_df = country_df.sort_values("year").copy()
        conflict_series = "armed_conflict_deaths" if "armed_conflict_deaths" in country_df.columns else "deaths_best"
        war_years = country_df[country_df[conflict_series] > 0]
        if war_years.empty:
            continue
        cumulative_deaths = float(country_df[conflict_series].fillna(0).sum())
        conflict_year_count = int(war_years["year"].nunique())
        if conflict_year_count < 5 or cumulative_deaths < 1000:
            continue
        war_start = war_years["year"].min()

        for indicator in [column for column in BROADER_IMPACT_COLUMNS if column in country_df.columns]:
            if country_df[indicator].dropna().empty:
                continue
            counterfactual = estimate_broader_counterfactual(country_df, indicator, war_start)
            if counterfactual.empty:
                continue
            spec = spec_lookup[indicator]
            detail = counterfactual.rename(columns={indicator: "actual"}).copy()
            detail["delta"] = detail["actual"] - detail["counterfactual"]
            detail["harm_delta"] = detail["delta"] if spec.higher_is_worse else -detail["delta"]
            detail["indicator"] = indicator
            detail["indicator_label"] = spec.label
            detail["indicator_category"] = spec.category
            detail["war_start_year"] = war_start.year
            detail["year_num"] = detail["year"].dt.year
            detail_frames.append(detail)

    if not detail_frames:
        return pd.DataFrame(), pd.DataFrame()

    detail = pd.concat(detail_frames, ignore_index=True)
    summary_rows: list[dict[str, object]] = []
    for keys, group in detail.groupby(["country", "indicator", "indicator_label", "indicator_category"]):
        group = group.sort_values("year")
        latest = group.iloc[-1]
        summary_rows.append(
            {
                "country": keys[0],
                "indicator": keys[1],
                "indicator_label": keys[2],
                "indicator_category": keys[3],
                "war_start_year": int(latest["war_start_year"]),
                "latest_year": int(latest["year_num"]),
                "latest_actual": float(latest["actual"]),
                "latest_counterfactual": float(latest["counterfactual"]),
                "latest_harm_delta": float(latest["harm_delta"]),
                "mean_harm_delta": float(group["harm_delta"].mean()),
                "peak_harm_delta": float(group["harm_delta"].max()),
                "short_term_harm_delta": horizon_delta(group, years_after_start=1),
                "long_term_harm_delta": horizon_delta(group, years_after_start=5),
            }
        )
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary[
            summary["peak_harm_delta"].abs() > 1e-9
        ].sort_values("latest_harm_delta", ascending=False).reset_index(drop=True)
        valid_pairs = set(zip(summary["country"], summary["indicator"]))
        detail = detail[
            detail.apply(lambda row: (row["country"], row["indicator"]) in valid_pairs, axis=1)
        ].reset_index(drop=True)
    return detail, summary


def build_highlights(
    correlations: pd.DataFrame,
    region_summary: pd.DataFrame,
    income_summary: pd.DataFrame,
    profiles: pd.DataFrame,
    outliers: pd.DataFrame,
    development_counterfactual_summary: pd.DataFrame,
) -> dict[str, object]:
    highlights: dict[str, object] = {
        "seasonality_note": "The core structural panel is annual, so the analytics layer reports long-run structural trends rather than seasonal travel-style seasonality.",
    }
    if not correlations.empty:
        strong = correlations[correlations["conflict_metric"] == "log_deaths_best"].copy()
        highlights["strongest_positive_development_correlations"] = strong.sort_values("pearson", ascending=False).head(5).to_dict(orient="records")
        highlights["strongest_negative_development_correlations"] = strong.sort_values("pearson", ascending=True).head(5).to_dict(orient="records")
    if not region_summary.empty:
        highlights["highest_conflict_regions_recent"] = region_summary[["wb_region_name", "log_deaths_best", "war_presence"]].head(5).to_dict(orient="records")
    if not income_summary.empty:
        highlights["highest_conflict_income_groups_recent"] = income_summary[["wb_income_group_name", "log_deaths_best", "war_presence"]].head(5).to_dict(orient="records")
    if not profiles.empty:
        highlights["best_balanced_countries_recent"] = profiles.head(10)[["country", "stability_development_balance"]].to_dict(orient="records")
        highlights["worst_balanced_countries_recent"] = profiles.tail(10)[["country", "stability_development_balance"]].to_dict(orient="records")
    if not outliers.empty:
        highlights["largest_positive_conflict_outliers"] = outliers.head(10)[["country", "year_num", "residual_zscore"]].to_dict(orient="records")
    if not development_counterfactual_summary.empty:
        highlights["largest_beyond_mdg_harms"] = development_counterfactual_summary.head(10)[["country", "indicator", "latest_harm_delta"]].to_dict(orient="records")
    return highlights


def run_advanced_analytics(data_dir: str = "data") -> str:
    data_path = Path(data_dir)
    output_dir = data_path / "analytics"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_analysis_frame(data_dir)
    correlations = compute_correlation_table(df)
    country_profiles, region_summary, income_summary = compute_group_summaries(df)
    country_profiles = compute_country_profiles(country_profiles)
    global_trend, regional_trend, income_trend = compute_trend_tables(df)
    conflict_outliers, media_anomalies = compute_outlier_tables(df)
    development_counterfactual_detail, development_counterfactual_summary = compute_development_counterfactuals(df)
    highlights = build_highlights(
        correlations,
        region_summary,
        income_summary,
        country_profiles,
        conflict_outliers,
        development_counterfactual_summary,
    )

    correlations.to_csv(output_dir / "conflict_development_correlations.csv", index=False)
    country_profiles.to_csv(output_dir / "country_development_conflict_profiles.csv", index=False)
    region_summary.to_csv(output_dir / "regional_summary_recent.csv", index=False)
    income_summary.to_csv(output_dir / "income_group_summary_recent.csv", index=False)
    global_trend.to_csv(output_dir / "global_trend_comparison.csv", index=False)
    regional_trend.to_csv(output_dir / "regional_trend_comparison.csv", index=False)
    income_trend.to_csv(output_dir / "income_group_trend_comparison.csv", index=False)
    conflict_outliers.to_csv(output_dir / "conflict_development_outliers.csv", index=False)
    media_anomalies.to_csv(output_dir / "media_conflict_anomalies.csv", index=False)
    development_counterfactual_detail.to_csv(output_dir / "broader_development_counterfactual_detail.csv", index=False)
    development_counterfactual_summary.to_csv(output_dir / "broader_development_counterfactual_summary.csv", index=False)
    (output_dir / "analytics_highlights.json").write_text(json.dumps(highlights, indent=2, allow_nan=False))

    return str(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run advanced conflict-development analytics and export summary tables.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    output_path = run_advanced_analytics(arguments.data_dir)
    print(f"Wrote analytics outputs to {output_path}")
