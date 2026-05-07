from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from war_impact.mdg_schema import MDG_GOALS, pathway_feature_name


def estimate_counterfactual(country_df: pd.DataFrame, variable: str, war_start_year: pd.Timestamp) -> pd.DataFrame:
    observed = country_df[["country", "year", variable]].dropna().copy()
    observed = observed.sort_values("year")
    train_df = observed[observed["year"] < war_start_year]

    if len(train_df) < 3:
        observed["counterfactual"] = observed[variable]
        observed["counterfactual_method"] = "copy_actual"
        return observed

    from sklearn.linear_model import LinearRegression

    X = train_df["year"].dt.year.to_numpy().reshape(-1, 1)
    y = train_df[variable].to_numpy()
    model = LinearRegression().fit(X, y)
    observed["counterfactual"] = model.predict(observed["year"].dt.year.to_numpy().reshape(-1, 1))
    observed["counterfactual_method"] = "linear_trend"
    return observed


def available_analysis_specs(features: pd.DataFrame) -> list[dict]:
    specs: list[dict] = []
    for goal in MDG_GOALS:
        for indicator in goal.outcome_indicators:
            if indicator.column in features.columns and features[indicator.column].notna().any():
                specs.append(
                    {
                        "goal_id": goal.goal_id,
                        "goal_short_name": goal.short_name,
                        "goal_title": goal.title,
                        "indicator": indicator.column,
                        "indicator_label": indicator.label,
                        "indicator_type": "outcome",
                        "higher_is_worse": indicator.higher_is_worse,
                    }
                )

        pathway_column = pathway_feature_name(goal.goal_id)
        if pathway_column in features.columns and features[pathway_column].fillna(0).sum() > 0:
            specs.append(
                {
                    "goal_id": goal.goal_id,
                    "goal_short_name": goal.short_name,
                    "goal_title": goal.title,
                    "indicator": pathway_column,
                    "indicator_label": f"{goal.short_name} issue mentions",
                    "indicator_type": "pathway",
                    "higher_is_worse": True,
                }
            )
    return specs


def horizon_delta(group: pd.DataFrame, years_after_start: int) -> float:
    target_year = int(group["war_start_year"].iloc[0]) + years_after_start
    eligible = group[group["year_num"] <= target_year]
    if eligible.empty:
        return np.nan
    return float(eligible.iloc[-1]["harm_delta"])


def run_impact_analysis(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    features = pd.read_csv(data_path / "conflict_features.csv")
    features["year"] = pd.to_datetime(features["year"])

    specs = available_analysis_specs(features)
    if not specs:
        raise ValueError(
            "No MDG outcome columns or MDG pathway features were found for impact analysis. "
            "Add data/mdg_proxies.csv for outcome indicators or rebuild features."
        )

    detail_frames: list[pd.DataFrame] = []
    for country, country_df in features.groupby("country"):
        country_df = country_df.sort_values("year").copy()
        war_years = country_df[country_df["deaths_best"] > 0]
        if war_years.empty:
            continue

        war_start = war_years["year"].min()
        for spec in specs:
            variable = spec["indicator"]
            if variable not in country_df.columns:
                continue
            if country_df[variable].dropna().empty:
                continue

            counterfactual = estimate_counterfactual(country_df, variable, war_start)
            if counterfactual.empty:
                continue

            detail = counterfactual.rename(columns={variable: "actual"}).copy()
            detail["delta"] = detail["actual"] - detail["counterfactual"]
            if spec["higher_is_worse"]:
                detail["harm_delta"] = detail["delta"]
            else:
                detail["harm_delta"] = -detail["delta"]

            detail["goal_id"] = spec["goal_id"]
            detail["goal_short_name"] = spec["goal_short_name"]
            detail["goal_title"] = spec["goal_title"]
            detail["indicator"] = spec["indicator"]
            detail["indicator_label"] = spec["indicator_label"]
            detail["indicator_type"] = spec["indicator_type"]
            detail["war_start_year"] = war_start.year
            detail["year_num"] = detail["year"].dt.year
            detail_frames.append(detail)

    if not detail_frames:
        raise ValueError("No countries with analyzable conflict and MDG data were found")

    result = pd.concat(detail_frames, ignore_index=True)
    result.to_csv(data_path / "impact_counterfactual.csv", index=False)

    summary_records: list[dict] = []
    group_columns = ["country", "goal_id", "goal_short_name", "goal_title", "indicator", "indicator_label", "indicator_type"]
    for keys, group in result.groupby(group_columns):
        group = group.sort_values("year")
        latest = group.iloc[-1]
        summary_records.append(
            {
                "country": keys[0],
                "goal_id": keys[1],
                "goal_short_name": keys[2],
                "goal_title": keys[3],
                "indicator": keys[4],
                "indicator_label": keys[5],
                "indicator_type": keys[6],
                "war_start_year": int(latest["war_start_year"]),
                "latest_year": int(latest["year_num"]),
                "latest_actual": float(latest["actual"]),
                "latest_counterfactual": float(latest["counterfactual"]),
                "latest_delta": float(latest["delta"]),
                "latest_harm_delta": float(latest["harm_delta"]),
                "mean_harm_delta": float(group["harm_delta"].mean()),
                "peak_harm_delta": float(group["harm_delta"].max()),
                "short_term_harm_delta": horizon_delta(group, years_after_start=1),
                "long_term_harm_delta": horizon_delta(group, years_after_start=5),
                "observed_years": int(group["year_num"].nunique()),
            }
        )

    indicator_summary = pd.DataFrame(summary_records)
    indicator_summary.to_csv(data_path / "impact_summary_by_indicator.csv", index=False)

    country_summary = (
        indicator_summary.groupby(["country", "goal_id", "goal_short_name", "goal_title"], as_index=False)
        .agg(
            indicators_used=("indicator", "nunique"),
            latest_harm_delta_mean=("latest_harm_delta", "mean"),
            short_term_harm_delta_mean=("short_term_harm_delta", "mean"),
            long_term_harm_delta_mean=("long_term_harm_delta", "mean"),
            peak_harm_delta_mean=("peak_harm_delta", "mean"),
        )
    )
    country_summary.to_csv(data_path / "impact_summary_by_country.csv", index=False)
    return result, country_summary


if __name__ == "__main__":
    print("Running impact analysis")
    detail, summary = run_impact_analysis()
    print("Wrote impact files; example summary:")
    print(summary.head())
