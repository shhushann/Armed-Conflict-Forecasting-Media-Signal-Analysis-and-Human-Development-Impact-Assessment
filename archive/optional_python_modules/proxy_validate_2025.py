from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd

from war_impact.build_gdelt_annual_features import build_gdelt_annual_features
from war_impact.impact_forecast import select_best_conflict_model


def ensure_2025_proxy_features(data_dir: str) -> Path:
    data_path = Path(data_dir)
    feature_path = data_path / "gdelt_country_year_2025_features.csv"
    if feature_path.exists():
        return feature_path

    outputs = build_gdelt_annual_features(
        data_dir=data_dir,
        start_date_text="2025-01-01",
        end_date_text="2025-12-31",
        output_prefix="gdelt_country_year_2025",
        write_raw=False,
    )
    return Path(outputs["annual"])


def top_overlap(left: pd.Series, right: pd.Series, top_n: int = 20) -> int:
    left_top = set(left.sort_values(ascending=False).head(top_n).index)
    right_top = set(right.sort_values(ascending=False).head(top_n).index)
    return int(len(left_top & right_top))


def run_proxy_validation_2025(data_dir: str = "data", model_name: str | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    data_path = Path(data_dir)
    if model_name is None:
        model_name = select_best_conflict_model(data_dir)

    forecast_path = data_path / f"{model_name}_future_forecast.csv"
    if not forecast_path.exists():
        raise FileNotFoundError(forecast_path)

    forecast = pd.read_csv(forecast_path)
    forecast["year"] = pd.to_datetime(forecast["year"])
    forecast_columns = ["country", "prediction"]
    for column in ("conflict_probability", "armed_conflict_probability", "high_intensity_probability"):
        if column in forecast.columns:
            forecast_columns.append(column)
    forecast_2025 = forecast[forecast["year"].dt.year == 2025][forecast_columns].copy()
    if forecast_2025.empty:
        raise ValueError(f"No 2025 forecast rows were found in {forecast_path}")

    proxy_path = ensure_2025_proxy_features(data_dir)
    proxy = pd.read_csv(proxy_path)
    proxy = proxy[proxy["year"] == 2025].copy()
    if proxy.empty:
        raise ValueError("No 2025 GDELT proxy rows were available for validation")

    merged = forecast_2025.merge(
        proxy[
            [
                "country",
                "gdelt_event_count",
                "gdelt_conflict_event_count",
                "gdelt_material_conflict_count",
                "gdelt_mass_violence_count",
                "gdelt_avg_tone_mean",
            ]
        ],
        how="inner",
        on="country",
    )
    if merged.empty:
        raise ValueError("No overlapping countries between the 2025 forecast and 2025 GDELT proxy data")

    merged["log_prediction"] = np.log1p(merged["prediction"].clip(lower=0))
    merged["log_gdelt_conflict"] = np.log1p(merged["gdelt_conflict_event_count"].clip(lower=0))
    merged["log_gdelt_material"] = np.log1p(merged["gdelt_material_conflict_count"].clip(lower=0))
    merged["log_gdelt_mass_violence"] = np.log1p(merged["gdelt_mass_violence_count"].clip(lower=0))

    prediction_series = merged.set_index("country")["log_prediction"]
    conflict_series = merged.set_index("country")["log_gdelt_conflict"]
    material_series = merged.set_index("country")["log_gdelt_material"]
    violence_series = merged.set_index("country")["log_gdelt_mass_violence"]

    metrics = {
        "model": model_name,
        "n_countries": int(len(merged)),
        "pearson_log_conflict_events": float(prediction_series.corr(conflict_series, method="pearson")),
        "spearman_log_conflict_events": float(prediction_series.corr(conflict_series.rank(), method="pearson")),
        "pearson_log_material_conflict_events": float(prediction_series.corr(material_series, method="pearson")),
        "pearson_log_mass_violence_events": float(prediction_series.corr(violence_series, method="pearson")),
        "top20_overlap_conflict_events": top_overlap(prediction_series, conflict_series, top_n=20),
    }

    if "conflict_probability" in merged.columns:
        conflict_probability_series = merged.set_index("country")["conflict_probability"]
        metrics["pearson_conflict_probability_vs_log_conflict_events"] = float(
            conflict_probability_series.corr(conflict_series, method="pearson")
        )
        metrics["top20_overlap_conflict_probability"] = top_overlap(conflict_probability_series, conflict_series, top_n=20)
    if "armed_conflict_probability" in merged.columns:
        armed_probability_series = merged.set_index("country")["armed_conflict_probability"]
        metrics["pearson_armed_conflict_probability_vs_log_conflict_events"] = float(
            armed_probability_series.corr(conflict_series, method="pearson")
        )
        metrics["spearman_armed_conflict_probability_vs_log_conflict_events"] = float(
            armed_probability_series.corr(conflict_series.rank(), method="pearson")
        )
        metrics["pearson_armed_conflict_probability_vs_log_mass_violence"] = float(
            armed_probability_series.corr(violence_series, method="pearson")
        )
        metrics["top20_overlap_armed_conflict_probability"] = top_overlap(
            armed_probability_series, conflict_series, top_n=20
        )

    merged.to_csv(data_path / "forecast_2025_proxy_validation.csv", index=False)
    with (data_path / "forecast_2025_proxy_validation_metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    return merged, metrics


if __name__ == "__main__":
    merged, metrics = run_proxy_validation_2025()
    print(metrics)
