from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RISK_COLUMNS = {
    "gdelt_conflict_event_count": 0.35,
    "gdelt_mass_violence_count": 0.20,
    "gdelt_fight_count": 0.15,
    "gdelt_sanctions_count": 0.05,
    "gdelt_protest_count": 0.10,
    "gdelt_negative_tone_event_count": 0.10,
    "gdelt_avg_tone_mean": 0.05,
}


def scaled_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    if values.nunique(dropna=True) <= 1:
        return pd.Series(np.zeros(len(values)), index=values.index)
    lower = float(values.quantile(0.05))
    upper = float(values.quantile(0.95))
    clipped = values.clip(lower=lower, upper=upper)
    if upper <= lower:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (clipped - lower) / (upper - lower)


def build_live_warning_snapshot(data_dir: str = "data") -> str:
    data_path = Path(data_dir)
    input_path = data_path / "gdelt_country_recent_snapshot.csv"
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    df = pd.read_csv(input_path)
    for column in RISK_COLUMNS:
        if column not in df.columns:
            df[column] = 0.0

    score = pd.Series(0.0, index=df.index)
    for column, weight in RISK_COLUMNS.items():
        column_values = -pd.to_numeric(df[column], errors="coerce").fillna(0.0) if column == "gdelt_avg_tone_mean" else df[column]
        score += scaled_series(column_values) * weight

    df["live_warning_risk_score"] = (score * 100).round(2)
    output_columns = [
        "country",
        "live_warning_risk_score",
        "gdelt_event_count",
        "gdelt_conflict_event_count",
        "gdelt_mass_violence_count",
        "gdelt_fight_count",
        "gdelt_protest_count",
        "gdelt_sanctions_count",
        "gdelt_negative_tone_event_count",
        "gdelt_avg_tone_mean",
    ]
    output = df[[column for column in output_columns if column in df.columns]].sort_values(
        "live_warning_risk_score",
        ascending=False,
    )
    output_path = data_path / "live_warning_risk_snapshot.csv"
    output.to_csv(output_path, index=False)
    return str(output_path)


if __name__ == "__main__":
    path = build_live_warning_snapshot()
    print("Built", path)
