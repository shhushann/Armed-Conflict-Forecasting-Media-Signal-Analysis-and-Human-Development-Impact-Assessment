from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from war_impact.boosting_forecast import run_boosting_forecast
from war_impact.forecast_common import build_comparison_row


ARCHIVED_BASELINE_MODELS = ("autogluon", "tuned_structural")


def existing_metrics_row(data_dir: str, model_name: str) -> dict | None:
    path = Path(data_dir) / f"{model_name}_forecast_metrics.json"
    if not path.exists():
        return None
    with path.open() as handle:
        metrics = json.load(handle)
    row = build_comparison_row(model_name, metrics)
    row["status"] = "loaded_existing_metrics"
    return row


def run_forecast_suite(
    data_dir: str = "data",
    prediction_length: int = 5,
    time_limit: int = 1800,
    include_experimental: bool = False,
) -> pd.DataFrame:
    _ = time_limit
    rows: list[dict] = []

    for model_name in ARCHIVED_BASELINE_MODELS:
        existing = existing_metrics_row(data_dir, model_name)
        if existing is not None:
            existing["status"] = "loaded_existing_metrics_archived_optional_code"
            rows.append(existing)
        else:
            rows.append({"model": model_name, "status": "archived_optional_code_no_existing_metrics"})

    boosting_preds, boosting_metrics = run_boosting_forecast(
        data_dir=data_dir,
        prediction_length=prediction_length,
    )
    rows.append(build_comparison_row("boosting", boosting_metrics))

    if include_experimental:
        rows.append({"model": "htm", "status": "archived_optional_experimental_code"})

    comparison = pd.DataFrame(rows)
    comparison.to_csv(Path(data_dir) / "forecast_model_comparison.csv", index=False)
    return comparison


if __name__ == "__main__":
    print(run_forecast_suite())
