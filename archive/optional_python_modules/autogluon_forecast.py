from __future__ import annotations

from pathlib import Path

import pandas as pd

from war_impact.forecast_common import (
    compute_error_metrics,
    load_univariate_forecast_frame,
    normalize_metric_value,
    save_forecast_outputs,
    save_future_forecast,
    split_train_test,
)


def run_autogluon(data_dir: str = "data", prediction_length: int = 5, time_limit: int = 1800):
    try:
        from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
    except ImportError as exc:
        raise ImportError(
            "AutoGluon is required for forecasting. Install it with "
            "`python3 -m pip install autogluon.timeseries`."
        ) from exc

    df = load_univariate_forecast_frame(data_dir)
    _, train_df, test_df, excluded_countries = split_train_test(df, prediction_length=prediction_length)

    if not excluded_countries.empty:
        excluded_list = ", ".join(excluded_countries.index.tolist())
        print(
            f"Skipping {len(excluded_countries)} countries with fewer than "
            f"{(3 * prediction_length) + 1} observations required for training and evaluation: "
            f"{excluded_list}"
        )

    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    ts_data = TimeSeriesDataFrame.from_data_frame(
        combined_df,
        id_column="country",
        timestamp_column="year",
    ).convert_frequency("YE-DEC")
    ag_train_data, ag_test_data = ts_data.train_test_split(prediction_length=prediction_length)

    predictor = TimeSeriesPredictor(
        target="deaths_best",
        prediction_length=prediction_length,
        freq="YE-DEC",
        eval_metric="MASE",
        path=Path(data_dir) / "autogluon_ts_model",
        verbosity=2,
    )
    predictor.fit(train_data=ag_train_data, time_limit=time_limit)

    predictions = predictor.predict(ag_train_data).reset_index()
    predictions = predictions.rename(
        columns={
            "item_id": "country",
            "timestamp": "year",
            "mean": "prediction",
        }
    )

    actuals = ag_test_data.reset_index().rename(columns={"item_id": "country", "timestamp": "year"})
    actuals = actuals.groupby("country", group_keys=False).tail(prediction_length)

    preds_df = predictions.merge(
        actuals[["country", "year", "deaths_best"]],
        on=["country", "year"],
        how="left",
    )
    preds_df["year"] = pd.to_datetime(preds_df["year"])

    ag_metrics = predictor.evaluate(ag_test_data)
    metrics = compute_error_metrics(preds_df, train_df)
    for key, value in ag_metrics.items():
        metrics[f"autogluon_{key}"] = normalize_metric_value(key, value)

    save_forecast_outputs(preds_df, metrics, data_dir, prefix="autogluon")

    future_predictions = predictor.predict(ts_data).reset_index()
    future_predictions = future_predictions.rename(
        columns={
            "item_id": "country",
            "timestamp": "year",
            "mean": "prediction",
        }
    )
    future_predictions["year"] = pd.to_datetime(future_predictions["year"])
    save_future_forecast(future_predictions[["country", "year", "prediction"]], data_dir, prefix="autogluon")
    return preds_df, metrics


if __name__ == "__main__":
    print("Running AutoGluon forecast")
    preds, metrics = run_autogluon()
    print("Saved predictions, metrics:")
    print(metrics)
