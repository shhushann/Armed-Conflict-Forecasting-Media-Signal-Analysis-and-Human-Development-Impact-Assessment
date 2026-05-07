from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from war_impact.forecast_common import (
    compute_error_metrics,
    load_univariate_forecast_frame,
    save_forecast_outputs,
    split_train_test,
)


@dataclass(frozen=True)
class HTMEncodingConfig:
    size: int = 256
    active_bits: int = 21
    cells_per_column: int = 8


def _make_encoder(minimum: float, maximum: float, config: HTMEncodingConfig):
    from htm.encoders.scalar_encoder import ScalarEncoder, ScalarEncoderParameters

    params = ScalarEncoderParameters()
    params.size = config.size
    params.activeBits = config.active_bits
    params.minimum = float(minimum)
    params.maximum = float(maximum)
    params.clipInput = True
    return ScalarEncoder(params)


def _make_tm(column_count: int, config: HTMEncodingConfig):
    from htm.algorithms import TemporalMemory as TM

    return TM(
        columnDimensions=(column_count,),
        cellsPerColumn=config.cells_per_column,
        activationThreshold=max(8, config.active_bits // 2),
        initialPermanence=0.21,
        connectedPermanence=0.5,
        minThreshold=max(6, config.active_bits // 3),
        maxNewSynapseCount=24,
        permanenceIncrement=0.08,
        permanenceDecrement=0.02,
        predictedSegmentDecrement=0.0,
        maxSegmentsPerCell=64,
        maxSynapsesPerSegment=64,
        checkInputs=True,
    )


def _bucket_from_value(value: float, minimum: float, resolution: float, max_bucket: int) -> int:
    bucket = int(round((value - minimum) / max(resolution, 1e-9)))
    return int(min(max(bucket, 0), max_bucket))


def _value_from_bucket(bucket: int, minimum: float, resolution: float, maximum: float) -> float:
    value = minimum + (bucket * resolution)
    return float(min(max(value, minimum), maximum))


def run_htm_forecast(data_dir: str = "data", prediction_length: int = 5):
    try:
        from htm.bindings.algorithms import Predictor
    except ImportError as exc:
        raise ImportError(
            "HTM forecasting requires htm.core. Install it inside the active virtualenv by cloning "
            "https://github.com/htm-community/htm.core and running `python htm_install.py`."
        ) from exc

    df = load_univariate_forecast_frame(data_dir)[["country", "year", "deaths_best"]].copy()
    _, train_df, test_df, excluded_countries = split_train_test(df, prediction_length=prediction_length)

    if not excluded_countries.empty:
        excluded_list = ", ".join(excluded_countries.index.tolist())
        print(
            f"HTM skipping {len(excluded_countries)} countries with fewer than "
            f"{(3 * prediction_length) + 1} observations required for training and evaluation: "
            f"{excluded_list}"
        )

    transformed_train = np.log1p(train_df["deaths_best"].clip(lower=0))
    minimum = 0.0
    maximum = float(max(transformed_train.max() * 1.05, 1.0))
    config = HTMEncodingConfig()
    encoder = _make_encoder(minimum, maximum, config)
    resolution = float(encoder.parameters.resolution)
    max_bucket = int(round((maximum - minimum) / max(resolution, 1e-9)))

    prediction_rows: list[dict] = []
    for country, country_train in train_df.groupby("country"):
        country_train = country_train.sort_values("year").reset_index(drop=True)
        country_test = test_df[test_df["country"] == country].sort_values("year").reset_index(drop=True)
        if country_test.empty:
            continue

        tm = _make_tm(encoder.size, config)
        predictor = Predictor([1], 1.0)

        last_active = None
        last_bucket = None
        for record_num, value in enumerate(country_train["deaths_best"].tolist()):
            transformed_value = float(np.log1p(max(value, 0.0)))
            encoded = encoder.encode(transformed_value)
            tm.compute(encoded, True)
            active_cells = tm.getActiveCells()
            bucket = _bucket_from_value(transformed_value, minimum, resolution, max_bucket)
            predictor.learn(record_num, active_cells, bucket)
            last_active = active_cells
            last_bucket = bucket

        if last_active is None or last_bucket is None:
            continue

        current_active = last_active
        current_bucket = last_bucket
        for _, test_row in country_test.iterrows():
            inferred = predictor.infer(current_active)
            probabilities = inferred.get(1, [])
            if len(probabilities) == 0:
                next_bucket = current_bucket
            else:
                next_bucket = int(np.argmax(probabilities))

            predicted_log_value = _value_from_bucket(next_bucket, minimum, resolution, maximum)
            predicted_value = float(np.expm1(predicted_log_value))
            prediction_rows.append(
                {
                    "country": country,
                    "year": pd.to_datetime(test_row["year"]),
                    "prediction": max(predicted_value, 0.0),
                    "deaths_best": float(test_row["deaths_best"]),
                    "model_bucket": next_bucket,
                }
            )

            encoded = encoder.encode(predicted_log_value)
            tm.compute(encoded, False)
            current_active = tm.getActiveCells()
            current_bucket = next_bucket

    preds_df = pd.DataFrame(prediction_rows).sort_values(["country", "year"]).reset_index(drop=True)
    if preds_df.empty:
        raise ValueError("HTM forecast did not produce any predictions")

    metrics = compute_error_metrics(preds_df, train_df)
    metrics["encoder_size"] = config.size
    metrics["encoder_active_bits"] = config.active_bits
    metrics["cells_per_column"] = config.cells_per_column

    save_forecast_outputs(preds_df, metrics, data_dir, prefix="htm")
    return preds_df, metrics


if __name__ == "__main__":
    print("Running HTM forecast")
    preds, metrics = run_htm_forecast()
    print("Saved predictions, metrics:")
    print(metrics)
