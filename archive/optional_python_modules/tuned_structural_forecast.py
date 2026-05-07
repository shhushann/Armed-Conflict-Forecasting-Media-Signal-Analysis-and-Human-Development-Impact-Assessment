from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from war_impact.boosting_forecast import actuals_for_years, recursive_forecast
from war_impact.forecast_common import (
    build_next_year_supervised_frame,
    compute_error_metrics,
    load_panel_features,
    recursive_conflict_feature_columns,
    save_forecast_outputs,
    save_future_forecast,
    split_supervised_train_holdout,
)


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    family: str
    params: dict[str, object]


def structural_candidate_specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            model_name="hist_gbm_default",
            family="hist_gradient_boosting",
            params={"learning_rate": 0.05, "max_depth": 6, "max_iter": 500, "min_samples_leaf": 20, "l2_regularization": 0.1},
        ),
        ModelSpec(
            model_name="hist_gbm_deeper",
            family="hist_gradient_boosting",
            params={"learning_rate": 0.03, "max_depth": 8, "max_iter": 800, "min_samples_leaf": 12, "l2_regularization": 0.0},
        ),
        ModelSpec(
            model_name="hist_gbm_fast",
            family="hist_gradient_boosting",
            params={"learning_rate": 0.08, "max_depth": 4, "max_iter": 350, "min_samples_leaf": 24, "l2_regularization": 0.2},
        ),
        ModelSpec(
            model_name="extra_trees",
            family="extra_trees",
            params={"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt", "random_state": 42, "n_jobs": -1},
        ),
        ModelSpec(
            model_name="random_forest",
            family="random_forest",
            params={"n_estimators": 500, "max_depth": 18, "min_samples_leaf": 4, "max_features": "sqrt", "random_state": 42, "n_jobs": -1},
        ),
        ModelSpec(
            model_name="gradient_boosting",
            family="gradient_boosting",
            params={"learning_rate": 0.05, "max_depth": 4, "n_estimators": 400, "subsample": 0.8, "random_state": 42},
        ),
    ]


def estimator_from_spec(spec: ModelSpec):
    if spec.family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**spec.params)
    if spec.family == "extra_trees":
        return ExtraTreesRegressor(**spec.params)
    if spec.family == "random_forest":
        return RandomForestRegressor(**spec.params)
    if spec.family == "gradient_boosting":
        return GradientBoostingRegressor(**spec.params)
    raise ValueError(f"Unsupported model family: {spec.family}")


def build_structural_pipeline(feature_columns: list[str], estimator) -> Pipeline:
    categorical_columns = [column for column in ["country", "primary_region_name"] if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0.0))]), numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def fit_structural_model(train_df: pd.DataFrame, feature_columns: list[str], spec: ModelSpec) -> Pipeline:
    model = build_structural_pipeline(feature_columns, estimator_from_spec(spec))
    X_train = train_df[feature_columns].copy()
    y_train = np.log1p(train_df["target_value"].clip(lower=0))
    model.fit(X_train, y_train)
    return model


def validation_split(train_df: pd.DataFrame, prediction_length: int) -> tuple[pd.DataFrame, list[int]]:
    max_validation_year = int(train_df["forecast_year"].max())
    validation_start = max_validation_year - prediction_length + 1
    search_train = train_df[train_df["forecast_year"] < validation_start].copy()
    validation_years = sorted(train_df[train_df["forecast_year"] >= validation_start]["forecast_year"].unique().tolist())
    return search_train, [int(year) for year in validation_years]


def evaluate_spec(
    spec: ModelSpec,
    panel: pd.DataFrame,
    search_train: pd.DataFrame,
    validation_years: list[int],
    feature_columns: list[str],
) -> dict[str, object]:
    validation_df = panel[panel["year_num"].isin(validation_years)][["country", "year", "deaths_best"]].copy()
    eligible_countries = sorted(set(search_train["country"]).intersection(validation_df["country"]))
    if not eligible_countries:
        raise ValueError("No overlapping countries were available for validation")

    train_subset = search_train[search_train["country"].isin(eligible_countries)].copy()
    model = fit_structural_model(train_subset, feature_columns, spec)
    start_year = min(validation_years) - 1
    prediction_horizon = len(validation_years)
    validation_predictions = recursive_forecast(
        model=model,
        panel=panel,
        countries=eligible_countries,
        feature_columns=feature_columns,
        start_year=start_year,
        horizon=prediction_horizon,
    )
    validation_actuals = actuals_for_years(panel, eligible_countries, validation_years)
    preds_df = validation_predictions.merge(validation_actuals, how="left", on=["country", "year"])
    metric_train = panel[(panel["country"].isin(eligible_countries)) & (panel["year_num"] <= start_year)][["country", "year", "deaths_best"]].copy()
    metrics = compute_error_metrics(preds_df, metric_train)
    return {
        "model": spec.model_name,
        "family": spec.family,
        "params_json": json.dumps(spec.params, sort_keys=True),
        **metrics,
    }


def run_tuned_structural_forecast(data_dir: str = "data", prediction_length: int = 5):
    panel = load_panel_features(data_dir)
    feature_columns = recursive_conflict_feature_columns(panel)
    supervised = build_next_year_supervised_frame(
        data_dir=data_dir,
        target_column="deaths_best",
        feature_columns=feature_columns,
    )
    train_df, holdout_df = split_supervised_train_holdout(supervised, prediction_length=prediction_length)
    search_train, validation_years = validation_split(train_df, prediction_length=prediction_length)
    if search_train.empty or not validation_years:
        raise ValueError("Not enough training history to run structural model search")

    search_rows: list[dict[str, object]] = []
    for spec in structural_candidate_specs():
        row = evaluate_spec(spec, panel, search_train, validation_years, feature_columns)
        search_rows.append(row)

    search_df = pd.DataFrame(search_rows).sort_values(["MASE", "RMSE", "model"], na_position="last").reset_index(drop=True)
    search_df.to_csv(Path(data_dir) / "tuned_structural_search_results.csv", index=False)
    best_spec = next(spec for spec in structural_candidate_specs() if spec.model_name == search_df.iloc[0]["model"])

    eligible_countries = sorted(set(train_df["country"]).intersection(holdout_df["country"]))
    best_model = fit_structural_model(train_df[train_df["country"].isin(eligible_countries)], feature_columns, best_spec)

    holdout_years = sorted(holdout_df["forecast_year"].unique().tolist())
    start_year = min(holdout_years) - 1
    holdout_predictions = recursive_forecast(
        model=best_model,
        panel=panel,
        countries=eligible_countries,
        feature_columns=feature_columns,
        start_year=start_year,
        horizon=prediction_length,
    )
    holdout_actuals = actuals_for_years(panel, eligible_countries, holdout_years)
    preds_df = holdout_predictions.merge(holdout_actuals, how="left", on=["country", "year"])
    metric_train = panel[(panel["country"].isin(eligible_countries)) & (panel["year_num"] <= start_year)][["country", "year", "deaths_best"]].copy()
    metrics = compute_error_metrics(preds_df, metric_train)
    metrics["best_model_name"] = best_spec.model_name
    metrics["best_model_family"] = best_spec.family
    metrics["best_model_params"] = json.dumps(best_spec.params, sort_keys=True)
    metrics["feature_count"] = len(feature_columns)
    save_forecast_outputs(preds_df, metrics, data_dir, prefix="tuned_structural")

    final_model = fit_structural_model(supervised, feature_columns, best_spec)
    full_panel_max_year = int(panel["year_num"].max())
    future_predictions = recursive_forecast(
        model=final_model,
        panel=panel,
        countries=sorted(panel["country"].unique().tolist()),
        feature_columns=feature_columns,
        start_year=full_panel_max_year,
        horizon=prediction_length,
    )
    save_future_forecast(future_predictions, data_dir, prefix="tuned_structural")
    return preds_df, metrics, search_df


if __name__ == "__main__":
    predictions, metric_values, search_results = run_tuned_structural_forecast()
    print(search_results.head())
    print(metric_values)
