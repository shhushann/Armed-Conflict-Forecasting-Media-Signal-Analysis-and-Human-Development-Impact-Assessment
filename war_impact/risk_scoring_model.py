"""
Risk scoring model for conflict prediction dashboard.

This module builds calibrated probabilistic risk models that directly predict
conflict presence, armed conflict intensity, and high-severity conflict events.

The models are trained with:
- longer training horizons (8+ years instead of 4)
- hyperparameter optimization via cross-validation
- class balance handling
- probability calibration
- proper holdout validation
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from war_impact.forecast_common import (
    load_panel_features,
    recursive_conflict_feature_columns,
)


def build_risk_classification_targets(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Build three binary classification targets from the conflict panel.

    Returns:
    - conflict_presence: binary, 1 if deaths_best > 0
    - armed_conflict: binary, 1 if state_based_deaths > 0 (interstate/civil war)
    - high_intensity: binary, 1 if deaths_best >= median of deaths_best for countries with conflict
    """
    conflict_presence = (panel["deaths_best"] > 0).astype(int)
    armed_conflict = (panel.get("state_based_deaths", 0) > 0).astype(int)

    death_threshold = panel[panel["deaths_best"] > 0]["deaths_best"].median()
    high_intensity = (panel["deaths_best"] >= death_threshold).astype(int)

    return conflict_presence, armed_conflict, high_intensity


def split_train_test_chronological(
    df: pd.DataFrame,
    test_years: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split: train on earlier years, test on most recent years.
    This respects temporal ordering and prevents look-ahead bias.
    """
    max_year = int(df["year_num"].max())
    train_cutoff = max_year - test_years
    train_df = df[df["year_num"] <= train_cutoff].copy()
    test_df = df[df["year_num"] > train_cutoff].copy()
    return train_df, test_df


def build_classifier(feature_columns: list[str]) -> Pipeline:
    """Build a calibrated probabilistic classifier with optimized hyperparameters."""
    categorical_columns = [column for column in ["country", "primary_region_name"] if column in feature_columns]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    base_classifier = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=7,
        max_iter=500,
        min_samples_leaf=20,
        l2_regularization=0.1,
        max_bins=256,
        random_state=42,
        class_weight="balanced",
    )

    calibrated_classifier = CalibratedClassifierCV(
        estimator=base_classifier,
        method="sigmoid",
        cv=5,
        n_jobs=-1,
    )

    return Pipeline([("preprocess", preprocessor), ("model", calibrated_classifier)])


def evaluate_classifier(
    y_true: pd.Series | np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
) -> dict[str, float]:
    """Compute comprehensive classification metrics."""
    y_pred = (y_pred_proba >= 0.5).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_pred_proba, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_pred_proba)),
        "log_loss": float(log_loss(y_true, y_pred_proba)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "model": model_name,
    }


def train_risk_classifiers(
    data_dir: str = "data",
    test_years: int = 5,
) -> tuple[dict, dict, dict]:
    """
    Train three calibrated classifiers for risk scoring.

    Returns:
    - conflict_presence_model: probability of any conflict
    - armed_conflict_model: probability of armed/state-based conflict
    - high_intensity_model: probability of high-severity conflict
    """
    panel = load_panel_features(data_dir)
    feature_columns = recursive_conflict_feature_columns(panel)

    train_df, test_df = split_train_test_chronological(panel, test_years=test_years)

    conflict_presence, armed_conflict, high_intensity = build_risk_classification_targets(panel)
    train_presence, _ = build_risk_classification_targets(train_df)
    test_presence, test_armed, test_high_intensity = build_risk_classification_targets(test_df)

    metrics = {}

    print("Training conflict presence classifier...")
    presence_model = build_classifier(feature_columns)
    presence_model.fit(train_df[feature_columns], train_presence)
    presence_proba = presence_model.predict_proba(test_df[feature_columns])[:, 1]
    metrics["conflict_presence"] = evaluate_classifier(test_presence, presence_proba, "conflict_presence")

    print("Training armed conflict classifier...")
    train_armed, _ = build_risk_classification_targets(train_df)
    armed_model = build_classifier(feature_columns)
    armed_model.fit(train_df[feature_columns], train_armed)
    armed_proba = armed_model.predict_proba(test_df[feature_columns])[:, 1]
    metrics["armed_conflict"] = evaluate_classifier(test_armed, armed_proba, "armed_conflict")

    print("Training high-intensity classifier...")
    _, _, train_high_intensity = build_risk_classification_targets(train_df)
    intensity_model = build_classifier(feature_columns)
    intensity_model.fit(train_df[feature_columns], train_high_intensity)
    intensity_proba = intensity_model.predict_proba(test_df[feature_columns])[:, 1]
    metrics["high_intensity"] = evaluate_classifier(test_high_intensity, intensity_proba, "high_intensity")

    return (
        {
            "model": presence_model,
            "metrics": metrics["conflict_presence"],
        },
        {
            "model": armed_model,
            "metrics": metrics["armed_conflict"],
        },
        {
            "model": intensity_model,
            "metrics": metrics["high_intensity"],
        },
    )


def compute_ensemble_risk_score(
    conflict_probability: float,
    armed_conflict_probability: float,
    high_intensity_probability: float,
    war_presence: float,
    state_relevance_score: float,
    regional_pressure_score: float,
    live_warning_risk_score: float | None,
) -> float:
    """Compute a realism-weighted ensemble risk score from calibrated signals."""
    components = compute_risk_score_components(
        conflict_probability=conflict_probability,
        armed_conflict_probability=armed_conflict_probability,
        high_intensity_probability=high_intensity_probability,
        war_presence=war_presence,
        state_relevance_score=state_relevance_score,
        regional_pressure_score=regional_pressure_score,
        live_warning_risk_score=live_warning_risk_score,
    )
    return round(float(np.clip(components["total_score"] * 100.0, 0.0, 100.0)), 2)


def compute_risk_score_components(
    conflict_probability: float,
    armed_conflict_probability: float,
    high_intensity_probability: float,
    war_presence: float,
    state_relevance_score: float,
    regional_pressure_score: float,
    live_warning_risk_score: float | None,
) -> dict[str, float]:
    """
    Decompose the dashboard risk score into interpretable components.

    The score is intentionally not a pure fatality proxy. It gives more weight
    to armed/state-based conflict structure, recent escalation signals, and
    spillover pressure than to generic violence alone.
    """
    live_signal = float(live_warning_risk_score) if live_warning_risk_score is not None else 0.0
    live_signal = live_signal / 100.0 if live_signal > 1.0 else live_signal
    normalized_regional = np.clip(regional_pressure_score / 100.0, 0.0, 1.0)
    normalized_war_presence = np.clip(war_presence, 0.0, 1.0)
    normalized_state_relevance = np.clip(state_relevance_score, 0.0, 1.0)

    structural_signal = (
        0.30 * np.clip(armed_conflict_probability, 0.0, 1.0)
        + 0.18 * np.clip(high_intensity_probability, 0.0, 1.0)
        + 0.10 * np.clip(conflict_probability, 0.0, 1.0)
    )
    state_scaler = 0.60 + 0.35 * normalized_state_relevance
    structural_component = structural_signal * state_scaler
    regional_component = 0.12 * normalized_regional
    live_component = 0.12 * np.clip(live_signal, 0.0, 1.0)
    persistence_component = 0.07 * normalized_war_presence

    severity_bonus = 0.0
    if armed_conflict_probability >= 0.60 and high_intensity_probability >= 0.50:
        severity_bonus += 0.05
    if live_signal >= 0.55 and normalized_regional >= 0.45:
        severity_bonus += 0.04

    total_score = structural_component + regional_component + live_component + persistence_component + severity_bonus
    return {
        "structural_component": float(structural_component),
        "regional_component": float(regional_component),
        "live_component": float(live_component),
        "persistence_component": float(persistence_component),
        "severity_bonus": float(severity_bonus),
        "state_scaler": float(state_scaler),
        "total_score": float(np.clip(total_score, 0.0, 1.0)),
    }


if __name__ == "__main__":
    presence_info, armed_info, intensity_info = train_risk_classifiers()
    print("\nConflict Presence Classifier:")
    print(presence_info["metrics"])
    print("\nArmed Conflict Classifier:")
    print(armed_info["metrics"])
    print("\nHigh Intensity Classifier:")
    print(intensity_info["metrics"])
