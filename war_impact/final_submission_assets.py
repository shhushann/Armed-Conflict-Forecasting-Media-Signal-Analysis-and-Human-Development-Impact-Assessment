from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.metrics import auc, confusion_matrix, f1_score, precision_score, recall_score, roc_curve

from war_impact.boosting_forecast import build_boosting_supervised_frame
from war_impact.forecast_common import (
    load_panel_features,
    recursive_conflict_feature_columns,
    split_supervised_train_holdout,
)


PLOT_COLOR = "#8f2d17"
SAFE_COLOR = "#2f855a"
ACCENT_COLOR = "#cf6b2b"
BLUE_COLOR = "#2c5282"
FIG_BG = "#0b1118"
PANEL_BG = "#151f2b"
PANEL_BG_ALT = "#192536"
TEXT_COLOR = "#e9f0f8"
MUTED_TEXT = "#aab8c7"
GRID_COLOR = "#314256"
WARN_COLOR = "#d97732"
CRITICAL_COLOR = "#b91c1c"
PALETTE = [BLUE_COLOR, SAFE_COLOR, PLOT_COLOR, ACCENT_COLOR, WARN_COLOR]
PAPER_BG = "#ffffff"
PAPER_TEXT = "#1f2933"
PAPER_MUTED = "#52606d"
PAPER_GRID = "#d9e2ec"
PAPER_BLUE = "#2563a6"
PAPER_GREEN = "#2f855a"
PAPER_RED = "#b42318"
PAPER_ORANGE = "#d97706"
PAPER_TEAL = "#0f766e"
PAPER_PURPLE = "#6d28d9"
PAPER_PALETTE = [PAPER_BLUE, PAPER_RED, PAPER_GREEN, PAPER_ORANGE, PAPER_TEAL, PAPER_PURPLE]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def save_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))


def configure_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": FIG_BG,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": FIG_BG,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.titlecolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": MUTED_TEXT,
            "ytick.color": MUTED_TEXT,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.28,
        }
    )
    return plt


def configure_paper_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": PAPER_BG,
            "axes.facecolor": PAPER_BG,
            "savefig.facecolor": PAPER_BG,
            "axes.edgecolor": PAPER_GRID,
            "axes.labelcolor": PAPER_TEXT,
            "axes.titlecolor": PAPER_TEXT,
            "text.color": PAPER_TEXT,
            "xtick.color": PAPER_MUTED,
            "ytick.color": PAPER_MUTED,
            "grid.color": PAPER_GRID,
            "grid.alpha": 0.75,
        }
    )
    return plt


def style_axis(ax, *, xlabel: str | None = None, ylabel: str | None = None, title: str | None = None, grid_axis: str = "y") -> None:
    ax.set_facecolor(PANEL_BG)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.tick_params(colors=MUTED_TEXT)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED_TEXT)
    if title:
        ax.set_title(title, color=TEXT_COLOR, pad=10, fontweight="bold")
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.28)


def style_paper_axis(
    ax,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    grid_axis: str = "y",
) -> None:
    ax.set_facecolor(PAPER_BG)
    for spine in ax.spines.values():
        spine.set_color(PAPER_GRID)
    ax.tick_params(colors=PAPER_MUTED)
    if xlabel:
        ax.set_xlabel(xlabel, color=PAPER_TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=PAPER_TEXT)
    if title:
        ax.set_title(title, color=PAPER_TEXT, pad=9, fontweight="bold")
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.75)


def finalize_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=FIG_BG)


def finalize_paper_figure(fig, path: Path, *, rect: tuple[float, float, float, float] | None = None) -> None:
    ensure_dir(path.parent)
    if rect:
        fig.tight_layout(rect=rect)
    else:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=PAPER_BG)


def metric_color(index: int) -> str:
    return PALETTE[index % len(PALETTE)]


def annotate_bar_values(ax, orientation: str = "vertical", fmt: str = "{:.2f}") -> None:
    if orientation == "vertical":
        for patch in ax.patches:
            height = patch.get_height()
            if not np.isfinite(height):
                continue
            ax.text(
                patch.get_x() + patch.get_width() / 2.0,
                height,
                fmt.format(height),
                ha="center",
                va="bottom",
                color=MUTED_TEXT,
                fontsize=8,
            )
    else:
        for patch in ax.patches:
            width = patch.get_width()
            if not np.isfinite(width):
                continue
            ax.text(
                width,
                patch.get_y() + patch.get_height() / 2.0,
                fmt.format(width),
                ha="left",
                va="center",
                color=MUTED_TEXT,
                fontsize=8,
            )


def latest_model_metrics(data_dir: Path) -> pd.DataFrame:
    comparison_path = data_dir / "forecast_model_comparison.csv"
    comparison = pd.read_csv(comparison_path) if comparison_path.exists() else pd.DataFrame()
    boosting_metrics = load_json(data_dir / "boosting_forecast_metrics.json")
    if not comparison.empty and boosting_metrics:
        mask = comparison["model"].astype(str) == "boosting"
        for key, value in boosting_metrics.items():
            if key in comparison.columns and isinstance(value, (int, float, str)):
                comparison.loc[mask, key] = value
    if not comparison.empty and "RMSE" in comparison.columns:
        comparison["RMSE"] = pd.to_numeric(comparison["RMSE"], errors="coerce")
        comparison["MSE"] = comparison["RMSE"] ** 2
        if comparison_path.exists():
            comparison.to_csv(comparison_path, index=False)
    return comparison


def classification_metrics(data_dir: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    results = pd.read_csv(data_dir / "boosting_forecast_results.csv")
    tasks = {
        "Any conflict": ("any_conflict_actual", "conflict_probability"),
        "Armed conflict": ("armed_conflict_actual", "armed_conflict_probability"),
        "High intensity": ("high_intensity_actual", "high_intensity_probability"),
    }
    rows: list[dict[str, float | int | str]] = []
    matrices: dict[str, np.ndarray] = {}
    for label, (actual_col, prob_col) in tasks.items():
        actual = results[actual_col].astype(int).to_numpy()
        predicted = (results[prob_col].astype(float).to_numpy() >= 0.5).astype(int)
        matrix = confusion_matrix(actual, predicted, labels=[0, 1])
        matrices[label] = matrix
        tn, fp, fn, tp = matrix.ravel()
        rows.append(
            {
                "target": label,
                "threshold": 0.5,
                "precision": precision_score(actual, predicted, zero_division=0),
                "recall": recall_score(actual, predicted, zero_division=0),
                "f1": f1_score(actual, predicted, zero_division=0),
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "support_positive": int(actual.sum()),
                "support_negative": int((actual == 0).sum()),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(data_dir / "final_classification_metrics.csv", index=False)
    return metrics, matrices


def feature_importance(data_dir: Path) -> pd.DataFrame:
    panel = load_panel_features(str(data_dir))
    feature_columns = recursive_conflict_feature_columns(panel)
    supervised = build_boosting_supervised_frame(str(data_dir), feature_columns=feature_columns)
    _, holdout = split_supervised_train_holdout(supervised)
    train = supervised[~supervised.index.isin(holdout.index)].copy()
    if train.empty:
        train = supervised.copy()

    numeric_features = [
        column
        for column in feature_columns
        if column in supervised.columns and pd.api.types.is_numeric_dtype(supervised[column])
    ]
    numeric_features = [
        column
        for column in numeric_features
        if supervised[column].nunique(dropna=True) > 1 and not column.startswith("target_")
    ]
    X = train[numeric_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    targets = {
        "any_conflict": ("target_any_conflict", RandomForestClassifier(
            n_estimators=500,
            max_depth=18,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
        "armed_conflict": ("target_armed_conflict", RandomForestClassifier(
            n_estimators=500,
            max_depth=18,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=43,
            n_jobs=-1,
        )),
        "high_intensity": ("target_high_intensity", RandomForestClassifier(
            n_estimators=500,
            max_depth=18,
            min_samples_leaf=4,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=44,
            n_jobs=-1,
        )),
        "severity": ("target_value", ExtraTreesRegressor(
            n_estimators=500,
            max_depth=22,
            min_samples_leaf=3,
            max_features="sqrt",
            random_state=45,
            n_jobs=-1,
        )),
    }

    rows: list[dict[str, float | str]] = []
    importance_lookup: dict[str, pd.Series] = {}
    for target_name, (target_col, model) in targets.items():
        y = train[target_col].astype(float)
        if target_col != "target_value":
            y = y.astype(int)
        model.fit(X, y)
        importances = pd.Series(model.feature_importances_, index=numeric_features)
        importance_lookup[target_name] = importances / max(float(importances.sum()), 1e-12)
        for feature, value in importance_lookup[target_name].sort_values(ascending=False).items():
            rows.append({"target": target_name, "feature": feature, "importance": float(value)})

    risk_importance = (
        0.10 * importance_lookup["any_conflict"]
        + 0.45 * importance_lookup["armed_conflict"]
        + 0.25 * importance_lookup["high_intensity"]
        + 0.20 * importance_lookup["severity"]
    )
    risk_importance = risk_importance / max(float(risk_importance.sum()), 1e-12)
    for feature, value in risk_importance.sort_values(ascending=False).items():
        rows.append({"target": "risk_score_proxy", "feature": feature, "importance": float(value)})

    output = pd.DataFrame(rows)
    output.to_csv(data_dir / "final_feature_importance.csv", index=False)
    return output


def plot_model_metrics(comparison: pd.DataFrame, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    metrics = ["MAE", "RMSE", "MSE", "WAPE", "sMAPE", "MASE"]
    available = [metric for metric in metrics if metric in comparison.columns]
    frame = comparison[["model", *available]].copy()
    for metric in available:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame.dropna(subset=available, how="all")

    fig, axes = plt.subplots(2, int(np.ceil(len(available) / 2)), figsize=(4.3 * int(np.ceil(len(available) / 2)), 8.2))
    axes = np.array(axes).reshape(-1)
    fig.patch.set_facecolor(FIG_BG)
    if len(available) == 1:
        axes = [axes]
    for ax, metric in zip(axes, available):
        metric_frame = frame[["model", metric]].dropna().sort_values(metric)
        bars = ax.bar(metric_frame["model"], metric_frame[metric], color=[metric_color(i) for i in range(len(metric_frame))])
        style_axis(ax, ylabel=metric, title=metric, grid_axis="y")
        ax.tick_params(axis="x", rotation=30)
        annotate_bar_values(ax, fmt="{:.3f}" if metric not in {"MSE", "RMSE", "MAE"} else "{:.1f}")
    for ax in axes[len(available):]:
        ax.axis("off")
    fig.suptitle("Forecast Model Metrics Comparison", y=1.02, fontsize=15, fontweight="bold", color=TEXT_COLOR)
    finalize_figure(fig, plot_dir / "model_metrics_comparison.png")
    plt.close(fig)


def plot_classification(metrics: pd.DataFrame, matrices: dict[str, np.ndarray], plot_dir: Path) -> None:
    plt = configure_matplotlib()
    x = np.arange(len(metrics))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    fig.patch.set_facecolor(FIG_BG)
    ax.bar(x - width, metrics["precision"], width, label="Precision", color=BLUE_COLOR)
    ax.bar(x, metrics["recall"], width, label="Recall", color=SAFE_COLOR)
    ax.bar(x + width, metrics["f1"], width, label="F1", color=PLOT_COLOR)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics["target"])
    ax.set_ylim(0, 1.05)
    style_axis(ax, ylabel="Score", title="Classification Performance at 0.50 Threshold", grid_axis="y")
    ax.legend()
    finalize_figure(fig, plot_dir / "classification_performance.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 4))
    fig.patch.set_facecolor(FIG_BG)
    for ax, (label, matrix) in zip(axes, matrices.items()):
        ax.set_facecolor(PANEL_BG)
        im = ax.imshow(matrix, cmap="Oranges")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color=TEXT_COLOR, fontweight="bold")
        ax.set_title(label, color=TEXT_COLOR)
        ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"], color=MUTED_TEXT)
        ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"], color=MUTED_TEXT)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Classification Confusion Matrices", y=1.03, fontsize=15, fontweight="bold", color=TEXT_COLOR)
    finalize_figure(fig, plot_dir / "classification_confusion_matrices.png")
    plt.close(fig)


def plot_feature_importance(importance: pd.DataFrame, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    labels = {
        "any_conflict": "Feature Importance: Any Conflict",
        "armed_conflict": "Feature Importance: Armed Conflict",
        "high_intensity": "Feature Importance: High Intensity",
        "severity": "Feature Importance: Fatality Severity",
        "risk_score_proxy": "Feature Importance: Risk Score Proxy",
    }
    for target, title in labels.items():
        frame = importance[importance["target"] == target].sort_values("importance", ascending=False).head(20)
        frame = frame.sort_values("importance")
        fig, ax = plt.subplots(figsize=(9, 7))
        fig.patch.set_facecolor(FIG_BG)
        ax.barh(frame["feature"], frame["importance"], color=PLOT_COLOR if target != "risk_score_proxy" else BLUE_COLOR)
        style_axis(ax, xlabel="Normalized importance", title=title, grid_axis="x")
        finalize_figure(fig, plot_dir / f"feature_importance_{target}.png")
        plt.close(fig)


def plot_report_scorecards(data_dir: Path, comparison: pd.DataFrame, cls_metrics: pd.DataFrame, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    boosting_metrics = load_json(data_dir / "boosting_forecast_metrics.json")
    proxy_metrics = load_json(data_dir / "forecast_2025_proxy_validation_metrics.json")
    development_coverage = pd.read_csv(data_dir / "development_indicator_coverage.csv")
    analytics_summary = pd.read_csv(data_dir / "analytics" / "broader_development_counterfactual_summary.csv")

    average_f1 = float(cls_metrics["f1"].mean()) if not cls_metrics.empty else float("nan")
    average_auc = float(np.nanmean([boosting_metrics.get("conflict_auc"), boosting_metrics.get("armed_conflict_auc"), boosting_metrics.get("high_intensity_auc")]))
    mse = float(boosting_metrics.get("RMSE", np.nan)) ** 2 if boosting_metrics.get("RMSE") is not None else float("nan")

    cards = [
        (
            "Regression Accuracy",
            [
                ("MAE", boosting_metrics.get("MAE")),
                ("RMSE", boosting_metrics.get("RMSE")),
                ("MSE", mse),
                ("MASE", boosting_metrics.get("MASE")),
            ],
        ),
        (
            "Classification Strength",
            [
                ("Mean F1", average_f1),
                ("Any-conflict AUC", boosting_metrics.get("conflict_auc")),
                ("Armed-conflict AUC", boosting_metrics.get("armed_conflict_auc")),
                ("High-intensity AUC", boosting_metrics.get("high_intensity_auc")),
            ],
        ),
        (
            "2025 Proxy Validation",
            [
                ("Pearson conflict-events", proxy_metrics.get("pearson_log_conflict_events")),
                ("Pearson mass-violence", proxy_metrics.get("pearson_log_mass_violence_events")),
                ("Top-20 overlap", proxy_metrics.get("top20_overlap_conflict_events")),
                ("Countries", proxy_metrics.get("n_countries")),
            ],
        ),
        (
            "Data Coverage",
            [
                ("Panel rows", 6936),
                ("Development indicators", len(development_coverage)),
                ("Countries with HDI", int(development_coverage.loc[development_coverage["column"] == "dev_hdi", "countries_with_data"].iloc[0])),
                ("Beyond-MDG harm rows", len(analytics_summary)),
            ],
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    fig.patch.set_facecolor(FIG_BG)
    for ax, (title, items) in zip(axes.reshape(-1), cards):
        ax.set_facecolor(PANEL_BG_ALT)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.set_title(title, color=TEXT_COLOR, fontsize=13, fontweight="bold", pad=10)
        y = 0.82
        for label, value in items:
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                display = "n/a"
            elif isinstance(value, (int, np.integer)) or (isinstance(value, float) and abs(value) >= 100):
                display = f"{value:,.0f}"
            else:
                display = f"{value:.3f}"
            ax.text(0.08, y, label, color=MUTED_TEXT, fontsize=10, transform=ax.transAxes)
            ax.text(0.92, y, display, color=TEXT_COLOR, fontsize=15, fontweight="bold", ha="right", transform=ax.transAxes)
            y -= 0.18
    fig.suptitle("Final Report Scorecards", y=1.01, fontsize=16, fontweight="bold", color=TEXT_COLOR)
    finalize_figure(fig, plot_dir / "forecast_scorecards.png")
    plt.close(fig)


def plot_risk_and_forecasts(data_dir: Path, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    rows = pd.read_json(data_dir / "dashboard" / "country_year.json")
    forecast = pd.read_csv(data_dir / "boosting_future_forecast.csv")
    forecast["year_num"] = pd.to_datetime(forecast["year"]).dt.year

    year = 2026
    subset = rows[rows["year"] == year].copy()
    top = subset.sort_values("risk_score", ascending=False).head(15).sort_values("risk_score")
    safe = subset.sort_values(["risk_score", "display_deaths"], ascending=True).head(15).sort_values("risk_score", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor(FIG_BG)
    axes[0].barh(top["country"], top["risk_score"], color=PLOT_COLOR)
    style_axis(axes[0], xlabel="Risk score", title=f"Highest-Risk Countries, {year}", grid_axis="x")
    axes[0].set_xlim(0, 100)
    axes[1].barh(safe["country"], safe["risk_score"], color=SAFE_COLOR)
    style_axis(axes[1], xlabel="Risk score", title=f"Lowest-Risk Countries, {year}", grid_axis="x")
    axes[1].set_xlim(0, max(10, safe["risk_score"].max() + 2))
    finalize_figure(fig, plot_dir / "risk_rankings_2026.png")
    plt.close(fig)

    top_countries = (
        forecast[forecast["year_num"].between(2026, 2031)]
        .groupby("country")["prediction"]
        .sum()
        .sort_values(ascending=False)
        .head(8)
        .index
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(FIG_BG)
    for country in top_countries:
        country_frame = forecast[(forecast["country"] == country) & (forecast["year_num"].between(2026, 2031))]
        ax.plot(country_frame["year_num"], country_frame["prediction"], marker="o", linewidth=2, label=country)
    style_axis(ax, xlabel="Forecast year", ylabel="Predicted fatalities", title="Fatalities Forecast, Top Cumulative Countries", grid_axis="both")
    ax.legend(ncol=2)
    finalize_figure(fig, plot_dir / "fatalities_forecast_top_countries.png")
    plt.close(fig)


def plot_mdg_and_reality(data_dir: Path, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    mdg = pd.read_csv(data_dir / "mdg_impact_forecast_country_summary.csv")
    if "cumulative_harm_delta_mean" in mdg.columns:
        top = (
            mdg.sort_values("cumulative_harm_delta_mean", ascending=False)
            .head(20)
            .sort_values("cumulative_harm_delta_mean")
        )
        labels = top["country"] + " - " + top["goal_short_name"]
        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor(FIG_BG)
        ax.barh(labels, top["cumulative_harm_delta_mean"], color=ACCENT_COLOR)
        style_axis(ax, xlabel="Mean cumulative harm delta", title="Top Projected Cumulative MDG Harm", grid_axis="x")
        finalize_figure(fig, plot_dir / "mdg_impacts_top_cumulative.png")
        plt.close(fig)

    detail = pd.read_csv(data_dir / "mdg_impact_forecast_detail.csv")
    summary = pd.read_csv(data_dir / "mdg_impact_forecast_summary.csv")
    if not detail.empty and not summary.empty:
        top_cases = summary.reindex(summary["cumulative_harm_delta"].abs().sort_values(ascending=False).index).head(6)
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
        fig.patch.set_facecolor(FIG_BG)
        axes = axes.reshape(-1)
        for ax, row in zip(axes, top_cases.itertuples(index=False)):
            subset = detail[(detail["country"] == row.country) & (detail["indicator"] == row.indicator)].sort_values("year")
            ax.plot(subset["year"], subset["war_forecast_value"], marker="o", linewidth=2, color=PLOT_COLOR, label="War scenario")
            ax.plot(subset["year"], subset["no_war_value"], marker="o", linewidth=2, color=BLUE_COLOR, label="No-war baseline")
            style_axis(
                ax,
                xlabel="Year",
                ylabel="Indicator value",
                title=f"{row.country}: {row.goal_short_name}",
                grid_axis="both",
            )
            ax.tick_params(axis="x", rotation=20)
            ax.text(
                0.02,
                0.04,
                f"{row.indicator_label}\nLatest harm {row.latest_harm_delta:.2f}",
                transform=ax.transAxes,
                fontsize=8,
                color=MUTED_TEXT,
                va="bottom",
            )
        for ax in axes[len(top_cases):]:
            ax.axis("off")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        fig.suptitle("MDG War vs No-War Baseline Comparison", y=1.02, fontsize=15, fontweight="bold", color=TEXT_COLOR)
        finalize_figure(fig, plot_dir / "mdg_war_vs_no_war_top_cases.png")
        plt.close(fig)

    validation = pd.read_csv(data_dir / "dashboard" / "fatality_validation.csv")
    observed = validation[validation["death_data_status"] == "reported_recent_overlay"].copy()
    if not observed.empty:
        observed = observed.sort_values("gap_reported_minus_model", ascending=False).head(10)
        x = np.arange(len(observed))
        fig, ax = plt.subplots(figsize=(11, 5.5))
        fig.patch.set_facecolor(FIG_BG)
        ax.bar(x - 0.18, observed["model_predicted_deaths"], width=0.36, label="Model baseline", color=BLUE_COLOR)
        ax.bar(x + 0.18, observed["reported_fatalities"], width=0.36, label="Reported overlay", color=PLOT_COLOR)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(observed["country"] + " " + observed["year"].astype(str), rotation=20, ha="right")
        style_axis(ax, ylabel="Fatalities, log scale", title="Model vs Reality: Recent Fatality Overlays", grid_axis="y")
        ax.legend()
        finalize_figure(fig, plot_dir / "model_vs_reality_recent_overlays.png")
        plt.close(fig)


def plot_development_analytics(data_dir: Path, plot_dir: Path) -> None:
    plt = configure_matplotlib()
    analytics_dir = data_dir / "analytics"
    correlations = pd.read_csv(analytics_dir / "conflict_development_correlations.csv")
    regional = pd.read_csv(analytics_dir / "regional_summary_recent.csv")
    income = pd.read_csv(analytics_dir / "income_group_summary_recent.csv")
    profiles = pd.read_csv(analytics_dir / "country_development_conflict_profiles.csv")
    broader = pd.read_csv(analytics_dir / "broader_development_counterfactual_summary.csv")

    if not correlations.empty:
        focus_conflict_metrics = [
            metric
            for metric in ["log_deaths_best", "war_presence", "armed_conflict_presence", "gdelt_conflict_event_count"]
            if metric in correlations["conflict_metric"].unique()
        ]
        focus_dev_metrics = (
            correlations[correlations["conflict_metric"] == "log_deaths_best"]
            .reindex(correlations[correlations["conflict_metric"] == "log_deaths_best"]["pearson"].abs().sort_values(ascending=False).index)
            .head(10)["development_metric"]
            .tolist()
        )
        heatmap = correlations[
            correlations["conflict_metric"].isin(focus_conflict_metrics)
            & correlations["development_metric"].isin(focus_dev_metrics)
        ].pivot(index="development_metric", columns="conflict_metric", values="pearson")
        heatmap = heatmap.loc[focus_dev_metrics, focus_conflict_metrics]
        fig, ax = plt.subplots(figsize=(11, 7))
        fig.patch.set_facecolor(FIG_BG)
        im = ax.imshow(heatmap.values, cmap="RdYlBu_r", vmin=-0.35, vmax=0.35)
        ax.set_xticks(np.arange(len(heatmap.columns)), labels=[c.replace("_", "\n") for c in heatmap.columns], color=MUTED_TEXT)
        ax.set_yticks(np.arange(len(heatmap.index)), labels=[i.replace("dev_", "") for i in heatmap.index], color=MUTED_TEXT)
        ax.set_title("Conflict vs Development Correlation Heatmap", color=TEXT_COLOR, pad=12, fontweight="bold")
        for y in range(len(heatmap.index)):
            for x in range(len(heatmap.columns)):
                value = heatmap.iloc[y, x]
                if pd.notna(value):
                    ax.text(x, y, f"{value:.2f}", ha="center", va="center", color=TEXT_COLOR, fontsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color=MUTED_TEXT)
        plt.setp(cbar.ax.get_yticklabels(), color=MUTED_TEXT)
        finalize_figure(fig, plot_dir / "development_correlation_heatmap.png")
        plt.close(fig)

    if not regional.empty and not income.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        fig.patch.set_facecolor(FIG_BG)

        region_frame = regional.sort_values("log_deaths_best", ascending=True)
        colors = plt.cm.Oranges(np.linspace(0.35, 0.95, len(region_frame)))
        axes[0].barh(region_frame["wb_region_name"], region_frame["log_deaths_best"], color=colors)
        style_axis(axes[0], xlabel="Average log conflict deaths", title="Regional Conflict Pressure", grid_axis="x")

        income_frame = income.sort_values("log_deaths_best", ascending=True)
        colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(income_frame)))
        axes[1].barh(income_frame["wb_income_group_name"], income_frame["log_deaths_best"], color=colors)
        style_axis(axes[1], xlabel="Average log conflict deaths", title="Income-Group Conflict Pressure", grid_axis="x")

        finalize_figure(fig, plot_dir / "regional_income_conflict_pressure.png")
        plt.close(fig)

    if not profiles.empty:
        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor(FIG_BG)
        scatter = ax.scatter(
            profiles["conflict_pressure_score"],
            profiles["development_resilience_score"],
            c=profiles["log_deaths_best"],
            cmap="OrRd",
            s=40,
            alpha=0.85,
            edgecolors="none",
        )
        style_axis(
            ax,
            xlabel="Conflict pressure score",
            ylabel="Development resilience score",
            title="Conflict Pressure vs Development Resilience",
            grid_axis="both",
        )
        annotate = pd.concat([profiles.head(5), profiles.tail(5)], ignore_index=True)
        for row in annotate.itertuples(index=False):
            ax.text(
                row.conflict_pressure_score + 0.03,
                row.development_resilience_score + 0.03,
                row.country,
                fontsize=8,
                color=MUTED_TEXT,
            )
        cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Average log conflict deaths", color=MUTED_TEXT)
        plt.setp(cbar.ax.get_yticklabels(), color=MUTED_TEXT)
        finalize_figure(fig, plot_dir / "development_resilience_vs_conflict_pressure.png")
        plt.close(fig)

    if not broader.empty:
        top = broader.reindex(broader["latest_harm_delta"].abs().sort_values(ascending=False).index).head(12).copy()
        top["label"] = top["country"] + " | " + top["indicator"].str.replace("dev_", "", regex=False)
        top = top.sort_values("latest_harm_delta")
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor(FIG_BG)
        colors = [CRITICAL_COLOR if value >= 0 else BLUE_COLOR for value in top["latest_harm_delta"]]
        ax.barh(top["label"], top["latest_harm_delta"], color=colors)
        style_axis(ax, xlabel="Latest harm delta", title="Broader Development Harms Beyond MDGs", grid_axis="x")
        finalize_figure(fig, plot_dir / "broader_development_harms.png")
        plt.close(fig)


def development_label(metric: str) -> str:
    labels = {
        "dev_hdi": "HDI",
        "dev_inequality_adjusted_hdi": "Inequality-adjusted HDI",
        "dev_hdi_loss_pct": "HDI loss (%)",
        "dev_life_expectancy_years": "Life expectancy",
        "dev_expected_years_schooling": "Expected schooling",
        "dev_mean_years_schooling": "Mean schooling",
        "dev_gni_per_capita_ppp": "GNI per capita",
        "dev_gender_inequality_index": "Gender inequality index",
        "dev_inequality_coefficient": "Inequality coefficient",
        "dev_gdp_per_capita_usd": "GDP per capita",
        "dev_gdp_per_capita_growth_pct": "GDP per capita growth",
        "dev_unemployment_total_pct": "Unemployment",
        "dev_gini_index": "Gini index",
    }
    return labels.get(metric, metric.replace("dev_", "").replace("_", " ").title())


def short_indicator_label(indicator: str, label: str) -> str:
    labels = {
        "dev_gni_per_capita_ppp": "GNI per capita",
        "dev_gdp_per_capita_usd": "GDP per capita",
        "dev_life_expectancy_years": "Life expectancy",
        "dev_expected_years_schooling": "Expected schooling",
        "dev_mean_years_schooling": "Mean schooling",
        "dev_hdi": "HDI",
        "maternal_mortality_ratio": "Maternal mortality",
        "malaria_incidence_rate": "Malaria incidence",
        "tb_incidence_rate": "TB incidence",
        "hiv_prevalence_rate": "HIV prevalence",
    }
    return labels.get(indicator, str(label).replace(" rate", "").replace(" ratio", ""))


def annotate_paper_barh(ax, values: pd.Series, *, fmt: str = "{:.2f}", xpad: float | None = None) -> None:
    max_value = float(values.max()) if len(values) else 0.0
    padding = xpad if xpad is not None else max(max_value * 0.015, 0.03)
    for patch in ax.patches:
        width = patch.get_width()
        if not np.isfinite(width):
            continue
        ax.text(
            width + padding,
            patch.get_y() + patch.get_height() / 2.0,
            fmt.format(width),
            ha="left",
            va="center",
            color=PAPER_MUTED,
            fontsize=8,
        )


def plot_paper_roc_curves(data_dir: Path, figure_dir: Path) -> None:
    plt = configure_paper_matplotlib()
    results = pd.read_csv(data_dir / "boosting_forecast_results.csv")
    tasks = [
        ("Any conflict", "any_conflict_actual", "conflict_probability", PAPER_BLUE),
        ("Armed conflict", "armed_conflict_actual", "armed_conflict_probability", PAPER_RED),
        ("High intensity", "high_intensity_actual", "high_intensity_probability", PAPER_GREEN),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for label, actual_col, prob_col, color in tasks:
        y_true = pd.to_numeric(results[actual_col], errors="coerce")
        y_score = pd.to_numeric(results[prob_col], errors="coerce")
        valid = y_true.notna() & y_score.notna()
        y_true = y_true[valid].astype(int).to_numpy()
        y_score = y_score[valid].astype(float).to_numpy()
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.2, color=color, label=f"{label} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="#9aa5b1", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style_paper_axis(
        ax,
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="ROC Curves: Conflict-State Classification Models",
        grid_axis="both",
    )
    ax.legend(loc="lower right", frameon=True, facecolor=PAPER_BG, edgecolor=PAPER_GRID)
    finalize_paper_figure(fig, figure_dir / "roc_curves.pdf")
    plt.close(fig)


def plot_paper_correlation_heatmap(
    data_dir: Path,
    figure_dir: Path,
    extra_paths: list[Path] | None = None,
) -> None:
    plt = configure_paper_matplotlib()
    correlations = pd.read_csv(data_dir / "analytics" / "conflict_development_correlations.csv")
    conflict_metrics = ["log_deaths_best", "war_presence", "armed_conflict_presence", "gdelt_conflict_event_count"]
    conflict_labels = {
        "log_deaths_best": "Log deaths",
        "war_presence": "War presence",
        "armed_conflict_presence": "Armed conflict",
        "gdelt_conflict_event_count": "GDELT count",
    }

    frame = correlations[correlations["conflict_metric"].isin(conflict_metrics)].copy()
    order = (
        frame.groupby("development_metric")["pearson"]
        .apply(lambda values: values.abs().mean())
        .sort_values(ascending=False)
        .index.tolist()
    )
    heatmap = frame.pivot(index="development_metric", columns="conflict_metric", values="pearson")
    heatmap = heatmap.reindex(index=order, columns=conflict_metrics)

    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    max_abs = max(0.25, float(np.nanmax(np.abs(heatmap.values))))
    im = ax.imshow(heatmap.values, cmap="RdBu_r", vmin=-max_abs, vmax=max_abs, aspect="auto")
    ax.set_xticks(np.arange(len(conflict_metrics)), labels=[conflict_labels[m] for m in conflict_metrics])
    ax.set_yticks(np.arange(len(heatmap.index)), labels=[development_label(metric) for metric in heatmap.index])
    ax.tick_params(axis="x", rotation=25)
    ax.set_title("Conflict vs. Development Correlation Heatmap", color=PAPER_TEXT, pad=10, fontweight="bold")
    for y in range(len(heatmap.index)):
        for x in range(len(heatmap.columns)):
            value = heatmap.iloc[y, x]
            if pd.notna(value):
                color = PAPER_BG if abs(value) > max_abs * 0.55 else PAPER_TEXT
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", color=color, fontsize=7.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation", color=PAPER_TEXT)
    cbar.ax.tick_params(colors=PAPER_MUTED)
    output_paths = [figure_dir / "corr_heatmap.pdf", *(extra_paths or [])]
    for index, path in enumerate(output_paths):
        if index == 0:
            finalize_paper_figure(fig, path)
        else:
            ensure_dir(path.parent)
            fig.savefig(path, bbox_inches="tight", facecolor=PAPER_BG)
    plt.close(fig)


def plot_paper_regional_income_pressure(data_dir: Path, figure_dir: Path) -> None:
    plt = configure_paper_matplotlib()
    regional = pd.read_csv(data_dir / "analytics" / "regional_summary_recent.csv")
    income = pd.read_csv(data_dir / "analytics" / "income_group_summary_recent.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    region_frame = regional.sort_values("log_deaths_best", ascending=True)
    income_frame = income.sort_values("log_deaths_best", ascending=True)

    axes[0].barh(region_frame["wb_region_name"], region_frame["log_deaths_best"], color=PAPER_BLUE)
    style_paper_axis(
        axes[0],
        xlabel="Average log deaths",
        title="Regional averages",
        grid_axis="x",
    )
    annotate_paper_barh(axes[0], region_frame["log_deaths_best"])

    axes[1].barh(income_frame["wb_income_group_name"], income_frame["log_deaths_best"], color=PAPER_RED)
    style_paper_axis(
        axes[1],
        xlabel="Average log deaths",
        title="Income-group averages",
        grid_axis="x",
    )
    annotate_paper_barh(axes[1], income_frame["log_deaths_best"])

    fig.suptitle("Regional and Income-Group Conflict Pressure", y=0.995, fontsize=13, fontweight="bold")
    finalize_paper_figure(fig, figure_dir / "regional_income_pressure.pdf", rect=(0, 0, 1, 0.95))
    plt.close(fig)


def plot_paper_conflict_burden(
    frame: pd.DataFrame,
    label_col: str,
    output_path: Path,
    title: str,
    color: str,
) -> None:
    plt = configure_paper_matplotlib()
    plot_frame = frame.sort_values("log_deaths_best", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(7.2, max(4.2, 0.48 * len(plot_frame) + 1.2)))
    ax.barh(plot_frame[label_col], plot_frame["log_deaths_best"], color=color)
    style_paper_axis(
        ax,
        xlabel="Average log conflict deaths",
        title=title,
        grid_axis="x",
    )
    max_value = max(float(plot_frame["log_deaths_best"].max()), 0.1)
    for patch, war_share, count in zip(ax.patches, plot_frame["war_presence"], plot_frame["country_count"]):
        width = patch.get_width()
        ax.text(
            width + max_value * 0.015,
            patch.get_y() + patch.get_height() / 2.0,
            f"{width:.2f} | war share {war_share:.0%} | n={int(count)}",
            ha="left",
            va="center",
            color=PAPER_MUTED,
            fontsize=7.8,
        )
    ax.set_xlim(0, max_value * 1.5)
    finalize_paper_figure(fig, output_path)
    plt.close(fig)


def plot_paper_broader_harms(data_dir: Path, figure_dir: Path) -> None:
    plt = configure_paper_matplotlib()
    broader = pd.read_csv(data_dir / "analytics" / "broader_development_counterfactual_summary.csv")
    top = broader.sort_values("latest_harm_delta", ascending=False).head(12).copy()
    top["label"] = [
        f"{country} - {short_indicator_label(indicator, label)}"
        for country, indicator, label in zip(top["country"], top["indicator"], top["indicator_label"])
    ]

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    ax.barh(top["label"], top["latest_harm_delta"], color=PAPER_RED)
    ax.invert_yaxis()
    style_paper_axis(
        ax,
        xlabel="Latest harm delta",
        title="Broader Development Harms Beyond MDGs",
        grid_axis="x",
    )
    max_value = float(top["latest_harm_delta"].max())
    for patch in ax.patches:
        width = patch.get_width()
        ax.text(
            width + max_value * 0.012,
            patch.get_y() + patch.get_height() / 2.0,
            f"{width:,.1f}",
            ha="left",
            va="center",
            color=PAPER_MUTED,
            fontsize=8,
        )
    ax.set_xlim(0, max_value * 1.16)
    finalize_paper_figure(fig, figure_dir / "broader_harms.pdf")
    plt.close(fig)


def plot_paper_counterfactual_trajectories(data_dir: Path, figure_dir: Path) -> None:
    plt = configure_paper_matplotlib()
    detail = pd.read_csv(data_dir / "mdg_impact_forecast_detail.csv")
    cases = [
        ("Afghanistan", "maternal_mortality_ratio", "Maternal health"),
        ("DR Congo (Zaire)", "maternal_mortality_ratio", "Maternal health"),
        ("South Sudan", "maternal_mortality_ratio", "Maternal health"),
        ("Mongolia", "tb_incidence_rate", "Disease burden"),
        ("Togo", "malaria_incidence_rate", "Disease burden"),
        ("Burkina Faso", "malaria_incidence_rate", "Disease burden"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), sharex=True)
    axes = axes.reshape(-1)
    for ax, (country, indicator, group_label) in zip(axes, cases):
        subset = detail[(detail["country"] == country) & (detail["indicator"] == indicator)].sort_values("year")
        display_country = "DR Congo" if country == "DR Congo (Zaire)" else country
        if subset.empty:
            ax.axis("off")
            ax.set_title(f"{display_country}: data unavailable", color=PAPER_TEXT)
            continue
        years = pd.to_numeric(subset["year"], errors="coerce")
        ax.plot(years, subset["war_forecast_value"], marker="o", linewidth=2.0, color=PAPER_RED, label="War scenario")
        ax.plot(years, subset["no_war_value"], marker="o", linewidth=2.0, color=PAPER_BLUE, label="No-war baseline")
        ax.fill_between(
            years.to_numpy(dtype=float),
            subset["war_forecast_value"].to_numpy(dtype=float),
            subset["no_war_value"].to_numpy(dtype=float),
            color=PAPER_ORANGE,
            alpha=0.13,
        )
        indicator_name = short_indicator_label(indicator, subset["indicator_label"].iloc[0])
        style_paper_axis(
            ax,
            xlabel="Forecast year",
            ylabel="Indicator value",
            title=f"{display_country}: {indicator_name}",
            grid_axis="both",
        )
        ax.text(
            0.02,
            0.93,
            group_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color=PAPER_MUTED,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("War vs. No-War Counterfactual Trajectories", y=1.04, fontsize=13, fontweight="bold")
    finalize_paper_figure(fig, figure_dir / "counterfactual_trajectories.pdf", rect=(0, 0, 1, 0.94))
    plt.close(fig)


def build_paper_figures(
    data_dir: str | Path = "data",
    figure_dir: str | Path = "figures",
    plot_dir: str | Path | None = "plots/final",
) -> str:
    data_path = Path(data_dir)
    output_dir = ensure_dir(Path(figure_dir))

    plot_paper_roc_curves(data_path, output_dir)
    correlation_outputs = [output_dir / "conflict_development_correlation_structure.pdf"]
    if plot_dir is not None:
        correlation_outputs.append(ensure_dir(Path(plot_dir)) / "conflict_development_correlation_structure.png")
    plot_paper_correlation_heatmap(data_path, output_dir, extra_paths=correlation_outputs)
    plot_paper_regional_income_pressure(data_path, output_dir)

    regional = pd.read_csv(data_path / "analytics" / "regional_summary_recent.csv")
    income = pd.read_csv(data_path / "analytics" / "income_group_summary_recent.csv")
    plot_paper_conflict_burden(
        regional,
        "wb_region_name",
        output_dir / "regional_conflict.pdf",
        "Regional Conflict Burden",
        PAPER_BLUE,
    )
    plot_paper_conflict_burden(
        income,
        "wb_income_group_name",
        output_dir / "income_conflict.pdf",
        "Income-Group Conflict Burden",
        PAPER_RED,
    )
    plot_paper_broader_harms(data_path, output_dir)
    plot_paper_counterfactual_trajectories(data_path, output_dir)
    return str(output_dir)


def write_risk_map_html(data_dir: Path, plot_dir: Path, years: list[int]) -> None:
    rows = pd.read_json(data_dir / "dashboard" / "country_year.json")
    for year in years:
        subset = rows[(rows["year"] == year) & rows["iso3_code"].notna()].copy()
        risk_column = "adjusted_risk_score" if "adjusted_risk_score" in subset.columns else "risk_score"
        payload = {
            "locations": subset["iso3_code"].tolist(),
            "z": subset[risk_column].round(2).tolist(),
            "text": subset["country"].tolist(),
            "year": year,
        }
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Risk Map {year}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    body{{font-family:'IBM Plex Sans',sans-serif;margin:0;padding:0;background:{FIG_BG};color:{TEXT_COLOR}}}
    header{{padding:28px 32px;background:linear-gradient(135deg,{PANEL_BG} 0%,{PANEL_BG_ALT} 100%);border-bottom:1px solid {GRID_COLOR}}}
    h1{{margin:0 0 8px 0;font-size:28px}}
    p{{margin:0;color:{MUTED_TEXT};max-width:860px;line-height:1.55}}
    #map{{height:78vh}}
  </style>
</head>
<body>
  <header>
    <h1>Conflict Risk Map, {year}</h1>
    <p>Dashboard-style map export for the final analytical report. The color scale reflects the spillover-aware country risk score used in the current interface.</p>
  </header>
  <div id="map"></div>
  <script>
    const payload = {json.dumps(payload)};
    Plotly.newPlot("map", [{{
      type: "choropleth",
      locations: payload.locations,
      z: payload.z,
      text: payload.text,
      zmin: 0,
      zmax: 100,
      colorscale: [[0, "#d2b48c"], [0.35, "#d98b45"], [0.7, "#c84a2a"], [1, "#7f1d1d"]],
      marker: {{line: {{color: "rgba(255,255,255,0.3)", width: 0.35}}}},
      colorbar: {{title: "Risk", tickfont: {{color: "{MUTED_TEXT}"}}, titlefont: {{color: "{TEXT_COLOR}"}}}},
      hovertemplate: "<b>%{{text}}</b><br>Risk: %{{z:.1f}}<extra></extra>"
    }}], {{
      paper_bgcolor: "{FIG_BG}",
      plot_bgcolor: "{FIG_BG}",
      font: {{color: "{TEXT_COLOR}"}},
      margin: {{l:0,r:0,t:20,b:0}},
      geo: {{
        projection: {{type: "natural earth"}},
        showframe: false,
        showcoastlines: true,
        coastlinecolor: "rgba(255,255,255,0.18)",
        bgcolor: "{FIG_BG}",
        landcolor: "{PANEL_BG}",
        oceancolor: "{FIG_BG}",
        showocean: true
      }}
    }}, {{responsive: true}});
  </script>
</body>
</html>
"""
        (plot_dir / f"risk_map_{year}.html").write_text(html)


def write_plot_gallery(plot_dir: Path) -> None:
    descriptions = {
        "forecast_scorecards.png": "Primary model, validation, classification, and data-coverage scorecards for the final report.",
        "model_metrics_comparison.png": "Small-multiple comparison of MAE, RMSE, MSE, WAPE, sMAPE, and MASE across forecast models.",
        "classification_performance.png": "Precision, recall, and F1 for the staged conflict classification tasks.",
        "classification_confusion_matrices.png": "Confusion matrices for any-conflict, armed-conflict, and high-intensity predictions.",
        "feature_importance_any_conflict.png": "Top drivers of any-conflict classification.",
        "feature_importance_armed_conflict.png": "Top drivers of armed-conflict classification.",
        "feature_importance_high_intensity.png": "Top drivers of high-intensity conflict classification.",
        "feature_importance_risk_score_proxy.png": "Composite risk-score feature importance used for report interpretation.",
        "feature_importance_severity.png": "Top drivers of fatality-severity prediction.",
        "risk_rankings_2026.png": "Highest-risk and lowest-risk countries in the 2026 forecast window.",
        "fatalities_forecast_top_countries.png": "Projected fatality trajectories for the highest-burden forecast countries.",
        "mdg_impacts_top_cumulative.png": "Largest projected MDG harm combinations by country and goal.",
        "mdg_war_vs_no_war_top_cases.png": "War-versus-no-war baseline comparison for the strongest MDG impact cases.",
        "model_vs_reality_recent_overlays.png": "Recent cases where reported fatalities materially exceed the structural model baseline.",
        "development_correlation_heatmap.png": "Correlation structure between conflict metrics and broader development indicators.",
        "conflict_development_correlation_structure.png": "Correlation structure between conflict intensity and broader development indicators.",
        "regional_income_conflict_pressure.png": "Recent conflict pressure by World Bank region and income group.",
        "development_resilience_vs_conflict_pressure.png": "Country-level balance between conflict pressure and development resilience.",
        "broader_development_harms.png": "Largest broader-development harm deltas beyond the MDG layer.",
    }
    pngs = sorted(path.name for path in plot_dir.glob("*.png"))
    html_items = "\n".join(
        f'<article><h2>{name.replace("_", " ").replace(".png", "").title()}</h2><p>{descriptions.get(name, "Final analytical report figure.")}</p><img src="{name}" alt="{name}" /></article>'
        for name in pngs
    )
    map_links = "\n".join(
        f'<li><a href="{path.name}">{path.name.replace("_", " ").replace(".html", "").title()}</a></li>'
        for path in sorted(plot_dir.glob("risk_map_*.html"))
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Final Plots</title>
  <style>
    body {{font-family: 'IBM Plex Sans', Arial, sans-serif; margin: 0; background: {FIG_BG}; color: {TEXT_COLOR};}}
    header {{padding: 32px; background: linear-gradient(135deg, {PANEL_BG} 0%, {PANEL_BG_ALT} 100%); color: white; border-bottom: 1px solid {GRID_COLOR};}}
    main {{padding: 24px; display: grid; gap: 24px;}}
    article {{background: {PANEL_BG}; border: 1px solid {GRID_COLOR}; border-radius: 12px; padding: 18px;}}
    img {{width: 100%; max-width: 1200px; display: block;}}
    p {{color: {MUTED_TEXT}; line-height: 1.55;}}
    a {{color: #f4b56b; font-weight: 700;}}
  </style>
</head>
<body>
  <header>
    <h1>Final Submission Plots</h1>
    <p>Model evaluation, feature importance, geography, MDG baselines, broader development analytics, and model-vs-reality outputs for the final analytical report.</p>
    <p><a href="../../frontend/index_enhanced.html">Back to Dashboard</a></p>
  </header>
  <main>
    <article>
      <h2>Interactive Risk Maps</h2>
      <ul>{map_links}</ul>
    </article>
    {html_items}
  </main>
</body>
</html>
"""
    (plot_dir / "index.html").write_text(html)


def write_dashboard_rankings(data_dir: Path) -> None:
    rows = pd.read_json(data_dir / "dashboard" / "country_year.json")
    rankings: dict[str, dict[str, list[dict[str, object]]]] = {}
    for year, frame in rows.groupby("year"):
        frame = frame.copy()
        frame["fatalities"] = frame["display_deaths"].fillna(frame["predicted_deaths"]).fillna(0.0)
        dangerous = frame.sort_values(["risk_score", "fatalities"], ascending=[False, False]).head(20)
        safest = frame.sort_values(["risk_score", "fatalities"], ascending=[True, True]).head(20)
        rankings[str(int(year))] = {
            "most_dangerous": dangerous[
                ["country", "risk_score", "fatalities", "most_likely_attacker", "attacker_confidence", "spillover_risk_increase"]
            ].round(3).to_dict(orient="records"),
            "safest": safest[
                ["country", "risk_score", "fatalities", "most_likely_attacker", "attacker_confidence", "spillover_risk_increase"]
            ].round(3).to_dict(orient="records"),
        }
    save_json(data_dir / "dashboard" / "risk_rankings.json", rankings)


def build_final_assets(data_dir: str = "data", plot_dir: str = "plots/final", figure_dir: str = "figures") -> str:
    data_path = Path(data_dir)
    final_plot_dir = ensure_dir(Path(plot_dir))

    comparison = latest_model_metrics(data_path)
    if not comparison.empty:
        comparison.to_csv(data_path / "final_model_metrics.csv", index=False)
        plot_model_metrics(comparison, final_plot_dir)

    cls_metrics, matrices = classification_metrics(data_path)
    plot_report_scorecards(data_path, comparison, cls_metrics, final_plot_dir)
    plot_classification(cls_metrics, matrices, final_plot_dir)

    importance = feature_importance(data_path)
    plot_feature_importance(importance, final_plot_dir)

    plot_risk_and_forecasts(data_path, final_plot_dir)
    plot_mdg_and_reality(data_path, final_plot_dir)
    plot_development_analytics(data_path, final_plot_dir)
    build_paper_figures(data_path, figure_dir)
    write_risk_map_html(data_path, final_plot_dir, years=[2026, 2031])
    write_dashboard_rankings(data_path)
    write_plot_gallery(final_plot_dir)
    return str(final_plot_dir)


if __name__ == "__main__":
    output = build_final_assets()
    print(f"Built final submission assets in {output}")
