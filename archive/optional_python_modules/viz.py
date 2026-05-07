from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


def safe_filename(*parts: str) -> str:
    joined = "_".join(str(part) for part in parts if str(part))
    return joined.replace("/", "_").replace(" ", "_")


def run_viz(data_dir: str = "data", output_dir: str = "plots") -> str:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        project_root = Path(data_dir).resolve().parent
        venv_python = project_root / "data" / ".venv" / "bin" / "python"
        message = (
            "Visualization requires a working matplotlib build for the current Python interpreter. "
            f"Current interpreter: {sys.executable}. "
        )
        if venv_python.exists():
            message += (
                f"Use the project virtualenv instead: {venv_python} -m war_impact.main "
                "or activate it first and rerun the pipeline."
            )
        else:
            message += (
                "Reinstall matplotlib in this interpreter, or run the pipeline from a virtualenv "
                "that has an ARM-compatible matplotlib build."
            )
        raise ImportError(message) from exc

    data_path = Path(data_dir)
    plot_path = Path(output_dir)
    plot_path.mkdir(parents=True, exist_ok=True)

    subdirs = {
        "counterfactual": plot_path / "counterfactual",
        "holdout_forecasts": plot_path / "holdout_forecasts",
        "future_conflict": plot_path / "future_conflict",
        "future_mdg_impact": plot_path / "future_mdg_impact",
        "comparisons": plot_path / "comparisons",
        "live_warning": plot_path / "live_warning",
    }
    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)

    counterfactual_path = data_path / "impact_counterfactual.csv"
    summary_path = data_path / "impact_summary_by_indicator.csv"
    if counterfactual_path.exists() and summary_path.exists():
        impact = pd.read_csv(counterfactual_path)
        summary = pd.read_csv(summary_path)
        impact["year"] = pd.to_datetime(impact["year"])

        top_rows = summary.reindex(summary["peak_harm_delta"].abs().sort_values(ascending=False).index).head(8)
        for row in top_rows.itertuples(index=False):
            subset = impact[
                (impact["country"] == row.country)
                & (impact["indicator"] == row.indicator)
            ].sort_values("year")
            if subset.empty:
                continue

            plt.figure(figsize=(10, 5))
            plt.plot(subset["year"], subset["actual"], label="actual")
            plt.plot(subset["year"], subset["counterfactual"], label="counterfactual")
            plt.title(f"{row.country}: {row.indicator_label}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(
                subdirs["counterfactual"] / f"{safe_filename('counterfactual', row.country, row.indicator)}.png"
            )
            plt.close()

    comparison_path = data_path / "forecast_model_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        metric_columns = [column for column in ["MAE", "RMSE", "WAPE", "sMAPE", "MASE"] if column in comparison.columns]
        for metric in metric_columns:
            metric_frame = comparison[["model", metric]].dropna()
            if metric_frame.empty:
                continue
            plt.figure(figsize=(8, 4))
            plt.bar(metric_frame["model"], metric_frame[metric], color=["#365486", "#4f772d", "#9d4edd"][: len(metric_frame)])
            plt.title(f"Forecast Model Comparison: {metric}")
            plt.ylabel(metric)
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(subdirs["comparisons"] / f"{safe_filename('forecast_model_comparison', metric)}.png")
            plt.close()

    for model_name in ("autogluon", "boosting"):
        holdout_path = data_path / f"{model_name}_forecast_results.csv"
        if holdout_path.exists():
            preds = pd.read_csv(holdout_path)
            preds["year"] = pd.to_datetime(preds["year"])
            if "deaths_best" in preds.columns:
                forecast_countries = (
                    preds.groupby("country")["deaths_best"].sum().sort_values(ascending=False).head(5).index.tolist()
                )
            else:
                forecast_countries = preds["country"].drop_duplicates().head(5).tolist()
            for country in forecast_countries:
                subset = preds[preds["country"] == country].sort_values("year")
                if subset.empty:
                    continue
                plt.figure(figsize=(10, 5))
                if "deaths_best" in subset.columns:
                    plt.plot(subset["year"], subset["deaths_best"], label="observed")
                plt.plot(subset["year"], subset["prediction"], label="predicted")
                plt.title(f"{country}: {model_name} holdout forecast")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.tight_layout()
                plt.savefig(
                    subdirs["holdout_forecasts"] / f"{safe_filename(model_name, country, 'holdout_forecast')}.png"
                )
                plt.close()

        future_path = data_path / f"{model_name}_future_forecast.csv"
        if future_path.exists():
            future = pd.read_csv(future_path)
            future["year"] = pd.to_datetime(future["year"])
            if future.empty:
                continue
            first_year = future["year"].dt.year.min()
            top_countries = (
                future[future["year"].dt.year == first_year]
                .sort_values("prediction", ascending=False)
                .head(6)["country"]
                .tolist()
            )
            for country in top_countries:
                subset = future[future["country"] == country].sort_values("year")
                plt.figure(figsize=(10, 5))
                plt.plot(subset["year"], subset["prediction"], marker="o", label="future prediction")
                plt.title(f"{country}: {model_name} future conflict forecast")
                plt.ylabel("Predicted deaths_best")
                plt.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                plt.legend()
                plt.tight_layout()
                plt.savefig(
                    subdirs["future_conflict"] / f"{safe_filename(model_name, country, 'future_conflict')}.png"
                )
                plt.close()

    impact_forecast_detail_path = data_path / "mdg_impact_forecast_detail.csv"
    impact_forecast_summary_path = data_path / "mdg_impact_forecast_summary.csv"
    if impact_forecast_detail_path.exists() and impact_forecast_summary_path.exists():
        detail = pd.read_csv(impact_forecast_detail_path)
        summary = pd.read_csv(impact_forecast_summary_path)
        top_rows = summary.reindex(summary["cumulative_harm_delta"].abs().sort_values(ascending=False).index).head(8)
        for row in top_rows.itertuples(index=False):
            subset = detail[
                (detail["country"] == row.country)
                & (detail["indicator"] == row.indicator)
            ].sort_values("year")
            if subset.empty:
                continue
            plt.figure(figsize=(10, 5))
            plt.plot(subset["year"], subset["war_forecast_value"], marker="o", label="war forecast")
            plt.plot(subset["year"], subset["no_war_value"], marker="o", label="no-war scenario")
            plt.title(f"{row.country}: {row.indicator_label} future impact")
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                subdirs["future_mdg_impact"] / f"{safe_filename('future_impact', row.country, row.indicator)}.png"
            )
            plt.close()

        top_goal_rows = (
            pd.read_csv(data_path / "mdg_impact_forecast_country_summary.csv")
            .sort_values("cumulative_harm_delta_mean", ascending=False)
            .head(15)
        )
        plt.figure(figsize=(12, 6))
        labels = [
            f"{row.country} | {row.goal_short_name}"
            for row in top_goal_rows.itertuples(index=False)
        ]
        plt.barh(labels[::-1], top_goal_rows["cumulative_harm_delta_mean"].iloc[::-1], color="#9d4edd")
        plt.title("Top Forecasted Cumulative MDG Harm")
        plt.xlabel("Cumulative harm delta mean")
        plt.tight_layout()
        plt.savefig(subdirs["future_mdg_impact"] / "top_cumulative_mdg_harm.png")
        plt.close()

    live_warning_path = data_path / "live_warning_risk_snapshot.csv"
    if live_warning_path.exists():
        live = pd.read_csv(live_warning_path).head(20)
        plt.figure(figsize=(12, 7))
        plt.barh(live["country"].iloc[::-1], live["live_warning_risk_score"].iloc[::-1], color="#d62828")
        plt.title("Top Live Warning Risk Scores")
        plt.xlabel("Risk score")
        plt.tight_layout()
        plt.savefig(subdirs["live_warning"] / "top_live_warning_risk.png")
        plt.close()

    return str(plot_path)


if __name__ == "__main__":
    print("Running visualization")
    output = run_viz()
    print("Plots saved in", output)
