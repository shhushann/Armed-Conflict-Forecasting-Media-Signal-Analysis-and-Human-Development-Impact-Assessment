from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from war_impact.build_context_features import build_context_features
from war_impact.build_development_features import build_development_features
from war_impact.data_load import load_conflict_data
from war_impact.feature_engineering import build_features


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / 'data'
    plot_dir = project_root / 'plots'

    context_path = data_dir / "context_features.csv"
    if not context_path.exists():
        print("Step 1/10: build context features")
        build_context_features(str(data_dir))
    else:
        print("Step 1/10: context features already present")

    development_path = data_dir / "development_indicators.csv"
    if not development_path.exists():
        print("Step 2/10: build broader development indicators")
        build_development_features(str(data_dir))
    else:
        print("Step 2/10: broader development indicators already present")

    print("Step 3/10: load conflict data")
    load_conflict_data(str(data_dir))

    print("Step 4/10: feature engineering")
    build_features(str(data_dir))

    print("Step 5/10: forecast models")
    from war_impact.forecast_compare import run_forecast_suite

    comparison = run_forecast_suite(str(data_dir))
    print("Forecast comparison:")
    print(comparison)

    print("Step 6/10: forecast future MDG impacts")
    from war_impact.impact_forecast import run_impact_forecast

    run_impact_forecast(str(data_dir))

    print("Step 7/10: impact analysis (counterfactual)")
    from war_impact.impact_analysis import run_impact_analysis

    run_impact_analysis(str(data_dir))

    print("Step 8/10: advanced analytics")
    from war_impact.advanced_analytics import run_advanced_analytics

    analytics_dir = run_advanced_analytics(str(data_dir))
    print("Built analytics outputs in", analytics_dir)

    print("Step 9/10: dashboard data")
    from war_impact.build_dashboard_data import build_dashboard_data

    dashboard_dir = build_dashboard_data(str(data_dir))
    print("Built dashboard data in", dashboard_dir)

    print("Step 10/10: final submission assets")
    from war_impact.final_submission_assets import build_final_assets

    final_plot_dir = build_final_assets(str(data_dir), str(plot_dir / "final"))
    print("Built final submission plots and tables in", final_plot_dir)


if __name__ == '__main__':
    main()
