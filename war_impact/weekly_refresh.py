from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import shutil

from war_impact.build_dashboard_data import build_dashboard_data
from war_impact.build_gdelt_features import build_gdelt_features
from war_impact.live_warning_model import build_live_warning_snapshot


def archive_outputs(outputs: dict[str, str], archive_dir: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path_text in outputs.values():
        path = Path(path_text)
        if path.exists():
            destination = archive_dir / path.name
            if path.is_dir():
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.copytree(path, destination)
            else:
                shutil.copy2(path, destination)


def run_weekly_refresh(data_dir: str = "data", hours_back: int = 24 * 7) -> dict[str, object]:
    data_path = Path(data_dir)
    run_started = datetime.now(timezone.utc)
    window_start = run_started - timedelta(hours=hours_back)
    outputs = build_gdelt_features(data_dir=data_dir, hours_back=hours_back)
    outputs["live_warning"] = build_live_warning_snapshot(data_dir=data_dir)
    outputs["dashboard_data"] = build_dashboard_data(data_dir=data_dir)

    snapshot_date = date.today().isoformat()
    archive_dir = data_path.parent / "archive" / "generated_artifacts" / "data_snapshots" / "weekly_gdelt_snapshots" / snapshot_date
    archive_outputs(outputs, archive_dir)

    status = {
        "run_date": snapshot_date,
        "run_started_utc": run_started.isoformat(),
        "window_start_utc": window_start.isoformat(),
        "window_end_utc": run_started.isoformat(),
        "hours_back": hours_back,
        "archive_dir": str(archive_dir),
        "outputs": outputs,
        "notes": [
            "Recent event files are rebuilt from the selected rolling time window.",
            "Dashboard JSON is rebuilt so frontend news and live-warning views do not remain stale after the refresh.",
        ],
    }
    with (data_path / "weekly_refresh_status.json").open("w") as handle:
        json.dump(status, handle, indent=2)
    return status


if __name__ == "__main__":
    status = run_weekly_refresh()
    print(json.dumps(status, indent=2))
