from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from war_impact.weekly_refresh import run_weekly_refresh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh recent GDELT events, live warning outputs, and dashboard JSON.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    parser.add_argument("--hours-back", type=int, default=24 * 7, help="Rolling lookback window for recent-event refresh.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    status = run_weekly_refresh(data_dir=args.data_dir, hours_back=args.hours_back)
    print(json.dumps(status, indent=2))
