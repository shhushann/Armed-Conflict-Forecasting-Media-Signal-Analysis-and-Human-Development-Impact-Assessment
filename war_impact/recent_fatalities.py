from __future__ import annotations

from pathlib import Path

import pandas as pd

from war_impact.data_load import normalize_country_name


RECENT_FATALITY_COLUMNS = [
    "country",
    "year",
    "event_type",
    "deaths",
    "casualties",
    "source_name",
    "source_url",
    "source_date",
    "confidence",
    "notes",
]


def load_recent_fatality_records(data_dir: str | Path = "data") -> pd.DataFrame:
    path = Path(data_dir) / "recent_conflict_fatalities.csv"
    if not path.exists():
        return pd.DataFrame(columns=RECENT_FATALITY_COLUMNS)

    records = pd.read_csv(path)
    for column in RECENT_FATALITY_COLUMNS:
        if column not in records.columns:
            records[column] = ""

    records = records[RECENT_FATALITY_COLUMNS].copy()
    records["country"] = records["country"].fillna("").map(normalize_country_name)
    records["year"] = pd.to_numeric(records["year"], errors="coerce")
    records["deaths"] = pd.to_numeric(records["deaths"], errors="coerce").fillna(0.0)
    records["casualties"] = pd.to_numeric(records["casualties"], errors="coerce").fillna(0.0)
    records = records.dropna(subset=["year"])
    records["year"] = records["year"].astype(int)
    records = records[(records["country"] != "") & ((records["deaths"] > 0) | (records["casualties"] > 0))]
    return records.reset_index(drop=True)


def aggregate_recent_fatalities(data_dir: str | Path = "data") -> tuple[dict[tuple[str, int], dict], pd.DataFrame]:
    records = load_recent_fatality_records(data_dir)
    if records.empty:
        return {}, records

    def unique_join(values: pd.Series) -> str:
        cleaned = [str(value).strip() for value in values if str(value).strip() and str(value).strip().lower() != "nan"]
        return "; ".join(dict.fromkeys(cleaned))

    grouped = (
        records.groupby(["country", "year"], as_index=False)
        .agg(
            reported_fatalities=("deaths", "sum"),
            reported_casualties=("casualties", "sum"),
            event_types=("event_type", unique_join),
            source_names=("source_name", unique_join),
            source_urls=("source_url", unique_join),
            source_dates=("source_date", unique_join),
            confidence=("confidence", unique_join),
            notes=("notes", unique_join),
        )
    )

    overlays: dict[tuple[str, int], dict] = {}
    for row in grouped.itertuples(index=False):
        overlays[(str(row.country), int(row.year))] = {
            "reported_fatalities": float(row.reported_fatalities),
            "reported_casualties": float(row.reported_casualties),
            "event_types": str(row.event_types),
            "source_names": str(row.source_names),
            "source_urls": str(row.source_urls),
            "source_dates": str(row.source_dates),
            "confidence": str(row.confidence),
            "notes": str(row.notes),
        }
    return overlays, records
