from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import ssl
import urllib.error
import urllib.request
import zipfile

import pandas as pd

from war_impact.data_load import normalize_country_name


GDELT_EVENT_COLUMNS = [
    "GLOBALEVENTID",
    "SQLDATE",
    "MonthYear",
    "Year",
    "FractionDate",
    "Actor1Code",
    "Actor1Name",
    "Actor1CountryCode",
    "Actor1KnownGroupCode",
    "Actor1EthnicCode",
    "Actor1Religion1Code",
    "Actor1Religion2Code",
    "Actor1Type1Code",
    "Actor1Type2Code",
    "Actor1Type3Code",
    "Actor2Code",
    "Actor2Name",
    "Actor2CountryCode",
    "Actor2KnownGroupCode",
    "Actor2EthnicCode",
    "Actor2Religion1Code",
    "Actor2Religion2Code",
    "Actor2Type1Code",
    "Actor2Type2Code",
    "Actor2Type3Code",
    "IsRootEvent",
    "EventCode",
    "EventBaseCode",
    "EventRootCode",
    "QuadClass",
    "GoldsteinScale",
    "NumMentions",
    "NumSources",
    "NumArticles",
    "AvgTone",
    "Actor1Geo_Type",
    "Actor1Geo_FullName",
    "Actor1Geo_CountryCode",
    "Actor1Geo_ADM1Code",
    "Actor1Geo_ADM2Code",
    "Actor1Geo_Lat",
    "Actor1Geo_Long",
    "Actor1Geo_FeatureID",
    "Actor2Geo_Type",
    "Actor2Geo_FullName",
    "Actor2Geo_CountryCode",
    "Actor2Geo_ADM1Code",
    "Actor2Geo_ADM2Code",
    "Actor2Geo_Lat",
    "Actor2Geo_Long",
    "Actor2Geo_FeatureID",
    "ActionGeo_Type",
    "ActionGeo_FullName",
    "ActionGeo_CountryCode",
    "ActionGeo_ADM1Code",
    "ActionGeo_ADM2Code",
    "ActionGeo_Lat",
    "ActionGeo_Long",
    "ActionGeo_FeatureID",
    "DATEADDED",
    "SOURCEURL",
]


GDELT_COUNTRY_ALIASES = {
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Brunei Darussalam": "Brunei",
    "Cape Verde": "Cabo Verde",
    "Czechia": "Czech Republic",
    "Democratic Republic of the Congo": "DR Congo (Zaire)",
    "Ivory Coast": "Cote d'Ivoire",
    "Myanmar": "Myanmar (Burma)",
    "Republic of the Congo": "Congo",
    "Russia": "Russia (Soviet Union)",
    "South Korea": "South Korea",
    "Syria": "Syria",
    "The Gambia": "Gambia",
    "Turkey": "Turkey",
    "United Kingdom": "United Kingdom",
    "United States": "United States of America",
}


ROOT_CODE_FEATURES = {
    "07": "gdelt_aid_count",
    "08": "gdelt_negotiation_count",
    "14": "gdelt_protest_count",
    "15": "gdelt_force_posture_count",
    "16": "gdelt_sanctions_count",
    "17": "gdelt_coercion_count",
    "18": "gdelt_assault_count",
    "19": "gdelt_fight_count",
    "20": "gdelt_mass_violence_count",
}


@dataclass(frozen=True)
class GDELTBatch:
    timestamp: datetime
    export_url: str


def fetch_text(url: str, timeout: int = 60) -> str:
    context = ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=context, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def load_panel_countries(data_dir: Path) -> set[str]:
    unified_path = data_dir / "conflict_unified.csv"
    if unified_path.exists():
        df = pd.read_csv(unified_path, usecols=["country"])
        return set(df["country"].dropna().astype(str).str.strip())

    organized_path = data_dir / "organizedviolencecy_v25_1.csv"
    if not organized_path.exists():
        raise FileNotFoundError(
            "Need data/conflict_unified.csv or data/organizedviolencecy_v25_1.csv "
            "to map GDELT locations onto the project country panel."
        )

    df = pd.read_csv(organized_path, usecols=["country_cy"], low_memory=False)
    return set(df["country_cy"].dropna().astype(str).str.strip())


def parse_lastupdate(lastupdate_text: str) -> GDELTBatch:
    lines = [line.strip() for line in lastupdate_text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("GDELT lastupdate.txt did not contain any lines")

    export_line = lines[0]
    export_url = export_line.split()[-1]
    timestamp_text = Path(export_url).name.split(".")[0]
    timestamp = datetime.strptime(timestamp_text, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return GDELTBatch(timestamp=timestamp, export_url=export_url)


def iter_recent_export_urls(latest: GDELTBatch, hours_back: int) -> list[GDELTBatch]:
    steps = max(1, int(hours_back * 60 / 15))
    batches: list[GDELTBatch] = []
    current = latest.timestamp
    for _ in range(steps):
        timestamp_text = current.strftime("%Y%m%d%H%M%S")
        export_url = f"http://data.gdeltproject.org/gdeltv2/{timestamp_text}.export.CSV.zip"
        batches.append(GDELTBatch(timestamp=current, export_url=export_url))
        current -= timedelta(minutes=15)
    batches.reverse()
    return batches


def extract_country_from_action_geo(full_name: str, panel_countries: set[str]) -> str | None:
    text = str(full_name).strip()
    if not text:
        return None

    candidates = [text]
    if "," in text:
        candidates.append(text.split(",")[-1].strip())

    for candidate in candidates:
        if not candidate:
            continue
        candidate = normalize_country_name(candidate)
        candidate = GDELT_COUNTRY_ALIASES.get(candidate, candidate)
        if candidate in panel_countries:
            return candidate

    return None


def download_export_rows(batch: GDELTBatch, panel_countries: set[str]) -> tuple[list[dict], dict[str, int]]:
    try:
        with urllib.request.urlopen(batch.export_url, timeout=60) as response:
            blob = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return [], {"downloaded_rows": 0, "kept_rows": 0, "unmatched_rows": 0}
        raise

    zip_file = zipfile.ZipFile(io.BytesIO(blob))
    member_name = zip_file.namelist()[0]
    lines = zip_file.read(member_name).decode("utf-8", errors="replace").splitlines()

    rows: list[dict] = []
    unmatched_rows = 0
    for fields in csv.reader(lines, delimiter="\t"):
        if len(fields) != len(GDELT_EVENT_COLUMNS):
            continue

        row = dict(zip(GDELT_EVENT_COLUMNS, fields))
        country = extract_country_from_action_geo(row["ActionGeo_FullName"], panel_countries)
        if country is None:
            unmatched_rows += 1
            continue

        try:
            dateadded = datetime.strptime(row["DATEADDED"], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            event_date = datetime.strptime(row["SQLDATE"], "%Y%m%d").date()
            quad_class = int(row["QuadClass"]) if row["QuadClass"] else 0
            goldstein = float(row["GoldsteinScale"]) if row["GoldsteinScale"] else 0.0
            mentions = int(row["NumMentions"]) if row["NumMentions"] else 0
            sources = int(row["NumSources"]) if row["NumSources"] else 0
            articles = int(row["NumArticles"]) if row["NumArticles"] else 0
            avg_tone = float(row["AvgTone"]) if row["AvgTone"] else 0.0
        except ValueError:
            continue

        rows.append(
            {
                "country": country,
                "batch_timestamp": batch.timestamp.isoformat(),
                "dateadded": dateadded.isoformat(),
                "event_date": event_date.isoformat(),
                "action_geo_country_code": row["ActionGeo_CountryCode"],
                "action_geo_full_name": row["ActionGeo_FullName"],
                "actor1_country_code": row["Actor1CountryCode"],
                "actor2_country_code": row["Actor2CountryCode"],
                "event_root_code": row["EventRootCode"].zfill(2),
                "quad_class": quad_class,
                "goldstein_scale": goldstein,
                "num_mentions": mentions,
                "num_sources": sources,
                "num_articles": articles,
                "avg_tone": avg_tone,
                "source_url": row["SOURCEURL"],
            }
        )

    return rows, {
        "downloaded_rows": len(lines),
        "kept_rows": len(rows),
        "unmatched_rows": unmatched_rows,
    }


def build_daily_features(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return raw

    daily = raw.copy()
    daily["date"] = pd.to_datetime(daily["dateadded"]).dt.date.astype(str)
    daily["is_negative_tone"] = (daily["avg_tone"] < 0).astype(int)
    daily["is_conflict_quad"] = daily["quad_class"].isin([3, 4]).astype(int)
    daily["is_verbal_conflict"] = (daily["quad_class"] == 3).astype(int)
    daily["is_material_conflict"] = (daily["quad_class"] == 4).astype(int)
    daily["is_verbal_cooperation"] = (daily["quad_class"] == 1).astype(int)
    daily["is_material_cooperation"] = (daily["quad_class"] == 2).astype(int)

    grouped = (
        daily.groupby(["country", "date"], as_index=False)
        .agg(
            gdelt_event_count=("event_root_code", "size"),
            gdelt_conflict_event_count=("is_conflict_quad", "sum"),
            gdelt_verbal_conflict_count=("is_verbal_conflict", "sum"),
            gdelt_material_conflict_count=("is_material_conflict", "sum"),
            gdelt_verbal_cooperation_count=("is_verbal_cooperation", "sum"),
            gdelt_material_cooperation_count=("is_material_cooperation", "sum"),
            gdelt_negative_tone_event_count=("is_negative_tone", "sum"),
            gdelt_avg_tone_mean=("avg_tone", "mean"),
            gdelt_avg_tone_min=("avg_tone", "min"),
            gdelt_goldstein_mean=("goldstein_scale", "mean"),
            gdelt_goldstein_min=("goldstein_scale", "min"),
            gdelt_mentions_sum=("num_mentions", "sum"),
            gdelt_sources_sum=("num_sources", "sum"),
            gdelt_articles_sum=("num_articles", "sum"),
            gdelt_unique_event_root_count=("event_root_code", "nunique"),
        )
    )

    for root_code, column_name in ROOT_CODE_FEATURES.items():
        counts = (
            daily.assign(match=(daily["event_root_code"] == root_code).astype(int))
            .groupby(["country", "date"], as_index=False)
            .agg(**{column_name: ("match", "sum")})
        )
        grouped = grouped.merge(counts, how="left", on=["country", "date"])

    metric_columns = [column for column in grouped.columns if column not in {"country", "date"}]
    grouped[metric_columns] = grouped[metric_columns].fillna(0)
    return grouped.sort_values(["country", "date"]).reset_index(drop=True)


def build_recent_snapshot(daily: pd.DataFrame, hours_back: int) -> pd.DataFrame:
    if daily.empty:
        return daily

    snapshot = (
        daily.groupby("country", as_index=False)
        .agg(
            gdelt_days_covered=("date", "nunique"),
            gdelt_event_count=("gdelt_event_count", "sum"),
            gdelt_conflict_event_count=("gdelt_conflict_event_count", "sum"),
            gdelt_verbal_conflict_count=("gdelt_verbal_conflict_count", "sum"),
            gdelt_material_conflict_count=("gdelt_material_conflict_count", "sum"),
            gdelt_verbal_cooperation_count=("gdelt_verbal_cooperation_count", "sum"),
            gdelt_material_cooperation_count=("gdelt_material_cooperation_count", "sum"),
            gdelt_negative_tone_event_count=("gdelt_negative_tone_event_count", "sum"),
            gdelt_avg_tone_mean=("gdelt_avg_tone_mean", "mean"),
            gdelt_avg_tone_min=("gdelt_avg_tone_min", "min"),
            gdelt_goldstein_mean=("gdelt_goldstein_mean", "mean"),
            gdelt_goldstein_min=("gdelt_goldstein_min", "min"),
            gdelt_mentions_sum=("gdelt_mentions_sum", "sum"),
            gdelt_sources_sum=("gdelt_sources_sum", "sum"),
            gdelt_articles_sum=("gdelt_articles_sum", "sum"),
            gdelt_unique_event_root_count=("gdelt_unique_event_root_count", "sum"),
            gdelt_aid_count=("gdelt_aid_count", "sum"),
            gdelt_negotiation_count=("gdelt_negotiation_count", "sum"),
            gdelt_protest_count=("gdelt_protest_count", "sum"),
            gdelt_force_posture_count=("gdelt_force_posture_count", "sum"),
            gdelt_sanctions_count=("gdelt_sanctions_count", "sum"),
            gdelt_coercion_count=("gdelt_coercion_count", "sum"),
            gdelt_assault_count=("gdelt_assault_count", "sum"),
            gdelt_fight_count=("gdelt_fight_count", "sum"),
            gdelt_mass_violence_count=("gdelt_mass_violence_count", "sum"),
        )
        .sort_values("gdelt_conflict_event_count", ascending=False)
        .reset_index(drop=True)
    )
    snapshot["gdelt_window_hours"] = hours_back
    return snapshot


def build_monthly_features(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty:
        return daily

    monthly = daily.copy()
    monthly["month"] = pd.to_datetime(monthly["date"]).dt.to_period("M").astype(str)
    metric_columns = [column for column in daily.columns if column not in {"country", "date"}]
    aggregations = {
        column: ("mean" if column.endswith("_mean") or column.endswith("_min") else "sum")
        for column in metric_columns
    }
    month_df = monthly.groupby(["country", "month"], as_index=False).agg(aggregations)
    return month_df.sort_values(["country", "month"]).reset_index(drop=True)


def build_gdelt_features(data_dir: str = "data", hours_back: int = 24) -> dict[str, str]:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    panel_countries = load_panel_countries(data_path)
    latest = parse_lastupdate(fetch_text("https://data.gdeltproject.org/gdeltv2/lastupdate.txt"))
    batches = iter_recent_export_urls(latest, hours_back=hours_back)

    raw_rows: list[dict] = []
    batch_stats: list[dict] = []
    for batch in batches:
        rows, stats = download_export_rows(batch, panel_countries)
        batch_stats.append(
            {
                "batch_timestamp": batch.timestamp.isoformat(),
                "export_url": batch.export_url,
                **stats,
            }
        )
        raw_rows.extend(rows)

    raw_df = pd.DataFrame(raw_rows)
    if raw_df.empty:
        raise ValueError("No GDELT rows were collected for the requested window")

    raw_df = raw_df.sort_values(["country", "dateadded", "source_url"]).reset_index(drop=True)
    daily_df = build_daily_features(raw_df)
    snapshot_df = build_recent_snapshot(daily_df, hours_back=hours_back)
    monthly_df = build_monthly_features(daily_df)
    batch_df = pd.DataFrame(batch_stats)

    raw_path = data_path / "gdelt_recent_events_raw.csv"
    daily_path = data_path / "gdelt_country_day_features.csv"
    snapshot_path = data_path / "gdelt_country_recent_snapshot.csv"
    monthly_path = data_path / "gdelt_country_month_features.csv"
    batch_path = data_path / "gdelt_download_log.csv"

    raw_df.to_csv(raw_path, index=False)
    daily_df.to_csv(daily_path, index=False)
    snapshot_df.to_csv(snapshot_path, index=False)
    monthly_df.to_csv(monthly_path, index=False)
    batch_df.to_csv(batch_path, index=False)

    return {
        "raw": str(raw_path),
        "daily": str(daily_path),
        "snapshot": str(snapshot_path),
        "monthly": str(monthly_path),
        "download_log": str(batch_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build recent GDELT event features for the war-impact project.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Project data directory where output CSV files should be written.",
    )
    parser.add_argument(
        "--hours-back",
        type=int,
        default=24,
        help="How many recent hours of 15-minute GDELT export files to collect.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outputs = build_gdelt_features(data_dir=args.data_dir, hours_back=args.hours_back)
    print("Built GDELT feature files:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
