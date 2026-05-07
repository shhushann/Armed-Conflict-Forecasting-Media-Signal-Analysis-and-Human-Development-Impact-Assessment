from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
import io
from pathlib import Path
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict

import pandas as pd

from war_impact.build_gdelt_features import GDELT_COUNTRY_ALIASES, ROOT_CODE_FEATURES
from war_impact.data_load import normalize_country_name


EARLIEST_AVAILABLE_DATE = date(2013, 6, 1)

GDELT_DAILY_EVENT_COLUMNS = [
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
    "Actor1Geo_Lat",
    "Actor1Geo_Long",
    "Actor1Geo_FeatureID",
    "Actor2Geo_Type",
    "Actor2Geo_FullName",
    "Actor2Geo_CountryCode",
    "Actor2Geo_ADM1Code",
    "Actor2Geo_Lat",
    "Actor2Geo_Long",
    "Actor2Geo_FeatureID",
    "ActionGeo_Type",
    "ActionGeo_FullName",
    "ActionGeo_CountryCode",
    "ActionGeo_ADM1Code",
    "ActionGeo_Lat",
    "ActionGeo_Long",
    "ActionGeo_FeatureID",
    "DATEADDED",
    "SOURCEURL",
]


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


def date_range(start: date, end: date) -> list[date]:
    values: list[date] = []
    current = start
    while current <= end:
        values.append(current)
        current += timedelta(days=1)
    return values


def daily_export_url(day: date) -> str:
    return f"http://data.gdeltproject.org/events/{day.strftime('%Y%m%d')}.export.CSV.zip"


def extract_country(full_name: str, panel_countries: set[str]) -> str | None:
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


def download_day_rows(day: date, panel_countries: set[str]) -> tuple[list[dict], dict[str, int | str]]:
    url = daily_export_url(day)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            blob = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return [], {
                "file_date": day.isoformat(),
                "export_url": url,
                "downloaded_rows": 0,
                "kept_rows": 0,
                "unmatched_rows": 0,
                "status": "missing",
            }
        raise

    zip_file = zipfile.ZipFile(io.BytesIO(blob))
    member_name = zip_file.namelist()[0]
    lines = zip_file.read(member_name).decode("utf-8", errors="replace").splitlines()

    rows: list[dict] = []
    unmatched_rows = 0
    for fields in csv.reader(lines, delimiter="\t"):
        if len(fields) != len(GDELT_DAILY_EVENT_COLUMNS):
            continue

        row = dict(zip(GDELT_DAILY_EVENT_COLUMNS, fields))
        country = extract_country(row["ActionGeo_FullName"], panel_countries)
        if country is None:
            unmatched_rows += 1
            continue

        try:
            file_year = int(row["DATEADDED"][:4])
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
                "year": file_year,
                "file_date": day.isoformat(),
                "event_root_code": row["EventRootCode"].zfill(2),
                "quad_class": quad_class,
                "goldstein_scale": goldstein,
                "num_mentions": mentions,
                "num_sources": sources,
                "num_articles": articles,
                "avg_tone": avg_tone,
            }
        )

    return rows, {
        "file_date": day.isoformat(),
        "export_url": url,
        "downloaded_rows": len(lines),
        "kept_rows": len(rows),
        "unmatched_rows": unmatched_rows,
        "status": "ok",
    }


def init_annual_record() -> dict:
    record = {
        "file_dates": set(),
        "event_root_codes": set(),
        "gdelt_event_count": 0,
        "gdelt_conflict_event_count": 0,
        "gdelt_verbal_conflict_count": 0,
        "gdelt_material_conflict_count": 0,
        "gdelt_verbal_cooperation_count": 0,
        "gdelt_material_cooperation_count": 0,
        "gdelt_negative_tone_event_count": 0,
        "gdelt_avg_tone_sum": 0.0,
        "gdelt_avg_tone_min": None,
        "gdelt_goldstein_sum": 0.0,
        "gdelt_goldstein_min": None,
        "gdelt_mentions_sum": 0,
        "gdelt_sources_sum": 0,
        "gdelt_articles_sum": 0,
    }
    for column_name in ROOT_CODE_FEATURES.values():
        record[column_name] = 0
    return record


def update_annual_store(store: dict[tuple[str, int], dict], rows: list[dict]) -> None:
    for row in rows:
        key = (row["country"], row["year"])
        record = store[key]
        record["file_dates"].add(row["file_date"])
        record["event_root_codes"].add(row["event_root_code"])
        record["gdelt_event_count"] += 1
        record["gdelt_mentions_sum"] += row["num_mentions"]
        record["gdelt_sources_sum"] += row["num_sources"]
        record["gdelt_articles_sum"] += row["num_articles"]
        record["gdelt_avg_tone_sum"] += row["avg_tone"]
        record["gdelt_goldstein_sum"] += row["goldstein_scale"]

        if record["gdelt_avg_tone_min"] is None or row["avg_tone"] < record["gdelt_avg_tone_min"]:
            record["gdelt_avg_tone_min"] = row["avg_tone"]
        if record["gdelt_goldstein_min"] is None or row["goldstein_scale"] < record["gdelt_goldstein_min"]:
            record["gdelt_goldstein_min"] = row["goldstein_scale"]

        quad_class = row["quad_class"]
        if quad_class in {3, 4}:
            record["gdelt_conflict_event_count"] += 1
        if quad_class == 3:
            record["gdelt_verbal_conflict_count"] += 1
        elif quad_class == 4:
            record["gdelt_material_conflict_count"] += 1
        elif quad_class == 1:
            record["gdelt_verbal_cooperation_count"] += 1
        elif quad_class == 2:
            record["gdelt_material_cooperation_count"] += 1

        if row["avg_tone"] < 0:
            record["gdelt_negative_tone_event_count"] += 1

        root_feature = ROOT_CODE_FEATURES.get(row["event_root_code"])
        if root_feature is not None:
            record[root_feature] += 1


def annual_store_to_frame(store: dict[tuple[str, int], dict]) -> pd.DataFrame:
    records: list[dict] = []
    for (country, year), values in store.items():
        event_count = values["gdelt_event_count"]
        if event_count == 0:
            continue

        record = {
            "country": country,
            "year": year,
            "gdelt_coverage_days": len(values["file_dates"]),
            "gdelt_event_count": event_count,
            "gdelt_conflict_event_count": values["gdelt_conflict_event_count"],
            "gdelt_verbal_conflict_count": values["gdelt_verbal_conflict_count"],
            "gdelt_material_conflict_count": values["gdelt_material_conflict_count"],
            "gdelt_verbal_cooperation_count": values["gdelt_verbal_cooperation_count"],
            "gdelt_material_cooperation_count": values["gdelt_material_cooperation_count"],
            "gdelt_negative_tone_event_count": values["gdelt_negative_tone_event_count"],
            "gdelt_avg_tone_mean": values["gdelt_avg_tone_sum"] / event_count,
            "gdelt_avg_tone_min": values["gdelt_avg_tone_min"],
            "gdelt_goldstein_mean": values["gdelt_goldstein_sum"] / event_count,
            "gdelt_goldstein_min": values["gdelt_goldstein_min"],
            "gdelt_mentions_sum": values["gdelt_mentions_sum"],
            "gdelt_sources_sum": values["gdelt_sources_sum"],
            "gdelt_articles_sum": values["gdelt_articles_sum"],
            "gdelt_unique_event_root_count": len(values["event_root_codes"]),
            "gdelt_year_feature_available": 1,
        }
        for column_name in ROOT_CODE_FEATURES.values():
            record[column_name] = values[column_name]
        records.append(record)

    if not records:
        return pd.DataFrame()

    annual = pd.DataFrame.from_records(records)
    metric_columns = [column for column in annual.columns if column not in {"country", "year"}]
    annual[metric_columns] = annual[metric_columns].fillna(0)
    return annual.sort_values(["country", "year"]).reset_index(drop=True)


def build_gdelt_annual_features(
    data_dir: str = "data",
    start_date_text: str = "2024-01-01",
    end_date_text: str = "2024-12-31",
    write_raw: bool = False,
    output_prefix: str = "gdelt_country_year",
) -> dict[str, str]:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    start_day = datetime.strptime(start_date_text, "%Y-%m-%d").date()
    end_day = datetime.strptime(end_date_text, "%Y-%m-%d").date()
    if end_day < start_day:
        raise ValueError("end_date must be greater than or equal to start_date")
    if start_day < EARLIEST_AVAILABLE_DATE:
        raise ValueError(
            f"GDELT daily event exports are only available from {EARLIEST_AVAILABLE_DATE.isoformat()} onward "
            "through this builder."
        )

    panel_countries = load_panel_countries(data_path)
    annual_store: dict[tuple[str, int], dict] = defaultdict(init_annual_record)
    download_log: list[dict] = []
    raw_path = data_path / f"{output_prefix}_raw.csv"
    raw_writer = None
    raw_handle = None
    if write_raw:
        raw_handle = raw_path.open("w", newline="")
        raw_writer = csv.DictWriter(
            raw_handle,
            fieldnames=[
                "country",
                "year",
                "file_date",
                "event_root_code",
                "quad_class",
                "goldstein_scale",
                "num_mentions",
                "num_sources",
                "num_articles",
                "avg_tone",
            ],
        )
        raw_writer.writeheader()

    try:
        all_days = date_range(start_day, end_day)
        total_days = len(all_days)
        for index, day in enumerate(all_days, start=1):
            rows, stats = download_day_rows(day, panel_countries)
            download_log.append(stats)
            if rows:
                update_annual_store(annual_store, rows)
                if raw_writer is not None:
                    raw_writer.writerows(rows)
            if index == 1 or index == total_days or index % 30 == 0:
                print(
                    f"Processed {index}/{total_days} daily GDELT files through {day.isoformat()}",
                    flush=True,
                )
    finally:
        if raw_handle is not None:
            raw_handle.close()

    annual_df = annual_store_to_frame(annual_store)
    if annual_df.empty:
        raise ValueError("No historical GDELT rows were collected for the requested date range")

    log_df = pd.DataFrame(download_log)

    annual_path = data_path / f"{output_prefix}_features.csv"
    log_path = data_path / f"{output_prefix}_download_log.csv"

    annual_df.to_csv(annual_path, index=False)
    log_df.to_csv(log_path, index=False)

    outputs = {
        "annual": str(annual_path),
        "download_log": str(log_path),
    }
    if write_raw:
        outputs["raw"] = str(raw_path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build annual GDELT country-year features for the war-impact project.")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Project data directory where output CSV files should be written.",
    )
    parser.add_argument(
        "--start-date",
        default="2024-01-01",
        help="Start date in YYYY-MM-DD format. Earliest supported date is 2013-06-01.",
    )
    parser.add_argument(
        "--end-date",
        default="2024-12-31",
        help="End date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--write-raw",
        action="store_true",
        help="Also write the intermediate raw country-event rows. Leave off for large date ranges.",
    )
    parser.add_argument(
        "--output-prefix",
        default="gdelt_country_year",
        help="Output file prefix inside the data directory. Default writes gdelt_country_year_features.csv.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outputs = build_gdelt_annual_features(
        data_dir=args.data_dir,
        start_date_text=args.start_date,
        end_date_text=args.end_date,
        write_raw=args.write_raw,
        output_prefix=args.output_prefix,
    )
    print("Built GDELT annual feature files:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
