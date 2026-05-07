from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import ssl
import urllib.parse
import urllib.request

import pandas as pd

from war_impact.build_context_features import build_panel_iso_lookup, load_panel_countries, world_bank_country_lookup
from war_impact.build_mdg_proxies import load_panel_template
from war_impact.data_load import END_YEAR, START_YEAR, normalize_country_name
from war_impact.development_schema import DEVELOPMENT_INDICATORS, development_indicator_columns


WORLD_BANK_API = "https://api.worldbank.org/v2"
UNDP_COMPOSITE_INDICES_URL = (
    "https://hdr.undp.org/sites/default/files/2025_HDR/"
    "HDR25_Composite_indices_complete_time_series.csv"
)

WORLD_BANK_DEVELOPMENT_INDICATORS = {
    "dev_gdp_per_capita_usd": "NY.GDP.PCAP.CD",
    "dev_gdp_per_capita_growth_pct": "NY.GDP.PCAP.KD.ZG",
    "dev_unemployment_total_pct": "SL.UEM.TOTL.ZS",
    "dev_gini_index": "SI.POV.GINI",
}

UNDP_PREFIX_TO_COLUMN = {
    "hdi": "dev_hdi",
    "ihdi": "dev_inequality_adjusted_hdi",
    "loss": "dev_hdi_loss_pct",
    "le": "dev_life_expectancy_years",
    "eys": "dev_expected_years_schooling",
    "mys": "dev_mean_years_schooling",
    "gnipc": "dev_gni_per_capita_ppp",
    "gii": "dev_gender_inequality_index",
    "coef_ineq": "dev_inequality_coefficient",
}


def fetch_json(url: str) -> object:
    context = ssl._create_unverified_context()
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120, context=context) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def fetch_bytes(url: str) -> bytes:
    context = ssl._create_unverified_context()
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300, context=context) as response:
        return response.read()


def ensure_iso_lookup(data_dir: Path) -> pd.DataFrame:
    lookup_path = data_dir / "country_iso_lookup.csv"
    if lookup_path.exists():
        lookup = pd.read_csv(lookup_path)
        required = {"country", "iso3_code"}
        missing = required - set(lookup.columns)
        if missing:
            raise ValueError(f"country_iso_lookup.csv missing columns: {sorted(missing)}")
        lookup["country"] = lookup["country"].astype(str).map(normalize_country_name)
        return lookup.drop_duplicates(subset=["country"]).reset_index(drop=True)

    panel_countries = load_panel_countries(data_dir)
    wb_lookup = world_bank_country_lookup()
    lookup = build_panel_iso_lookup(panel_countries, wb_lookup)
    lookup.to_csv(lookup_path, index=False)
    return lookup


def fetch_world_bank_country_classifications() -> pd.DataFrame:
    url = f"{WORLD_BANK_API}/country/all?format=json&per_page=400"
    payload = fetch_json(url)
    rows = payload[1]
    records: list[dict[str, str]] = []
    for row in rows:
        region = str((row.get("region") or {}).get("value", "")).strip()
        if not region or region == "Aggregates":
            continue
        income_level = str((row.get("incomeLevel") or {}).get("value", "")).strip()
        records.append(
            {
                "iso3_code": str(row.get("id", "")).strip(),
                "wb_country_name": str(row.get("name", "")).strip(),
                "wb_region_name": region,
                "wb_income_group_name": income_level,
                "wb_income_group_code": str((row.get("incomeLevel") or {}).get("id", "")).strip(),
            }
        )
    return pd.DataFrame(records).drop_duplicates(subset=["iso3_code"])


def fetch_world_bank_indicator(code: str, start_year: int, end_year: int) -> pd.DataFrame:
    base_url = (
        f"{WORLD_BANK_API}/country/all/indicator/{urllib.parse.quote(code)}"
        "?format=json&per_page=20000"
    )
    payload = fetch_json(base_url)
    metadata = payload[0]
    rows = payload[1] or []
    for page in range(2, int(metadata["pages"]) + 1):
        page_rows = fetch_json(f"{base_url}&page={page}")[1] or []
        rows.extend(page_rows)

    records: list[dict[str, object]] = []
    for row in rows:
        iso3 = str(row.get("countryiso3code", "")).strip()
        if not iso3 or row.get("value") is None:
            continue
        year = pd.to_numeric(row.get("date"), errors="coerce")
        if pd.isna(year):
            continue
        year = int(year)
        if year < start_year or year > end_year:
            continue
        records.append({"iso3_code": iso3, "year": year, "value": float(row["value"])})
    return pd.DataFrame(records)


def fetch_undp_composite_time_series() -> pd.DataFrame:
    blob = fetch_bytes(UNDP_COMPOSITE_INDICES_URL)
    return pd.read_csv(io.BytesIO(blob), encoding="latin1")


def undp_long_panel(undp: pd.DataFrame, start_year: int, end_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    records: list[pd.DataFrame] = []
    base = undp[["iso3", "country", "hdicode", "region", "hdi_rank_2023"]].copy()
    base = base.rename(
        columns={
            "iso3": "iso3_code",
            "country": "undp_country_name",
            "region": "undp_region_name",
            "hdicode": "undp_hdi_group",
            "hdi_rank_2023": "undp_hdi_rank_2023",
        }
    )

    for prefix, target_column in UNDP_PREFIX_TO_COLUMN.items():
        selected = [column for column in undp.columns if re.fullmatch(rf"{re.escape(prefix)}_\d{{4}}", str(column))]
        if not selected:
            continue
        long_df = undp[["iso3"] + selected].melt(id_vars=["iso3"], var_name="indicator_year", value_name=target_column)
        long_df["year"] = pd.to_numeric(long_df["indicator_year"].str.rsplit("_", n=1).str[-1], errors="coerce")
        long_df = long_df.dropna(subset=["year"])
        long_df["year"] = long_df["year"].astype(int)
        long_df = long_df[long_df["year"].between(start_year, end_year)].copy()
        long_df[target_column] = pd.to_numeric(long_df[target_column], errors="coerce")
        long_df = long_df.rename(columns={"iso3": "iso3_code"})[["iso3_code", "year", target_column]]
        records.append(long_df)

    merged: pd.DataFrame | None = None
    for frame in records:
        merged = frame if merged is None else merged.merge(frame, how="outer", on=["iso3_code", "year"])

    if merged is None:
        merged = pd.DataFrame(columns=["iso3_code", "year"])
    return merged, base


def build_development_features(data_dir: str = "data", start_year: int = START_YEAR, end_year: int = END_YEAR) -> str:
    data_path = Path(data_dir)
    template = load_panel_template(data_path)
    template = template[template["year"].between(start_year, end_year)].copy()
    template["country"] = template["country"].astype(str).map(normalize_country_name)

    iso_lookup = ensure_iso_lookup(data_path)
    panel = template.merge(iso_lookup, how="left", on="country")

    wb_classifications = fetch_world_bank_country_classifications()
    undp = fetch_undp_composite_time_series()
    undp_long, undp_base = undp_long_panel(undp, start_year=start_year, end_year=end_year)

    development = panel.merge(wb_classifications, how="left", on="iso3_code")
    development = development.merge(undp_base, how="left", on="iso3_code")
    development = development.merge(undp_long, how="left", on=["iso3_code", "year"])

    for column_name, indicator_code in WORLD_BANK_DEVELOPMENT_INDICATORS.items():
        series = fetch_world_bank_indicator(indicator_code, start_year=start_year, end_year=end_year)
        if series.empty:
            development[column_name] = pd.NA
            continue
        series = series.rename(columns={"value": column_name}).drop_duplicates(subset=["iso3_code", "year"], keep="last")
        development = development.merge(series, how="left", on=["iso3_code", "year"])

    value_columns = development_indicator_columns()
    original_missing = development[value_columns].isna()
    development[value_columns] = (
        development.sort_values(["country", "year"])
        .groupby("country", group_keys=False)[value_columns]
        .ffill(limit=1)
    )
    development["dev_forward_filled_flag"] = (
        original_missing & development[value_columns].notna()
    ).any(axis=1).astype(int)

    ordered_columns = [
        "country",
        "iso3_code",
        "year",
        "wb_region_name",
        "wb_income_group_name",
        "wb_income_group_code",
        "undp_country_name",
        "undp_region_name",
        "undp_hdi_group",
        "undp_hdi_rank_2023",
        *value_columns,
        "dev_forward_filled_flag",
    ]
    extra_columns = [column for column in development.columns if column not in ordered_columns]
    development = development[ordered_columns + extra_columns].sort_values(["country", "year"]).reset_index(drop=True)

    output_path = data_path / "development_indicators.csv"
    development.to_csv(output_path, index=False)

    classification_path = data_path / "country_development_classifications.csv"
    development[
        [
            "country",
            "iso3_code",
            "wb_region_name",
            "wb_income_group_name",
            "wb_income_group_code",
            "undp_region_name",
            "undp_hdi_group",
            "undp_hdi_rank_2023",
        ]
    ].drop_duplicates(subset=["country"]).sort_values("country").to_csv(classification_path, index=False)

    coverage_rows: list[dict[str, object]] = []
    for indicator in DEVELOPMENT_INDICATORS:
        series = development[indicator.column]
        available_years = development.loc[series.notna(), "year"]
        coverage_rows.append(
            {
                "column": indicator.column,
                "label": indicator.label,
                "source": indicator.source,
                "non_null_rows": int(series.notna().sum()),
                "countries_with_data": int(development.loc[series.notna(), "country"].nunique()),
                "first_year": None if available_years.empty else int(available_years.min()),
                "last_year": None if available_years.empty else int(available_years.max()),
            }
        )
    coverage_path = data_path / "development_indicator_coverage.csv"
    pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)

    return str(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build HDI and broader development indicators for the conflict panel.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    path = build_development_features(arguments.data_dir, arguments.start_year, arguments.end_year)
    print(f"Wrote {path}")
