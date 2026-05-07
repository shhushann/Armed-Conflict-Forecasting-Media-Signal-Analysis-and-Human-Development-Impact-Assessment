from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import ssl
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from war_impact.data_load import END_YEAR, START_YEAR, normalize_country_name


WORLD_BANK_API = "https://api.worldbank.org/v2"
UNHCR_POPULATION_API = "https://api.unhcr.org/population/v1/population/"
CCKP_API = "https://cckpapi.worldbank.org/cckp/v1"

WORLD_BANK_COUNTRY_OVERRIDES = {
    "Brunei Darussalam": "Brunei",
    "Cabo Verde": "Cabo Verde",
    "Congo, Dem. Rep.": "DR Congo (Zaire)",
    "Congo, Rep.": "Congo",
    "Egypt, Arab Rep.": "Egypt",
    "Gambia, The": "Gambia",
    "Iran, Islamic Rep.": "Iran",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao PDR": "Laos",
    "Russian Federation": "Russia (Soviet Union)",
    "Slovak Republic": "Slovakia",
    "Syrian Arab Republic": "Syria",
    "Timor-Leste": "East Timor",
    "Turkiye": "Turkey",
    "Venezuela, RB": "Venezuela",
    "Viet Nam": "Vietnam",
    "Yemen, Rep.": "Yemen",
}

COUNTRY_TO_ISO3_OVERRIDES = {
    "Bahamas": "BHS",
    "Bosnia-Herzegovina": "BIH",
    "Brunei": "BRN",
    "Cabo Verde": "CPV",
    "Congo": "COG",
    "DR Congo (Zaire)": "COD",
    "East Timor": "TLS",
    "Egypt": "EGY",
    "Gambia": "GMB",
    "Iran": "IRN",
    "Ivory Coast": "CIV",
    "Kyrgyzstan": "KGZ",
    "Laos": "LAO",
    "Micronesia": "FSM",
    "North Korea": "PRK",
    "Russia (Soviet Union)": "RUS",
    "Saint Kitts and Nevis": "KNA",
    "Saint Lucia": "LCA",
    "Saint Vincent and the Grenadines": "VCT",
    "Slovakia": "SVK",
    "South Korea": "KOR",
    "Syria": "SYR",
    "Turkey": "TUR",
    "United States of America": "USA",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
    "Yemen": "YEM",
}

GOVERNANCE_INDICATORS = {
    "gov_wgi_control_corruption_est": "GOV_WGI_CC.EST",
    "gov_wgi_government_effectiveness_est": "GOV_WGI_GE.EST",
    "gov_wgi_political_stability_est": "GOV_WGI_PV.EST",
    "gov_wgi_regulatory_quality_est": "GOV_WGI_RQ.EST",
    "gov_wgi_rule_of_law_est": "GOV_WGI_RL.EST",
    "gov_wgi_voice_accountability_est": "GOV_WGI_VA.EST",
}

UNHCR_NUMERIC_COLUMNS = {
    "Refugees under UNHCR's mandate": "hum_refugee_flow",
    "Asylum-seekers": "hum_asylum_flow",
    "Returned refugees": "hum_returned_refugees",
    "IDPs of concern to UNHCR": "hum_idps",
    "Returned IDPss": "hum_returned_idps",
    "Stateless persons": "hum_stateless",
    "Others of concern": "hum_others_of_concern",
    "Host Community": "hum_host_community",
}

CLIMATE_VARIABLES = {
    "clim_tas_annual_c": "tas",
    "clim_pr_annual_mm": "pr",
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


def load_panel_countries(data_dir: Path) -> list[str]:
    for filename, column in (("conflict_unified.csv", "country"), ("organizedviolencecy_v25_1.csv", "country_cy")):
        path = data_dir / filename
        if path.exists():
            df = pd.read_csv(path, usecols=[column])
            return sorted(set(df[column].dropna().astype(str).map(normalize_country_name)))
    raise FileNotFoundError("Need conflict_unified.csv or organizedviolencecy_v25_1.csv to build context features")


def world_bank_country_lookup() -> pd.DataFrame:
    url = f"{WORLD_BANK_API}/country/all?format=json&per_page=400"
    payload = fetch_json(url)
    rows = payload[1]
    country_rows: list[dict[str, str]] = []
    for row in rows:
        iso3 = str(row.get("id", "")).strip()
        name = str(row.get("name", "")).strip()
        region = str((row.get("region") or {}).get("value", "")).strip()
        if not iso3 or not name or region == "Aggregates":
            continue
        panel_name = normalize_country_name(WORLD_BANK_COUNTRY_OVERRIDES.get(name, name))
        country_rows.append({"iso3_code": iso3, "world_bank_name": name, "country": panel_name})
    return pd.DataFrame(country_rows).drop_duplicates(subset=["iso3_code"])


def build_panel_iso_lookup(panel_countries: list[str], wb_lookup: pd.DataFrame) -> pd.DataFrame:
    normalized_wb = {normalize_country_name(row.country): row.iso3_code for row in wb_lookup.itertuples(index=False)}
    rows: list[dict[str, str]] = []
    for country in panel_countries:
        iso3 = COUNTRY_TO_ISO3_OVERRIDES.get(country)
        if iso3 is None:
            iso3 = normalized_wb.get(normalize_country_name(country))
        if iso3 is None:
            continue
        rows.append({"country": country, "iso3_code": iso3})
    return pd.DataFrame(rows).drop_duplicates(subset=["country"])


def build_governance_features() -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for column_name, indicator_id in GOVERNANCE_INDICATORS.items():
        params = urllib.parse.urlencode(
            {
                "source": 3,
                "format": "json",
                "per_page": 20000,
            }
        )
        url = f"{WORLD_BANK_API}/country/all/indicator/{indicator_id}?{params}"
        payload = fetch_json(url)
        rows = payload[1]
        records: list[dict[str, object]] = []
        for row in rows:
            iso3 = str(row.get("countryiso3code", "")).strip()
            year = pd.to_numeric(row.get("date"), errors="coerce")
            value = row.get("value")
            if not iso3 or pd.isna(year) or value is None:
                continue
            year = int(year)
            if year < START_YEAR or year > END_YEAR:
                continue
            records.append({"iso3_code": iso3, "year": year, column_name: float(value)})
        frame = pd.DataFrame(records)
        if frame.empty:
            continue
        merged = frame if merged is None else merged.merge(frame, how="outer", on=["iso3_code", "year"])

    if merged is None or merged.empty:
        return pd.DataFrame(columns=["iso3_code", "year"])

    governance_columns = [column for column in merged.columns if column.startswith("gov_wgi_")]
    merged["gov_wgi_mean_est"] = merged[governance_columns].mean(axis=1, skipna=True)
    return merged.sort_values(["iso3_code", "year"]).reset_index(drop=True)


def build_humanitarian_features() -> pd.DataFrame:
    params = urllib.parse.urlencode(
        {
            "yearFrom": START_YEAR,
            "yearTo": END_YEAR,
            "download": "true",
            "coa_all": "true",
            "coo_all": "true",
            "cf_type": "iso3",
        }
    )
    blob = fetch_bytes(f"{UNHCR_POPULATION_API}?{params}")
    archive = zipfile.ZipFile(io.BytesIO(blob))
    with archive.open("population.csv") as handle:
        population = pd.read_csv(handle)

    population = population.rename(columns={"Year": "year"})
    population["year"] = pd.to_numeric(population["year"], errors="coerce").astype("Int64")
    population = population.dropna(subset=["year"])
    population["year"] = population["year"].astype(int)
    population = population[population["year"].between(START_YEAR, END_YEAR)].copy()
    population["origin_iso3_code"] = population["Country of origin (ISO)"].fillna("").astype(str).str.strip()
    population["asylum_iso3_code"] = population["Country of asylum (ISO)"].fillna("").astype(str).str.strip()

    for source_name, target_name in UNHCR_NUMERIC_COLUMNS.items():
        population[target_name] = pd.to_numeric(population[source_name], errors="coerce").fillna(0.0)

    origin = (
        population.groupby(["origin_iso3_code", "year"], as_index=False)
        .agg(
            hum_refugee_outflow=("hum_refugee_flow", "sum"),
            hum_asylum_outflow=("hum_asylum_flow", "sum"),
            hum_idps=("hum_idps", "sum"),
            hum_returned_refugees=("hum_returned_refugees", "sum"),
            hum_returned_idps=("hum_returned_idps", "sum"),
            hum_stateless=("hum_stateless", "sum"),
            hum_others_of_concern=("hum_others_of_concern", "sum"),
        )
        .rename(columns={"origin_iso3_code": "iso3_code"})
    )

    asylum = (
        population.groupby(["asylum_iso3_code", "year"], as_index=False)
        .agg(
            hum_refugee_inflow=("hum_refugee_flow", "sum"),
            hum_asylum_inflow=("hum_asylum_flow", "sum"),
            hum_host_community=("hum_host_community", "sum"),
        )
        .rename(columns={"asylum_iso3_code": "iso3_code"})
    )

    humanitarian = origin.merge(asylum, how="outer", on=["iso3_code", "year"])
    humanitarian["hum_displacement_pressure"] = np.log1p(
        humanitarian[["hum_refugee_outflow", "hum_asylum_outflow", "hum_idps"]].fillna(0).sum(axis=1)
    )
    humanitarian["hum_hosting_pressure"] = np.log1p(
        humanitarian[["hum_refugee_inflow", "hum_asylum_inflow"]].fillna(0).sum(axis=1)
    )
    return humanitarian[humanitarian["iso3_code"] != ""].sort_values(["iso3_code", "year"]).reset_index(drop=True)


def fetch_climate_variable(variable_code: str) -> pd.DataFrame:
    url = (
        f"{CCKP_API}/cru-x0.5_timeseries_{variable_code}_timeseries_annual_1901-2022_mean_"
        f"historical_cru_ts4.07_mean/all_countries?_format=json"
    )
    payload = fetch_json(url)
    data = payload["data"]
    rows: list[dict[str, object]] = []
    for iso3, year_values in data.items():
        for year_token, value in year_values.items():
            year = int(str(year_token).split("-")[0])
            if year < START_YEAR or year > END_YEAR:
                continue
            if value is None:
                continue
            rows.append({"iso3_code": iso3, "year": year, "value": float(value)})
    return pd.DataFrame(rows)


def build_climate_features() -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for column_name, variable_code in CLIMATE_VARIABLES.items():
        frame = fetch_climate_variable(variable_code).rename(columns={"value": column_name})
        merged = frame if merged is None else merged.merge(frame, how="outer", on=["iso3_code", "year"])

    if merged is None or merged.empty:
        return pd.DataFrame(columns=["iso3_code", "year"])

    def complete_country(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_values("year").copy()
        full_years = pd.DataFrame({"year": list(range(START_YEAR, END_YEAR + 1))})
        full = full_years.merge(frame, how="left", on="year")
        full["iso3_code"] = frame["iso3_code"].iloc[0]
        source_max_year = int(frame["year"].max())
        full["clim_forward_filled_flag"] = (full["year"] > source_max_year).astype(int)
        full["clim_tas_annual_c"] = full["clim_tas_annual_c"].ffill()
        full["clim_pr_annual_mm"] = full["clim_pr_annual_mm"].ffill()
        tas_roll = full["clim_tas_annual_c"].rolling(10, min_periods=3).mean().shift(1)
        pr_roll = full["clim_pr_annual_mm"].rolling(10, min_periods=3).mean().shift(1)
        full["clim_tas_anomaly_10y"] = full["clim_tas_annual_c"] - tas_roll
        full["clim_pr_anomaly_10y"] = np.where(pr_roll.abs() < 1e-9, np.nan, (full["clim_pr_annual_mm"] - pr_roll) / pr_roll)
        full["clim_dry_shock_flag"] = (full["clim_pr_anomaly_10y"] <= -0.2).astype(int)
        return full

    return (
        merged.groupby("iso3_code", group_keys=False)
        .apply(complete_country, include_groups=False)
        .reset_index(drop=True)
        .sort_values(["iso3_code", "year"])
    )


def build_context_features(data_dir: str = "data") -> dict[str, str]:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    panel_countries = load_panel_countries(data_path)
    wb_lookup = world_bank_country_lookup()
    panel_lookup = build_panel_iso_lookup(panel_countries, wb_lookup)

    governance = build_governance_features()
    humanitarian = build_humanitarian_features()
    climate = build_climate_features()

    context = governance.merge(humanitarian, how="outer", on=["iso3_code", "year"])
    context = context.merge(climate, how="outer", on=["iso3_code", "year"])
    context = panel_lookup.merge(context, how="left", on="iso3_code")
    context = context[context["year"].between(START_YEAR, END_YEAR)].copy()

    numeric_columns = [column for column in context.columns if column not in {"country", "iso3_code", "year"}]
    coverage = pd.DataFrame(
        {
            "column": numeric_columns,
            "non_null_rows": [int(context[column].notna().sum()) for column in numeric_columns],
        }
    ).sort_values(["non_null_rows", "column"], ascending=[False, True])

    context_path = data_path / "context_features.csv"
    lookup_path = data_path / "country_iso_lookup.csv"
    coverage_path = data_path / "context_feature_coverage.csv"

    context.to_csv(context_path, index=False)
    panel_lookup.sort_values("country").to_csv(lookup_path, index=False)
    coverage.to_csv(coverage_path, index=False)
    return {
        "context_features": str(context_path),
        "country_lookup": str(lookup_path),
        "coverage": str(coverage_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build governance, humanitarian, and climate context features.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outputs = build_context_features(data_dir=args.data_dir)
    print("Built context feature files:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
