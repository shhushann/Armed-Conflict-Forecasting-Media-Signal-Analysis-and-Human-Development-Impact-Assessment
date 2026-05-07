from __future__ import annotations

from pathlib import Path
import json
import ssl
import urllib.parse
import urllib.request

import pandas as pd


WORLD_BANK_INDICATORS: dict[str, dict[str, str]] = {
    "poverty_headcount_ratio": {"code": "SI.POV.NAHC"},
    "undernourishment_rate": {"code": "SN.ITK.DEFC.ZS"},
    "youth_unemployment_rate": {"code": "SL.UEM.1524.ZS"},
    "primary_completion_rate": {"code": "SE.PRM.CMPT.ZS"},
    "primary_school_enrollment_rate": {"code": "SE.PRM.ENRR"},
    "adult_literacy_rate": {"code": "SE.ADT.LITR.ZS"},
    "gender_parity_gap_primary": {"code": "SE.ENR.PRIM.FM.ZS"},
    "female_labor_force_participation": {"code": "SL.TLF.CACT.FE.ZS"},
    "women_in_parliament_pct": {"code": "SG.GEN.PARL.ZS"},
    "under_5_mortality_rate": {"code": "SH.DYN.MORT"},
    "infant_mortality_rate": {"code": "SP.DYN.IMRT.IN"},
    "measles_immunization_rate": {"code": "SH.IMM.MEAS"},
    "maternal_mortality_ratio": {"code": "SH.STA.MMRT"},
    "skilled_birth_attendance_rate": {"code": "SH.STA.BRTC.ZS"},
    "adolescent_birth_rate": {"code": "SP.ADO.TFRT"},
    "hiv_prevalence_rate": {"code": "SH.DYN.AIDS.ZS"},
    "tb_incidence_rate": {"code": "SH.TBS.INCD"},
    "malaria_incidence_rate": {"code": "SH.MLR.INCD.P3"},
    "access_to_basic_drinking_water_rate": {"code": "SH.H2O.BASW.ZS"},
    "access_to_basic_sanitation_rate": {"code": "SH.STA.BASS.ZS"},
    "forest_area_pct": {"code": "AG.LND.FRST.ZS"},
    "net_oda_received_pct_gni": {"code": "DT.ODA.ODAT.GN.ZS"},
    "trade_openness_pct_gdp": {"code": "NE.TRD.GNFS.ZS"},
    "internet_users_pct": {"code": "IT.NET.USER.ZS"},
}


WORLD_BANK_TO_PANEL_COUNTRY = {
    "Bahamas, The": "Bahamas",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Brunei Darussalam": "Brunei",
    "Cabo Verde": "Cape Verde",
    "Congo, Dem. Rep.": "DR Congo (Zaire)",
    "Congo, Rep.": "Congo",
    "Cote d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Egypt, Arab Rep.": "Egypt",
    "Gambia, The": "Gambia",
    "Iran, Islamic Rep.": "Iran",
    "Korea, Dem. People's Rep.": "North Korea",
    "Korea, Rep.": "South Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao PDR": "Laos",
    "Micronesia, Fed. Sts.": "Federated States of Micronesia",
    "Russian Federation": "Russia (Soviet Union)",
    "Slovak Republic": "Slovakia",
    "Syrian Arab Republic": "Syria",
    "Timor-Leste": "East Timor",
    "Turkiye": "Turkey",
    "United States": "United States of America",
    "Venezuela, RB": "Venezuela",
}


def fetch_world_bank_json(url: str) -> list:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return json.load(response)
    except Exception:
        insecure_context = ssl._create_unverified_context()
        with urllib.request.urlopen(url, context=insecure_context, timeout=60) as response:
            return json.load(response)


def fetch_world_bank_indicator(code: str, start_year: int, end_year: int) -> pd.DataFrame:
    base_url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        f"{urllib.parse.quote(code)}?format=json&per_page=20000"
    )

    first_page = fetch_world_bank_json(base_url)
    metadata = first_page[0]
    rows = first_page[1] or []
    for page in range(2, int(metadata["pages"]) + 1):
        page_rows = fetch_world_bank_json(f"{base_url}&page={page}")[1] or []
        rows.extend(page_rows)

    records: list[dict[str, object]] = []
    for row in rows:
        if row.get("value") is None:
            continue
        year = int(row["date"])
        if year < start_year or year > end_year:
            continue
        country_name = row["country"]["value"]
        panel_country = WORLD_BANK_TO_PANEL_COUNTRY.get(country_name, country_name)
        records.append(
            {
                "country": panel_country,
                "year": year,
                "value": row["value"],
            }
        )

    return pd.DataFrame.from_records(records)


def load_panel_template(data_dir: Path) -> pd.DataFrame:
    conflict_path = data_dir / "conflict_unified.csv"
    if conflict_path.exists():
        panel = pd.read_csv(conflict_path, usecols=["country", "year"])
        return panel.drop_duplicates().sort_values(["country", "year"]).reset_index(drop=True)

    organized_path = data_dir / "organizedviolencecy_v25_1.csv"
    if not organized_path.exists():
        raise FileNotFoundError(
            "Need either data/conflict_unified.csv or data/organizedviolencecy_v25_1.csv "
            "to build the MDG proxy panel."
        )

    panel = pd.read_csv(organized_path, usecols=["country_cy", "year_cy"], low_memory=False)
    panel = panel.rename(columns={"country_cy": "country", "year_cy": "year"})
    return panel.drop_duplicates().sort_values(["country", "year"]).reset_index(drop=True)


def build_mdg_proxies(data_dir: str = "data", start_year: int = 1989, end_year: int = 2024) -> str:
    data_path = Path(data_dir)
    panel = load_panel_template(data_path)
    panel = panel[panel["year"].between(start_year, end_year)].copy()

    output = panel.copy()
    coverage_records: list[dict[str, object]] = []

    for column_name, config in WORLD_BANK_INDICATORS.items():
        code = config["code"]
        print(f"Downloading {column_name} from World Bank indicator {code}")
        series = fetch_world_bank_indicator(code, start_year=start_year, end_year=end_year)
        if series.empty:
            output[column_name] = pd.NA
            coverage_records.append({"column": column_name, "code": code, "non_null_rows": 0})
            continue

        if column_name == "gender_parity_gap_primary":
            series["value"] = (pd.to_numeric(series["value"], errors="coerce") - 1.0).abs()

        series = (
            series.rename(columns={"value": column_name})
            .sort_values(["country", "year"])
            .drop_duplicates(subset=["country", "year"], keep="last")
        )
        output = output.merge(series, how="left", on=["country", "year"])
        coverage_records.append(
            {
                "column": column_name,
                "code": code,
                "non_null_rows": int(output[column_name].notna().sum()),
            }
        )

    output_path = data_path / "mdg_proxies.csv"
    output.to_csv(output_path, index=False)

    coverage = pd.DataFrame(coverage_records)
    coverage_path = data_path / "mdg_proxy_coverage.csv"
    coverage.to_csv(coverage_path, index=False)

    print(f"Wrote {output_path}")
    print(f"Wrote {coverage_path}")
    print("Coverage summary:")
    print(coverage.to_string(index=False))
    return str(output_path)


if __name__ == "__main__":
    path = build_mdg_proxies()
    print("Built", path)
