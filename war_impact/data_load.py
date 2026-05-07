from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

from war_impact.development_schema import development_indicator_columns
from war_impact.mdg_schema import MDG_GOALS, outcome_indicator_columns, pathway_feature_name


START_YEAR = 1989
END_YEAR = 2024

COUNTRY_ALIASES = {
    "Bahamas, The": "Bahamas",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Brunei Darussalam": "Brunei",
    "Cabo Verde": "Cabo Verde",
    "Cape Verde": "Cabo Verde",
    "Congo, Dem. Rep.": "DR Congo (Zaire)",
    "Congo, Rep.": "Congo",
    "Czechia": "Czech Republic",
    "Democratic Republic of the Congo": "DR Congo (Zaire)",
    "Egypt, Arab Rep.": "Egypt",
    "Gambia, The": "Gambia",
    "Iran (Islamic Republic of)": "Iran",
    "Iran, Islamic Rep.": "Iran",
    "Ivory Coast": "Ivory Coast",
    "Korea, Dem. People's Rep.": "North Korea",
    "Korea, Rep.": "South Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Lao PDR": "Laos",
    "Macedonia, FYR": "North Macedonia",
    "Micronesia, Fed. Sts.": "Micronesia",
    "Rumania": "Romania",
    "Russian Federation": "Russia (Soviet Union)",
    "Slovak Republic": "Slovakia",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Syrian Arab Republic": "Syria",
    "The Bahamas": "Bahamas",
    "The Gambia": "Gambia",
    "Timor-Leste": "East Timor",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "United States": "United States of America",
    "Venezuela, RB": "Venezuela",
    "Viet Nam": "Vietnam",
    "Yemen, Rep.": "Yemen",
}


def normalize_country_name(value: str) -> str:
    name = str(value).strip()
    return COUNTRY_ALIASES.get(name, name)


def split_location_countries(location: str) -> list[str]:
    parts = [part.strip() for part in str(location).split(",")]
    return [normalize_country_name(part) for part in parts if part.strip()]


def aggregate_yearly_conflict(yearly: pd.DataFrame) -> pd.DataFrame:
    yearly = yearly.copy()
    yearly = yearly[yearly["year"].between(START_YEAR, END_YEAR)].copy()
    yearly["country"] = yearly["location"].fillna("").apply(split_location_countries)
    yearly = yearly.explode("country")
    yearly = yearly[yearly["country"].notna() & yearly["country"].ne("")]

    summary = (
        yearly.groupby(["country", "year"], as_index=False)
        .agg(
            conflict_count=("conflict_id", "nunique"),
            record_count=("conflict_id", "size"),
            max_conflict_intensity=("intensity_level", "max"),
            avg_conflict_intensity=("intensity_level", "mean"),
            cumulative_intensity_flag=("cumulative_intensity", "max"),
        )
    )

    def code_counts(column: str, prefix: str) -> pd.DataFrame:
        subset = yearly[["country", "year", column]].dropna().copy()
        subset[column] = subset[column].astype(str).str.split(",")
        subset = subset.explode(column)
        subset[column] = subset[column].str.strip()
        subset = subset[subset[column] != ""]
        subset["count"] = 1
        counts = (
            subset.pivot_table(
                index=["country", "year"],
                columns=column,
                values="count",
                aggfunc="sum",
                fill_value=0,
            )
            .reset_index()
        )
        counts.columns = [
            f"{prefix}_{col}_count" if col not in {"country", "year"} else col for col in counts.columns
        ]
        return counts

    merged = summary
    for column, prefix in (
        ("incompatibility", "incompatibility"),
        ("type_of_conflict", "conflict_type"),
        ("region", "region"),
    ):
        merged = merged.merge(code_counts(column, prefix), how="left", on=["country", "year"])

    return merged


def aggregate_issue_features(issues: pd.DataFrame) -> pd.DataFrame:
    issues = issues.copy()
    issues = issues[issues["year"].between(START_YEAR, END_YEAR)].copy()
    issues["country"] = issues["location"].fillna("").map(normalize_country_name)
    issues["issue_text"] = issues["issue_text"].fillna("").astype(str).str.strip()
    issues = issues[issues["country"] != ""]

    summary = (
        issues.groupby(["country", "year"], as_index=False)
        .agg(
            issue_count=("issue_text", lambda values: values[values != ""].nunique()),
            issue_record_count=("issue_text", "size"),
            active_issue_count=("active_year", "sum"),
        )
    )

    tier1 = (
        issues.dropna(subset=["tier1"])
        .assign(tier1=lambda frame: frame["tier1"].astype(str).str.strip())
        .pivot_table(
            index=["country", "year"],
            columns="tier1",
            values="issue_text",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    tier1.columns = [f"issue_tier1_{col}_count" if col not in {"country", "year"} else col for col in tier1.columns]

    issues["issue_text_lower"] = issues["issue_text"].str.lower()
    pathway_frames = [summary[["country", "year"]].copy()]
    for goal in MDG_GOALS:
        pattern = "|".join(re.escape(keyword) for keyword in goal.pathway_keywords)
        matched = issues["issue_text_lower"].str.contains(pattern, regex=True, na=False).astype(int)
        pathway = (
            issues.assign(_match=matched)
            .groupby(["country", "year"], as_index=False)
            .agg(**{pathway_feature_name(goal.goal_id): ("_match", "sum")})
        )
        pathway_frames.append(pathway)

    merged = summary.merge(tier1, how="left", on=["country", "year"])
    for frame in pathway_frames[1:]:
        merged = merged.merge(frame, how="left", on=["country", "year"])
    return merged


def load_mdg_proxies(data_dir: Path) -> pd.DataFrame | None:
    mdg_path = data_dir / "mdg_proxies.csv"
    if not mdg_path.exists():
        return None

    mdg = pd.read_csv(mdg_path)
    required_columns = {"country", "year"}
    missing_columns = required_columns - set(mdg.columns)
    if missing_columns:
        raise ValueError(f"mdg_proxies.csv is missing required columns: {sorted(missing_columns)}")

    mdg = mdg.copy()
    mdg["country"] = mdg["country"].fillna("").map(normalize_country_name)
    mdg["year"] = pd.to_numeric(mdg["year"], errors="coerce")
    mdg = mdg.dropna(subset=["year"])
    mdg["year"] = mdg["year"].astype(int)
    mdg = mdg[mdg["country"] != ""]

    ordered_columns = ["country", "year"] + [column for column in outcome_indicator_columns() if column in mdg.columns]
    extra_columns = [column for column in mdg.columns if column not in ordered_columns]
    return mdg[ordered_columns + extra_columns]


def load_gdelt_year_features(data_dir: Path) -> pd.DataFrame | None:
    gdelt_path = data_dir / "gdelt_country_year_features.csv"
    if not gdelt_path.exists():
        return None

    gdelt = pd.read_csv(gdelt_path)
    required_columns = {"country", "year"}
    missing_columns = required_columns - set(gdelt.columns)
    if missing_columns:
        raise ValueError(f"gdelt_country_year_features.csv is missing required columns: {sorted(missing_columns)}")

    gdelt = gdelt.copy()
    gdelt["country"] = gdelt["country"].fillna("").map(normalize_country_name)
    gdelt["year"] = pd.to_numeric(gdelt["year"], errors="coerce")
    gdelt = gdelt.dropna(subset=["year"])
    gdelt["year"] = gdelt["year"].astype(int)
    gdelt = gdelt[gdelt["country"] != ""]
    return gdelt


def load_context_features(data_dir: Path) -> pd.DataFrame | None:
    context_path = data_dir / "context_features.csv"
    if not context_path.exists():
        return None

    context = pd.read_csv(context_path)
    required_columns = {"country", "year"}
    missing_columns = required_columns - set(context.columns)
    if missing_columns:
        raise ValueError(f"context_features.csv is missing required columns: {sorted(missing_columns)}")

    context = context.copy()
    context["country"] = context["country"].fillna("").map(normalize_country_name)
    context["year"] = pd.to_numeric(context["year"], errors="coerce")
    context = context.dropna(subset=["year"])
    context["year"] = context["year"].astype(int)
    context = context[context["country"] != ""]
    return context


def load_development_features(data_dir: Path) -> pd.DataFrame | None:
    development_path = data_dir / "development_indicators.csv"
    if not development_path.exists():
        return None

    development = pd.read_csv(development_path)
    required_columns = {"country", "year"}
    missing_columns = required_columns - set(development.columns)
    if missing_columns:
        raise ValueError(f"development_indicators.csv is missing required columns: {sorted(missing_columns)}")

    development = development.copy()
    development["country"] = development["country"].fillna("").map(normalize_country_name)
    development["year"] = pd.to_numeric(development["year"], errors="coerce")
    development = development.dropna(subset=["year"])
    development["year"] = development["year"].astype(int)
    development = development[development["country"] != ""]
    return development


def load_conflict_data(data_dir: str = "data") -> str:
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    files = {
        "organizedviolencecy": "organizedviolencecy_v25_1.csv",
        "yearly_conflict": "yearly_conflict_data_1946-2024.csv",
        "issues": "ucdp_issues_dataset_dyadissueyear_232.csv",
    }

    paths = {name: data_path / filename for name, filename in files.items()}
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Data file required: {path}")

    org = pd.read_csv(paths["organizedviolencecy"], low_memory=False)
    org = org.rename(
        columns={
            "year_cy": "year",
            "country_cy": "country",
            "region_cy": "primary_region_name",
            "sb_total_deaths_best_cy": "state_based_deaths",
            "ns_total_deaths_best_cy": "non_state_deaths",
            "os_total_deaths_best_cy": "onesided_deaths",
        }
    )
    org = org[
        [
            "country",
            "year",
            "primary_region_name",
            "state_based_deaths",
            "non_state_deaths",
            "onesided_deaths",
        ]
    ].copy()
    org["country"] = org["country"].map(normalize_country_name)
    org = org[org["year"].between(START_YEAR, END_YEAR)].copy()
    org["primary_region_name"] = org["primary_region_name"].fillna("").astype(str).str.strip()
    org["deaths_best"] = (
        org["state_based_deaths"].fillna(0)
        + org["non_state_deaths"].fillna(0)
        + org["onesided_deaths"].fillna(0)
    )
    org_agg = (
        org.groupby(["country", "year"], as_index=False)
        .agg(
            primary_region_name=("primary_region_name", "first"),
            state_based_deaths=("state_based_deaths", "sum"),
            non_state_deaths=("non_state_deaths", "sum"),
            onesided_deaths=("onesided_deaths", "sum"),
            deaths_best=("deaths_best", "sum"),
        )
    )

    yearly = pd.read_csv(paths["yearly_conflict"], low_memory=False)
    yearly_country = aggregate_yearly_conflict(yearly)

    issues = pd.read_csv(paths["issues"], sep=";", encoding="latin-1", low_memory=False)
    issues_country = aggregate_issue_features(issues)

    conflict = org_agg.merge(yearly_country, how="left", on=["country", "year"])
    conflict = conflict.merge(issues_country, how="left", on=["country", "year"])

    mdg = load_mdg_proxies(data_path)
    if mdg is not None:
        conflict = conflict.merge(mdg, how="left", on=["country", "year"])

    context = load_context_features(data_path)
    if context is not None:
        conflict = conflict.merge(context, how="left", on=["country", "year"])

    development = load_development_features(data_path)
    if development is not None:
        merge_keys = ["country", "year"]
        if "iso3_code" in conflict.columns and "iso3_code" in development.columns:
            merge_keys.append("iso3_code")
        conflict = conflict.merge(development, how="left", on=merge_keys)

    gdelt = load_gdelt_year_features(data_path)
    if gdelt is not None:
        conflict = conflict.merge(gdelt, how="left", on=["country", "year"])

    numeric_columns = conflict.select_dtypes(include=["number"]).columns.tolist()
    protected_missing = set(outcome_indicator_columns()) | set(development_indicator_columns())
    fill_columns = [column for column in numeric_columns if column not in protected_missing]
    conflict[fill_columns] = conflict[fill_columns].fillna(0)

    output_path = data_path / "conflict_unified.csv"
    conflict.to_csv(output_path, index=False)
    return str(output_path)


if __name__ == "__main__":
    print("Running data load")
    path = load_conflict_data()
    print("Wrote", path)
