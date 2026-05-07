from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from war_impact.data_load import normalize_country_name
from war_impact.mdg_schema import MDG_GOALS, outcome_indicator_columns
from war_impact.recent_fatalities import aggregate_recent_fatalities, load_recent_fatality_records
from war_impact.risk_scoring_model import compute_ensemble_risk_score, compute_risk_score_components


MDG_COLUMNS = outcome_indicator_columns()
GOAL_ID_TO_MDG_KEY = {goal_id: f"mdg{goal_id}" for goal_id in range(1, 9)}
MDG_GOAL_LOOKUP = {f"mdg{goal.goal_id}": goal for goal in MDG_GOALS}
SPILLOVER_OUTPUT_THRESHOLD = 1.0
SPILLOVER_MIN_EVIDENCE_SCORE = 0.55
SPILLOVER_WEAK_DISPLAY_THRESHOLD = 0.35
ATTACKER_RECENT_SIGNAL_YEAR = 2015
ATTACKER_LEGACY_SIGNAL_YEAR = 2005
MAX_SECONDARY_ACTORS_FOR_COUNTERPART_INFERENCE = 3
CONFLICT_EVENT_ROOT_CODES = {"13", "14", "15", "16", "17", "18", "19", "20"}
CORE_CONFLICT_NEWS_KEYWORDS = re.compile(
    r"\b(?:"
    r"war|conflict|airstrike|missile|drone|shelling|bomb|military|army|troops|"
    r"protest|riot|clash|fighting|battle|insurgent|rebel|militia|ceasefire|"
    r"invasion|occupation|border|hostage|crackdown|martial|coercion|sanction|"
    r"casualt|fatalit|displac|refugee|evacuat|aid convoy|humanitarian"
    r")\b",
    re.IGNORECASE,
)
LOCAL_CRIME_NEWS_KEYWORDS = re.compile(
    r"\b(?:"
    r"domestic violence|battery|sentenced|sentence|jury|court|felon|cops briefs|"
    r"sheriff|county officer|museum lecture|death penalty|murder|murders|homicide|"
    r"pleaded|legal filing|legal battle|supreme court|father|energy chief|oil and gas|"
    r"migrant murders"
    r")\b",
    re.IGNORECASE,
)
LOCAL_CONTEXT_ALLOWLIST_KEYWORDS = re.compile(
    r"\b(?:"
    r"war|conflict|military|army|troops|protest|riot|anti ice|border"
    r")\b",
    re.IGNORECASE,
)
HARD_NON_CONFLICT_NEWS_KEYWORDS = re.compile(
    r"\b(?:"
    r"museum lecture|legal battle|supreme court|energy chief|oil and gas|"
    r"migrant murders|trump vs pope|pope leo|white house and the vatican|"
    r"home invasion|rape case|convicted|arrested|accused|killing|executes teen|"
    r"illegal immigrant invasion|coffee|energy drinks|veteran|court records|suspect allegedly|"
    r"etv classics|battle camden|august 16 1780|melania|epstein|time bomb"
    r")\b",
    re.IGNORECASE,
)
PEACE_NEWS_KEYWORDS = re.compile(
    r"\b(?:ceasefire|truce|negotiation|talks|peace deal|agreement|diplomatic|de-escalat|withdrawal)\b",
    re.IGNORECASE,
)
MILITARY_NEWS_KEYWORDS = re.compile(
    r"\b(?:airstrike|missile|drone|shelling|military|troops|offensive|incursion|mobilization|army|battle)\b",
    re.IGNORECASE,
)
PROTEST_NEWS_KEYWORDS = re.compile(
    r"\b(?:protest|riot|demonstration|crackdown|police|detention|civil unrest|strike)\b",
    re.IGNORECASE,
)
ESCALATION_NEWS_KEYWORDS = re.compile(
    r"\b(?:attack|clash|fighting|violence|hostage|sanction|retaliation|border clash|insurgent|rebel)\b",
    re.IGNORECASE,
)
HUMANITARIAN_NEWS_KEYWORDS = re.compile(
    r"\b(?:refugee|displac|evacuat|aid|humanitarian|casualt|fatalit|civilian|shelter|food aid)\b",
    re.IGNORECASE,
)

SPILLOVER_CHANNEL_PRIORITY = {
    "direct geographic spillover": 5,
    "short-water geographic spillover": 4,
    "historical adversary linkage": 4,
    "security or military exposure": 3,
    "humanitarian or refugee pressure": 3,
    "maritime proximity": 2,
    "regional background pressure": 1,
}
# -------------------------------
# 1. POWER TIERS (REFINED + EXTENDED)
# -------------------------------
POWER_TIER_OVERRIDES = {
    # Tier 5 — Global superpowers
    "United States of America": 5.0,
    "China": 5.0,
    "Russia": 5.0,

    # Tier 4.5 — Near-global / nuclear / major projection
    "India": 4.5,

    # Tier 4 — Major military powers
    "United Kingdom": 4.3,
    "France": 4.3,
    "Turkey": 4.2,
    "Iran": 4.2,
    "Israel": 4.2,
    "Pakistan": 4.2,

    # Tier 3.8–4 — Advanced economies / regional influence
    "Germany": 3.9,
    "Japan": 3.9,
    "Saudi Arabia": 3.8,
    "South Korea": 3.8,

    # Tier 3–3.7 — Strong regional actors
    "Italy": 3.6,
    "Spain": 3.5,
    "Ukraine": 3.5,
    "Egypt": 3.5,
    "Brazil": 3.5,
    "Indonesia": 3.4,
    "South Africa": 3.3,
    "Australia": 3.3,

    # Tier 2.5–3 — Secondary regional actors
    "Azerbaijan": 2.7,
    "Algeria": 2.8,
    "Nigeria": 2.8,
    "Vietnam": 2.7,
    "Thailand": 2.6,

    # Tier 2 — Small but active militaries
    "Armenia": 1.8,
    "Georgia": 1.9,
    "Serbia": 2.0,

    # Tier 1–1.5 — Minimal projection capacity
    "Nepal": 1.3,
    "Luxembourg": 1.0,
    "Iceland": 1.0,
}

REGIONAL_MAJOR_POWERS = {
    "Europe": [
        "Russia", "United Kingdom", "France", "Germany",
        "Turkey", "Italy", "Spain", "Ukraine"
    ],
    "Middle East": [
        "Iran", "Turkey", "Israel", "Saudi Arabia", "Egypt"
    ],
    "Asia": [
        "China", "India", "Pakistan", "Japan", "South Korea"
    ],
    "Africa": [
        "Egypt", "South Africa", "Nigeria", "Algeria"
    ],
    "Americas": [
        "United States of America", "Brazil"
    ],
    "Oceania": [
        "Australia"
    ],
}

SMALL_STATE_POWER_TIER_THRESHOLD = 2.2
MAJOR_TARGET_POWER_TIER_THRESHOLD = 4.0
SOVEREIGN_ACTOR_PREFIXES = (
    "Government of ",
    "Republic of ",
    "State of ",
    "Kingdom of ",
    "Federation of ",
    "Islamic Republic of ",
    "People's Republic of ",
    "Federal Republic of ",
)


def safe_float(value: object, default: float | None = None) -> float | None:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def select_best_model(data_dir: Path) -> str:
    required_future_year = 2031
    comparison_path = data_dir / "forecast_model_comparison.csv"
    if not comparison_path.exists():
        return "boosting"
    comparison = pd.read_csv(comparison_path)
    comparison["MASE"] = pd.to_numeric(comparison.get("MASE"), errors="coerce")
    valid = comparison[comparison["MASE"].notna()].copy()
    coverage: list[int] = []
    for model in valid["model"].astype(str):
        future_path = data_dir / f"{model}_future_forecast.csv"
        if not future_path.exists():
            coverage.append(0)
            continue
        years = pd.to_datetime(pd.read_csv(future_path, usecols=["year"])["year"], errors="coerce").dt.year
        coverage.append(int(years.max()) if years.notna().any() else 0)
    valid["future_max_year"] = coverage
    horizon_valid = valid[valid["future_max_year"] >= required_future_year]
    if not horizon_valid.empty:
        valid = horizon_valid
    valid = valid.sort_values(["MASE", "RMSE", "model"])
    if valid.empty:
        return "boosting"
    return str(valid.iloc[0]["model"])


def normalize_conflict_burden(series: pd.Series) -> pd.Series:
    """Normalize death burden using log scale for consistent interpretation."""
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    if values.nunique() <= 1:
        return pd.Series(np.repeat(0.0, len(values)), index=series.index)
    log_values = np.log1p(values.clip(lower=0))
    min_value = float(log_values.min())
    max_value = float(log_values.max())
    if abs(max_value - min_value) < 1e-9:
        return pd.Series(np.repeat(0.0, len(values)), index=series.index)
    return ((log_values - min_value) / (max_value - min_value) * 100.0).round(2)


def normalize_pressure_score(values: np.ndarray | pd.Series) -> np.ndarray:
    """Normalize pressure scores using percentile method."""
    if isinstance(values, pd.Series):
        values = values.values
    values = np.clip(values, 0.0, None)
    if values.max() <= values.min():
        return np.zeros_like(values)
    return ((values - values.min()) / (values.max() - values.min()) * 100.0)


def clean_country_name(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    replacements = {
        "United States": "United States of America",
        "USA": "United States of America",
        "US": "United States of America",
        "Russia": "Russia",
        "Russian Federation": "Russia",
        "Soviet Union": "Russia",
        "DR Congo": "DR Congo (Zaire)",
        "Democratic Republic of Congo": "DR Congo (Zaire)",
        "Congo, Democratic Republic of": "DR Congo (Zaire)",
        "Congo-Kinshasa": "DR Congo (Zaire)",
        "Cote d'Ivoire": "Ivory Coast",
        "Côte d'Ivoire": "Ivory Coast",
        "Myanmar": "Myanmar (Burma)",
        "Burma": "Myanmar (Burma)",
        "Eswatini": "Swaziland",
        "Czechia": "Czech Republic",
        "Cabo Verde": "Cape Verde",
        "North Macedonia": "Macedonia, FYR",
        "South Korea": "Korea, Republic of",
        "North Korea": "Korea, Dem. People's Rep.",
        "Iran": "Iran",
        "Viet Nam": "Vietnam",
        "Syria": "Syria",
        "Türkiye": "Turkey",
    }
    return replacements.get(text, text)


def country_from_text(text: object, known_countries: set[str]) -> str | None:
    candidate = clean_country_name(text)
    if not candidate:
        return None
    if candidate in known_countries:
        return candidate
    parenthetical_base = re.sub(r"\s*\(.+\)\s*$", "", candidate).strip()
    if parenthetical_base in known_countries:
        return parenthetical_base
    for country in sorted(known_countries, key=len, reverse=True):
        if country in candidate:
            return country
        base_country = re.sub(r"\s*\(.+\)\s*$", "", country).strip()
        if base_country and base_country in candidate:
            return country
    return None


def actor_country(actor: object, known_countries: set[str]) -> str | None:
    raw_text = str(actor or "").strip()
    if not raw_text or raw_text.lower() == "nan":
        return None

    for prefix in SOVEREIGN_ACTOR_PREFIXES:
        if raw_text.startswith(prefix):
            candidate = country_from_text(raw_text[len(prefix):], known_countries)
            if candidate:
                return candidate

    candidate = country_from_text(raw_text, known_countries)
    if candidate:
        return candidate
    return None


def actor_countries(actor: object, known_countries: set[str]) -> list[str]:
    raw_text = str(actor or "").strip()
    if not raw_text or raw_text.lower() == "nan":
        return []
    countries = []
    for part in re.split(r",|;", raw_text):
        country = actor_country(part.strip(), known_countries)
        if country:
            countries.append(country)
    if not countries:
        country = actor_country(raw_text, known_countries)
        if country:
            countries.append(country)
    return sorted(set(countries))


def split_location_countries(value: object, known_countries: set[str]) -> list[str]:
    text = str(value or "")
    parts = [clean_country_name(part) for part in re.split(r",|;", text)]
    countries = [part for part in parts if part in known_countries]
    if countries:
        return sorted(set(countries))
    return sorted(country for country in known_countries if country in text)


def region_lookup_from_features(data_dir: Path, countries: set[str]) -> dict[str, str]:
    features_path = data_dir / "conflict_features.csv"
    if not features_path.exists():
        return {country: "Unknown" for country in countries}
    features = pd.read_csv(features_path, usecols=["country", "year", "primary_region_name"])
    features["year"] = pd.to_datetime(features["year"]).dt.year
    latest = features.sort_values(["country", "year"]).groupby("country", as_index=False).tail(1)
    lookup = {str(row.country): str(row.primary_region_name) for row in latest.itertuples(index=False)}
    return {country: lookup.get(country, "Unknown") for country in countries}


def attacker_recency_weight(year_value: object) -> float:
    year = safe_float(year_value)
    if year is None:
        return 0.5
    year_int = int(year)
    if year_int < 2000:
        return 0.18
    if year_int < 2010:
        return 0.55
    if year_int < 2020:
        return 0.85
    return 1.25


def infer_power_tiers(
    countries: set[str],
    attacker_weight: Counter[str],
    involvement_weight: Counter[str],
) -> dict[str, float]:
    """Build a coarse country scale proxy from historical roles plus curated major-power overrides."""
    max_attack = max(attacker_weight.values(), default=1.0)
    max_involvement = max(involvement_weight.values(), default=1.0)
    tiers: dict[str, float] = {}
    for country in countries:
        attack_component = np.log1p(attacker_weight.get(country, 0.0)) / np.log1p(max_attack)
        involvement_component = np.log1p(involvement_weight.get(country, 0.0)) / np.log1p(max_involvement)
        data_tier = 1.0 + 3.2 * (0.65 * attack_component + 0.35 * involvement_component)
        tiers[country] = max(float(data_tier), POWER_TIER_OVERRIDES.get(country, 0.0))
    return tiers


def plausible_attacker_target(
    attacker: str,
    target: str,
    power_tiers: dict[str, float],
    direct_signal_count: int,
    latest_signal_year: int | None,
) -> tuple[bool, str | None]:
    attacker_tier = power_tiers.get(attacker, 1.0)
    target_tier = power_tiers.get(target, 1.0)
    recent_signal = latest_signal_year is not None and latest_signal_year >= 2000
    very_recent_signal = latest_signal_year is not None and latest_signal_year >= 2015

    if target_tier >= 4.7 and attacker_tier < 3.0:
        return False, "blocked by major-power plausibility filter"
    if (
        target_tier >= MAJOR_TARGET_POWER_TIER_THRESHOLD
        and attacker_tier <= SMALL_STATE_POWER_TIER_THRESHOLD
        and (direct_signal_count < 5 or not very_recent_signal)
    ):
        return False, "blocked by dynamic small-state/major-target plausibility rule"
    if target_tier - attacker_tier >= 2.8 and direct_signal_count < 3:
        return False, "blocked by weak signal and large power asymmetry"
    if target_tier - attacker_tier >= 2.2 and not recent_signal:
        return False, "blocked because the only signal is old and asymmetric"
    return True, None


def confidence_strength(signal_count: int, weight: float, total: float, source: str) -> tuple[float, str, str]:
    raw_probability = 0.0 if total <= 0 else float(weight / total)
    if signal_count <= 1 or weight < 4.0:
        return min(raw_probability, 0.45), "weak", "Confidence capped because usable signal count is low."
    if signal_count < 3 or weight < 10.0:
        return min(raw_probability, 0.65), "limited", "Confidence capped because the attacker-target signal is limited."
    if source != "country-specific" and raw_probability > 0.75:
        return min(raw_probability, 0.75), "fallback", "Fallback confidence is capped because it is not country-specific."
    if signal_count >= 8 and weight >= 30.0:
        return raw_probability, "strong", "Confidence is based on repeated weighted attacker-target signals."
    return min(raw_probability, 0.85), "moderate", "Confidence is based on recurring but not dominant signals."


def build_attacker_profiles(data_dir: Path, countries: set[str]) -> dict[str, dict]:
    """Infer plausible likely attacking countries from UCDP dyads and recent GDELT hostile signals."""
    region_lookup = region_lookup_from_features(data_dir, countries)
    country_counts: dict[str, Counter[str]] = defaultdict(Counter)
    region_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_counts: Counter[str] = Counter()
    country_signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    region_signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_signal_counts: Counter[str] = Counter()
    country_ucdp_signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    country_ucdp_latest_year: dict[str, dict[str, int]] = defaultdict(dict)
    region_ucdp_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_ucdp_counts: Counter[str] = Counter()
    region_ucdp_signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_ucdp_signal_counts: Counter[str] = Counter()
    country_counterpart_counts: dict[str, Counter[str]] = defaultdict(Counter)
    country_counterpart_signal_counts: dict[str, Counter[str]] = defaultdict(Counter)
    country_counterpart_latest_year: dict[str, dict[str, int]] = defaultdict(dict)
    region_ucdp_latest_year: dict[str, dict[str, int]] = defaultdict(dict)
    global_ucdp_latest_year: dict[str, int] = {}
    country_latest_year: dict[str, dict[str, int]] = defaultdict(dict)
    region_latest_year: dict[str, dict[str, int]] = defaultdict(dict)
    global_latest_year: dict[str, int] = {}
    actor_role_weight: Counter[str] = Counter()
    involvement_weight: Counter[str] = Counter()

    def add_signal(
        target: str,
        attacker: str,
        weight: float,
        year: int | None,
        count_units: int = 1,
        source_type: str = "unknown",
    ) -> None:
        if not target or not attacker or target == attacker:
            return
        target_region = region_lookup.get(target, "Unknown")
        country_counts[target][attacker] += weight
        region_counts[target_region][attacker] += weight
        global_counts[attacker] += weight
        country_signal_counts[target][attacker] += count_units
        region_signal_counts[target_region][attacker] += count_units
        global_signal_counts[attacker] += count_units
        actor_role_weight[attacker] += weight
        involvement_weight[attacker] += weight
        involvement_weight[target] += weight
        if source_type == "ucdp":
            country_ucdp_signal_counts[target][attacker] += count_units
            if year is not None:
                country_ucdp_latest_year[target][attacker] = max(
                    country_ucdp_latest_year[target].get(attacker, 0),
                    year,
                )
            region_ucdp_counts[target_region][attacker] += weight
            global_ucdp_counts[attacker] += weight
            region_ucdp_signal_counts[target_region][attacker] += count_units
            global_ucdp_signal_counts[attacker] += count_units
        if year is not None:
            country_latest_year[target][attacker] = max(country_latest_year[target].get(attacker, 0), year)
            region_latest_year[target_region][attacker] = max(region_latest_year[target_region].get(attacker, 0), year)
            global_latest_year[attacker] = max(global_latest_year.get(attacker, 0), year)
            if source_type == "ucdp":
                region_ucdp_latest_year[target_region][attacker] = max(
                    region_ucdp_latest_year[target_region].get(attacker, 0),
                    year,
                )
                global_ucdp_latest_year[attacker] = max(global_ucdp_latest_year.get(attacker, 0), year)

    battle_path = data_dir / "BattleDeaths_v25_1.csv"
    if battle_path.exists():
        battle = pd.read_csv(battle_path)
        for row in battle.itertuples(index=False):
            location_targets = set(split_location_countries(getattr(row, "location_inc", ""), countries))
            battle_targets = set(split_location_countries(getattr(row, "battle_location", ""), countries))
            side_a = actor_country(getattr(row, "side_a", None), countries)
            side_b = actor_country(getattr(row, "side_b", None), countries)
            side_a_secondaries = actor_countries(getattr(row, "side_a_2nd", None), countries)
            side_b_secondaries = actor_countries(getattr(row, "side_b_2nd", None), countries)
            deaths = safe_float(getattr(row, "bd_best", 0), 0.0) or 0.0
            year = int(safe_float(getattr(row, "year", None), 0) or 0)
            weight = (1.0 + np.log1p(max(deaths, 0.0))) * attacker_recency_weight(year)
            direct_country_attackers = {attacker for attacker in (side_a, side_b) if attacker}
            for target in location_targets:
                for attacker in direct_country_attackers:
                    add_signal(target, attacker, weight, year, source_type="ucdp")
            counterpart_weight = weight * 0.65
            if len(side_a_secondaries) <= MAX_SECONDARY_ACTORS_FOR_COUNTERPART_INFERENCE and side_b:
                if side_b in location_targets:
                    for counterpart in side_a_secondaries:
                        add_signal(side_b, counterpart, counterpart_weight, year, source_type="ucdp")
                        country_counterpart_counts[side_b][counterpart] += counterpart_weight
                        country_counterpart_signal_counts[side_b][counterpart] += 1
                        country_counterpart_latest_year[side_b][counterpart] = max(
                            country_counterpart_latest_year[side_b].get(counterpart, 0),
                            year,
                        )
                for target in location_targets.intersection(side_a_secondaries):
                    add_signal(target, side_b, counterpart_weight, year, source_type="ucdp")
                    country_counterpart_counts[target][side_b] += counterpart_weight
                    country_counterpart_signal_counts[target][side_b] += 1
                    country_counterpart_latest_year[target][side_b] = max(
                        country_counterpart_latest_year[target].get(side_b, 0),
                        year,
                    )
            if len(side_b_secondaries) <= MAX_SECONDARY_ACTORS_FOR_COUNTERPART_INFERENCE and side_a:
                if side_a in location_targets:
                    for counterpart in side_b_secondaries:
                        add_signal(side_a, counterpart, counterpart_weight, year, source_type="ucdp")
                        country_counterpart_counts[side_a][counterpart] += counterpart_weight
                        country_counterpart_signal_counts[side_a][counterpart] += 1
                        country_counterpart_latest_year[side_a][counterpart] = max(
                            country_counterpart_latest_year[side_a].get(counterpart, 0),
                            year,
                        )
                for target in location_targets.intersection(side_b_secondaries):
                    add_signal(target, side_a, counterpart_weight, year, source_type="ucdp")
                    country_counterpart_counts[target][side_a] += counterpart_weight
                    country_counterpart_signal_counts[target][side_a] += 1
                    country_counterpart_latest_year[target][side_a] = max(
                        country_counterpart_latest_year[target].get(side_a, 0),
                        year,
                    )

            extra_battle_targets = battle_targets - location_targets
            if len(side_a_secondaries) <= MAX_SECONDARY_ACTORS_FOR_COUNTERPART_INFERENCE and side_b:
                for target in extra_battle_targets.intersection(side_a_secondaries):
                    add_signal(target, side_b, counterpart_weight, year, source_type="ucdp")
                    country_counterpart_counts[target][side_b] += counterpart_weight
                    country_counterpart_signal_counts[target][side_b] += 1
                    country_counterpart_latest_year[target][side_b] = max(
                        country_counterpart_latest_year[target].get(side_b, 0),
                        year,
                    )
            if len(side_b_secondaries) <= MAX_SECONDARY_ACTORS_FOR_COUNTERPART_INFERENCE and side_a:
                for target in extra_battle_targets.intersection(side_b_secondaries):
                    add_signal(target, side_a, counterpart_weight, year, source_type="ucdp")
                    country_counterpart_counts[target][side_a] += counterpart_weight
                    country_counterpart_signal_counts[target][side_a] += 1
                    country_counterpart_latest_year[target][side_a] = max(
                        country_counterpart_latest_year[target].get(side_a, 0),
                        year,
                    )

    gdelt_path = data_dir / "gdelt_recent_events_raw.csv"
    iso_path = data_dir / "country_iso_lookup.csv"
    iso_to_country: dict[str, str] = {}
    if gdelt_path.exists() and iso_path.exists():
        iso = pd.read_csv(iso_path).dropna()
        iso_to_country = {str(row.iso3_code).upper(): str(row.country) for row in iso.itertuples(index=False)}
        gdelt = pd.read_csv(gdelt_path)
        for row in gdelt.itertuples(index=False):
            target = clean_country_name(getattr(row, "country", None))
            if target not in countries:
                continue
            event_root = str(getattr(row, "event_root_code", "")).zfill(2)
            if event_root not in CONFLICT_EVENT_ROOT_CODES:
                continue
            actor_codes = [getattr(row, "actor1_country_code", None), getattr(row, "actor2_country_code", None)]
            mentions = safe_float(getattr(row, "num_mentions", 1), 1.0) or 1.0
            tone = safe_float(getattr(row, "avg_tone", 0), 0.0) or 0.0
            goldstein = safe_float(getattr(row, "goldstein_scale", 0), 0.0) or 0.0
            year = None
            event_date = pd.to_datetime(getattr(row, "event_date", None), errors="coerce")
            if pd.notna(event_date):
                year = int(event_date.year)
            weight = (
                max(1.0, np.log1p(mentions))
                * (1.25 if tone < -2 else 1.0)
                * (1.15 if goldstein < -5 else 1.0)
            )
            for code in actor_codes:
                attacker = iso_to_country.get(str(code or "").upper())
                if attacker and attacker in countries and attacker != target:
                    add_signal(target, attacker, 0.12 * weight, year, source_type="gdelt")

    power_tiers = infer_power_tiers(countries, actor_role_weight, involvement_weight)

    def candidate_rows(
        target: str,
        counts: Counter[str],
        signal_counts: Counter[str],
        latest_years: dict[str, int],
        source: str,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        raw_total = float(sum(counts.values()))
        if raw_total <= 0:
            return [], []

        plausible: list[tuple[str, float]] = []
        blocked_entries: list[dict[str, object]] = []
        for attacker, weight in counts.most_common():
            if attacker == target:
                continue
            if source == "country-specific" and country_ucdp_signal_counts[target].get(attacker, 0) <= 0:
                continue
            if source == "regional fallback":
                target_region = region_lookup.get(target, "Unknown")
                regional_major_set = set(REGIONAL_MAJOR_POWERS.get(target_region, []))
                if attacker not in regional_major_set:
                    continue
            direct_count = int(signal_counts.get(attacker, 0))
            latest_year = latest_years.get(attacker)
            if (
                source == "country-specific"
                and latest_year is not None
                and (
                    latest_year < ATTACKER_LEGACY_SIGNAL_YEAR
                    or (latest_year < ATTACKER_RECENT_SIGNAL_YEAR and direct_count < 5)
                )
            ):
                blocked_entries.append(
                    {
                        "country": attacker,
                        "historical_weight": round(float(weight), 2),
                        "signal_count": direct_count,
                        "latest_signal_year": latest_year,
                        "reason": "blocked because the country-specific attacker signal is stale and too sparse for a current forecast",
                        "rejection_type": "recency",
                    }
                )
                continue
            ok, reason = plausible_attacker_target(attacker, target, power_tiers, direct_count, latest_year)
            if ok:
                plausible.append((attacker, float(weight)))
            elif reason:
                blocked_entries.append(
                    {
                        "country": attacker,
                        "historical_weight": round(float(weight), 2),
                        "signal_count": direct_count,
                        "latest_signal_year": latest_year,
                        "reason": reason,
                        "rejection_type": "plausibility",
                    }
                )

        filtered_total = float(sum(weight for _, weight in plausible))
        if filtered_total <= 0:
            return [], blocked_entries[:5]

        rows: list[dict[str, object]] = []
        rejected: list[dict[str, object]] = []
        for attacker, weight in plausible[:3]:
            direct_count = int(signal_counts.get(attacker, 0))
            confidence, strength, note = confidence_strength(direct_count, weight, filtered_total, source)
            latest_year = latest_years.get(attacker)
            counterpart_weight = float(country_counterpart_counts[target].get(attacker, 0.0))
            recency_text = f" Latest signal year: {latest_year}." if latest_year else ""
            explanation = (
                f"{source.title()} pattern after recency weighting and plausibility checks: "
                f"{attacker} contributes {weight / filtered_total * 100:.0f}% of filtered attacker signal. "
                f"{note}{recency_text}"
            )
            if counterpart_weight > 0:
                explanation += (
                    f" Part of the country-specific signal comes from battlefield locations where {attacker} "
                    f"appears as the sovereign counterpart to the target."
                )
            rows.append(
                {
                    "country": attacker,
                    "confidence": round(float(confidence), 3),
                    "historical_weight": round(float(weight), 2),
                    "signal_count": direct_count,
                    "latest_signal_year": latest_year,
                    "data_strength": strength,
                    "attacker_power_tier": round(float(power_tiers.get(attacker, 1.0)), 2),
                    "target_power_tier": round(float(power_tiers.get(target, 1.0)), 2),
                    "basis": source,
                    "explanation": explanation,
                    "counterpart_weight": round(counterpart_weight, 2),
                }
            )
        for attacker, weight in plausible[3:6]:
            rejected.append(
                {
                    "country": attacker,
                    "historical_weight": round(float(weight), 2),
                    "signal_count": int(signal_counts.get(attacker, 0)),
                    "latest_signal_year": latest_years.get(attacker),
                    "reason": "Not selected because stronger rivals carried more country-specific and recent weighted signal.",
                    "rejection_type": "lower_ranked",
                }
            )
        rejected.extend(blocked_entries[:4])
        if rows and blocked_entries:
            rows[0]["plausibility_filter_note"] = "; ".join(
                f"{entry['country']}: {entry['reason']}" for entry in blocked_entries[:3]
            )
        return rows, rejected

    def regional_major_power_rows(country: str) -> list[dict[str, object]]:
        region = region_lookup.get(country, "Unknown")
        candidates = [
            power
            for power in REGIONAL_MAJOR_POWERS.get(region, [])
            if power in countries and power != country and power_tiers.get(power, 0.0) >= 3.0
        ]
        rows = []
        for power in candidates[:3]:
            signal_weight = float(global_counts.get(power, 0.0))
            if signal_weight <= 0:
                continue
            ok, _ = plausible_attacker_target(
                power,
                country,
                power_tiers,
                int(global_signal_counts.get(power, 0)),
                global_latest_year.get(power),
            )
            if not ok:
                continue
            rows.append(
                {
                    "country": power,
                    "confidence": 0.25,
                    "historical_weight": round(signal_weight, 2),
                    "signal_count": int(global_signal_counts.get(power, 0)),
                    "latest_signal_year": global_latest_year.get(power),
                    "data_strength": "fallback",
                    "attacker_power_tier": round(float(power_tiers.get(power, 1.0)), 2),
                    "target_power_tier": round(float(power_tiers.get(country, 1.0)), 2),
                    "basis": "regional major-power fallback",
                    "explanation": (
                        f"No reliable country-specific attacker signal survived plausibility checks; "
                        f"{power} is retained only as a low-confidence regional major-power fallback."
                    ),
                }
            )
        return rows

    profiles: dict[str, dict] = {}
    for country in sorted(countries):
        source = "Insufficient Data"
        predicted_attackers = []
        rejected_candidates: list[dict[str, object]] = []
        source_specs = [
            (
                "country-specific",
                country_counts.get(country, Counter()),
                country_signal_counts.get(country, Counter()),
                country_ucdp_latest_year.get(country, {}),
            ),
            (
                "regional fallback",
                region_ucdp_counts.get(region_lookup.get(country, "Unknown"), Counter()),
                region_ucdp_signal_counts.get(region_lookup.get(country, "Unknown"), Counter()),
                region_ucdp_latest_year.get(region_lookup.get(country, "Unknown"), {}),
            ),
            (
                "global fallback",
                global_ucdp_counts,
                global_ucdp_signal_counts,
                global_ucdp_latest_year,
            ),
        ]
        for candidate_source, counts, signal_counts, latest_years in source_specs:
            predicted_attackers, rejected_candidates = candidate_rows(
                country,
                counts,
                signal_counts,
                latest_years,
                candidate_source,
            )
            if predicted_attackers:
                source = candidate_source
                break
        if not predicted_attackers:
            predicted_attackers = regional_major_power_rows(country)
            if predicted_attackers:
                source = "regional major-power fallback"
        if predicted_attackers and source != "country-specific":
            top_candidate = predicted_attackers[0]
            if float(top_candidate.get("confidence", 0.0) or 0.0) < 0.5 or int(top_candidate.get("signal_count", 0) or 0) < 2:
                predicted_attackers = []
                source = "Insufficient Data"
        profiles[country] = {
            "region": region_lookup.get(country, "Unknown"),
            "predicted_attackers": predicted_attackers,
            "rejected_candidates": rejected_candidates,
            "target_power_tier": round(float(power_tiers.get(country, 1.0)), 2),
            "fallback_source": source if predicted_attackers else "Insufficient Data",
        }
    return profiles


def classify_issue_theme(issue_text: object, conflict_name: object) -> str:
    issue = str(issue_text or "").lower()
    conflict = str(conflict_name or "").lower()
    text = f"{issue} {conflict}"
    is_karabakh = "artsakh" in conflict or "nagorno-karabakh" in conflict or "karabakh" in conflict
    if is_karabakh and any(term in issue for term in ["independence", "autonomy", "decentralization", "recognition"]):
        return "Artsakh/Nagorno-Karabakh status and recognition"
    if is_karabakh and any(term in issue for term in ["ethnic", "civil rights", "human rights", "language", "cultural", "citizenship"]):
        return "Armenian-Azerbaijani identity and minority rights"
    if is_karabakh and any(term in issue for term in ["executive", "democracy", "parliament", "constitution", "rule of law", "law and order"]):
        return "governance and security administration in Artsakh"
    if any(term in text for term in ["independence", "autonomy", "decentralization", "territor", "recognition", "border"]):
        return "territorial status, autonomy, and recognition"
    if any(term in text for term in ["ethnic", "civil rights", "human rights", "language", "cultural", "religious", "citizenship", "minority"]):
        return "identity, minority rights, and civil liberties"
    if any(term in text for term in ["oust", "executive", "democracy", "parliament", "constitution", "rule of law", "judicial", "law and order"]):
        return "governance, regime authority, and rule of law"
    if any(term in text for term in ["foreign", "intervention", "military support", "political support", "withdrawal", "proxy"]):
        return "foreign intervention and external support"
    if any(term in text for term in ["economic", "basic needs", "public services", "resources", "environment", "food", "water"]):
        return "economic stress, services, and resource access"
    if any(term in text for term in ["atrocities", "collective targeting", "revenge", "prisoners", "reprisal", "blasphemy"]):
        return "civilian protection, reprisals, and detention issues"
    if any(term in text for term in ["islamic state", "cps:", "jihad"]):
        return "armed movement ideology and state structure"
    return str(issue_text or "historic conflict grievance").strip() or "historic conflict grievance"


def build_issue_profiles(data_dir: Path, countries: set[str], region_lookup: dict[str, str]) -> dict[str, dict[str, object]]:
    """Build concise country conflict-driver summaries from the UCDP issue dataset."""
    country_counts: dict[str, Counter[str]] = defaultdict(Counter)
    region_counts: dict[str, Counter[str]] = defaultdict(Counter)
    issue_examples: dict[str, Counter[str]] = defaultdict(Counter)
    global_counts: Counter[str] = Counter()

    conflict_target_counts: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    battle_path = data_dir / "BattleDeaths_v25_1.csv"
    if battle_path.exists():
        battle = pd.read_csv(battle_path)
        for row in battle.itertuples(index=False):
            conflict_id = int(getattr(row, "conflict_id", -1))
            dyad_id = int(getattr(row, "dyad_id", -1))
            direct_targets = set(split_location_countries(getattr(row, "location_inc", ""), countries))
            supplemental_targets = set(split_location_countries(getattr(row, "battle_location", ""), countries))
            for target in direct_targets:
                conflict_target_counts[(conflict_id, dyad_id)][target] += 3.0
            for target in supplemental_targets - direct_targets:
                conflict_target_counts[(conflict_id, dyad_id)][target] += 1.0

    issues_path = data_dir / "ucdp_issues_dataset_dyadissueyear_232.csv"
    if issues_path.exists():
        issues = pd.read_csv(issues_path, sep=";")
        issues["year"] = pd.to_numeric(issues.get("year"), errors="coerce")
        latest_year = int(issues["year"].max()) if issues["year"].notna().any() else 2024
        for row in issues.dropna(subset=["year"]).itertuples(index=False):
            issue_text = str(getattr(row, "issue_text", "") or "").strip()
            if not issue_text or issue_text.lower() == "nan":
                continue
            conflict_name = str(getattr(row, "conflict", "") or "")
            conflict_id = safe_float(getattr(row, "conflict_id", None))
            dyad_id = safe_float(getattr(row, "dyad_id", None))
            targets = set(split_location_countries(getattr(row, "location", ""), countries))
            if conflict_id is not None and dyad_id is not None:
                targets.update(
                    target
                    for target, count in conflict_target_counts.get((int(conflict_id), int(dyad_id)), Counter()).items()
                    if count >= 2.0
                )
            if not targets:
                continue

            issue_theme = classify_issue_theme(issue_text, conflict_name)
            active = safe_float(getattr(row, "active_year", 0), 0.0) or 0.0
            year = int(getattr(row, "year"))
            recency = max(0.0, (year - 1989) / max(latest_year - 1989, 1))
            weight = 1.0 + 1.25 * active + 1.0 * recency
            for target in targets:
                country_counts[target][issue_theme] += weight
                region_counts[region_lookup.get(target, "Unknown")][issue_theme] += weight
                issue_examples[issue_theme][issue_text] += weight
                global_counts[issue_theme] += weight

    profiles: dict[str, dict[str, object]] = {}
    for country in sorted(countries):
        source = "country-specific UCDP issue history"
        counts = country_counts.get(country, Counter())
        if not counts:
            source = "regional UCDP issue fallback"
            counts = region_counts.get(region_lookup.get(country, "Unknown"), Counter())
        if not counts:
            source = "global UCDP issue fallback"
            counts = global_counts

        if counts:
            root_issues = [issue for issue, _ in counts.most_common(3)]
            issue_details = []
            for issue in root_issues:
                examples = [example for example, _ in issue_examples.get(issue, Counter()).most_common(2)]
                issue_details.append({"theme": issue, "examples": examples})
            summary = "; ".join(root_issues)
        else:
            root_issues = []
            issue_details = []
            source = "Insufficient Data"
            summary = "No country-specific UCDP issue profile is available; attacker ranking uses historical dyads and recent event signals."

        profiles[country] = {
            "root_issues": root_issues,
            "issue_details": issue_details,
            "issue_source": source,
            "summary": summary,
        }
    return profiles
def load_spillover_edge_lookup(data_dir: Path) -> dict[tuple[str, str], dict[str, object]]:
    edges_path = data_dir / "spillover_edges.csv"
    if not edges_path.exists():
        from war_impact.build_spillover_graph import build_spillover_graph

        build_spillover_graph(str(data_dir))

    if not edges_path.exists():
        return {}

    edges = pd.read_csv(edges_path)
    lookup: dict[tuple[str, str], dict[str, object]] = {}
    for row in edges.itertuples(index=False):
        lookup[(str(row.source_country), str(row.target_country))] = {
            "edge_category": str(row.edge_category),
            "geographic_weight": float(row.geographic_weight),
            "hard_geographic_edge": bool(int(row.hard_geographic_edge)),
            "default_display_edge": bool(int(row.default_display_edge)),
            "source_dataset": str(row.source_dataset),
            "notes": str(getattr(row, "notes", "") or ""),
        }
    return lookup


def build_spillover_outputs(
    records: list[dict],
    attacker_profiles: dict[str, dict],
    spillover_edges: dict[tuple[str, str], dict[str, object]],
) -> tuple[dict[str, list[dict]], dict[tuple[str, int], dict]]:
    def evidence_strength_label(score: float) -> str:
        if score >= 0.85:
            return "Strong"
        if score >= SPILLOVER_MIN_EVIDENCE_SCORE:
            return "Moderate"
        return "Weak"

    def edge_reason(edge: dict[str, object] | None) -> tuple[str | None, str | None]:
        if not edge:
            return None, None
        category = str(edge.get("edge_category", ""))
        if category == "land_border":
            return "direct geographic spillover", "direct geographic spillover"
        if category == "short_water_crossing":
            return "short-water geographic spillover", "short-water geographic spillover"
        if category in {"narrow_maritime", "maritime_near", "maritime_far"}:
            return "maritime proximity", "maritime proximity"
        return None, None

    by_year: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        by_year[int(record["year"])].append(record)

    spillover_by_country: dict[str, list[dict]] = defaultdict(list)
    adjusted: dict[tuple[str, int], dict] = {}
    inbound: dict[tuple[str, int], list[float]] = defaultdict(list)

    for year, rows in by_year.items():
        row_by_country = {str(row["country"]): row for row in rows}
        max_deaths = max(float(row.get("display_deaths", row.get("predicted_deaths", 0.0)) or 0.0) for row in rows) or 1.0
        for source in rows:
            source_country = str(source["country"])
            source_region = attacker_profiles.get(source_country, {}).get("region", "Unknown")
            source_risk = float(source.get("risk_score", 0.0))
            source_deaths = float(source.get("display_deaths", source.get("predicted_deaths", 0.0)) or 0.0)
            if source_risk < 15 and source_deaths <= 0:
                continue
            candidates: list[dict] = []
            attacker_names = {
                item["country"]
                for item in attacker_profiles.get(source_country, {}).get("predicted_attackers", [])
                if item.get("country")
            }
            for target in rows:
                target_country = str(target["country"])
                if target_country == source_country:
                    continue
                edge = spillover_edges.get((source_country, target_country))
                edge_category = str(edge.get("edge_category")) if edge else None
                geographic_weight = float(edge.get("geographic_weight", 0.0)) if edge else 0.0
                hard_geographic_edge = bool(edge.get("hard_geographic_edge", False)) if edge else False
                same_region = attacker_profiles.get(target_country, {}).get("region", "Unknown") == source_region
                attacker_link = target_country in attacker_names
                reverse_attacker_names = {
                    item["country"]
                    for item in attacker_profiles.get(target_country, {}).get("predicted_attackers", [])
                    if item.get("country")
                }
                reverse_link = source_country in reverse_attacker_names
                if not edge and not same_region and not attacker_link and not reverse_link:
                    continue
                target_base = float(target.get("risk_score", 0.0))
                target_live = float(target.get("live_warning_risk_score", 0.0) or 0.0)
                target_refugee_inflow = float(target.get("hum_refugee_inflow", 0.0) or 0.0)
                target_hosting_pressure = float(target.get("hum_hosting_pressure", 0.0) or 0.0)
                target_displacement_pressure = float(target.get("hum_displacement_pressure", 0.0) or 0.0)
                target_regional_war = float(target.get("regional_war_pressure_score", 0.0) or 0.0)
                source_refugee_outflow = float(source.get("hum_refugee_outflow", 0.0) or 0.0)
                source_armed_regional = float(source.get("armed_regional_pressure", 0.0) or 0.0)
                source_live = float(source.get("live_warning_risk_score", 0.0) or 0.0)

                humanitarian_link = (
                    (
                        edge
                        or attacker_link
                        or reverse_link
                        or same_region
                    )
                    and (
                        target_refugee_inflow >= 5000
                        or target_hosting_pressure >= 0.5
                        or target_displacement_pressure >= 0.5
                        or source_refugee_outflow >= 5000
                    )
                )
                security_link = (
                    target_live >= 40.0
                    or target_base >= 35.0
                    or target_regional_war >= 40.0
                    or source_armed_regional >= 1.0
                    or source_live >= 45.0
                )
                evidence_score = 0.0
                reasons = []
                primary_channel = None
                geo_reason, inferred_channel = edge_reason(edge)
                if hard_geographic_edge and geo_reason:
                    evidence_score += 0.42 if edge_category == "land_border" else 0.34
                    reasons.append(geo_reason)
                    primary_channel = inferred_channel
                elif edge and geo_reason:
                    evidence_score += 0.16 + 0.10 * geographic_weight
                    reasons.append(geo_reason)
                    primary_channel = inferred_channel
                if attacker_link or reverse_link:
                    evidence_score += 0.28
                    reasons.append("historical attacker-target linkage")
                    primary_channel = primary_channel or "historical adversary linkage"
                if humanitarian_link:
                    evidence_score += 0.18
                    reasons.append("humanitarian/displacement connection")
                    primary_channel = primary_channel or "humanitarian or refugee pressure"
                if security_link and (edge or attacker_link or reverse_link or same_region):
                    evidence_score += 0.13
                    reasons.append("shared security pressure")
                    primary_channel = primary_channel or "security or military exposure"
                if same_region:
                    evidence_score += 0.04
                    reasons.append(f"same region ({source_region})")
                    primary_channel = primary_channel or "regional background pressure"
                if source_risk >= 60 and source_deaths >= 1000:
                    evidence_score += 0.08
                    reasons.append("high-source conflict burden")

                evidence_label = evidence_strength_label(evidence_score)
                has_hard_trigger = (
                    hard_geographic_edge
                    or attacker_link
                    or reverse_link
                    or (edge and humanitarian_link)
                    or (edge and security_link)
                )
                include_in_adjustment = evidence_score >= SPILLOVER_MIN_EVIDENCE_SCORE and has_hard_trigger
                source_pressure = 0.45 * source_risk + 35.0 * min(np.log1p(source_deaths) / np.log1p(max_deaths), 1.0)
                if hard_geographic_edge and (attacker_link or reverse_link):
                    link_multiplier = 1.24
                elif hard_geographic_edge:
                    link_multiplier = 1.02 + 0.15 * geographic_weight
                elif attacker_link or reverse_link:
                    link_multiplier = 0.86
                elif edge and humanitarian_link:
                    link_multiplier = 0.64
                elif edge and security_link:
                    link_multiplier = 0.58
                elif same_region and security_link:
                    link_multiplier = 0.28
                else:
                    link_multiplier = 0.16
                increase = min(10.0, max(0.0, source_pressure * link_multiplier * 0.018 * max(evidence_score, 0.15)))
                if increase < SPILLOVER_OUTPUT_THRESHOLD:
                    continue
                adjusted_risk = min(100.0, target_base + increase)
                if include_in_adjustment:
                    inbound[(target_country, year)].append(increase)
                candidates.append(
                    {
                        "year": year,
                        "source_country": source_country,
                        "neighbor": target_country,
                        "relationship": ", ".join(reasons),
                        "base_risk": round(target_base, 2),
                        "spillover_risk_increase": round(increase, 2),
                        "adjusted_risk": round(adjusted_risk, 2),
                        "confidence": round(min(0.95, 0.35 + increase / 50.0), 3),
                        "evidence_strength": evidence_label,
                        "evidence_score": round(evidence_score, 3),
                        "included_in_adjustment": include_in_adjustment,
                        "primary_channel": primary_channel or "regional background pressure",
                        "geographic_edge_type": edge_category,
                        "hard_geographic_edge": hard_geographic_edge,
                        "explanation": (
                            f"Risk transfer from {source_country}: {', '.join(reasons)}. "
                            f"Broad regional background is treated as weak context and cannot trigger adjusted spillover on its own."
                        ),
                    }
                )
            spillover_by_country[source_country].extend(
                sorted(candidates, key=lambda item: item["spillover_risk_increase"], reverse=True)[:5]
            )

        for country, row in row_by_country.items():
            inbound_increases = inbound.get((country, year), [])
            if inbound_increases:
                strongest = sorted(inbound_increases, reverse=True)[:3]
                retained_risk = float(np.prod([1.0 - min(value, 95.0) / 100.0 for value in strongest]))
                increase = min(22.0, 100.0 * (1.0 - retained_risk))
            else:
                increase = 0.0
            base_risk = float(row.get("risk_score", 0.0))
            base_deaths = float(row.get("display_deaths", row.get("predicted_deaths", 0.0)) or 0.0)
            adjusted[(country, year)] = {
                "adjusted_risk_score": round(min(100.0, base_risk + increase), 2),
                "adjusted_predicted_deaths": round(base_deaths * (1.0 + increase / 100.0), 2),
                "spillover_risk_increase": round(increase, 2),
            }

    for country, rows in spillover_by_country.items():
        rows.sort(
            key=lambda item: (
                SPILLOVER_CHANNEL_PRIORITY.get(str(item.get("primary_channel", "")), 0),
                float(item.get("evidence_score", 0.0)),
                float(item.get("spillover_risk_increase", 0.0)),
            ),
            reverse=True,
        )
        spillover_by_country[country] = rows[:5]

    return dict(spillover_by_country), adjusted


def latest_conflict_snapshot(data_dir: Path) -> pd.DataFrame | None:
    features_path = data_dir / "conflict_features.csv"
    if not features_path.exists():
        return None

    features = pd.read_csv(features_path)
    features["year"] = pd.to_datetime(features["year"]).dt.year
    snapshot = (
        features.sort_values(["country", "year"])
        .groupby("country", as_index=False)
        .tail(1)[
            [
                "country",
                "primary_region_name",
                "war_presence",
                "state_death_share",
                "non_state_death_share",
                "onesided_death_share",
                "regional_conflict_deaths_excl_self",
                "regional_war_pressure_score",
                "armed_regional_pressure",
                "hum_refugee_inflow",
                "hum_hosting_pressure",
                "hum_displacement_pressure",
                "hum_refugee_outflow",
                "gdelt_conflict_event_count",
            ]
        ]
        .copy()
    )
    return snapshot


def classify_news_category(url_text: str, event_root_code: str) -> str:
    if PEACE_NEWS_KEYWORDS.search(url_text):
        return "peace"
    if HUMANITARIAN_NEWS_KEYWORDS.search(url_text):
        return "humanitarian impact"
    if PROTEST_NEWS_KEYWORDS.search(url_text) or event_root_code in {"14"}:
        return "protests"
    if MILITARY_NEWS_KEYWORDS.search(url_text) or event_root_code in {"18", "19", "20"}:
        return "military activity"
    return "escalation"


def build_article_index(data_dir: Path) -> dict[str, dict[str, object]]:
    raw_path = data_dir / "gdelt_recent_events_raw.csv"
    if not raw_path.exists():
        return {}

    raw = pd.read_csv(raw_path)
    raw["event_date_dt"] = pd.to_datetime(raw.get("event_date"), errors="coerce")
    if raw["event_date_dt"].notna().any():
        latest_date = raw["event_date_dt"].max()
        raw = raw[raw["event_date_dt"] >= latest_date - pd.Timedelta(days=45)].copy()

    raw["event_root_code"] = raw["event_root_code"].fillna("").astype(str).str.zfill(2)
    raw["source_url_text"] = raw["source_url"].fillna("").astype(str)
    normalized_url_text = raw["source_url_text"].str.replace(r"[-_/?.=&]+", " ", regex=True)
    raw["is_conflict_event"] = raw["event_root_code"].isin(CONFLICT_EVENT_ROOT_CODES).astype(int)
    raw["has_conflict_keyword"] = normalized_url_text.str.contains(CORE_CONFLICT_NEWS_KEYWORDS, na=False)
    raw["has_local_crime_keyword"] = normalized_url_text.str.contains(LOCAL_CRIME_NEWS_KEYWORDS, na=False)
    raw["has_local_context_allowlist"] = normalized_url_text.str.contains(LOCAL_CONTEXT_ALLOWLIST_KEYWORDS, na=False)
    raw["has_hard_non_conflict_context"] = normalized_url_text.str.contains(HARD_NON_CONFLICT_NEWS_KEYWORDS, na=False)
    raw = raw[
        (raw["is_conflict_event"] == 1)
        & raw["has_conflict_keyword"]
        & (~raw["has_local_crime_keyword"] | raw["has_local_context_allowlist"])
        & ~raw["has_hard_non_conflict_context"]
    ].copy()
    if raw.empty:
        return {}
    raw["event_root_code"] = raw["event_root_code"].fillna("").astype(str).str.zfill(2)
    raw["news_category"] = [
        classify_news_category(url_text, event_root_code)
        for url_text, event_root_code in zip(raw["source_url_text"], raw["event_root_code"], strict=False)
    ]
    raw["conflict_intensity_signal"] = (
        1.0
        + np.log1p(pd.to_numeric(raw.get("num_mentions"), errors="coerce").fillna(0.0)) / 5.0
        + pd.to_numeric(raw.get("quad_class"), errors="coerce").fillna(0.0).clip(lower=0.0) / 4.0
        + pd.to_numeric(raw.get("goldstein_scale"), errors="coerce").fillna(0.0).clip(upper=0.0).abs() / 8.0
        + pd.to_numeric(raw.get("avg_tone"), errors="coerce").fillna(0.0).clip(upper=0.0).abs() / 12.0
    )
    grouped = (
        raw.groupby(["country", "source_url"], as_index=False)
        .agg(
            mentions=("num_mentions", "sum"),
            articles=("num_articles", "sum"),
            conflict_events=("is_conflict_event", "sum"),
            conflict_intensity=("conflict_intensity_signal", "sum"),
            avg_tone=("avg_tone", "mean"),
            last_event_date=("event_date", "max"),
            category=("news_category", lambda values: Counter(values).most_common(1)[0][0] if len(values) else "escalation"),
        )
        .sort_values(
            ["country", "conflict_intensity", "conflict_events", "mentions", "articles", "last_event_date"],
            ascending=[True, False, False, False, False, False],
        )
    )

    articles: dict[str, dict[str, object]] = {}
    for country, country_df in grouped.groupby("country"):
        rows: list[dict] = []
        for row in country_df.head(5).itertuples(index=False):
            host = urlparse(str(row.source_url)).netloc
            rows.append(
                {
                    "url": str(row.source_url),
                    "host": host,
                    "mentions": int(row.mentions),
                    "articles": int(row.articles),
                    "conflict_events": int(row.conflict_events),
                    "conflict_intensity": round(float(row.conflict_intensity), 2),
                    "avg_tone": float(row.avg_tone),
                    "last_event_date": str(row.last_event_date),
                    "category": str(row.category),
                }
            )
        category_counts = Counter(country_df["category"].tolist())
        weighted_counts = (
            country_df.groupby("category")["conflict_intensity"].sum().to_dict()
            if not country_df.empty
            else {}
        )
        escalation_weight = float(weighted_counts.get("escalation", 0.0) + weighted_counts.get("military activity", 0.0))
        peace_weight = float(weighted_counts.get("peace", 0.0))
        protest_weight = float(weighted_counts.get("protests", 0.0))
        avg_tone = float(country_df["avg_tone"].mean()) if country_df["avg_tone"].notna().any() else 0.0
        if peace_weight > escalation_weight * 1.15 and avg_tone > -1.5:
            direction = "decreasing"
        elif escalation_weight > max(peace_weight * 1.25, 2.5) or (avg_tone < -3 and escalation_weight >= 2.0):
            direction = "increasing"
        else:
            direction = "mixed"
        summary_bits = []
        if escalation_weight > 0:
            summary_bits.append(f"{int(round(escalation_weight))} weighted escalation or military signals")
        if protest_weight > 0:
            summary_bits.append(f"{int(round(protest_weight))} protest-related signals")
        if peace_weight > 0:
            summary_bits.append(f"{int(round(peace_weight))} peace or negotiation signals")
        if not summary_bits:
            summary_bits.append("few recent conflict-relevant articles")
        summary = (
            f"Recent signals suggest {direction} risk because the GDELT feed shows "
            f"{', '.join(summary_bits)} over the latest 45-day window."
        )
        articles[str(country)] = {
            "articles": rows,
            "direction": direction,
            "category_counts": dict(category_counts),
            "summary": summary,
            "average_tone": round(avg_tone, 2),
        }
    return articles


def issue_context_logic(issue_profile: dict[str, object]) -> tuple[str, list[str]]:
    root_issues = [str(item) for item in issue_profile.get("root_issues", []) if item]
    summary = str(issue_profile.get("summary", "") or "")
    combined = " ".join(root_issues + [summary]).lower()
    if any(term in combined for term in ["karabakh", "artsakh"]):
        return (
            "The conflict profile is anchored in the unresolved Nagorno-Karabakh / Artsakh dispute, which keeps territorial control and security guarantees politically salient.",
            ["territorial status", "ceasefire instability", "identity and minority-rights grievances"],
        )
    if any(term in combined for term in ["territorial", "border", "autonomy", "recognition"]):
        return (
            "Territorial status and border control are the dominant structural drivers in the historical issue profile.",
            ["territorial claims", "cross-border security pressure", "recognition or autonomy disputes"],
        )
    if any(term in combined for term in ["identity", "minority", "rights", "ethnic", "cultural"]):
        return (
            "Identity and minority-rights disputes remain a central source of political friction in the historical record.",
            ["identity grievances", "minority protection", "contested local governance"],
        )
    if any(term in combined for term in ["governance", "regime", "rule of law", "authority"]):
        return (
            "Governance and regime-authority disputes are prominent in the conflict history for this country.",
            ["state legitimacy", "security-sector pressure", "rule-of-law erosion"],
        )
    if any(term in combined for term in ["economic", "services", "resources", "food", "water"]):
        return (
            "Economic stress and access to services appear repeatedly in the issue profile, increasing fragility under conflict pressure.",
            ["livelihood disruption", "service access", "resource competition"],
        )
    return (
        "The historical issue profile points to recurring conflict grievances rather than a one-off shock.",
        ["historical grievance persistence", "security pressure", "institutional strain"],
    )


def regional_context_logic(region: str) -> str:
    mapping = {
        "Europe": "The regional environment matters because nearby state competition, frozen conflicts, and alliance politics can reactivate otherwise contained disputes.",
        "Middle East": "The regional environment matters because interstate rivalry, proxy competition, and security spillovers regularly intensify domestic and cross-border crises.",
        "Asia": "The regional environment matters because border disputes, great-power competition, and strategic trade routes create persistent escalation pathways.",
        "Africa": "The regional environment matters because cross-border armed groups, refugee flows, and weak border administration often transmit instability.",
        "Americas": "The regional environment matters because violence can spill across borders through armed networks, migration pressure, and political polarization rather than only formal interstate war.",
        "Oceania": "Regional isolation lowers some spillover channels, but strategic alignment and maritime disputes can still affect local conflict risk.",
    }
    return mapping.get(region, "Regional dynamics matter because neighboring instability and external alignments can raise local conflict pressure.")


def build_country_context_summary(
    country: str,
    region: str,
    issue_profile: dict[str, object],
    top_attacker: dict[str, object] | None,
) -> dict[str, object]:
    issue_summary, driver_list = issue_context_logic(issue_profile)
    attacker_text = (
        f"The most plausible external attacker in the current model view is {top_attacker.get('country')}."
        if top_attacker
        else "No single external attacker dominates after the plausibility and signal-strength checks."
    )
    return {
        "summary": f"{country}'s forecast reflects long-running conflict drivers rather than a purely statistical spike. {issue_summary} {regional_context_logic(region)} {attacker_text}",
        "historical_pattern": issue_summary,
        "regional_context": regional_context_logic(region),
        "typical_drivers": driver_list,
    }


def build_attacker_reasoning(
    target: str,
    attacker: dict[str, object],
    rejected_candidates: list[dict[str, object]],
    profile: dict[str, object],
    issue_profile: dict[str, object],
) -> dict[str, object]:
    attacker_name = str(attacker.get("country", "Unknown"))
    weight = float(attacker.get("historical_weight", 0.0) or 0.0)
    target_tier = float(attacker.get("target_power_tier", profile.get("target_power_tier", 1.0)) or 1.0)
    attacker_tier = float(attacker.get("attacker_power_tier", 1.0) or 1.0)
    signal_count = int(attacker.get("signal_count", 0) or 0)
    latest_year = attacker.get("latest_signal_year")
    counterpart_weight = float(attacker.get("counterpart_weight", 0.0) or 0.0)
    total_weight = sum(float(item.get("historical_weight", 0.0) or 0.0) for item in profile.get("predicted_attackers", [])) or weight or 1.0
    share = weight / total_weight
    issue_summary, _ = issue_context_logic(issue_profile)

    historical_text = (
        f"{attacker_name} carries {share * 100:.0f}% of the filtered attacker signal against {target}, so it dominates the historical directional pattern used by the model."
        if share >= 0.45
        else f"{attacker_name} remains historically involved, but the dominance margin is limited and should be read cautiously."
    )
    if counterpart_weight > 0:
        historical_text += " Part of that signal comes from dyad locations where the other sovereign counterpart appears in the same battlefield geography."

    tier_gap = attacker_tier - target_tier
    if tier_gap >= 0.8:
        military_text = f"The plausibility layer sees {attacker_name} as materially stronger than {target} on the model's power-tier proxy, which supports offensive feasibility."
    elif tier_gap >= 0.0:
        military_text = f"The model rates {attacker_name} as at least comparable to {target} in power-tier terms, so it is not downweighted as a weaker actor."
    else:
        military_text = f"{attacker_name} is not stronger than {target} in the power-tier proxy, so its selection depends more on historical directionality than raw capacity."

    if latest_year is None:
        recent_text = "Recent activity is weak in the available signal, so the attacker rank relies more on accumulated historical pattern than fresh escalation data."
    elif int(latest_year) >= 2024:
        recent_text = f"Recent hostile or conflict-linked signals persist into {int(latest_year)}, which supports current relevance rather than only legacy history."
    elif int(latest_year) >= 2015:
        recent_text = f"The latest meaningful signal is from {int(latest_year)}, so the rivalry is recent enough to remain actionable but not fully real-time."
    else:
        recent_text = f"The latest signal is old ({int(latest_year)}), which lowers confidence even if the historical pattern still points toward {attacker_name}."

    political_text = f"Political direction is inferred from the conflict-issue profile rather than from a dedicated leadership-intent model. {issue_summary}"
    regional_text = regional_context_logic(str(profile.get("region", "Unknown")))

    why_this = " ".join([historical_text, military_text, recent_text, political_text, regional_text])

    alternatives: list[str] = []
    for rejected in rejected_candidates[:3]:
        rejected_name = str(rejected.get("country", "Unknown"))
        reason = str(rejected.get("reason", "weaker evidence")).rstrip(".")
        if reason.lower().startswith("not selected because "):
            reason = reason[len("not selected because "):]
        alternatives.append(f"{rejected_name} is not selected because {reason.lower()}.")
    if not alternatives:
        alternatives.append("No alternative rival produced enough weighted signal to displace the selected attacker.")

    return {
        "why_this_attacker": why_this,
        "why_others_not_selected": " ".join(alternatives),
        "categories": {
            "historical_dominance": historical_text,
            "military_capacity": military_text,
            "recent_activity": recent_text,
            "political_direction": political_text,
            "regional_dynamics": regional_text,
        },
    }


def build_risk_driver_breakdown(record: dict[str, object]) -> list[dict[str, object]]:
    components = compute_risk_score_components(
        conflict_probability=float(record.get("conflict_probability", 0.0) or 0.0),
        armed_conflict_probability=float(record.get("armed_conflict_probability", 0.0) or 0.0),
        high_intensity_probability=float(record.get("high_intensity_probability", 0.0) or 0.0),
        war_presence=float(record.get("war_presence", 0.0) or 0.0),
        state_relevance_score=float(record.get("state_relevance_score", 0.0) or 0.0),
        regional_pressure_score=float(record.get("regional_pressure_score", 0.0) or 0.0),
        live_warning_risk_score=record.get("live_warning_risk_score"),
    )
    drivers = [
        {
            "label": "Armed-conflict structure",
            "score": round(components["structural_component"] * 100.0, 2),
            "explanation": "This reflects the combined probability of state-based conflict, broader conflict presence, and higher-intensity escalation after applying the state-relevance scaler.",
        },
        {
            "label": "Regional pressure",
            "score": round(components["regional_component"] * 100.0, 2),
            "explanation": "This reflects conflict burden in the surrounding region and the chance of spillover pressure from nearby instability.",
        },
        {
            "label": "Live warning signals",
            "score": round(components["live_component"] * 100.0, 2),
            "explanation": "This reflects recent GDELT escalation, military, protest, and hostile-event pressure in the live news layer.",
        },
        {
            "label": "Conflict persistence",
            "score": round(components["persistence_component"] * 100.0, 2),
            "explanation": "This captures whether the country is already in or near a persistent conflict state rather than starting from a clean baseline.",
        },
    ]
    if components["severity_bonus"] > 0:
        drivers.append(
            {
                "label": "Escalation bonus",
                "score": round(components["severity_bonus"] * 100.0, 2),
                "explanation": "This bonus activates when structural conflict probabilities and current live/regional escalation signals line up at the same time.",
            }
        )
    drivers = [driver for driver in drivers if driver["score"] > 0]
    return sorted(drivers, key=lambda item: float(item["score"]), reverse=True)[:3]


def build_prediction_confidence(record: dict[str, object]) -> tuple[str, str]:
    attacker_source = str(record.get("attacker_prediction_source", ""))
    signal_count = int(record.get("attacker_signal_count", 0) or 0)
    armed_prob = float(record.get("armed_conflict_probability", 0.0) or 0.0)
    high_prob = float(record.get("high_intensity_probability", 0.0) or 0.0)
    live_score = float(record.get("live_warning_risk_score", 0.0) or 0.0)
    has_articles = int(record.get("article_count", 0) or 0) > 0

    if attacker_source == "country-specific" and signal_count >= 4 and (armed_prob >= 0.45 or live_score >= 45):
        return "High", "Confidence is higher because the attacker ranking is country-specific, signal counts are not sparse, and the structural model is reinforced by current conflict indicators."
    if "fallback" in attacker_source or signal_count <= 1:
        return "Low", "Confidence is lower because the attacker view depends on fallback logic or very limited directional signal, so the result is more approximate than country-specific."
    if armed_prob < 0.20 and high_prob < 0.15 and not has_articles:
        return "Low", "Confidence is lower because the forecast is built on weak escalation probabilities and thin recent-event support."
    return "Medium", "Confidence is moderate: the model has usable historical and structural evidence, but the signal is not dominant enough to treat the forecast as highly certain."


def build_validation_note(record: dict[str, object]) -> str:
    model_deaths = float(record.get("model_predicted_deaths", record.get("predicted_deaths", 0.0)) or 0.0)
    display_deaths = float(record.get("display_deaths", model_deaths) or 0.0)
    live_score = float(record.get("live_warning_risk_score", 0.0) or 0.0)
    if str(record.get("death_data_status")) == "reported_recent_overlay" and display_deaths > max(model_deaths * 1.2, model_deaths + 100):
        return (
            "Reality-check note: recent reported fatalities are materially above the historical-model baseline, so the dashboard uses a real-time overlay. "
            "This usually means the trained annual model is lagging a fast-moving escalation that is visible in current reporting but not yet in the historical panel."
        )
    if live_score >= 70 and float(record.get("risk_score", 0.0) or 0.0) < 45:
        return (
            "Reality-check note: live news pressure is materially higher than the structural annual risk score. "
            "This can happen when fresh escalation appears after the end of the historical training window."
        )
    return (
        "Reality-check note: this row is mainly model-driven. Annual structural training data are historical, while recent live signals are used as an overlay rather than a full real-time retraining target."
    )


def build_mdg_goal_explanation(record: dict[str, object], key: str, impact: dict[str, object], issue_profile: dict[str, object]) -> dict[str, object]:
    goal = MDG_GOAL_LOOKUP.get(key)
    goal_name = str(impact.get("goal", key))
    indicator_label = str(impact.get("indicator_label", "selected indicator"))
    no_war_value = safe_float(impact.get("display_no_war_value", impact.get("no_war_value")), 0.0) or 0.0
    war_value = safe_float(impact.get("display_war_value", impact.get("war_forecast_value")), 0.0) or 0.0
    difference = safe_float(impact.get("display_difference", impact.get("scenario_difference")), 0.0) or 0.0
    risk_score = float(record.get("risk_score", 0.0) or 0.0)
    deaths = float(record.get("display_deaths", record.get("predicted_deaths", 0.0)) or 0.0)
    driver_map = {
        "mdg1": ["livelihood disruption", "food and market access shocks", "household income loss under displacement"],
        "mdg2": ["school disruption", "displacement-driven dropout", "teacher and service interruption"],
        "mdg3": ["reduced female economic participation", "security-related mobility constraints", "higher vulnerability to gendered harm"],
        "mdg4": ["child health-service disruption", "falling vaccination continuity", "malnutrition and displacement effects"],
        "mdg5": ["maternal care disruption", "reduced safe-delivery access", "strain on reproductive-health services"],
        "mdg6": ["damaged health-system capacity", "weaker disease surveillance", "treatment interruption in conflict areas"],
        "mdg7": ["water and sanitation stress", "environmental damage around conflict zones", "resource-management disruption"],
        "mdg8": ["trade disruption", "aid dependence and fiscal stress", "weaker external connectivity and recovery support"],
    }
    drivers = driver_map.get(key, ["service disruption", "institutional strain", "conflict-related welfare loss"])
    issue_summary, _ = issue_context_logic(issue_profile)
    scenario_text = (
        f"For {indicator_label}, the no-war scenario is {no_war_value:.2f} and the war scenario is {war_value:.2f}, a difference of {difference:+.2f}."
    )
    why_text = (
        f"{goal_name} is affected because conflict raises pressure on {drivers[0]}, {drivers[1]}, and {drivers[2]}. "
        f"{issue_summary} The dashboard scales this scenario using risk {risk_score:.1f}/100 and {deaths:,.0f} fatalities used in the selected forecast view."
    )
    return {
        "why_affected": why_text,
        "war_vs_no_war_summary": scenario_text,
        "impact_drivers": drivers,
        "goal_description": goal.description if goal else "",
    }


def apply_mdg_values(records: list[dict], data_dir: Path) -> dict[str, object]:
    mdg_path = data_dir / "mdg_proxies.csv"
    coverage = {"status": "missing_file", "indicators": MDG_COLUMNS, "filled_values": 0, "missing_values": 0}
    if not mdg_path.exists():
        for record in records:
            record["mdg_data_status"] = "Insufficient Data"
            record["mdg_source_years"] = {}
            for column in MDG_COLUMNS:
                record[column] = None
        coverage["missing_values"] = len(records) * len(MDG_COLUMNS)
        return coverage

    mdg = pd.read_csv(mdg_path)
    mdg["country"] = mdg["country"].fillna("").map(normalize_country_name)
    mdg["year"] = pd.to_numeric(mdg["year"], errors="coerce")
    mdg = mdg.dropna(subset=["country", "year"])
    mdg["year"] = mdg["year"].astype(int)
    available_columns = [column for column in MDG_COLUMNS if column in mdg.columns]
    for column in available_columns:
        mdg[column] = pd.to_numeric(mdg[column], errors="coerce")

    grouped = {country: frame.sort_values("year") for country, frame in mdg.groupby("country")}
    filled = 0
    missing = 0
    for record in records:
        country = normalize_country_name(str(record["country"]))
        year = int(record["year"])
        country_mdg = grouped.get(country)
        source_years: dict[str, int] = {}
        for column in MDG_COLUMNS:
            value = None
            source_year = None
            if country_mdg is not None and column in available_columns:
                valid = country_mdg[["year", column]].dropna(subset=[column])
                if not valid.empty:
                    prior = valid[valid["year"] <= year]
                    nearest = prior.iloc[-1] if not prior.empty else valid.iloc[(valid["year"] - year).abs().argsort().iloc[0]]
                    value = float(nearest[column])
                    source_year = int(nearest["year"])
            record[column] = value
            if source_year is not None:
                source_years[column] = source_year
                filled += 1
            else:
                missing += 1
        record["mdg_source_years"] = source_years
        record["mdg_data_status"] = "nearest_available_year" if source_years else "Insufficient Data"

    coverage.update(
        {
            "status": "ok",
            "source_year_min": int(mdg["year"].min()) if not mdg.empty else None,
            "source_year_max": int(mdg["year"].max()) if not mdg.empty else None,
            "filled_values": filled,
            "missing_values": missing,
        }
    )
    return coverage


def apply_recent_fatality_overlays(records: list[dict], data_dir: Path) -> pd.DataFrame:
    overlays, _ = aggregate_recent_fatalities(data_dir)
    validation_rows: list[dict[str, object]] = []
    for record in records:
        country = str(record["country"])
        year = int(record["year"])
        model_deaths = float(record.get("model_predicted_deaths", record.get("predicted_deaths", 0.0)) or 0.0)
        model_risk = float(record.get("risk_score", 0.0) or 0.0)
        record["model_predicted_deaths"] = model_deaths
        record["model_risk_score"] = model_risk

        overlay = overlays.get((country, year))
        if overlay:
            reported_fatalities = float(overlay["reported_fatalities"])
            reported_casualties = float(overlay["reported_casualties"])
            display_deaths = max(model_deaths, reported_fatalities)
            observed_risk = round(min(100.0, 30.0 + 70.0 * (np.log1p(display_deaths) / np.log1p(10000.0))), 2)
            record["reported_fatalities"] = reported_fatalities
            record["reported_casualties"] = reported_casualties
            record["display_deaths"] = display_deaths
            record["death_data_status"] = "reported_recent_overlay"
            record["fatality_sources"] = overlay["source_names"]
            record["fatality_source_urls"] = overlay["source_urls"]
            record["fatality_notes"] = overlay["notes"]
            overlay_articles: list[dict[str, object]] = []
            source_names = [item.strip() for item in str(overlay["source_names"]).split(";") if item.strip()]
            source_urls = [item.strip() for item in str(overlay["source_urls"]).split(";") if item.strip()]
            for index, source_url in enumerate(source_urls):
                overlay_articles.append(
                    {
                        "url": source_url,
                        "host": source_names[index] if index < len(source_names) else urlparse(source_url).netloc,
                        "mentions": None,
                        "articles": None,
                        "conflict_events": None,
                        "avg_tone": None,
                        "last_event_date": str(overlay["source_dates"]),
                    }
                )
            if overlay_articles:
                existing_articles = list(record.get("articles", []))
                record["articles"] = overlay_articles + existing_articles
                record["article_count"] = len(record["articles"])
            record["risk_score"] = max(model_risk, observed_risk)
            record["conflict_probability"] = max(float(record.get("conflict_probability", 0.0) or 0.0), 0.99)
            record["armed_conflict_probability"] = max(float(record.get("armed_conflict_probability", 0.0) or 0.0), 0.95)
            record["high_intensity_probability"] = max(float(record.get("high_intensity_probability", 0.0) or 0.0), 0.95)
            record["narrative"] = (
                f"For {country} in {year}, recent reported fatalities are used as a nowcast overlay "
                f"({display_deaths:,.0f} reported deaths) because they exceed the pure model forecast of "
                f"{model_deaths:,.0f}. {record.get('narrative', '')}"
            )
        else:
            reported_fatalities = None
            display_deaths = model_deaths
            record["reported_fatalities"] = None
            record["reported_casualties"] = None
            record["display_deaths"] = display_deaths
            record["death_data_status"] = "model_forecast"
            record["fatality_sources"] = ""
            record["fatality_source_urls"] = ""
            record["fatality_notes"] = ""

        gap = None if reported_fatalities is None else float(reported_fatalities - model_deaths)
        validation_rows.append(
            {
                "country": country,
                "year": year,
                "model_predicted_deaths": model_deaths,
                "reported_fatalities": reported_fatalities,
                "display_deaths": display_deaths,
                "gap_reported_minus_model": gap,
                "death_data_status": record["death_data_status"],
                "sources": record["fatality_sources"],
            }
        )
    return pd.DataFrame(validation_rows)


def scale_mdg_impacts_for_record(record: dict) -> None:
    """Scale model MDG harm deltas by the dashboard conflict exposure used for the same row."""
    impacts = record.get("mdg_impacts")
    if not isinstance(impacts, dict) or not impacts:
        return

    year = int(record.get("year", 0) or 0)
    deaths = float(record.get("display_deaths", record.get("predicted_deaths", 0.0)) or 0.0)
    risk_score = float(record.get("risk_score", 0.0) or 0.0)
    death_pressure = min(np.log1p(max(deaths, 0.0)) / np.log1p(10000.0), 1.0)
    risk_pressure = min(max(risk_score / 100.0, 0.0), 1.0)
    duration_pressure = 1.0 + 0.04 * max(0, year - 2026)
    exposure_multiplier = float(np.clip((0.70 + 0.40 * risk_pressure + 0.35 * death_pressure) * duration_pressure, 0.65, 2.35))

    for key, impact in impacts.items():
        if not isinstance(impact, dict):
            continue
        base_harm = float(impact.get("model_harm_delta", impact.get("harm", 0.0)) or 0.0)
        source_year = int(impact.get("source_year", year) or year)
        fallback_gap = max(0, year - source_year)
        fallback_multiplier = 1.0 + 0.03 * fallback_gap
        raw_no_war = safe_float(impact.get("no_war_value"), 0.0) or 0.0
        raw_war = safe_float(impact.get("war_forecast_value"), raw_no_war) or raw_no_war
        raw_difference = safe_float(impact.get("scenario_difference"), raw_war - raw_no_war) or 0.0
        scaled_harm = max(0.0, base_harm) * exposure_multiplier * fallback_multiplier
        scaled_difference = raw_difference * exposure_multiplier * fallback_multiplier
        impact["harm"] = round(float(scaled_harm), 3)
        impact["exposure_multiplier"] = round(exposure_multiplier * fallback_multiplier, 3)
        impact["display_no_war_value"] = round(float(raw_no_war), 3)
        impact["display_war_value"] = round(float(raw_no_war + scaled_difference), 3)
        impact["display_difference"] = round(float(scaled_difference), 3)
        impact["basis"] = (
            "recursive MDG war-vs-no-war forecast scaled by selected-year fatalities, risk, and duration"
        )
        impact["explanation"] = (
            f"{impact.get('goal', key)} uses a war-vs-no-war scenario comparison. The displayed gap is scaled for "
            f"{year} using {deaths:,.0f} fatalities, risk {risk_score:.1f}/100, and cumulative forecast-year exposure."
        )


def refresh_mdg_summaries(record: dict) -> None:
    impacts = record.get("mdg_impacts")
    if not isinstance(impacts, dict) or not impacts:
        record["top_goals"] = []
        record["mdg_harm_description"] = build_mdg_description([])
        return
    top_goals = sorted(
        (
            {"goal": str(impact.get("goal", key)), "harm": float(impact.get("harm", 0.0) or 0.0)}
            for key, impact in impacts.items()
            if isinstance(impact, dict)
        ),
        key=lambda item: item["harm"],
        reverse=True,
    )[:3]
    record["top_goals"] = top_goals
    record["mdg_harm_description"] = build_mdg_description(top_goals)


def build_data_quality_report(
    data_dir: Path,
    records: list[dict],
    fatality_validation: pd.DataFrame,
    mdg_coverage: dict[str, object],
) -> dict[str, object]:
    report: dict[str, object] = {
        "forecast_years": sorted({int(record["year"]) for record in records}),
        "country_count": len({str(record["country"]) for record in records}),
        "mdg_coverage": mdg_coverage,
        "warnings": [],
    }
    features_path = data_dir / "conflict_features.csv"
    if features_path.exists():
        feature_years = pd.to_datetime(pd.read_csv(features_path, usecols=["year"])["year"]).dt.year
        report["historical_conflict_year_min"] = int(feature_years.min())
        report["historical_conflict_year_max"] = int(feature_years.max())
        if int(feature_years.max()) < max(report["forecast_years"]):
            report["warnings"].append(
                "Historical UCDP conflict features end before the forecast horizon; recent fatality overlays are required for current-year observed events."
            )
    gdelt_path = data_dir / "gdelt_recent_events_raw.csv"
    if gdelt_path.exists():
        gdelt_dates = pd.to_datetime(pd.read_csv(gdelt_path, usecols=["event_date"])["event_date"], errors="coerce")
        report["gdelt_recent_event_min"] = str(gdelt_dates.min().date()) if gdelt_dates.notna().any() else None
        report["gdelt_recent_event_max"] = str(gdelt_dates.max().date()) if gdelt_dates.notna().any() else None
    recent = load_recent_fatality_records(data_dir)
    report["recent_fatality_records"] = int(len(recent))
    report["recent_fatality_total_deaths"] = float(recent["deaths"].sum()) if not recent.empty else 0.0
    report["recent_fatality_countries"] = sorted(recent["country"].unique().tolist()) if not recent.empty else []
    if not fatality_validation.empty:
        observed = fatality_validation[fatality_validation["death_data_status"] == "reported_recent_overlay"]
        report["observed_overlay_rows"] = int(len(observed))
        report["largest_reported_model_gap"] = (
            None if observed.empty else float(observed["gap_reported_minus_model"].max())
        )
    return report


def build_country_year_records(data_dir: Path, model_name: str) -> list[dict]:
    future_path = data_dir / f"{model_name}_future_forecast.csv"
    if not future_path.exists():
        raise FileNotFoundError(f"Future forecast file not found for dashboard: {future_path}")

    future = pd.read_csv(future_path)
    future["forecast_year"] = pd.to_datetime(future["year"]).dt.year
    
    # Use normalized conflict burden for comparison within each year
    future["conflict_burden_score"] = future.groupby("forecast_year")["prediction"].transform(normalize_conflict_burden)
    
    # Ensure probability columns exist; will be populated from risk classifiers
    for column in ("conflict_probability", "armed_conflict_probability", "high_intensity_probability"):
        if column not in future.columns:
            future[column] = 0.0

    iso_lookup_path = data_dir / "country_iso_lookup.csv"
    if iso_lookup_path.exists():
        iso_lookup = pd.read_csv(iso_lookup_path)
        future = future.merge(iso_lookup, how="left", on="country")
    elif "iso3_code" not in future.columns:
        future["iso3_code"] = np.nan

    live_warning_path = data_dir / "live_warning_risk_snapshot.csv"
    if live_warning_path.exists():
        live = pd.read_csv(live_warning_path)[["country", "live_warning_risk_score"]]
        future = future.merge(live, how="left", on="country")
    else:
        future["live_warning_risk_score"] = np.nan

    snapshot = latest_conflict_snapshot(data_dir)
    if snapshot is not None:
        future = future.merge(snapshot, how="left", on="country")
    else:
        future["war_presence"] = 0.0
        future["state_death_share"] = 0.0
        future["non_state_death_share"] = 0.0
        future["onesided_death_share"] = 0.0
        future["regional_conflict_deaths_excl_self"] = 0.0

    # Ensure all context columns are numeric
    for col in [
        "state_death_share",
        "non_state_death_share",
        "onesided_death_share",
        "war_presence",
        "regional_conflict_deaths_excl_self",
        "regional_war_pressure_score",
        "armed_regional_pressure",
        "hum_refugee_inflow",
        "hum_hosting_pressure",
        "hum_displacement_pressure",
        "hum_refugee_outflow",
        "gdelt_conflict_event_count",
    ]:
        future[col] = pd.to_numeric(future[col], errors="coerce").fillna(0.0)

    # Compute state relevance (what % of deaths are from state-based conflict)
    future["state_relevance_score"] = (
        0.65 * future["state_death_share"]
        + 0.25 * future["onesided_death_share"]
        + 0.10 * future["non_state_death_share"]
    ).clip(0.0, 1.0)

    # Normalize regional pressure
    regional_values = np.log1p(future["regional_conflict_deaths_excl_self"].clip(lower=0.0).values)
    future["regional_pressure_score"] = normalize_pressure_score(regional_values)

    # Ensure probabilities are in [0, 1] range
    future["conflict_probability"] = pd.to_numeric(future["conflict_probability"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    future["armed_conflict_probability"] = pd.to_numeric(future["armed_conflict_probability"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    future["high_intensity_probability"] = pd.to_numeric(future["high_intensity_probability"], errors="coerce").fillna(0.0).clip(0.0, 1.0)

    # Compute ensemble risk score using calibrated probabilities
    risk_scores = []
    for row in future.itertuples(index=False):
        live_score = float(row.live_warning_risk_score) if pd.notna(row.live_warning_risk_score) else 0.0
        risk_score = compute_ensemble_risk_score(
            conflict_probability=float(row.conflict_probability),
            armed_conflict_probability=float(row.armed_conflict_probability),
            high_intensity_probability=float(row.high_intensity_probability),
            war_presence=float(row.war_presence),
            state_relevance_score=float(row.state_relevance_score),
            regional_pressure_score=float(row.regional_pressure_score),
            live_warning_risk_score=live_score,
        )
        risk_scores.append(risk_score)
    
    future["risk_score"] = risk_scores

    impact_detail_path = data_dir / "mdg_impact_forecast_detail.csv"
    impact_lookup: dict[str, dict[int, list[dict[str, object]]]] = defaultdict(dict)
    if impact_detail_path.exists():
        impact_detail = pd.read_csv(impact_detail_path)
        impact_detail["year"] = pd.to_numeric(impact_detail.get("year"), errors="coerce")
        for column in ("war_forecast_value", "no_war_value", "forecast_delta", "forecast_harm_delta"):
            impact_detail[column] = pd.to_numeric(impact_detail.get(column), errors="coerce")
        impact_detail = impact_detail.dropna(subset=["country", "year", "goal_id"])
        impact_detail["year"] = impact_detail["year"].astype(int)
        for (country, year), frame in impact_detail.groupby(["country", "year"]):
            goal_rows: list[dict[str, object]] = []
            for (_, goal_frame) in frame.groupby(["goal_id", "goal_short_name", "goal_title"], sort=False):
                ranked = goal_frame.sort_values(["forecast_harm_delta", "forecast_delta"], ascending=[False, False])
                best = ranked.iloc[0]
                raw_harm = float(best["forecast_harm_delta"]) if pd.notna(best["forecast_harm_delta"]) else 0.0
                war_value = float(best["war_forecast_value"]) if pd.notna(best["war_forecast_value"]) else 0.0
                no_war_value = float(best["no_war_value"]) if pd.notna(best["no_war_value"]) else 0.0
                difference = war_value - no_war_value
                goal_rows.append(
                    {
                        "goal_id": int(best["goal_id"]),
                        "goal_short_name": str(best["goal_short_name"]),
                        "goal_title": str(best["goal_title"]),
                        "indicator": str(best.get("indicator", "")),
                        "indicator_label": str(best.get("indicator_label", "selected indicator")),
                        "model_harm_delta": raw_harm,
                        "harm": max(0.0, raw_harm),
                        "war_forecast_value": war_value,
                        "no_war_value": no_war_value,
                        "scenario_difference": difference,
                    }
                )
            impact_lookup[str(country)][int(year)] = sorted(
                goal_rows,
                key=lambda item: float(item["harm"]),
                reverse=True,
            )

    articles = build_article_index(data_dir)

    records: list[dict] = []
    for row in future.itertuples(index=False):
        year = int(row.forecast_year)
        country = str(row.country)
        risk_score = float(row.risk_score)
        top_goals: list[dict[str, object]] = []
        mdg_impacts: dict[str, dict[str, object]] = {}
        goal_rows = impact_lookup.get(country, {}).get(year, [])
        source_kind = "exact recursive impact forecast"
        source_year = year
        if not goal_rows:
            country_goal_lookup = impact_lookup.get(country, {})
            prior_years = [candidate_year for candidate_year in country_goal_lookup if candidate_year <= year]
            if prior_years:
                source_year = max(prior_years)
                goal_rows = country_goal_lookup[source_year]
                source_kind = "nearest prior recursive impact forecast"
        subset = goal_rows[:3]
        top_goals = [
            {"goal": str(goal_row["goal_short_name"]), "harm": float(goal_row["harm"])}
            for goal_row in subset
        ]
        for goal_row in goal_rows:
            key = GOAL_ID_TO_MDG_KEY.get(int(goal_row["goal_id"]))
            if key:
                mdg_impacts[key] = {
                    "goal": str(goal_row["goal_short_name"]),
                    "goal_title": str(goal_row["goal_title"]),
                    "indicator": str(goal_row["indicator"]),
                    "indicator_label": str(goal_row["indicator_label"]),
                    "harm": float(goal_row["harm"]),
                    "model_harm_delta": float(goal_row["model_harm_delta"]),
                    "war_forecast_value": float(goal_row["war_forecast_value"]),
                    "no_war_value": float(goal_row["no_war_value"]),
                    "scenario_difference": float(goal_row["scenario_difference"]),
                    "source_year": int(source_year),
                    "source_kind": source_kind,
                }

        live_score = float(row.live_warning_risk_score) if pd.notna(row.live_warning_risk_score) else None
        article_bundle = articles.get(country, {})
        article_list = article_bundle.get("articles", []) if isinstance(article_bundle, dict) else []
        narrative = build_narrative(
            country=country,
            year=year,
            risk_score=risk_score,
            live_warning_score=live_score,
            armed_conflict_probability=float(row.armed_conflict_probability),
            high_intensity_probability=float(row.high_intensity_probability),
            top_goals=top_goals,
        )
        records.append(
            {
                "country": country,
                "iso3_code": None if pd.isna(row.iso3_code) else str(row.iso3_code),
                "year": year,
                "predicted_deaths": float(row.prediction),
                "model_predicted_deaths": float(getattr(row, "model_prediction", row.prediction)),
                "risk_score": risk_score,
                "war_presence": float(row.war_presence),
                "primary_region_name": str(getattr(row, "primary_region_name", "") or ""),
                "conflict_burden_score": float(row.conflict_burden_score),
                "state_relevance_score": float(row.state_relevance_score),
                "conflict_probability": float(row.conflict_probability),
                "armed_conflict_probability": float(row.armed_conflict_probability),
                "high_intensity_probability": float(row.high_intensity_probability),
                "regional_pressure_score": float(row.regional_pressure_score),
                "regional_war_pressure_score": float(getattr(row, "regional_war_pressure_score", 0.0)),
                "armed_regional_pressure": float(getattr(row, "armed_regional_pressure", 0.0)),
                "hum_refugee_inflow": float(getattr(row, "hum_refugee_inflow", 0.0)),
                "hum_hosting_pressure": float(getattr(row, "hum_hosting_pressure", 0.0)),
                "hum_displacement_pressure": float(getattr(row, "hum_displacement_pressure", 0.0)),
                "hum_refugee_outflow": float(getattr(row, "hum_refugee_outflow", 0.0)),
                "gdelt_conflict_event_count": float(getattr(row, "gdelt_conflict_event_count", 0.0)),
                "live_warning_risk_score": live_score,
                "top_goals": top_goals,
                "mdg_impacts": mdg_impacts,
                "article_count": len(article_list),
                "articles": article_list,
                "news_signal_summary": article_bundle.get("summary") if isinstance(article_bundle, dict) else "",
                "news_direction": article_bundle.get("direction") if isinstance(article_bundle, dict) else "",
                "news_category_counts": article_bundle.get("category_counts") if isinstance(article_bundle, dict) else {},
                "mdg_harm_description": build_mdg_description(top_goals),
                "narrative": narrative,
                "model": model_name,
            }
        )
    return records


def build_mdg_description(top_goals: list[dict[str, object]]) -> str:
    if not top_goals:
        return "No strong MDG harm signal is visible from the projected conflict path."

    goal_names = ", ".join(str(item["goal"]) for item in top_goals[:3])
    return f"Projected conflict exposure is most likely to affect {goal_names} over the forecast horizon."


def build_narrative(
    country: str,
    year: int,
    risk_score: float,
    live_warning_score: float | None,
    armed_conflict_probability: float | None,
    high_intensity_probability: float | None,
    top_goals: list[dict[str, object]],
) -> str:
    if risk_score >= 75:
        risk_band = "very high"
    elif risk_score >= 60:
        risk_band = "high"
    elif risk_score >= 40:
        risk_band = "moderate"
    else:
        risk_band = "lower"

    prob_text = ""
    if armed_conflict_probability is not None and armed_conflict_probability >= 0.5:
        prob_text = f" Armed-conflict probability: {armed_conflict_probability*100:.0f}%."
    if high_intensity_probability is not None and high_intensity_probability >= 0.5:
        if prob_text:
            prob_text += f" High-intensity conflict: {high_intensity_probability*100:.0f}%."
        else:
            prob_text = f" High-intensity conflict probability: {high_intensity_probability*100:.0f}%."

    goal_text = "No strong MDG harm signal is visible from the projected conflict path."
    if top_goals:
        goal_names = ", ".join(str(item["goal"]) for item in top_goals[:3])
        goal_text = f"The strongest projected human-development stress from forecasted conflict exposure is concentrated in {goal_names}."

    live_text = ""
    if live_warning_score is not None:
        if live_warning_score >= 75:
            live_text = " Recent live news signals are elevated and consistent with escalation."
        elif live_warning_score >= 45:
            live_text = " Recent live news signals show mixed activity."
        else:
            live_text = " Recent live news pressure remains contained."

    return (
        f"For {country} in {year}, the projected conflict risk is {risk_band}.{prob_text} "
        f"{goal_text}{live_text}"
    )


def build_dashboard_data(data_dir: str = "data") -> str:
    data_path = Path(data_dir)
    dashboard_path = data_path / "dashboard"
    dashboard_path.mkdir(parents=True, exist_ok=True)

    model_name = select_best_model(data_path)
    country_year_records = build_country_year_records(data_path, model_name=model_name)
    mdg_coverage = apply_mdg_values(country_year_records, data_path)
    fatality_validation = apply_recent_fatality_overlays(country_year_records, data_path)
    for record in country_year_records:
        scale_mdg_impacts_for_record(record)
        refresh_mdg_summaries(record)
        record["narrative"] = build_narrative(
            country=str(record["country"]),
            year=int(record["year"]),
            risk_score=float(record.get("risk_score", 0.0) or 0.0),
            live_warning_score=record.get("live_warning_risk_score"),
            armed_conflict_probability=float(record.get("armed_conflict_probability", 0.0) or 0.0),
            high_intensity_probability=float(record.get("high_intensity_probability", 0.0) or 0.0),
            top_goals=record.get("top_goals", []),
        )
    countries = {str(record["country"]) for record in country_year_records}
    attacker_profiles = build_attacker_profiles(data_path, countries)
    region_lookup = {
        country: str(profile.get("region", "Unknown"))
        for country, profile in attacker_profiles.items()
    }
    issue_profiles = build_issue_profiles(data_path, countries, region_lookup)
    spillover_edges = load_spillover_edge_lookup(data_path)
    contagion_effects, adjusted_lookup = build_spillover_outputs(country_year_records, attacker_profiles, spillover_edges)

    country_attack_predictions: dict[str, dict] = {}
    latest_year = max(int(record["year"]) for record in country_year_records)
    latest_rows = {str(record["country"]): record for record in country_year_records if int(record["year"]) == latest_year}
    rows_by_country_year = {
        (str(record["country"]), int(record["year"])): record
        for record in country_year_records
    }
    for country in sorted(countries):
        profile = attacker_profiles.get(country, {})
        issue_profile = issue_profiles.get(country, {})
        rejected_candidates = list(profile.get("rejected_candidates", []))
        enriched_attackers = []
        for attacker in profile.get("predicted_attackers", []):
            attacker_row = latest_rows.get(str(attacker.get("country")))
            reasoning = build_attacker_reasoning(country, attacker, rejected_candidates, profile, issue_profile)
            enriched_attackers.append(
                {
                    **attacker,
                    "risk_score": float(attacker_row["risk_score"]) if attacker_row else 0.0,
                    "predicted_deaths": float(attacker_row["predicted_deaths"]) if attacker_row else 0.0,
                    **reasoning,
                }
            )
        context_bundle = build_country_context_summary(
            country=country,
            region=str(profile.get("region", "Unknown")),
            issue_profile=issue_profile,
            top_attacker=enriched_attackers[0] if enriched_attackers else None,
        )
        country_attack_predictions[country] = {
            "predicted_attackers": enriched_attackers,
            "non_selected_attackers": rejected_candidates[:5],
            "fallback_source": profile.get("fallback_source", "Insufficient Data"),
            "target_power_tier": profile.get("target_power_tier"),
            "context_summary": context_bundle["summary"],
            "historical_conflict_pattern": context_bundle["historical_pattern"],
            "regional_context": context_bundle["regional_context"],
            "typical_conflict_drivers": context_bundle["typical_drivers"],
            "conflict_details": [
                {
                    "predicted_conflict_type": "State-based / internationalized" if enriched_attackers else "Insufficient Data",
                    "intensity": float(latest_rows.get(country, {}).get("high_intensity_probability", 0.0)),
                    "top_issues": issue_profile.get("summary", "Insufficient Data"),
                    "root_issues": issue_profile.get("root_issues", []),
                    "issue_details": issue_profile.get("issue_details", []),
                    "issue_source": issue_profile.get("issue_source", "Insufficient Data"),
                }
            ],
        }

    for record in country_year_records:
        country = str(record["country"])
        year = int(record["year"])
        profile = attacker_profiles.get(country, {})
        record.update(adjusted_lookup.get((country, year), {}))
        issue_profile = issue_profiles.get(country, {})
        context_bundle = build_country_context_summary(
            country=country,
            region=str(profile.get("region", "Unknown")),
            issue_profile=issue_profile,
            top_attacker=profile.get("predicted_attackers", [None])[0] if profile.get("predicted_attackers") else None,
        )
        record["spillover_explanation"] = (
            f"Spillover is now anchored on bilateral geographic edges from the contiguity graph. "
            f"Same-region background alone is not enough; adjusted spillover requires at least one hard edge or a reinforced attacker, humanitarian, or security linkage. "
            f"{regional_context_logic(str(profile.get('region', 'Unknown')))}"
        )
        record["root_issue_summary"] = issue_profile.get("summary", "Insufficient Data")
        record["root_issue_source"] = issue_profile.get("issue_source", "Insufficient Data")
        record["root_issues"] = issue_profile.get("root_issues", [])
        record["country_context_summary"] = context_bundle["summary"]
        record["historical_conflict_pattern"] = context_bundle["historical_pattern"]
        record["regional_context"] = context_bundle["regional_context"]
        record["typical_conflict_drivers"] = context_bundle["typical_drivers"]
        record["attacker_prediction_source"] = profile.get("fallback_source", "Insufficient Data")
        record_attackers = []
        rejected_candidates = list(profile.get("rejected_candidates", []))
        for attacker in profile.get("predicted_attackers", []):
            attacker_country = str(attacker.get("country"))
            attacker_row = rows_by_country_year.get((attacker_country, year))
            reasoning = build_attacker_reasoning(country, attacker, rejected_candidates, profile, issue_profile)
            record_attackers.append(
                {
                    **attacker,
                    "risk_score": float(attacker_row["risk_score"]) if attacker_row else 0.0,
                    "predicted_deaths": float(attacker_row["predicted_deaths"]) if attacker_row else 0.0,
                    **reasoning,
                }
            )
        record["attacker_candidates"] = record_attackers
        record["non_selected_attackers"] = rejected_candidates[:5]
        if record_attackers:
            top_attacker = record_attackers[0]
            record["most_likely_attacker"] = top_attacker["country"]
            record["attacker_confidence"] = top_attacker["confidence"]
            record["attacker_explanation"] = top_attacker["why_this_attacker"]
            record["attacker_non_selection_explanation"] = top_attacker["why_others_not_selected"]
            record["attacker_explanation_categories"] = top_attacker["categories"]
            record["attacker_data_strength"] = top_attacker.get("data_strength", "unknown")
            record["attacker_signal_count"] = top_attacker.get("signal_count", 0)
        else:
            record["most_likely_attacker"] = "No clear dominant attacker"
            record["attacker_confidence"] = 0.0
            record["attacker_data_strength"] = "insufficient"
            record["attacker_signal_count"] = 0
            record["attacker_non_selection_explanation"] = "No alternative candidate survived the plausibility and signal-strength checks."
            record["attacker_explanation_categories"] = {}
            record["attacker_explanation"] = (
                "No usable attacker-target, regional, or global pattern survived the plausibility and signal-strength checks."
            )
        for key, impact in record.get("mdg_impacts", {}).items():
            if isinstance(impact, dict):
                impact.update(build_mdg_goal_explanation(record, key, impact, issue_profile))
        record["risk_drivers"] = build_risk_driver_breakdown(record)
        confidence_label, confidence_explanation = build_prediction_confidence(record)
        record["prediction_confidence_label"] = confidence_label
        record["prediction_confidence_explanation"] = confidence_explanation
        record["validation_note"] = build_validation_note(record)
        if not record.get("news_signal_summary"):
            record["news_signal_summary"] = "No recent conflict-relevant GDELT article bundle was available for this country in the current snapshot."
        record["narrative"] = (
            f"{record.get('narrative', '').strip()} "
            f"{context_bundle['historical_pattern']} "
            f"{record['news_signal_summary']} "
            f"Confidence: {confidence_label.lower()}."
        ).strip()

    article_index = {record["country"]: record["articles"] for record in country_year_records}
    analytics_highlights = None
    analytics_highlights_path = data_path / "analytics" / "analytics_highlights.json"
    if analytics_highlights_path.exists():
        analytics_highlights = json.loads(analytics_highlights_path.read_text())
    metadata = {
        "selected_model": model_name,
        "years": sorted({int(record["year"]) for record in country_year_records}),
        "countries": sorted({str(record["country"]) for record in country_year_records}),
        "dashboard_version": "Enhanced explanation layer v7",
    }
    if analytics_highlights is not None:
        metadata["analytics_highlights"] = analytics_highlights

    data_quality_report = build_data_quality_report(data_path, country_year_records, fatality_validation, mdg_coverage)

    fatality_validation.to_csv(dashboard_path / "fatality_validation.csv", index=False)
    (dashboard_path / "country_year.json").write_text(json.dumps(country_year_records, indent=2, allow_nan=False))
    (dashboard_path / "articles.json").write_text(json.dumps(article_index, indent=2, allow_nan=False))
    (dashboard_path / "country_attack_predictions.json").write_text(json.dumps(country_attack_predictions, indent=2, allow_nan=False))
    (dashboard_path / "country_contagion_effects.json").write_text(json.dumps(contagion_effects, indent=2, allow_nan=False))
    (dashboard_path / "data_quality_report.json").write_text(json.dumps(data_quality_report, indent=2, allow_nan=False))
    (dashboard_path / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    if analytics_highlights is not None:
        (dashboard_path / "analytics_highlights.json").write_text(json.dumps(analytics_highlights, indent=2, allow_nan=False))
    return str(dashboard_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dashboard-ready JSON data from model outputs.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_dir = build_dashboard_data(data_dir=args.data_dir)
    print(f"Built dashboard data in {output_dir}")
