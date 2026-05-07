from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DevelopmentIndicatorSpec:
    column: str
    label: str
    higher_is_worse: bool
    category: str
    source: str


DEVELOPMENT_INDICATORS: list[DevelopmentIndicatorSpec] = [
    DevelopmentIndicatorSpec("dev_hdi", "Human Development Index", False, "human_development", "UNDP HDR"),
    DevelopmentIndicatorSpec(
        "dev_inequality_adjusted_hdi",
        "Inequality-adjusted Human Development Index",
        False,
        "human_development",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_hdi_loss_pct",
        "Human Development Index loss due to inequality (%)",
        True,
        "inequality",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec("dev_life_expectancy_years", "Life expectancy at birth (years)", False, "health", "UNDP HDR"),
    DevelopmentIndicatorSpec(
        "dev_expected_years_schooling",
        "Expected years of schooling",
        False,
        "education",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_mean_years_schooling",
        "Mean years of schooling",
        False,
        "education",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_gni_per_capita_ppp",
        "GNI per capita (2017 PPP $)",
        False,
        "economic",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_gender_inequality_index",
        "Gender Inequality Index",
        True,
        "gender",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_inequality_coefficient",
        "Human development inequality coefficient",
        True,
        "inequality",
        "UNDP HDR",
    ),
    DevelopmentIndicatorSpec(
        "dev_gdp_per_capita_usd",
        "GDP per capita (current US$)",
        False,
        "economic",
        "World Bank",
    ),
    DevelopmentIndicatorSpec(
        "dev_gdp_per_capita_growth_pct",
        "GDP per capita growth (annual %)",
        False,
        "economic",
        "World Bank",
    ),
    DevelopmentIndicatorSpec(
        "dev_unemployment_total_pct",
        "Unemployment, total (% of labor force)",
        True,
        "economic",
        "World Bank",
    ),
    DevelopmentIndicatorSpec(
        "dev_gini_index",
        "Gini index",
        True,
        "inequality",
        "World Bank",
    ),
]

DEVELOPMENT_GROUPING_COLUMNS = [
    "wb_region_name",
    "wb_income_group_name",
    "undp_hdi_group",
]


def development_indicator_columns() -> list[str]:
    return [indicator.column for indicator in DEVELOPMENT_INDICATORS]


def development_indicator_lookup() -> dict[str, DevelopmentIndicatorSpec]:
    return {indicator.column: indicator for indicator in DEVELOPMENT_INDICATORS}
