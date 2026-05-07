from dataclasses import dataclass


@dataclass(frozen=True)
class MDGIndicator:
    column: str
    label: str
    description: str
    source_hint: str
    higher_is_worse: bool


@dataclass(frozen=True)
class MDGGoal:
    goal_id: int
    short_name: str
    title: str
    description: str
    outcome_indicators: tuple[MDGIndicator, ...]
    pathway_keywords: tuple[str, ...]


MDG_GOALS: tuple[MDGGoal, ...] = (
    MDGGoal(
        goal_id=1,
        short_name="Poverty and Hunger",
        title="Eradicate Extreme Poverty and Hunger",
        description="Track how war pushes households into poverty, hunger, and labor-market distress.",
        outcome_indicators=(
            MDGIndicator(
                column="poverty_headcount_ratio",
                label="Poverty headcount ratio",
                description="Share of population living below the national or international poverty line.",
                source_hint="World Bank poverty indicators or national poverty statistics",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="undernourishment_rate",
                label="Undernourishment rate",
                description="Share of population whose caloric intake is insufficient.",
                source_hint="FAO / World Bank food security indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="youth_unemployment_rate",
                label="Youth unemployment rate",
                description="Share of the youth labor force that is unemployed.",
                source_hint="ILO / World Bank labor indicators",
                higher_is_worse=True,
            ),
        ),
        pathway_keywords=(
            "economic reforms",
            "public services",
            "labor rights",
            "revenues from natural resources",
            "natural resources",
            "food",
            "agriculture",
            "employment",
            "livelihood",
        ),
    ),
    MDGGoal(
        goal_id=2,
        short_name="Education",
        title="Achieve Universal Primary Education",
        description="Capture education disruption, lost schooling, and human-capital erosion caused by conflict.",
        outcome_indicators=(
            MDGIndicator(
                column="primary_completion_rate",
                label="Primary completion rate",
                description="Share of children completing primary school.",
                source_hint="World Bank / UNESCO education indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="primary_school_enrollment_rate",
                label="Primary school enrollment rate",
                description="Gross or net enrollment in primary school.",
                source_hint="World Bank / UNESCO education indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="adult_literacy_rate",
                label="Adult literacy rate",
                description="Share of adults who can read and write a simple statement.",
                source_hint="UNESCO / World Bank education indicators",
                higher_is_worse=False,
            ),
        ),
        pathway_keywords=("education", "school", "teacher", "literacy", "university"),
    ),
    MDGGoal(
        goal_id=3,
        short_name="Gender Equality",
        title="Promote Gender Equality and Empower Women",
        description="Measure how war changes gender access, representation, and safety.",
        outcome_indicators=(
            MDGIndicator(
                column="gender_parity_gap_primary",
                label="Primary gender parity gap",
                description="Absolute distance from parity in girls versus boys primary enrollment.",
                source_hint="UNESCO / World Bank gender-parity indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="female_labor_force_participation",
                label="Female labor force participation",
                description="Share of women participating in the labor force.",
                source_hint="ILO / World Bank labor indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="women_in_parliament_pct",
                label="Women in parliament",
                description="Share of parliamentary seats held by women.",
                source_hint="IPU / World Bank governance indicators",
                higher_is_worse=False,
            ),
        ),
        pathway_keywords=("gender", "women", "girls", "sexual violence", "marriage"),
    ),
    MDGGoal(
        goal_id=4,
        short_name="Child Survival",
        title="Reduce Child Mortality",
        description="Estimate deterioration in child health, mortality, and immunization during and after war.",
        outcome_indicators=(
            MDGIndicator(
                column="under_5_mortality_rate",
                label="Under-5 mortality rate",
                description="Deaths of children under age five per 1,000 live births.",
                source_hint="UNICEF / World Bank child health indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="infant_mortality_rate",
                label="Infant mortality rate",
                description="Deaths of infants under age one per 1,000 live births.",
                source_hint="UNICEF / World Bank child health indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="measles_immunization_rate",
                label="Measles immunization rate",
                description="Share of children receiving measles vaccination.",
                source_hint="UNICEF / World Bank immunization indicators",
                higher_is_worse=False,
            ),
        ),
        pathway_keywords=("child", "children", "vaccin", "immunization", "nutrition"),
    ),
    MDGGoal(
        goal_id=5,
        short_name="Maternal Health",
        title="Improve Maternal Health",
        description="Track maternal mortality and service disruption in reproductive and birth care.",
        outcome_indicators=(
            MDGIndicator(
                column="maternal_mortality_ratio",
                label="Maternal mortality ratio",
                description="Maternal deaths per 100,000 live births.",
                source_hint="WHO / World Bank maternal health indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="skilled_birth_attendance_rate",
                label="Skilled birth attendance rate",
                description="Share of births attended by skilled health staff.",
                source_hint="WHO / World Bank maternal health indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="adolescent_birth_rate",
                label="Adolescent birth rate",
                description="Births per 1,000 women ages 15-19.",
                source_hint="World Bank fertility indicators",
                higher_is_worse=True,
            ),
        ),
        pathway_keywords=("maternal", "pregnan", "birth", "midwife", "reproductive"),
    ),
    MDGGoal(
        goal_id=6,
        short_name="Disease Burden",
        title="Combat HIV/AIDS, Malaria and Other Diseases",
        description="Capture how conflict weakens disease control and health-system capacity.",
        outcome_indicators=(
            MDGIndicator(
                column="hiv_prevalence_rate",
                label="HIV prevalence rate",
                description="Share of adults living with HIV.",
                source_hint="UNAIDS / World Bank disease indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="tb_incidence_rate",
                label="Tuberculosis incidence rate",
                description="New and relapse TB cases per 100,000 population.",
                source_hint="WHO / World Bank disease indicators",
                higher_is_worse=True,
            ),
            MDGIndicator(
                column="malaria_incidence_rate",
                label="Malaria incidence rate",
                description="Estimated malaria cases per 1,000 population at risk.",
                source_hint="WHO / World Bank disease indicators",
                higher_is_worse=True,
            ),
        ),
        pathway_keywords=("health", "hospital", "clinic", "hiv", "aids", "malaria", "tuberculosis", "disease", "epidemic"),
    ),
    MDGGoal(
        goal_id=7,
        short_name="Environment",
        title="Ensure Environmental Sustainability",
        description="Measure damage to water, sanitation, land, and natural-resource sustainability.",
        outcome_indicators=(
            MDGIndicator(
                column="access_to_basic_drinking_water_rate",
                label="Access to basic drinking water",
                description="Share of population with access to basic drinking water services.",
                source_hint="WHO / UNICEF JMP or World Bank water indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="access_to_basic_sanitation_rate",
                label="Access to basic sanitation",
                description="Share of population with access to basic sanitation services.",
                source_hint="WHO / UNICEF JMP or World Bank sanitation indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="forest_area_pct",
                label="Forest area percentage",
                description="Forest area as a share of total land area.",
                source_hint="World Bank environmental indicators",
                higher_is_worse=False,
            ),
        ),
        pathway_keywords=("water", "sanitation", "natural resources", "forest", "environment", "pollution", "land"),
    ),
    MDGGoal(
        goal_id=8,
        short_name="Global Partnership",
        title="Develop a Global Partnership for Development",
        description="Track how war changes external support, connectivity, and integration with the global economy.",
        outcome_indicators=(
            MDGIndicator(
                column="net_oda_received_pct_gni",
                label="Net ODA received (% of GNI)",
                description="Official development assistance received as a share of GNI.",
                source_hint="World Bank / OECD development finance indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="trade_openness_pct_gdp",
                label="Trade openness (% of GDP)",
                description="Exports plus imports as a share of GDP.",
                source_hint="World Bank macro indicators",
                higher_is_worse=False,
            ),
            MDGIndicator(
                column="internet_users_pct",
                label="Internet users (%)",
                description="Share of population using the internet.",
                source_hint="World Bank ICT indicators",
                higher_is_worse=False,
            ),
        ),
        pathway_keywords=("refugee", "idp", "aid", "humanitarian", "trade", "foreign policy", "sanction", "debt", "internet"),
    ),
)


def outcome_indicator_columns() -> list[str]:
    columns: list[str] = []
    for goal in MDG_GOALS:
        for indicator in goal.outcome_indicators:
            columns.append(indicator.column)
    return columns


def pathway_feature_name(goal_id: int) -> str:
    return f"mdg_{goal_id}_issue_mentions"


def pathway_feature_columns() -> list[str]:
    return [pathway_feature_name(goal.goal_id) for goal in MDG_GOALS]


def goal_lookup() -> dict[int, MDGGoal]:
    return {goal.goal_id: goal for goal in MDG_GOALS}
