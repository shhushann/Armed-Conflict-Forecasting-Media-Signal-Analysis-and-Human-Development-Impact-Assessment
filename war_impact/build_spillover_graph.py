from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import zipfile

import pandas as pd

from war_impact.data_load import normalize_country_name


DIRECT_CONTIGUITY_URL = "https://correlatesofwar.org/wp-content/uploads/DirectContiguity320.zip"
STATE_MEMBERSHIP_URL = "https://correlatesofwar.org/wp-content/uploads/States2024.zip"
REFERENCE_PERIOD = 201612

STATE_NAME_OVERRIDES = {
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Cape Verde": "Cabo Verde",
    "Democratic Republic of the Congo": "DR Congo (Zaire)",
    "Macedonia": "North Macedonia",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
}

EDGE_CATEGORY_MAP = {
    1: ("land_border", 1.00, True),
    2: ("short_water_crossing", 0.75, True),
    3: ("narrow_maritime", 0.45, False),
    4: ("maritime_near", 0.22, False),
    5: ("maritime_far", 0.10, False),
}


def _download_zip(url: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / Path(url).name
    if not archive_path.exists():
        with urlopen(url, timeout=120) as response:
            archive_path.write_bytes(response.read())
    return archive_path


def _extract_csv(archive_path: Path, csv_name: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_path = output_dir / csv_name
    if extracted_path.exists():
        return extracted_path

    with zipfile.ZipFile(BytesIO(archive_path.read_bytes())) as zipped:
        for member in zipped.namelist():
            if member.lower().endswith(f"/{csv_name.lower()}") or Path(member).name.lower() == csv_name.lower():
                extracted_path.write_bytes(zipped.read(member))
                return extracted_path

    raise FileNotFoundError(f"{csv_name} not found in {archive_path.name}")


def _load_panel_lookup(data_dir: Path) -> pd.DataFrame:
    lookup_path = data_dir / "country_iso_lookup.csv"
    if not lookup_path.exists():
        raise FileNotFoundError(f"Country ISO lookup not found: {lookup_path}")
    lookup = pd.read_csv(lookup_path).dropna(subset=["country", "iso3_code"]).copy()
    lookup["country"] = lookup["country"].astype(str)
    lookup["normalized_country"] = lookup["country"].map(normalize_country_name)
    return lookup


def _build_state_mapping(states: pd.DataFrame, panel_lookup: pd.DataFrame) -> pd.DataFrame:
    panel_map = {
        str(row.normalized_country): (str(row.country), str(row.iso3_code))
        for row in panel_lookup.itertuples(index=False)
    }

    active = states[(states["styear"] <= 2024) & (states["endyear"] >= 2024)].drop_duplicates(subset=["stateabb"]).copy()
    active["project_country_candidate"] = active["statenme"].map(lambda value: STATE_NAME_OVERRIDES.get(str(value), str(value)))
    active["normalized_country"] = active["project_country_candidate"].map(normalize_country_name)
    active["mapped_country"] = active["normalized_country"].map(lambda key: panel_map.get(key, (None, None))[0])
    active["iso3_code"] = active["normalized_country"].map(lambda key: panel_map.get(key, (None, None))[1])
    active["mapping_status"] = active["mapped_country"].map(lambda value: "mapped" if isinstance(value, str) and value else "unmapped")
    return active[
        [
            "stateabb",
            "ccode",
            "statenme",
            "project_country_candidate",
            "mapped_country",
            "iso3_code",
            "mapping_status",
        ]
    ].sort_values(["mapping_status", "mapped_country", "stateabb"])


def build_spillover_graph(data_dir: str = "data") -> str:
    data_path = Path(data_dir)
    cache_dir = data_path / "external" / "cow"
    cache_dir.mkdir(parents=True, exist_ok=True)

    contig_archive = _download_zip(DIRECT_CONTIGUITY_URL, cache_dir)
    states_archive = _download_zip(STATE_MEMBERSHIP_URL, cache_dir)

    contig_csv = _extract_csv(contig_archive, "contdir.csv", cache_dir)
    states_csv = _extract_csv(states_archive, "statelist2024.csv", cache_dir)

    contig = pd.read_csv(contig_csv)
    states = pd.read_csv(states_csv)
    panel_lookup = _load_panel_lookup(data_path)
    state_mapping = _build_state_mapping(states, panel_lookup)
    mapped_states = state_mapping[state_mapping["mapping_status"] == "mapped"].copy()

    mapping_lookup = {
        str(row.stateabb): (str(row.mapped_country), str(row.iso3_code), int(row.ccode))
        for row in mapped_states.itertuples(index=False)
    }

    active_edges = contig[(contig["begin"] <= REFERENCE_PERIOD) & (contig["end"] >= REFERENCE_PERIOD)].copy()
    active_edges = active_edges[
        active_edges["statelab"].isin(mapping_lookup) & active_edges["statehab"].isin(mapping_lookup)
    ].copy()

    rows: list[dict[str, object]] = []
    for edge in active_edges.itertuples(index=False):
        source_country, source_iso3, source_ccode = mapping_lookup[str(edge.statelab)]
        target_country, target_iso3, target_ccode = mapping_lookup[str(edge.statehab)]
        if source_country == target_country:
            continue

        edge_category, geographic_weight, hard_geographic_edge = EDGE_CATEGORY_MAP.get(
            int(edge.conttype),
            ("unknown", 0.0, False),
        )
        for left_country, left_iso3, left_ccode, right_country, right_iso3, right_ccode in (
            (source_country, source_iso3, source_ccode, target_country, target_iso3, target_ccode),
            (target_country, target_iso3, target_ccode, source_country, source_iso3, source_ccode),
        ):
            rows.append(
                {
                    "source_country": left_country,
                    "source_iso3_code": left_iso3,
                    "source_cow_code": left_ccode,
                    "target_country": right_country,
                    "target_iso3_code": right_iso3,
                    "target_cow_code": right_ccode,
                    "conttype": int(edge.conttype),
                    "edge_category": edge_category,
                    "geographic_weight": geographic_weight,
                    "hard_geographic_edge": int(hard_geographic_edge),
                    "default_display_edge": int(hard_geographic_edge or geographic_weight >= 0.45),
                    "source_dataset": "COW Direct Contiguity v3.2",
                    "reference_period": REFERENCE_PERIOD,
                    "notes": str(edge.notes or ""),
                }
            )

    if not rows:
        raise RuntimeError("No spillover edges were mapped into the panel.")

    edges = pd.DataFrame(rows)
    edges = (
        edges.sort_values(
            ["source_country", "target_country", "hard_geographic_edge", "geographic_weight", "conttype"],
            ascending=[True, True, False, False, True],
        )
        .drop_duplicates(subset=["source_country", "target_country"], keep="first")
        .reset_index(drop=True)
    )

    edges_path = data_path / "spillover_edges.csv"
    mapping_path = data_path / "spillover_state_mapping.csv"
    coverage_path = data_path / "spillover_edge_coverage.csv"

    edges.to_csv(edges_path, index=False)
    state_mapping.to_csv(mapping_path, index=False)

    coverage = pd.DataFrame(
        [
            {"metric": "mapped_current_states", "value": int((state_mapping["mapping_status"] == "mapped").sum())},
            {"metric": "unmapped_current_states", "value": int((state_mapping["mapping_status"] != "mapped").sum())},
            {"metric": "directed_edges_written", "value": int(len(edges))},
            {"metric": "land_or_short_water_edges", "value": int((edges["hard_geographic_edge"] == 1).sum())},
            {"metric": "maritime_context_edges", "value": int((edges["hard_geographic_edge"] == 0).sum())},
        ]
    )
    coverage.to_csv(coverage_path, index=False)

    return str(edges_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reusable country-pair spillover graph from COW contiguity data.")
    parser.add_argument("--data-dir", default="data", help="Project data directory.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    output_path = build_spillover_graph(arguments.data_dir)
    print(f"Wrote {output_path}")
