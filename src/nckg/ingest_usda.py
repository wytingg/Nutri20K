from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import source_path


CORE_NUTRIENTS = {
    ("Protein", "G"): "protein",
    ("Total lipid (fat)", "G"): "fat",
    ("Carbohydrate, by difference", "G"): "carbohydrate",
    ("Carbohydrate, by summation", "G"): "carbohydrate",
    ("Fiber, total dietary", "G"): "fiber",
    ("Sodium, Na", "MG"): "sodium",
    ("Energy", "KCAL"): "energy",
    ("Energy (Atwater Specific Factors)", "KCAL"): "energy",
    ("Energy (Atwater General Factors)", "KCAL"): "energy",
}
COMPLEMENT_NUTRIENTS = {
    ("Iron, Fe", "MG"): "iron",
    ("Vitamin C, total ascorbic acid", "MG"): "vitamin_c",
    ("Calcium, Ca", "MG"): "calcium",
    ("Vitamin D (D2 + D3)", "UG"): "vitamin_d",
}
NUTRIENT_NAMES = CORE_NUTRIENTS | COMPLEMENT_NUTRIENTS

ENERGY_PRIORITY = {
    "Energy": 0,
    "Energy (Atwater Specific Factors)": 1,
    "Energy (Atwater General Factors)": 2,
}

CARBOHYDRATE_PRIORITY = {
    "Carbohydrate, by difference": 0,
    "Carbohydrate, by summation": 1,
}


def _read_source(source_dir: Path, id_file: str | None, source_id: str) -> tuple:
    foods = pd.read_csv(
        source_dir / "food.csv",
        usecols=[
            "fdc_id",
            "data_type",
            "description",
            "food_category_id",
            "publication_date",
        ],
    )
    if id_file is not None:
        ids = pd.read_csv(source_dir / id_file, usecols=["fdc_id"])
        foods = foods[foods["fdc_id"].isin(ids["fdc_id"])].copy()
    foods["source_id"] = source_id
    foods["source_record_id"] = foods["fdc_id"].astype(str)

    nutrients = pd.read_csv(source_dir / "nutrient.csv")
    facts = pd.read_csv(
        source_dir / "food_nutrient.csv",
        usecols=["fdc_id", "nutrient_id", "amount"],
    )
    facts = _label_facts(facts[facts["fdc_id"].isin(foods["fdc_id"])], nutrients, source_id, "source_reported")
    portion_path = source_dir / "food_portion.csv"
    portions = pd.read_csv(portion_path)
    portions = portions[portions["fdc_id"].isin(foods["fdc_id"])].copy()
    portions["source_id"] = source_id
    portions["source_record_id"] = portions["id"].astype(str)
    return foods, facts, portions


def _label_facts(facts: pd.DataFrame, nutrients: pd.DataFrame, source_id: str, method: str) -> pd.DataFrame:
    nutrient_lookup = nutrients[["id", "name", "unit_name"]].rename(
        columns={"id": "nutrient_id", "name": "source_nutrient_name"}
    )
    facts = facts.merge(nutrient_lookup, on="nutrient_id", how="left", validate="many_to_one")
    facts["unit_name"] = facts["unit_name"].astype(str).str.upper()
    facts["nutrient"] = [
        NUTRIENT_NAMES.get((name, unit))
        for name, unit in zip(facts["source_nutrient_name"], facts["unit_name"])
    ]
    facts["amount"] = pd.to_numeric(facts["amount"], errors="coerce").astype("float64")
    facts = facts[
        facts["nutrient"].notna() & np.isfinite(facts["amount"]) & facts["amount"].ge(0)
    ].copy()
    facts["source_id"] = source_id
    facts["source_record_id"] = facts["fdc_id"].astype(str)
    facts["basis"] = "per_100g"
    facts["calculation_method"] = method
    return facts


def _read_archived_catalog(directory: Path, pinned_food_ids: set[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_id = "usda_fndds_archival_catalog_v1"
    foods = pd.read_parquet(directory / "food_processed.parquet", columns=[
        "fdc_id", "data_type", "description_norm", "food_category_id", "publication_date",
    ]).rename(columns={"description_norm": "description"})
    foods = foods[~foods["fdc_id"].isin(pinned_food_ids)].copy()
    foods["publication_date"] = pd.to_datetime(foods["publication_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    foods["source_id"] = source_id
    foods["source_record_id"] = foods["fdc_id"].astype(str)
    facts = pd.read_parquet(
        directory / "food_nutrient_processed.parquet", columns=["fdc_id", "nutrient_id", "amount"],
    )
    nutrients = pd.read_csv(directory / "nutrient_catalog_usda_fndds.csv")
    facts = _label_facts(
        facts[facts["fdc_id"].isin(foods["fdc_id"])], nutrients, source_id, "archived_processed_usda",
    )
    return foods, facts


def ingest_usda(
    project_root: Path, output_dir: Path, archived_catalog: Path | None = None,
    supporting_source: Path | None = None,
) -> dict:
    foundation_dir = source_path(project_root, "usda_foundation_2025_04")
    sr_dir = source_path(project_root, "usda_sr_legacy_2018_04")
    required = [
        foundation_dir / "foundation_food.csv",
        sr_dir / "sr_legacy_food.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing USDA source files: {missing}")

    source_specs = [
        (
            foundation_dir,
            "foundation_food.csv",
            "usda_foundation_2025_04",
        ),
        (sr_dir, "sr_legacy_food.csv", "usda_sr_legacy_2018_04"),
    ]
    food_frames = []
    fact_frames = []
    portion_frames = []
    for source_dir, id_file, source_id in source_specs:
        foods, facts, portions = _read_source(source_dir, id_file, source_id)
        food_frames.append(foods)
        fact_frames.append(facts)
        portion_frames.append(portions)

    foods = pd.concat(food_frames, ignore_index=True)
    raw_facts = pd.concat(fact_frames, ignore_index=True)
    portions = pd.concat(portion_frames, ignore_index=True)
    if supporting_source is not None:
        extra, extra_facts, extra_portions = _read_source(supporting_source, None, "usda_legacy_supporting_bundle")
        new_ids = extra.loc[~extra["fdc_id"].isin(foods["fdc_id"]), "fdc_id"]
        foods = pd.concat([foods, extra[extra["fdc_id"].isin(new_ids)]], ignore_index=True)
        raw_facts = pd.concat([raw_facts, extra_facts[extra_facts["fdc_id"].isin(new_ids)]], ignore_index=True)
        portions = pd.concat([portions, extra_portions[extra_portions["fdc_id"].isin(new_ids)]], ignore_index=True)
    if archived_catalog is not None:
        archived_foods, archived_facts = _read_archived_catalog(archived_catalog, set(foods["fdc_id"]))
        foods = pd.concat([foods, archived_foods], ignore_index=True)
        raw_facts = pd.concat([raw_facts, archived_facts], ignore_index=True)

    duplicate_food_ids = int(foods["fdc_id"].duplicated().sum())
    if duplicate_food_ids:
        raise ValueError(f"Duplicate FDC IDs across pinned sources: {duplicate_food_ids}")

    raw_facts["_priority"] = 0
    energy_mask = raw_facts["nutrient"] == "energy"
    carbohydrate_mask = raw_facts["nutrient"] == "carbohydrate"
    raw_facts.loc[energy_mask, "_priority"] = (
        raw_facts.loc[energy_mask, "source_nutrient_name"]
        .map(ENERGY_PRIORITY)
        .fillna(99)
    )
    raw_facts.loc[carbohydrate_mask, "_priority"] = (
        raw_facts.loc[carbohydrate_mask, "source_nutrient_name"]
        .map(CARBOHYDRATE_PRIORITY)
        .fillna(99)
    )
    canonical_facts = (
        raw_facts.sort_values(
            ["fdc_id", "nutrient", "_priority", "nutrient_id"], kind="stable"
        )
        .drop_duplicates(["fdc_id", "nutrient"], keep="first")
        .copy()
    )
    canonical_facts = canonical_facts[
        [
            "fdc_id",
            "nutrient",
            "amount",
            "unit_name",
            "nutrient_id",
            "source_nutrient_name",
            "source_id",
            "source_record_id",
            "basis",
            "calculation_method",
        ]
    ].rename(columns={"unit_name": "unit"})

    output_dir.mkdir(parents=True, exist_ok=True)
    foods.to_parquet(output_dir / "usda_foods.parquet", index=False)
    canonical_facts[canonical_facts["nutrient"].isin(COMPLEMENT_NUTRIENTS.values())].to_parquet(
        output_dir / "usda_complement_nutrients.parquet", index=False
    )
    canonical_facts = canonical_facts[canonical_facts["nutrient"].isin(CORE_NUTRIENTS.values())]
    canonical_facts.to_parquet(
        output_dir / "usda_core_nutrients.parquet", index=False
    )
    portions.to_parquet(output_dir / "usda_portions.parquet", index=False)

    coverage = (
        canonical_facts.assign(present=True)
        .pivot_table(
            index="fdc_id",
            columns="nutrient",
            values="present",
            aggfunc="any",
            fill_value=False,
        )
        .reindex(columns=sorted({value for value in CORE_NUTRIENTS.values()}), fill_value=False)
    )
    coverage["core_nutrient_count"] = coverage.sum(axis=1)
    coverage = foods[["fdc_id", "source_id"]].merge(
        coverage.reset_index(), on="fdc_id", how="left"
    )
    nutrient_columns = sorted({value for value in CORE_NUTRIENTS.values()})
    coverage[nutrient_columns] = coverage[nutrient_columns].fillna(False)
    coverage["core_nutrient_count"] = (
        coverage["core_nutrient_count"].fillna(0).astype(int)
    )
    coverage["has_all_six"] = coverage["core_nutrient_count"] == 6
    coverage.to_parquet(output_dir / "usda_core_coverage.parquet", index=False)

    report = {
        "pipeline_version": "0.1.0",
        "food_count": int(len(foods)),
        "core_nutrient_fact_count": int(len(canonical_facts)),
        "portion_count": int(len(portions)),
        "foods_with_all_six": int(coverage["has_all_six"].sum()),
        "by_source": {},
    }
    for source_id, group in coverage.groupby("source_id"):
        report["by_source"][source_id] = {
            "food_count": int(len(group)),
            "foods_with_all_six": int(group["has_all_six"].sum()),
        }
    (output_dir / "usda_ingest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
