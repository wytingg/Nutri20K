from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


MASS_FACTORS = {
    "g": 1.0, "gram": 1.0, "grams": 1.0,
    "kg": 1000.0, "kilogram": 1000.0, "kilograms": 1000.0,
    "mg": 0.001, "milligram": 0.001, "milligrams": 0.001,
    "oz": 28.349523125, "ounce": 28.349523125, "ounces": 28.349523125,
    "lb": 453.59237, "lbs": 453.59237, "pound": 453.59237, "pounds": 453.59237,
}
MASS_TEXT = re.compile(r"^((?:\d+\s+)?\d+/\d+|\d+(?:\.\d+)?|\.\d+)\s*([a-z]+)\.?$")


def explicit_grams(quantity: str | None) -> float | None:
    if not isinstance(quantity, str):
        return None
    text = re.sub(r"(?<=\d)(?=[¼½¾⅐-⅞])", " ", quantity)
    text = unicodedata.normalize("NFKC", text).lower().strip().replace("⁄", "/")
    match = MASS_TEXT.fullmatch(text)
    if not match or match[2] not in MASS_FACTORS:
        return None
    try:
        value = float(sum(Fraction(part) for part in match[1].split()) * MASS_FACTORS[match[2]])
    except (OverflowError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _gram_overrides(path: Path | None) -> dict:
    if path is None:
        return {}
    columns = ["recipe_id", "position", "ingredient_id", "grams"]
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
    else:
        frame = pd.read_csv(path, usecols=columns)
    frame["grams"] = pd.to_numeric(frame["grams"], errors="coerce")
    if frame[columns].isna().any().any() or not frame["grams"].map(lambda v: math.isfinite(v) and v > 0).all():
        raise ValueError("Every gram override must identify an ingredient occurrence and a finite positive mass")
    keys = ["recipe_id", "position", "ingredient_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate recipe ingredient gram override")
    return frame.set_index(keys)["grams"].to_dict()


def _literal_key(name: str, quantity: str | None) -> tuple[str, str]:
    name = " ".join(unicodedata.normalize("NFKC", name).casefold().split())
    quantity = " ".join(unicodedata.normalize("NFKC", quantity or "").replace("⁄", "/").split())
    return name, quantity


def _archive_groups(path: Path | None, allow_defaults: bool):
    if path is None:
        return
    parquet = pq.ParquetFile(path)
    columns = ["recipe_id", "ingredient_raw", "qty_raw", "grams_eff", "grams_source", "fdc_id"]
    rows = (row for batch in parquet.iter_batches(columns=columns) for row in batch.to_pylist())
    previous = None
    for recipe_id, items in groupby(rows, key=lambda row: row["recipe_id"]):
        if recipe_id is None or not math.isfinite(recipe_id) or recipe_id != int(recipe_id):
            raise ValueError("Expected numeric recipe IDs in the archived gram table")
        recipe_id = int(recipe_id)
        if previous is not None and recipe_id <= previous:
            raise ValueError("Archived grams must be ordered by recipe ID")
        previous = recipe_id
        values = {}
        conflicted = set()
        for row in items:
            mass, source = row["grams_eff"], row["grams_source"]
            if not row["ingredient_raw"] or mass is None or not math.isfinite(mass) or mass <= 0:
                continue
            if source not in {"household", "heuristic"} and not (source == "default" and allow_defaults):
                continue
            key = _literal_key(row["ingredient_raw"], row["qty_raw"])
            value = (mass, source, row["fdc_id"])
            if key in values and value != values[key]:
                conflicted.add(key)
            values[key] = value
        for key in conflicted:
            del values[key]
        yield recipe_id, values


def write_derived_recipe_nutrients(
    project_root: Path, graph_dir: Path, core_nutrients: list[tuple[str, str]],
    grams_path: Path | None = None,
    archived_grams_path: Path | None = None,
    allow_archive_defaults: bool = False,
) -> dict:
    foodcom = project_root / "data/processed/foodcom"
    raw = pd.read_parquet(
        foodcom / "foodcom_recipes.parquet", columns=["recipe_id", "servings", "ingredient_names"]
    )
    servings = pd.to_numeric(raw.set_index("recipe_id")["servings"], errors="coerce").astype(float).to_dict()
    expected_positions = raw.set_index("recipe_id")["ingredient_names"].map(
        lambda names: len(names) if isinstance(names, (list, tuple)) or hasattr(names, "__len__") else 0
    ).to_dict()
    ingredients = pd.read_parquet(graph_dir / "ingredient_usda_alignment.parquet")
    ingredients = ingredients.dropna(subset=["fdc_id"]).set_index("ingredient_id")["fdc_id"].to_dict()
    raw_densities = pd.read_parquet(project_root / "data/processed/usda/usda_core_nutrients.parquet")
    nutrients = [nutrient for nutrient, _ in core_nutrients]
    density = raw_densities.pivot(index="fdc_id", columns="nutrient", values="amount").reindex(columns=nutrients)
    density = density.dropna().to_dict(orient="index")
    overrides = _gram_overrides(grams_path)
    schema = pa.schema([
        ("head_id", pa.string()), ("tail_id", pa.string()), ("relation", pa.string()),
        ("value", pa.float64()), ("recipe_total", pa.float64()), ("servings", pa.float64()), ("unit", pa.string()),
        ("basis", pa.string()), ("calculation_method", pa.string()),
        ("mass_sources", pa.string()),
        ("source_id", pa.string()), ("source_record_id", pa.string()),
        ("pipeline_version", pa.string()),
    ])
    stats = {"edge_count": 0, "derived_recipes": 0, "missing_mass_recipes": 0,
             "missing_density_recipes": 0, "missing_servings_recipes": 0,
             "missing_ingredient_recipes": 0}
    mass_counts = Counter()
    recipe_mass_sources = Counter()
    archived_recipes = _archive_groups(archived_grams_path, allow_archive_defaults)
    archived = next(archived_recipes, None)
    buffer = []
    current = None
    totals = dict.fromkeys(nutrients, 0.0)
    missing_mass = missing_density = False
    positions_seen = 0

    def flush(writer) -> None:
        if current is None:
            return
        count = servings.get(current, float("nan"))
        missing_servings = not math.isfinite(count) or count <= 0
        missing_ingredient = positions_seen != expected_positions.get(current, 0)
        stats["missing_servings_recipes"] += missing_servings
        stats["missing_mass_recipes"] += missing_mass
        stats["missing_density_recipes"] += missing_density
        stats["missing_ingredient_recipes"] += missing_ingredient
        if missing_servings or missing_mass or missing_density or missing_ingredient or totals["energy"] <= 0:
            return
        source_labels = ",".join(sorted(recipe_mass_sources))
        for nutrient, unit in core_nutrients:
            buffer.append({
                "head_id": f"recipe:{current}", "tail_id": f"nutrient:{nutrient}",
                "relation": "hasNutrient", "value": totals[nutrient] / count,
                "recipe_total": totals[nutrient], "servings": count, "unit": unit, "basis": "per_serving",
                "calculation_method": "sum_usda_density_times_grams",
                "mass_sources": source_labels,
                "source_id": "foodcom_usda_ingredient_sum", "source_record_id": str(current),
                "pipeline_version": "0.2.0",
            })
        stats["derived_recipes"] += 1
        stats["edge_count"] += len(core_nutrients)
        if len(buffer) >= 100_000:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            buffer.clear()

    input_file = pq.ParquetFile(graph_dir / "edges_hasIngredient.parquet")
    columns = ["recipe_id", "position", "ingredient_id", "ingredient_name", "quantity_text"]
    with pq.ParquetWriter(graph_dir / "edges_hasNutrient.parquet", schema) as writer:
        for batch in input_file.iter_batches(columns=columns):
            data = batch.to_pydict()
            for rid, position, ingredient, name, quantity in zip(*(data[column] for column in columns)):
                if current != rid:
                    flush(writer)
                    current = rid
                    totals = dict.fromkeys(nutrients, 0.0)
                    missing_mass = missing_density = False
                    positions_seen = 0
                    recipe_mass_sources.clear()
                    while archived is not None and archived[0] < rid:
                        archived = next(archived_recipes, None)
                positions_seen += 1
                mass = overrides.get((rid, position, ingredient))
                origin = "position_override"
                fdc_id = ingredients.get(ingredient)
                if mass is None:
                    mass = explicit_grams(quantity)
                    origin = "explicit_mass"
                if mass is None and archived is not None and archived[0] == rid:
                    match = archived[1].get(_literal_key(name, quantity))
                    if match is not None:
                        mass, source, archive_fdc_id = match
                        origin = f"archive_{source}"
                        if archive_fdc_id is not None:
                            fdc_id = archive_fdc_id
                values = density.get(fdc_id)
                missing_mass |= mass is None
                missing_density |= values is None
                mass_counts[origin if mass is not None else "missing"] += 1
                if mass is not None:
                    recipe_mass_sources[origin] += 1
                if mass is not None and values is not None:
                    for nutrient in nutrients:
                        totals[nutrient] += values[nutrient] * mass / 100
        flush(writer)
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
    return {**stats, "ingredient_mass_sources": dict(mass_counts)}
