from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .sources import source_path


NUTRIENT_COLUMNS = {
    "Calories": ("energy", "kcal"),
    "ProteinContent": ("protein", "g"),
    "FatContent": ("fat", "g"),
    "CarbohydrateContent": ("carbohydrate", "g"),
    "FiberContent": ("fiber", "g"),
    "SodiumContent": ("sodium", "mg"),
}

INGREDIENT_SCHEMA = pa.schema([
    ("recipe_id", pa.int64()),
    ("position", pa.int64()),
    ("ingredient_name", pa.string()),
    ("quantity_text", pa.string()),
    ("source_id", pa.string()),
    ("source_record_id", pa.string()),
])

def _source_dir(project_root: Path, source_id: str) -> Path:
    return source_path(project_root, source_id)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if isinstance(value, list):
        return value
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    return [value]


def _write_chunk(
    writer: pq.ParquetWriter | None,
    output_path: Path,
    buffer: dict[str, list[Any]],
) -> pq.ParquetWriter:
    table = pa.Table.from_pydict(buffer, schema=INGREDIENT_SCHEMA)
    if writer is None:
        writer = pq.ParquetWriter(output_path, table.schema)
    writer.write_table(table)
    for values in buffer.values():
        values.clear()
    return writer


def _write_recipe_ingredients(recipes: pd.DataFrame, output_path: Path) -> int:
    buffer: dict[str, list[Any]] = {
        "recipe_id": [],
        "position": [],
        "ingredient_name": [],
        "quantity_text": [],
        "source_id": [],
        "source_record_id": [],
    }
    writer = None
    row_count = 0
    for row in recipes[
        ["recipe_id", "ingredient_names", "ingredient_quantities"]
    ].itertuples(index=False):
        names = _as_list(row.ingredient_names)
        quantities = _as_list(row.ingredient_quantities)
        for position, name in enumerate(names, start=1):
            quantity = quantities[position - 1] if position <= len(quantities) else None
            buffer["recipe_id"].append(int(row.recipe_id))
            buffer["position"].append(position)
            buffer["ingredient_name"].append(
                str(name).strip() if name is not None else ""
            )
            buffer["quantity_text"].append(
                str(quantity).strip()
                if quantity is not None and not pd.isna(quantity)
                else None
            )
            buffer["source_id"].append("foodcom_complete_local_2025")
            buffer["source_record_id"].append(str(int(row.recipe_id)))
            row_count += 1
            if row_count % 100_000 == 0:
                writer = _write_chunk(writer, output_path, buffer)
    if buffer["recipe_id"] or writer is None:
        writer = _write_chunk(writer, output_path, buffer)
    if writer is not None:
        writer.close()
    return row_count


def _write_recipe_nutrients(recipes: pd.DataFrame, output_path: Path) -> int:
    writer = None
    row_count = 0
    for source_column, (nutrient, unit) in NUTRIENT_COLUMNS.items():
        facts = recipes[["recipe_id", source_column]].rename(
            columns={source_column: "amount"}
        )
        facts = facts[facts["amount"].notna()].copy()
        facts["recipe_id"] = facts["recipe_id"].astype("int64")
        facts["nutrient"] = nutrient
        facts["unit"] = unit
        facts["basis"] = "per_serving"
        facts["calculation_method"] = "source_reported"
        facts["source_id"] = "foodcom_complete_local_2025"
        facts["source_record_id"] = facts["recipe_id"].astype(str)
        table = pa.Table.from_pandas(facts, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema)
        writer.write_table(table)
        row_count += int(len(facts))
        del facts
    if writer is not None:
        writer.close()
    return row_count


def ingest_foodcom(project_root: Path, output_dir: Path) -> dict[str, Any]:
    source_id = "foodcom_complete_local_2025"
    source_dir = _source_dir(project_root, source_id)
    recipe_path = source_dir / "recipes.parquet"
    review_path = source_dir / "reviews.parquet"
    missing = [str(path) for path in (recipe_path, review_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Food.com source files: {missing}")

    recipe_source_columns = [
        "RecipeId",
        "Name",
        "AuthorId",
        "DatePublished",
        "RecipeCategory",
        "RecipeIngredientQuantities",
        "RecipeIngredientParts",
        "AggregatedRating",
        "ReviewCount",
        "Calories",
        "FatContent",
        "SodiumContent",
        "CarbohydrateContent",
        "FiberContent",
        "ProteinContent",
        "RecipeServings",
    ]
    review_source_columns = [
        "ReviewId",
        "RecipeId",
        "AuthorId",
        "Rating",
        "DateSubmitted",
    ]
    recipes_raw = pd.read_parquet(recipe_path, columns=recipe_source_columns)
    reviews_raw = pd.read_parquet(review_path, columns=review_source_columns)

    recipes_raw.rename(
        columns={
            "RecipeId": "recipe_id",
            "Name": "name",
            "AuthorId": "author_id",
            "DatePublished": "date_published",
            "RecipeCategory": "category",
            "RecipeIngredientQuantities": "ingredient_quantities",
            "RecipeIngredientParts": "ingredient_names",
            "AggregatedRating": "aggregated_rating",
            "ReviewCount": "review_count",
            "RecipeServings": "servings",
        },
        inplace=True,
    )
    recipes = recipes_raw
    recipes["recipe_id"] = recipes["recipe_id"].astype("int64")
    if recipes["recipe_id"].duplicated().any():
        raise ValueError("Food.com recipe IDs must be unique")
    recipes.sort_values("recipe_id", kind="stable", inplace=True)
    for column in NUTRIENT_COLUMNS:
        values = pd.to_numeric(recipes[column], errors="coerce").astype("float64")
        valid = np.isfinite(values) & (values > 0 if column == "Calories" else values >= 0)
        recipes[column] = values.where(valid)
    recipes["source_id"] = source_id
    recipes["source_record_id"] = recipes["recipe_id"].astype(str)
    recipes["nutrition_basis"] = "per_serving"
    recipes["calculation_method"] = "source_reported"
    recipes["has_complete_core_nutrition"] = recipes[
        list(NUTRIENT_COLUMNS)
    ].notna().all(axis=1)

    recipe_columns = [
        "recipe_id",
        "name",
        "author_id",
        "date_published",
        "category",
        "ingredient_quantities",
        "ingredient_names",
        "aggregated_rating",
        "review_count",
        "Calories",
        "FatContent",
        "SodiumContent",
        "CarbohydrateContent",
        "FiberContent",
        "ProteinContent",
        "servings",
        "source_id",
        "source_record_id",
        "nutrition_basis",
        "calculation_method",
        "has_complete_core_nutrition",
    ]
    recipes = recipes[recipe_columns].rename(
        columns={
            "Calories": "energy_kcal",
            "FatContent": "fat_g",
            "SodiumContent": "sodium_mg",
            "CarbohydrateContent": "carbohydrate_g",
            "FiberContent": "fiber_g",
            "ProteinContent": "protein_g",
        }
    )

    reviews_raw.rename(
        columns={
            "ReviewId": "review_id",
            "RecipeId": "recipe_id",
            "AuthorId": "user_id",
            "Rating": "rating",
            "DateSubmitted": "date_submitted",
        },
        inplace=True,
    )
    reviews = reviews_raw
    reviews["source_id"] = source_id
    reviews["source_record_id"] = reviews["review_id"].astype(str)

    users = (
        reviews[["user_id"]]
        .sort_values(["user_id"], kind="stable")
        .drop_duplicates(["user_id"], keep="first")
        .copy()
    )
    users["demographic_origin"] = "not_available_in_foodcom_reviews"
    users["profile_origin"] = "foodcom_review_author"
    users["source_id"] = source_id
    users["source_record_id"] = users["user_id"].astype(str)

    recipe_ids = set(recipes["recipe_id"])
    known_recipe_reviews = reviews["recipe_id"].isin(recipe_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    recipes.to_parquet(output_dir / "foodcom_recipes.parquet", index=False)
    reviews.to_parquet(output_dir / "foodcom_reviews.parquet", index=False)
    users.to_parquet(output_dir / "foodcom_users.parquet", index=False)
    recipe_nutrient_count = _write_recipe_nutrients(
        recipes_raw,
        output_dir / "foodcom_recipe_nutrients.parquet",
    )
    recipe_ingredient_count = _write_recipe_ingredients(
        recipes, output_dir / "foodcom_recipe_ingredients.parquet"
    )

    cutoff = pd.Timestamp("2018-12-31 23:59:59", tz="UTC")
    report = {
        "pipeline_version": "0.1.0",
        "source_id": source_id,
        "source_dir": str(source_dir),
        "recipe_count": int(len(recipes)),
        "unique_recipe_id_count": int(recipes["recipe_id"].nunique()),
        "recipe_date_min": str(recipes["date_published"].min()),
        "recipe_date_max": str(recipes["date_published"].max()),
        "recipes_published_through_2018": int(
            (recipes["date_published"] <= cutoff).sum()
        ),
        "recipes_with_complete_core_nutrition": int(
            recipes["has_complete_core_nutrition"].sum()
        ),
        "recipe_nutrient_fact_count": recipe_nutrient_count,
        "recipe_ingredient_literal_count": recipe_ingredient_count,
        "review_count": int(len(reviews)),
        "unique_review_id_count": int(reviews["review_id"].nunique()),
        "unique_user_id_count": int(users["user_id"].nunique()),
        "unique_reviewed_recipe_count": int(reviews["recipe_id"].nunique()),
        "reviews_with_known_recipe_count": int(known_recipe_reviews.sum()),
        "reviews_with_unknown_recipe_count": int((~known_recipe_reviews).sum()),
        "review_date_min": str(reviews["date_submitted"].min()),
        "review_date_max": str(reviews["date_submitted"].max()),
        "reviews_submitted_through_2018": int(
            (reviews["date_submitted"] <= cutoff).sum()
        ),
        "rating_distribution": {
            str(key): int(value)
            for key, value in reviews["rating"]
            .value_counts(dropna=False)
            .sort_index()
            .items()
        },
        "notes": [
            "Food.com recipe nutrition is retained as source-reported per-serving nutrition.",
            "Food.com users are derived from distinct review author IDs.",
            "Age, gender, and health status are not present in these raw Food.com recipe/review files.",
        ],
    }
    (output_dir / "foodcom_ingest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
