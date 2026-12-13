from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .recipe_composition import write_derived_recipe_nutrients
from .ingest_usda import COMPLEMENT_NUTRIENTS


CORE_NUTRIENTS = [
    ("energy", "kcal"),
    ("protein", "g"),
    ("fat", "g"),
    ("carbohydrate", "g"),
    ("fiber", "g"),
    ("sodium", "mg"),
]
TAG_NUTRIENTS = [nutrient for nutrient, _ in CORE_NUTRIENTS] + sorted(COMPLEMENT_NUTRIENTS.values())

STOP_DESCRIPTORS = {
    "fresh",
    "dried",
    "frozen",
    "chopped",
    "minced",
    "sliced",
    "diced",
    "crushed",
    "ground",
    "grated",
    "shredded",
    "cooked",
    "uncooked",
    "raw",
    "boneless",
    "skinless",
    "large",
    "small",
    "medium",
    "lean",
    "lowfat",
    "low-fat",
    "reduced-fat",
    "extra",
}

RECIPE_NUTRIENT_SANITY_LIMITS = {
    "energy_kcal": (1.0, 5000.0),
    "protein_g": (0.0, 300.0),
    "fat_g": (0.0, 400.0),
    "carbohydrate_g": (0.0, 1000.0),
    "fiber_g": (0.0, 150.0),
    "sodium_mg": (0.0, 10000.0),
}

NON_FOOD_CATEGORY_PATTERNS = [
    "bath",
    "beauty",
    "pet food",
    "household",
    "cleaner",
    "non-food",
]


def normalize_ingredient_name(value: object) -> str:
    text = "" if value is None else str(value)
    text = text.lower()
    text = text.replace("&", " and ")
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    words = [word for word in text.split() if word not in STOP_DESCRIPTORS]
    text = " ".join(words)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 3 and text.endswith("ies"):
        text = text[:-3] + "y"
    elif len(text) > 3 and text.endswith("es"):
        text = text[:-2]
    elif len(text) > 3 and text.endswith("s"):
        text = text[:-1]
    return text


def node_id(entity_type: str, raw_id: object) -> str:
    return f"{entity_type}:{raw_id}"


def _writer_from_buffer(
    writer: pq.ParquetWriter | None,
    output_path: Path,
    buffer: dict[str, list[Any]],
    schema: pa.Schema,
) -> pq.ParquetWriter:
    table = pa.Table.from_pydict(buffer, schema=schema)
    if writer is None:
        writer = pq.ParquetWriter(output_path, schema)
    writer.write_table(table)
    for values in buffer.values():
        values.clear()
    return writer


def _close_writer(writer: pq.ParquetWriter | None) -> None:
    if writer is not None:
        writer.close()


def _load_complement_rules(project_root: Path) -> list[dict[str, Any]]:
    path = project_root / "config" / "complementarity_rules.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rules"]


def _passes_recipe_quality(row: pd.Series) -> tuple[bool, str | None]:
    category = "" if pd.isna(row.get("category")) else str(row.get("category")).lower()
    if any(pattern in category for pattern in NON_FOOD_CATEGORY_PATTERNS):
        return False, "non_food_category"
    for column, (low, high) in RECIPE_NUTRIENT_SANITY_LIMITS.items():
        value = row.get(column)
        if pd.isna(value):
            return False, f"missing_{column}"
        value = float(value)
        if value < low:
            return False, f"low_{column}"
        if value > high:
            return False, f"high_{column}"
    return True, None


def _load_allowed_recipe_ids(
    project_root: Path, output_dir: Path, enabled: bool
) -> tuple[set[int] | None, dict[str, Any]]:
    recipe_path = (
        project_root / "data" / "processed" / "foodcom" / "foodcom_recipes.parquet"
    )
    recipes = pd.read_parquet(
        recipe_path,
        columns=[
            "recipe_id",
            "name",
            "category",
            "energy_kcal",
            "protein_g",
            "fat_g",
            "carbohydrate_g",
            "fiber_g",
            "sodium_mg",
        ],
    )
    if not enabled:
        return None, {
            "enabled": False,
            "input_recipe_count": int(len(recipes)),
            "kept_recipe_count": int(len(recipes)),
            "removed_recipe_count": 0,
            "rules": {},
        }
    reasons = []
    keep_mask = []
    for _idx, row in recipes.iterrows():
        passed, reason = _passes_recipe_quality(row)
        keep_mask.append(passed)
        reasons.append(reason)
    recipes["_quality_keep"] = keep_mask
    recipes["_quality_reason"] = reasons
    removed = recipes[~recipes["_quality_keep"]].copy()
    removed.to_parquet(output_dir / "recipe_quality_removed_recipes.parquet", index=False)
    allowed = set(recipes.loc[recipes["_quality_keep"], "recipe_id"].astype("int64"))
    report = {
        "enabled": True,
        "input_recipe_count": int(len(recipes)),
        "kept_recipe_count": int(len(allowed)),
        "removed_recipe_count": int(len(removed)),
        "reason_counts": {
            str(key): int(value)
            for key, value in removed["_quality_reason"].value_counts().items()
        },
        "rules": {
            "nutrient_limits": RECIPE_NUTRIENT_SANITY_LIMITS,
            "excluded_category_patterns": NON_FOOD_CATEGORY_PATTERNS,
        },
    }
    (output_dir / "recipe_quality_filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return allowed, report


def _load_allowed_user_ids(
    project_root: Path, output_dir: Path, enabled: bool
) -> tuple[set[int] | None, dict[str, Any]]:
    user_path = project_root / "data" / "processed" / "users" / "nckg_users.parquet"
    users = pd.read_parquet(
        user_path,
        columns=[
            "user_id",
            "has_legacy_profile",
            "has_all_six_numeric_targets",
            "energy_kcal",
            "protein_g",
            "fat_g",
            "carbohydrate_g",
            "fiber_g",
            "sodium_mg",
        ],
    )
    complete_mask = users["has_all_six_numeric_targets"].fillna(False).astype(bool)
    if not enabled:
        return None, {
            "enabled": False,
            "input_user_count": int(len(users)),
            "kept_user_count": int(len(users)),
            "removed_user_count": 0,
            "complete_target_user_count": int(complete_mask.sum()),
            "rules": {},
        }

    target_columns = list(RECIPE_NUTRIENT_SANITY_LIMITS)
    numeric_target_mask = pd.Series(True, index=users.index)
    missing_fields: list[list[str]] = []
    for _idx, row in users[target_columns].iterrows():
        missing_fields.append(
            [
                column
                for column in target_columns
                if pd.isna(row[column])
            ]
        )
    for column in target_columns:
        numeric_target_mask &= pd.to_numeric(users[column], errors="coerce").notna()
    keep_mask = complete_mask & numeric_target_mask
    removed = users.loc[~keep_mask].copy()
    removed["_missing_target_fields"] = [
        ",".join(fields) for keep, fields in zip(keep_mask.tolist(), missing_fields) if not keep
    ]
    removed["_target_quality_reason"] = "incomplete_numeric_targets"
    removed.loc[
        ~removed["has_legacy_profile"].fillna(False).astype(bool),
        "_target_quality_reason",
    ] = "missing_user_profile"
    removed.to_parquet(output_dir / "user_target_removed_users.parquet", index=False)

    allowed = set(users.loc[keep_mask, "user_id"].astype("int64"))
    report = {
        "enabled": True,
        "input_user_count": int(len(users)),
        "kept_user_count": int(len(allowed)),
        "removed_user_count": int(len(removed)),
        "reason_counts": {
            str(key): int(value)
            for key, value in removed["_target_quality_reason"].value_counts().items()
        },
        "missing_target_field_counts": {
            column: int(users[column].isna().sum()) for column in target_columns
        },
        "rules": {
            "required_target_columns": target_columns,
            "requires_has_all_six_numeric_targets": True,
        },
    }
    (output_dir / "user_target_filter_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return allowed, report


def _load_usda_tag_rows(
    project_root: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    food_path = project_root / "data" / "processed" / "usda" / "usda_foods.parquet"
    nutrient_path = (
        project_root / "data" / "processed" / "usda" / "usda_core_nutrients.parquet"
    )
    foods = pd.read_parquet(
        food_path,
        columns=["fdc_id", "description", "source_id", "source_record_id"],
    )
    columns = ["fdc_id", "nutrient", "amount"]
    facts = pd.read_parquet(nutrient_path, columns=columns)
    extra_path = nutrient_path.with_name("usda_complement_nutrients.parquet")
    if extra_path.exists():
        facts = pd.concat([facts, pd.read_parquet(extra_path, columns=columns)], ignore_index=True)
    pivot = facts.pivot_table(
        index="fdc_id", columns="nutrient", values="amount", aggfunc="first"
    ).reindex(columns=TAG_NUTRIENTS).reset_index()
    merged = foods.merge(pivot, on="fdc_id", how="left")
    merged["ingredient_id"] = merged["description"].map(normalize_ingredient_name)
    merged["coverage"] = merged[[name for name, _ in CORE_NUTRIENTS]].notna().sum(axis=1)
    merged = merged.sort_values(
        ["ingredient_id", "coverage", "fdc_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    best = merged.drop_duplicates(["ingredient_id"], keep="first")
    lookup = {
        row.ingredient_id: {
            "fdc_id": int(row.fdc_id),
            "description": row.description,
            "source_id": row.source_id,
            "alignment_method": "exact_normalized_name",
            **{nutrient: getattr(row, nutrient) for nutrient in TAG_NUTRIENTS},
        }
        for row in best.itertuples(index=False)
        if row.ingredient_id
    }
    candidates = []
    for row in best.itertuples(index=False):
        if not row.ingredient_id:
            continue
        tokens = set(str(row.ingredient_id).split())
        if not tokens:
            continue
        candidates.append(
            {
                "ingredient_id": row.ingredient_id,
                "tokens": tokens,
                "fdc_id": int(row.fdc_id),
                "description": row.description,
                "source_id": row.source_id,
                "coverage": int(row.coverage),
                **{nutrient: getattr(row, nutrient) for nutrient in TAG_NUTRIENTS},
            }
        )
    return lookup, candidates


def _align_usda(
    ingredient_id: str,
    lookup: dict[str, dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    exact = lookup.get(ingredient_id)
    if exact is not None:
        return exact
    tokens = set(ingredient_id.split())
    best: tuple[tuple[float, int, int, int], dict[str, Any]] | None = None
    for candidate in candidates:
        candidate_tokens = candidate["tokens"]
        overlap = len(tokens & candidate_tokens)
        if len(tokens) == 1:
            token = next(iter(tokens))
            variants = {token, f"{token}s", f"{token}es"}
            starts_with_token = any(
                candidate["ingredient_id"].startswith(f"{variant} ")
                or candidate["ingredient_id"] == variant
                for variant in variants
            )
            contains_token = bool(variants & candidate_tokens)
            if not (starts_with_token or contains_token):
                continue
            ratio = overlap / max(1, len(candidate_tokens))
            score = (
                1.0 if starts_with_token else 0.0,
                -len(candidate_tokens),
                candidate["coverage"],
                ratio,
            )
            if best is None or score > best[0]:
                best = (score, candidate)
            continue
        if not (tokens <= candidate_tokens or candidate_tokens <= tokens):
            continue
        ratio = overlap / max(len(tokens), len(candidate_tokens))
        if ratio < 0.5:
            continue
        score = (ratio, overlap, -abs(len(tokens) - len(candidate_tokens)), candidate["coverage"])
        if best is None or score > best[0]:
            best = (score, candidate)
    if best is None:
        return None
    aligned = dict(best[1])
    aligned.pop("tokens", None)
    aligned["alignment_method"] = (
        "lexical_single_token" if len(tokens) == 1 else "lexical_token_subset"
    )
    return aligned


def _write_recipe_ingredient_edges(
    input_path: Path,
    output_path: Path,
    allowed_recipe_ids: set[int] | None = None,
) -> tuple[Counter[str], Counter[str], Counter[tuple[str, str]], Counter[str], int]:
    schema = pa.schema(
        [
            ("head_id", pa.string()),
            ("tail_id", pa.string()),
            ("relation", pa.string()),
            ("recipe_id", pa.int64()),
            ("ingredient_id", pa.string()),
            ("ingredient_name", pa.string()),
            ("quantity_text", pa.string()),
            ("position", pa.int64()),
            ("source_id", pa.string()),
            ("source_record_id", pa.string()),
            ("pipeline_version", pa.string()),
        ]
    )
    buffer = {name: [] for name in schema.names}
    writer = None
    ingredient_edge_count: Counter[str] = Counter()
    ingredient_recipe_count: Counter[str] = Counter()
    pair_count: Counter[tuple[str, str]] = Counter()
    original_name_count: Counter[str] = Counter()
    recipe_count = 0
    current_recipe: int | None = None
    current_ingredients: set[str] = set()

    def flush_recipe() -> None:
        nonlocal recipe_count
        if current_recipe is None:
            return
        recipe_count += 1
        for ingredient_id in current_ingredients:
            ingredient_recipe_count[ingredient_id] += 1
        for left, right in combinations(sorted(current_ingredients), 2):
            pair_count[(left, right)] += 1

    parquet_file = pq.ParquetFile(input_path)
    columns = ["recipe_id", "position", "ingredient_name", "quantity_text"]
    for batch in parquet_file.iter_batches(batch_size=5_000, columns=columns):
        data = batch.to_pydict()
        for recipe_id_raw, position, raw_name, quantity in zip(
            data["recipe_id"],
            data["position"],
            data["ingredient_name"],
            data["quantity_text"],
        ):
            recipe_id = int(recipe_id_raw)
            if allowed_recipe_ids is not None and recipe_id not in allowed_recipe_ids:
                continue
            ingredient_id = normalize_ingredient_name(raw_name)
            if not ingredient_id:
                continue
            if current_recipe is None:
                current_recipe = recipe_id
            elif recipe_id != current_recipe:
                flush_recipe()
                current_recipe = recipe_id
                current_ingredients = set()
            raw_name_clean = str(raw_name).strip()
            current_ingredients.add(ingredient_id)
            ingredient_edge_count[ingredient_id] += 1
            original_name_count[f"{ingredient_id}\t{raw_name_clean}"] += 1

            buffer["head_id"].append(node_id("recipe", recipe_id))
            buffer["tail_id"].append(node_id("ingredient", ingredient_id))
            buffer["relation"].append("hasIngredient")
            buffer["recipe_id"].append(recipe_id)
            buffer["ingredient_id"].append(ingredient_id)
            buffer["ingredient_name"].append(raw_name_clean)
            buffer["quantity_text"].append(quantity)
            buffer["position"].append(int(position))
            buffer["source_id"].append("foodcom_complete_local_2025")
            buffer["source_record_id"].append(str(recipe_id))
            buffer["pipeline_version"].append("0.1.0")
            if len(buffer["head_id"]) >= 100_000:
                writer = _writer_from_buffer(writer, output_path, buffer, schema)
    flush_recipe()
    if buffer["head_id"] or writer is None:
        writer = _writer_from_buffer(writer, output_path, buffer, schema)
    _close_writer(writer)
    return (
        ingredient_edge_count,
        ingredient_recipe_count,
        pair_count,
        original_name_count,
        recipe_count,
    )


def _write_simple_edge_transform(
    input_path: Path,
    output_path: Path,
    relation: str,
    columns: list[str],
    build_rows,
    schema: pa.Schema,
) -> int:
    writer = None
    buffer = {name: [] for name in schema.names}
    row_count = 0
    parquet_file = pq.ParquetFile(input_path)
    for batch in parquet_file.iter_batches(batch_size=10_000, columns=columns):
        for row in build_rows(batch.to_pydict()):
            row["relation"] = relation
            for name in schema.names:
                buffer[name].append(row.get(name))
            row_count += 1
            if len(buffer["head_id"]) >= 100_000:
                writer = _writer_from_buffer(writer, output_path, buffer, schema)
    if buffer["head_id"] or writer is None:
        writer = _writer_from_buffer(writer, output_path, buffer, schema)
    _close_writer(writer)
    return row_count


def _write_has_nutrient_edges(
    project_root: Path, output_dir: Path, allowed_recipe_ids: set[int] | None = None,
) -> int:
    schema = pa.schema(
        [
            ("head_id", pa.string()),
            ("tail_id", pa.string()),
            ("relation", pa.string()),
            ("value", pa.float64()),
            ("unit", pa.string()),
            ("basis", pa.string()),
            ("calculation_method", pa.string()),
            ("source_id", pa.string()),
            ("source_record_id", pa.string()),
            ("pipeline_version", pa.string()),
        ]
    )

    def rows(data: dict[str, list[Any]]):
        for recipe_id, nutrient, amount, unit, basis, method, source_id, source_record_id in zip(
            data["recipe_id"],
            data["nutrient"],
            data["amount"],
            data["unit"],
            data["basis"],
            data["calculation_method"],
            data["source_id"],
            data["source_record_id"],
        ):
            recipe_id_int = int(recipe_id)
            if allowed_recipe_ids is not None and recipe_id_int not in allowed_recipe_ids:
                continue
            yield {
                "head_id": node_id("recipe", recipe_id_int),
                "tail_id": node_id("nutrient", nutrient),
                "value": float(amount),
                "unit": unit,
                "basis": basis,
                "calculation_method": method,
                "source_id": source_id,
                "source_record_id": source_record_id,
                "pipeline_version": "0.1.0",
            }

    return _write_simple_edge_transform(
        project_root
        / "data"
        / "processed"
        / "foodcom"
        / "foodcom_recipe_nutrients.parquet",
        output_dir / "edges_hasNutrient.parquet",
        "hasNutrient",
        [
            "recipe_id",
            "nutrient",
            "amount",
            "unit",
            "basis",
            "calculation_method",
            "source_id",
            "source_record_id",
        ],
        rows,
        schema,
    )


def _write_has_target_edges(
    project_root: Path,
    output_dir: Path,
    allowed_user_ids: set[int] | None = None,
) -> int:
    input_path = project_root / "data/processed/users/legacy_user_targets.parquet"
    columns = ["user_id", "nutrient", "target_value", "unit", "target_basis", "source_id", "profile_origin"]
    if "source_record_id" in pq.ParquetFile(input_path).schema_arrow.names:
        columns.append("source_record_id")
    schema = pa.schema(
        [
            ("head_id", pa.string()),
            ("tail_id", pa.string()),
            ("relation", pa.string()),
            ("target_value", pa.float64()),
            ("unit", pa.string()),
            ("target_basis", pa.string()),
            ("source_id", pa.string()),
            ("source_record_id", pa.string()),
            ("profile_origin", pa.string()),
            ("pipeline_version", pa.string()),
        ]
    )

    def rows(data: dict[str, list[Any]]):
        for user_id, nutrient, value, unit, basis, source_id, origin, source_record in zip(
            data["user_id"],
            data["nutrient"],
            data["target_value"],
            data["unit"],
            data["target_basis"],
            data["source_id"],
            data["profile_origin"],
            data.get("source_record_id", [None] * len(data["user_id"])),
        ):
            user_id_int = int(user_id)
            if allowed_user_ids is not None and user_id_int not in allowed_user_ids:
                continue
            yield {
                "head_id": node_id("user", user_id_int),
                "tail_id": node_id("nutrient", nutrient),
                "target_value": float(value),
                "unit": unit,
                "target_basis": basis,
                "source_id": source_id,
                "source_record_id": source_record,
                "profile_origin": origin,
                "pipeline_version": "0.1.0",
            }

    return _write_simple_edge_transform(
        input_path,
        output_dir / "edges_hasNutrientTarget.parquet",
        "hasNutrientTarget",
        columns,
        rows,
        schema,
    )


def _write_preference_edges(
    project_root: Path,
    output_dir: Path,
    preference_counts: Counter[str],
    allowed_user_ids: set[int] | None = None,
) -> int:
    schema = pa.schema(
        [
            ("head_id", pa.string()),
            ("tail_id", pa.string()),
            ("relation", pa.string()),
            ("preference", pa.string()),
            ("ingredient_id", pa.string()),
            ("ingredient_name", pa.string()),
            ("source_id", pa.string()),
            ("profile_origin", pa.string()),
            ("pipeline_version", pa.string()),
        ]
    )

    def rows(data: dict[str, list[Any]]):
        for user_id, preference, name, source_id, origin in zip(
            data["user_id"],
            data["preference"],
            data["ingredient_name"],
            data["source_id"],
            data["profile_origin"],
        ):
            user_id_int = int(user_id)
            if allowed_user_ids is not None and user_id_int not in allowed_user_ids:
                continue
            ingredient_id = normalize_ingredient_name(name)
            if not ingredient_id:
                continue
            preference_counts[ingredient_id] += 1
            yield {
                "head_id": node_id("user", user_id_int),
                "tail_id": node_id("ingredient", ingredient_id),
                "preference": preference,
                "ingredient_id": ingredient_id,
                "ingredient_name": str(name).strip(),
                "source_id": source_id,
                "profile_origin": origin,
                "pipeline_version": "0.1.0",
            }

    return _write_simple_edge_transform(
        project_root
        / "data"
        / "processed"
        / "users"
        / "legacy_user_preferences.parquet",
        output_dir / "edges_hasPreference.parquet",
        "hasPreference",
        ["user_id", "preference", "ingredient_name", "source_id", "profile_origin"],
        rows,
        schema,
    )


def _build_ingredient_nodes(
    ingredient_edge_count: Counter[str],
    ingredient_recipe_count: Counter[str],
    preference_counts: Counter[str],
    original_name_count: Counter[str],
) -> pd.DataFrame:
    best_name: dict[str, tuple[str, int]] = {}
    for key, count in original_name_count.items():
        ingredient_id, original_name = key.split("\t", 1)
        if ingredient_id not in best_name or count > best_name[ingredient_id][1]:
            best_name[ingredient_id] = (original_name, count)
    ingredient_ids = sorted(set(ingredient_edge_count) | set(preference_counts))
    return pd.DataFrame(
        [
            {
                "node_id": node_id("ingredient", ingredient_id),
                "entity_type": "Ingredient",
                "ingredient_id": ingredient_id,
                "name": best_name.get(ingredient_id, (ingredient_id, 0))[0],
                "normalized_name": ingredient_id,
                "recipe_edge_count": int(ingredient_edge_count[ingredient_id]),
                "recipe_count": int(ingredient_recipe_count[ingredient_id]),
                "preference_edge_count": int(preference_counts[ingredient_id]),
                "normalization_method": "nckg_simple_lexical_v0.1.0",
                "pipeline_version": "0.1.0",
            }
            for ingredient_id in ingredient_ids
        ]
    )


def _write_cooccurrence_edges(
    output_dir: Path,
    pair_count: Counter[tuple[str, str]],
    ingredient_recipe_count: Counter[str],
    recipe_count: int,
    min_count: int,
    ppmi_threshold: float,
) -> int:
    records = []
    for (left, right), count_ab in pair_count.items():
        if count_ab < min_count:
            continue
        count_left = ingredient_recipe_count[left]
        count_right = ingredient_recipe_count[right]
        if not count_left or not count_right:
            continue
        pmi = math.log((count_ab * recipe_count) / (count_left * count_right))
        ppmi = max(0.0, pmi)
        if ppmi < ppmi_threshold:
            continue
        for head, tail, confidence_denominator in (
            (left, right, count_left),
            (right, left, count_right),
        ):
            records.append(
                {
                    "head_id": node_id("ingredient", head),
                    "tail_id": node_id("ingredient", tail),
                    "relation": "cooccursWith",
                    "cooccurrence_count": int(count_ab),
                    "ppmi": float(ppmi),
                    "confidence": float(count_ab / confidence_denominator),
                    "support": float(count_ab / recipe_count),
                    "min_count": min_count,
                    "ppmi_threshold": ppmi_threshold,
                    "source_id": "foodcom_complete_local_2025",
                    "pipeline_version": "0.1.0",
                }
            )
    edges = pd.DataFrame.from_records(records, columns=[
        "head_id", "tail_id", "relation", "cooccurrence_count", "ppmi", "confidence",
        "support", "min_count", "ppmi_threshold", "source_id", "pipeline_version",
    ])
    edges.to_parquet(output_dir / "edges_cooccursWith.parquet", index=False)
    return int(len(edges))


def _write_tag_and_complement_edges(
    project_root: Path,
    output_dir: Path,
    ingredient_nodes: pd.DataFrame,
    max_per_tag: int,
    tag_quantile: float,
) -> tuple[int, int, pd.DataFrame]:
    lookup, candidates = _load_usda_tag_rows(project_root)
    tag_records = []
    alignment_records = []
    alignments = [
        (row, _align_usda(row.ingredient_id, lookup, candidates))
        for row in ingredient_nodes.itertuples(index=False)
    ]
    matched = pd.DataFrame([values for _, values in alignments if values is not None], columns=TAG_NUTRIENTS)
    thresholds = matched.quantile(tag_quantile, numeric_only=False).to_dict()
    for row, usda in alignments:
        ingredient_id = row.ingredient_id
        if usda is None:
            alignment_records.append(
                {
                    "ingredient_id": ingredient_id,
                    "node_id": row.node_id,
                    "alignment_method": "none",
                    "fdc_id": None,
                    "usda_description": None,
                }
            )
            continue
        alignment_records.append(
                {
                    "ingredient_id": ingredient_id,
                    "node_id": row.node_id,
                    "alignment_method": usda["alignment_method"],
                    "fdc_id": usda["fdc_id"],
                    "usda_description": usda["description"],
                }
        )
        for nutrient in TAG_NUTRIENTS:
            value = usda.get(nutrient)
            if pd.notna(value) and float(value) > 0 and float(value) >= thresholds[nutrient]:
                tag_records.append(
                    {
                        "head_id": row.node_id,
                        "tail_id": node_id("nutrient_tag", f"high_{nutrient}"),
                        "relation": "hasNutriTag",
                        "ingredient_id": ingredient_id,
                        "tag": f"high_{nutrient}",
                        "nutrient": nutrient,
                        "value_per_100g": float(value),
                        "threshold_value": thresholds[nutrient],
                        "threshold_quantile": tag_quantile,
                        "source_id": usda["source_id"],
                        "fdc_id": usda["fdc_id"],
                        "tagging_method": f"usda_{usda['alignment_method']}_q{tag_quantile:g}",
                        "pipeline_version": "0.1.0",
                    }
                )
    tag_edges = pd.DataFrame.from_records(tag_records, columns=[
        "head_id", "tail_id", "relation", "ingredient_id", "tag", "nutrient", "value_per_100g",
        "threshold_value", "threshold_quantile", "source_id", "fdc_id", "tagging_method",
        "pipeline_version",
    ])
    alignment = pd.DataFrame.from_records(alignment_records, columns=[
        "ingredient_id", "node_id", "alignment_method", "fdc_id", "usda_description",
    ])
    tag_edges.to_parquet(output_dir / "edges_hasNutriTag.parquet", index=False)
    alignment.to_parquet(output_dir / "ingredient_usda_alignment.parquet", index=False)

    tag_to_ingredients: dict[str, list[tuple[str, int]]] = defaultdict(list)
    frequency = {
        row.ingredient_id: int(row.recipe_count)
        for row in ingredient_nodes.itertuples(index=False)
    }
    for row in tag_edges[["ingredient_id", "tag"]].itertuples(index=False):
        tag_to_ingredients[row.tag].append((row.ingredient_id, frequency[row.ingredient_id]))
    for tag, values in tag_to_ingredients.items():
        values.sort(key=lambda item: (-item[1], item[0]))
        tag_to_ingredients[tag] = values[:max_per_tag]

    complement_records = []
    for rule in _load_complement_rules(project_root):
        sources = [item[0] for item in tag_to_ingredients.get(rule["source_tag"], [])]
        targets = [item[0] for item in tag_to_ingredients.get(rule["target_tag"], [])]
        for source in sources:
            for target in targets:
                if source == target:
                    continue
                complement_records.append(
                    {
                        "head_id": node_id("ingredient", source),
                        "tail_id": node_id("ingredient", target),
                        "relation": "complements",
                        "source_tag": rule["source_tag"],
                        "target_tag": rule["target_tag"],
                        "rule_id": rule["rule_id"],
                        "score": float(rule["score"]),
                        "mechanism": rule["mechanism"],
                        "max_ingredients_per_tag": max_per_tag,
                        "source_id": "nckg_complementarity_rules_v0.2.0",
                        "pipeline_version": "0.1.0",
                    }
                )
    complement_edges = pd.DataFrame.from_records(complement_records, columns=[
        "head_id", "tail_id", "relation", "source_tag", "target_tag", "rule_id", "score",
        "mechanism", "max_ingredients_per_tag", "source_id", "pipeline_version",
    ])
    complement_edges.to_parquet(output_dir / "edges_complements.parquet", index=False)
    return int(len(tag_edges)), int(len(complement_edges)), alignment


def _write_node_tables(
    project_root: Path,
    output_dir: Path,
    ingredient_nodes: pd.DataFrame,
    tag_edges: pd.DataFrame,
    allowed_recipe_ids: set[int] | None = None,
    allowed_user_ids: set[int] | None = None,
) -> dict[str, int]:
    recipes = pd.read_parquet(
        project_root / "data" / "processed" / "foodcom" / "foodcom_recipes.parquet",
        columns=["recipe_id", "name", "date_published", "category", "source_id", "source_record_id"],
    )
    if allowed_recipe_ids is not None:
        recipes = recipes[recipes["recipe_id"].isin(allowed_recipe_ids)].copy()
    recipe_nodes = pd.DataFrame(
        {
            "node_id": [node_id("recipe", int(value)) for value in recipes["recipe_id"]],
            "entity_type": "Recipe",
            "source_record_id": recipes["source_record_id"].astype(str),
            "name": recipes["name"],
            "date_published": recipes["date_published"],
            "category": recipes["category"],
            "source_id": recipes["source_id"],
            "pipeline_version": "0.1.0",
        }
    )
    users = pd.read_parquet(project_root / "data" / "processed" / "users" / "nckg_users.parquet")
    if allowed_user_ids is not None:
        users = users[users["user_id"].isin(allowed_user_ids)].copy()
    user_nodes = users.copy()
    user_nodes.insert(0, "node_id", [node_id("user", int(value)) for value in users["user_id"]])
    user_nodes.insert(1, "entity_type", "User")
    nutrients = pd.DataFrame(
        [
            {
                "node_id": node_id("nutrient", nutrient),
                "entity_type": "Nutrient",
                "nutrient_id": nutrient,
                "name": nutrient,
                "unit": unit,
                "pipeline_version": "0.1.0",
            }
            for nutrient, unit in CORE_NUTRIENTS
        ]
    )
    tag_names = sorted(tag_edges["tag"].dropna().unique().tolist()) if len(tag_edges) else []
    tag_nodes = pd.DataFrame.from_records(
        [
            {
                "node_id": node_id("nutrient_tag", tag),
                "entity_type": "NutrientTag",
                "tag_id": tag,
                "name": tag,
                "pipeline_version": "0.1.0",
            }
            for tag in tag_names
        ],
        columns=["node_id", "entity_type", "tag_id", "name", "pipeline_version"],
    )
    recipe_nodes.to_parquet(output_dir / "nodes_recipes.parquet", index=False)
    user_nodes.to_parquet(output_dir / "nodes_users.parquet", index=False)
    ingredient_nodes.to_parquet(output_dir / "nodes_ingredients.parquet", index=False)
    nutrients.to_parquet(output_dir / "nodes_nutrients.parquet", index=False)
    tag_nodes.to_parquet(output_dir / "nodes_nutrient_tags.parquet", index=False)
    return {
        "Recipe": int(len(recipe_nodes)),
        "User": int(len(user_nodes)),
        "Ingredient": int(len(ingredient_nodes)),
        "Nutrient": int(len(nutrients)),
        "NutrientTag": int(len(tag_nodes)),
    }


def build_graph(
    project_root: Path,
    output_dir: Path,
    min_cooccurrence_count: int = 10,
    ppmi_threshold: float = 2.0,
    max_complement_ingredients_per_tag: int = 100,
    recipe_quality_filter: bool = False,
    require_complete_user_targets: bool = False,
    tag_quantile: float = 0.75,
    recipe_nutrition: str = "ingredient-sum",
    recipe_grams: Path | None = None,
    archived_recipe_grams: Path | None = None,
    allow_archive_defaults: bool = False,
) -> dict[str, Any]:
    if recipe_nutrition not in {"ingredient-sum", "source-reported"}:
        raise ValueError("Unknown recipe nutrient source")
    if (recipe_grams is not None or archived_recipe_grams is not None) and recipe_nutrition != "ingredient-sum":
        raise ValueError("Recipe gram overrides require ingredient-sum nutrition")
    if allow_archive_defaults and archived_recipe_grams is None:
        raise ValueError("Allowing archived defaults requires an archived gram table")
    if min_cooccurrence_count < 1 or ppmi_threshold < 0 or not 0 <= tag_quantile <= 1:
        raise ValueError("Invalid graph count, PPMI threshold, or tag quantile")
    output_dir.mkdir(parents=True, exist_ok=True)
    allowed_recipe_ids, quality_report = _load_allowed_recipe_ids(
        project_root, output_dir, recipe_quality_filter
    )
    allowed_user_ids, user_target_report = _load_allowed_user_ids(
        project_root, output_dir, require_complete_user_targets
    )
    ingredient_edge_count, ingredient_recipe_count, pair_count, original_name_count, recipe_count = (
        _write_recipe_ingredient_edges(
            project_root
            / "data"
            / "processed"
            / "foodcom"
            / "foodcom_recipe_ingredients.parquet",
            output_dir / "edges_hasIngredient.parquet",
            allowed_recipe_ids=allowed_recipe_ids,
        )
    )
    preference_counts: Counter[str] = Counter()
    has_preference_count = _write_preference_edges(
        project_root,
        output_dir,
        preference_counts,
        allowed_user_ids=allowed_user_ids,
    )
    ingredient_nodes = _build_ingredient_nodes(
        ingredient_edge_count,
        ingredient_recipe_count,
        preference_counts,
        original_name_count,
    )
    cooccurrence_count = _write_cooccurrence_edges(
        output_dir,
        pair_count,
        ingredient_recipe_count,
        quality_report["kept_recipe_count"],
        min_cooccurrence_count,
        ppmi_threshold,
    )
    has_target_count = _write_has_target_edges(
        project_root,
        output_dir,
        allowed_user_ids=allowed_user_ids,
    )
    tag_count, complement_count, _alignment = _write_tag_and_complement_edges(
        project_root,
        output_dir,
        ingredient_nodes,
        max_complement_ingredients_per_tag,
        tag_quantile,
    )
    if recipe_nutrition == "ingredient-sum":
        composition = write_derived_recipe_nutrients(
            project_root, output_dir, CORE_NUTRIENTS, recipe_grams, archived_recipe_grams, allow_archive_defaults,
        )
    else:
        composition = {"edge_count": _write_has_nutrient_edges(project_root, output_dir, allowed_recipe_ids)}
    tag_edges = pd.read_parquet(output_dir / "edges_hasNutriTag.parquet")
    node_counts = _write_node_tables(
        project_root,
        output_dir,
        ingredient_nodes,
        tag_edges,
        allowed_recipe_ids,
        allowed_user_ids,
    )

    edge_counts = {
        "hasIngredient": int(sum(ingredient_edge_count.values())),
        "hasNutrient": composition["edge_count"],
        "hasNutrientTarget": has_target_count,
        "hasPreference": has_preference_count,
        "cooccursWith": cooccurrence_count,
        "complements": complement_count,
        "hasNutriTag": tag_count,
    }
    report = {
        "pipeline_version": "0.1.0",
        "node_counts": node_counts,
        "edge_counts": edge_counts,
        "total_nodes": int(sum(node_counts.values())),
        "total_edges": int(sum(edge_counts.values())),
        "ingredient_recipe_count_source": recipe_count,
        "cooccurrence": {
            "unique_pair_count_before_filter": int(len(pair_count)),
            "denominator_recipe_count": quality_report["kept_recipe_count"],
            "min_count": min_cooccurrence_count,
            "ppmi_threshold": ppmi_threshold,
        },
        "complementarity": {
            "max_ingredients_per_tag": max_complement_ingredients_per_tag,
            "rule_count": len(_load_complement_rules(project_root)),
        },
        "tagging": {
            "threshold_quantile": tag_quantile,
        },
        "recipe_quality_filter": quality_report,
        "recipe_nutrition": {"method": recipe_nutrition, **composition},
        "user_target_filter": user_target_report,
        "notes": [
            "Recipe nutrition method and coverage are reported separately.",
            "Ingredient nodes are normalized Food.com ingredient strings.",
            "USDA exact normalized-name matches and lexical token-subset matches are used for first-pass tags and complements.",
            "User demographic and target fields are synthetic and provenance-marked.",
        ],
    }
    (output_dir / "graph_build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
