from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .sources import source_path
from .profile_rules import ProfileRules, sample_profile


CORE_TARGETS = {
    "energy_kcal": ("energy", "kcal"),
    "protein_g": ("protein", "g"),
    "fat_g": ("fat", "g"),
    "carbohydrate_g": ("carbohydrate", "g"),
    "fiber_g": ("fiber", "g"),
    "sodium_mg": ("sodium", "mg"),
}

PROFILE_ORIGIN = "derived_legacy_user_profile_v1"
DEMOGRAPHIC_ORIGIN = "synthetic_population_sampling_seed_42"
HEALTH_STATUS_ORIGIN = "synthetic_age_stratified_prevalence_sampling_v1"
RNI_ORIGIN = "rni_workbook_lookup_v1"
LEGACY_SOURCE_ID = "legacy_user_profiles_v1"

PREFERENCE_SCHEMA = pa.schema([
    ("user_id", pa.int64()), ("preference", pa.string()), ("position", pa.int64()),
    ("ingredient_name", pa.string()), ("source_id", pa.string()), ("profile_origin", pa.string()),
])
TARGET_SCHEMA = pa.schema([
    ("user_id", pa.int64()), ("relation", pa.string()), ("nutrient", pa.string()),
    ("target_value", pa.float64()), ("unit", pa.string()), ("target_basis", pa.string()),
    ("source_id", pa.string()), ("source_record_id", pa.string()), ("profile_origin", pa.string()),
])
PROFILE_FIELDS = [
    "user_id", "age", "gender", "profile_state", "has_legacy_profile", "profile_origin",
    "demographic_origin", "health_status_origin", "rni_origin", "generator_version",
    "random_seed", "rni_rule_row", "rni_rule_state", *CORE_TARGETS, "has_all_six_numeric_targets",
]

def _write_chunk(
    writer: pq.ParquetWriter | None,
    output_path: Path,
    buffer: dict[str, list[Any]],
    schema: pa.Schema,
) -> pq.ParquetWriter:
    table = pa.Table.from_pydict(buffer, schema=schema)
    if writer is None:
        writer = pq.ParquetWriter(output_path, table.schema)
    writer.write_table(table)
    for values in buffer.values():
        values.clear()
    return writer


def _clean_name(item: Any) -> str | None:
    if isinstance(item, dict) and isinstance(item.get("name"), str):
        name = item["name"].strip()
        return name or None
    return None


def ingest_users(
    project_root: Path, output_dir: Path, target_source: str = "workbook", resample: bool = False,
) -> dict[str, Any]:
    foodcom_users_path = (
        project_root / "data" / "processed" / "foodcom" / "foodcom_users.parquet"
    )
    legacy_profile_path = source_path(project_root, "legacy_user_profiles")
    if not foodcom_users_path.exists():
        raise FileNotFoundError(
            f"Run `nckg ingest foodcom` first: {foodcom_users_path}"
        )
    if not legacy_profile_path.exists():
        raise FileNotFoundError(legacy_profile_path)
    if target_source not in {"workbook", "archived"} or (resample and target_source != "workbook"):
        raise ValueError("Resampling requires workbook-derived targets")
    rules = (
        ProfileRules(project_root / "data/processed/rni/rni_core_rules.parquet")
        if target_source == "workbook" else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    users = pd.read_parquet(foodcom_users_path)
    users["user_id"] = users["user_id"].astype("int64")
    users = users[["user_id"]].drop_duplicates(["user_id"]).copy()

    profile_records = []
    preference_buffer: dict[str, list[Any]] = {
        "user_id": [],
        "preference": [],
        "position": [],
        "ingredient_name": [],
        "source_id": [],
        "profile_origin": [],
    }
    target_buffer: dict[str, list[Any]] = {
        "user_id": [],
        "relation": [],
        "nutrient": [],
        "target_value": [],
        "unit": [],
        "target_basis": [],
        "source_id": [],
        "source_record_id": [],
        "profile_origin": [],
    }
    preference_writer = None
    target_writer = None
    legacy_count = 0
    invalid_preference_count = 0
    numeric_target_count = 0
    missing_or_non_numeric_targets = 0
    users_with_all_six_numeric_targets = 0
    seen_user_ids = set()
    user_ids = set(users["user_id"])

    with legacy_profile_path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                user_id = int(row["user_id"])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{legacy_profile_path}:{line_number}: invalid profile record") from exc
            legacy_count += 1
            if user_id not in user_ids:
                continue
            if user_id in seen_user_ids:
                raise ValueError(f"{legacy_profile_path}:{line_number}: duplicate matched user ID")
            seen_user_ids.add(user_id)
            age, sex, state = (row.get("age"), row.get("gender"), row.get("physiological_state"))
            if resample:
                age, sex, state = sample_profile(random.Random(f"42:{user_id}"))
            rule_row, rule_state = None, None
            rni = row.get("nutrition_rni") or {}
            if rules is not None:
                values, rule_row, rule_state = rules.match(age, sex, state)
                rni = {key: values.get(descriptor) for key, descriptor in CORE_TARGETS.items()}
            if not isinstance(rni, dict):
                raise ValueError(f"{legacy_profile_path}:{line_number}: nutrition_rni must be an object")
            numeric_targets = {}
            for key in CORE_TARGETS:
                value = rni.get(key)
                try:
                    number = float(value) if type(value) in {int, float} else float("nan")
                except OverflowError:
                    number = float("nan")
                numeric_targets[key] = (
                    number if math.isfinite(number) and number > 0 else None
                )
            numeric_core = sum(value is not None for value in numeric_targets.values())
            profile_record = {
                "user_id": user_id,
                "age": age,
                "gender": sex,
                "profile_state": state,
                "has_legacy_profile": True,
                "profile_origin": PROFILE_ORIGIN,
                "demographic_origin": DEMOGRAPHIC_ORIGIN,
                "health_status_origin": HEALTH_STATUS_ORIGIN,
                "rni_origin": RNI_ORIGIN if rules is not None else "archived_profile_targets",
                "rni_rule_row": rule_row,
                "rni_rule_state": rule_state,
                "generator_version": "profile_rules.seed42_user" if resample else "initial_code.generate_user_profiles_final",
                "random_seed": 42,
            }
            profile_record.update(numeric_targets)
            profile_record["has_all_six_numeric_targets"] = numeric_core == 6
            if numeric_core == 6:
                users_with_all_six_numeric_targets += 1
            profile_records.append(profile_record)

            for preference, field in (
                ("like", "liked_ingredients"),
                ("dislike", "disliked_ingredients"),
            ):
                for position, item in enumerate(row.get(field) or [], start=1):
                    name = _clean_name(item)
                    if name is None:
                        invalid_preference_count += 1
                        continue
                    preference_buffer["user_id"].append(user_id)
                    preference_buffer["preference"].append(preference)
                    preference_buffer["position"].append(position)
                    preference_buffer["ingredient_name"].append(name)
                    preference_buffer["source_id"].append(LEGACY_SOURCE_ID)
                    preference_buffer["profile_origin"].append(PROFILE_ORIGIN)
                    if len(preference_buffer["user_id"]) >= 100_000:
                        preference_writer = _write_chunk(
                            preference_writer,
                            output_dir / "legacy_user_preferences.parquet",
                            preference_buffer,
                            PREFERENCE_SCHEMA,
                        )

            for key, (nutrient, unit) in CORE_TARGETS.items():
                value = numeric_targets[key]
                if value is None:
                    missing_or_non_numeric_targets += 1
                    continue
                target_buffer["user_id"].append(user_id)
                target_buffer["relation"].append("hasNutrientTarget")
                target_buffer["nutrient"].append(nutrient)
                target_buffer["target_value"].append(float(value))
                target_buffer["unit"].append(unit)
                target_buffer["target_basis"].append("daily")
                target_buffer["source_id"].append("rni_internal_workbook" if rules is not None else LEGACY_SOURCE_ID)
                target_buffer["source_record_id"].append(str(rule_row) if rule_row is not None else None)
                target_buffer["profile_origin"].append(PROFILE_ORIGIN)
                numeric_target_count += 1
                if len(target_buffer["user_id"]) >= 100_000:
                    target_writer = _write_chunk(
                        target_writer,
                        output_dir / "legacy_user_targets.parquet",
                        target_buffer,
                        TARGET_SCHEMA,
                    )

    if preference_buffer["user_id"] or preference_writer is None:
        preference_writer = _write_chunk(
            preference_writer,
            output_dir / "legacy_user_preferences.parquet",
            preference_buffer,
            PREFERENCE_SCHEMA,
        )
    if target_buffer["user_id"] or target_writer is None:
        target_writer = _write_chunk(
            target_writer,
            output_dir / "legacy_user_targets.parquet",
            target_buffer,
            TARGET_SCHEMA,
        )
    if preference_writer is not None:
        preference_writer.close()
    if target_writer is not None:
        target_writer.close()

    profiles = pd.DataFrame.from_records(profile_records, columns=PROFILE_FIELDS)
    profiles["user_id"] = profiles["user_id"].astype("int64")
    for field in ("has_legacy_profile", "has_all_six_numeric_targets"):
        profiles[field] = profiles[field].astype("boolean")
    merged = users.merge(profiles, on="user_id", how="left", validate="one_to_one")
    merged["has_legacy_profile"] = (
        merged["has_legacy_profile"].fillna(False).astype(bool)
    )
    merged["has_all_six_numeric_targets"] = merged["has_all_six_numeric_targets"].fillna(False)
    for field in [
        "profile_origin",
        "demographic_origin",
        "health_status_origin",
        "rni_origin",
        "generator_version",
    ]:
        merged[field] = merged[field].fillna("missing_legacy_profile")
    merged.to_parquet(output_dir / "nckg_users.parquet", index=False)

    report = {
        "pipeline_version": "0.1.0",
        "foodcom_user_count": int(len(users)),
        "legacy_profile_count": legacy_count,
        "target_source": target_source,
        "resampled_demographics": resample,
        "users_with_legacy_profile": int(merged["has_legacy_profile"].sum()),
        "users_missing_legacy_profile": int((~merged["has_legacy_profile"]).sum()),
        "users_with_all_six_numeric_targets": users_with_all_six_numeric_targets,
        "numeric_has_target_edge_count": numeric_target_count,
        "missing_or_non_numeric_target_values": missing_or_non_numeric_targets,
        "invalid_preference_items_dropped": invalid_preference_count,
        "notes": [
            "Food.com user IDs are canonical and come from review AuthorId values.",
            "Legacy profile demographics and health states are synthetic and provenance-marked.",
            "Targets must be finite positive numbers; missing fiber targets are not imputed.",
        ],
    }
    (output_dir / "user_ingest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
