from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CORE_RNI_KEYS = {
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
    "fiber_g",
    "sodium_mg",
}
REQUIRED_FIELDS = {
    "user_id",
    "gender",
    "age",
    "physiological_state",
    "liked_ingredients",
    "disliked_ingredients",
    "nutrition_rni",
}


def _ingredient_names(value: Any) -> tuple[list[str], list[str]]:
    if not isinstance(value, list):
        return [], [f"container:{type(value).__name__}:{value!r}"]
    names = []
    invalid = []
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            name = item["name"].strip()
            if name:
                names.append(name)
            else:
                invalid.append(f"empty_name:{item!r}")
        else:
            invalid.append(f"item:{type(item).__name__}:{item!r}")
    return names, invalid


def audit_user_profiles(input_path: Path, output_path: Path) -> dict[str, Any]:
    line_count = 0
    valid_json_count = 0
    malformed_lines = []
    missing_fields = Counter()
    genders = Counter()
    states = Counter()
    ages = Counter()
    rni_keysets = Counter()
    missing_core = Counter()
    non_numeric_core = Counter()
    non_numeric_core_values: dict[str, Counter] = defaultdict(Counter)
    non_numeric_core_strata: dict[str, Counter] = defaultdict(Counter)
    nonpositive_core = Counter()
    invalid_preference_items = 0
    invalid_preference_samples = []
    duplicate_preference_items = 0
    like_dislike_overlap_users = 0
    users_without_preferences = 0
    liked_lengths = Counter()
    disliked_lengths = Counter()
    user_ids = set()
    duplicate_user_ids = []
    profile_vectors: dict[tuple, set] = defaultdict(set)

    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line_count += 1
            try:
                row = json.loads(line)
            except Exception as exc:
                if len(malformed_lines) < 100:
                    malformed_lines.append(
                        {"line": line_number, "error": f"{type(exc).__name__}: {exc}"}
                    )
                continue
            valid_json_count += 1
            for field in REQUIRED_FIELDS - set(row):
                missing_fields[field] += 1

            user_id = row.get("user_id")
            if user_id in user_ids:
                if len(duplicate_user_ids) < 100:
                    duplicate_user_ids.append(user_id)
            else:
                user_ids.add(user_id)

            gender = row.get("gender")
            state = row.get("physiological_state")
            age = row.get("age")
            genders[str(gender)] += 1
            states[str(state)] += 1
            ages[str(age)] += 1

            liked, liked_invalid = _ingredient_names(row.get("liked_ingredients"))
            disliked, disliked_invalid = _ingredient_names(
                row.get("disliked_ingredients")
            )
            invalid_preference_items += len(liked_invalid) + len(disliked_invalid)
            for side, invalid_items in (
                ("liked", liked_invalid),
                ("disliked", disliked_invalid),
            ):
                for detail in invalid_items:
                    if len(invalid_preference_samples) < 100:
                        invalid_preference_samples.append(
                            {
                                "line": line_number,
                                "user_id": user_id,
                                "side": side,
                                "detail": detail,
                            }
                        )
            duplicate_preference_items += (len(liked) - len(set(liked))) + (
                len(disliked) - len(set(disliked))
            )
            liked_set = set(liked)
            disliked_set = set(disliked)
            if liked_set & disliked_set:
                like_dislike_overlap_users += 1
            if not liked and not disliked:
                users_without_preferences += 1
            liked_lengths[len(liked)] += 1
            disliked_lengths[len(disliked)] += 1

            rni = row.get("nutrition_rni")
            if not isinstance(rni, dict):
                for key in CORE_RNI_KEYS:
                    missing_core[key] += 1
                continue
            rni_keysets[tuple(sorted(rni))] += 1
            vector = []
            for key in sorted(CORE_RNI_KEYS):
                if key not in rni:
                    missing_core[key] += 1
                    vector.append(None)
                    continue
                value = rni[key]
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    non_numeric_core[key] += 1
                    non_numeric_core_values[key][repr(value)] += 1
                    non_numeric_core_strata[key][
                        f"{gender}|{age}|{state}|{value!r}"
                    ] += 1
                    vector.append(None)
                    continue
                if value <= 0:
                    nonpositive_core[key] += 1
                vector.append(float(value))
            profile_vectors[(str(gender), str(age), str(state))].add(tuple(vector))

    numeric_ages = []
    for key, count in ages.items():
        try:
            numeric_ages.extend([float(key)] * count)
        except ValueError:
            pass
    inconsistent_strata = [
        {
            "gender": key[0],
            "age": key[1],
            "state": key[2],
            "vector_count": len(vectors),
        }
        for key, vectors in profile_vectors.items()
        if len(vectors) > 1
    ]

    expected_paper_count = 271_907
    report = {
        "pipeline_version": "0.1.0",
        "input_path": str(input_path.resolve()),
        "line_count": line_count,
        "valid_json_count": valid_json_count,
        "unique_user_id_count": len(user_ids),
        "paper_claimed_user_count": expected_paper_count,
        "difference_from_paper_claim": line_count - expected_paper_count,
        "expected_has_target_edges_from_file": line_count * 6,
        "paper_claimed_has_target_edges": expected_paper_count * 6,
        "malformed_line_count": line_count - valid_json_count,
        "malformed_lines_sample": malformed_lines,
        "duplicate_user_id_count": valid_json_count - len(user_ids),
        "duplicate_user_ids_sample": duplicate_user_ids,
        "missing_required_fields": dict(missing_fields),
        "gender_distribution": dict(genders),
        "health_status_distribution": dict(states),
        "age_min": min(numeric_ages) if numeric_ages else None,
        "age_max": max(numeric_ages) if numeric_ages else None,
        "distinct_age_values": len(ages),
        "rni_schema_count": len(rni_keysets),
        "rni_schema_distribution": [
            {"keys": list(keys), "count": count}
            for keys, count in rni_keysets.most_common()
        ],
        "missing_core_rni": dict(missing_core),
        "non_numeric_core_rni": dict(non_numeric_core),
        "non_numeric_core_rni_values": {
            key: dict(values.most_common(100))
            for key, values in non_numeric_core_values.items()
        },
        "non_numeric_core_rni_strata": {
            key: dict(values.most_common(100))
            for key, values in non_numeric_core_strata.items()
        },
        "nonpositive_core_rni": dict(nonpositive_core),
        "inconsistent_rni_strata_count": len(inconsistent_strata),
        "inconsistent_rni_strata_sample": inconsistent_strata[:100],
        "inconsistent_rni_strata_vectors": [
            {
                "gender": key[0],
                "age": key[1],
                "state": key[2],
                "vectors": [list(vector) for vector in sorted(vectors, key=str)],
            }
            for key, vectors in profile_vectors.items()
            if len(vectors) > 1
        ][:100],
        "invalid_preference_item_count": invalid_preference_items,
        "invalid_preference_samples": invalid_preference_samples,
        "duplicate_preference_item_count": duplicate_preference_items,
        "like_dislike_overlap_user_count": like_dislike_overlap_users,
        "users_without_any_preferences": users_without_preferences,
        "liked_ingredient_count_distribution": dict(sorted(liked_lengths.items())),
        "disliked_ingredient_count_distribution": dict(
            sorted(disliked_lengths.items())
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
