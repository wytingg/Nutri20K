from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .validate_graph import edge_path

TARGET_COLUMNS = [
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
    "fiber_g",
    "sodium_mg",
]

TASK_PREFERENCE_ORIGIN = "derived_legacy_user_profile_v1_cleaned_for_benchmark"


def _rank_key(user_id: int, ingredient_id: str, preference: str) -> str:
    raw = f"{user_id}|{preference}|{ingredient_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _select_items(user_id: int, values: set[str], preference: str, max_items: int) -> list[str]:
    return sorted(values, key=lambda item: _rank_key(user_id, item, preference))[:max_items]


def prepare_task_users(
    graph_dir: Path,
    output_dir: Path,
    max_likes: int = 2,
    max_dislikes: int = 1,
) -> dict[str, Any]:
    if max_likes < 0 or max_dislikes < 0:
        raise ValueError("Preference limits must be nonnegative")
    users = pd.read_parquet(graph_dir / "nodes_users.parquet")
    preferences = pd.read_parquet(
        graph_dir / "edges_hasPreference.parquet",
        columns=["head_id", "preference", "ingredient_id"],
    )
    targets = pd.read_parquet(
        edge_path(graph_dir, "hasNutrientTarget"), columns=["head_id", "tail_id", "target_value"]
    )
    nutrient_keys = {f"nutrient:{column.rsplit('_', 1)[0]}": column for column in TARGET_COLUMNS}
    targets["nutrient"] = targets["tail_id"].map(nutrient_keys)
    target_view = targets.pivot(index="head_id", columns="nutrient", values="target_value")
    target_view = target_view.reindex(columns=TARGET_COLUMNS).dropna()
    target_view = target_view[target_view.gt(0).all(axis=1) & target_view.lt(float("inf")).all(axis=1)]
    eligible = users.drop(columns=TARGET_COLUMNS, errors="ignore").merge(
        target_view, left_on="node_id", right_index=True, validate="one_to_one"
    )
    eligible_ids = set(eligible["node_id"])
    preferences = preferences[preferences["head_id"].isin(eligible_ids)].drop_duplicates(
        ["head_id", "preference", "ingredient_id"]
    )

    grouped: dict[str, dict[str, set[str]]] = {}
    for row in preferences.itertuples(index=False):
        entry = grouped.setdefault(row.head_id, {"like": set(), "dislike": set()})
        entry[row.preference].add(row.ingredient_id)

    records = []
    conflict_pair_count = 0
    for row in eligible.itertuples(index=False):
        user_id = int(row.user_id)
        entry = grouped.get(row.node_id, {"like": set(), "dislike": set()})
        likes = set(entry["like"])
        dislikes = set(entry["dislike"])
        overlap = likes & dislikes
        conflict_pair_count += len(overlap)
        likes -= overlap
        selected_likes = _select_items(user_id, likes, "like", max_likes)
        selected_dislikes = _select_items(user_id, dislikes, "dislike", max_dislikes)
        records.append(
            {
                "user_id": user_id,
                "node_id": row.node_id,
                "profile_state": row.profile_state,
                "age": row.age,
                "gender": row.gender,
                "targets": {
                    column: float(getattr(row, column)) for column in TARGET_COLUMNS
                },
                "liked_ingredients": selected_likes,
                "disliked_ingredients": selected_dislikes,
                "raw_like_count": len(entry["like"]),
                "raw_dislike_count": len(entry["dislike"]),
                "conflicting_preference_count": len(overlap),
                "preference_origin": TASK_PREFERENCE_ORIGIN,
                "demographic_origin": row.demographic_origin,
                "health_status_origin": row.health_status_origin,
                "rni_origin": row.rni_origin,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    task_users = pd.DataFrame.from_records(records, columns=[
        "user_id", "node_id", "profile_state", "age", "gender", "targets",
        "liked_ingredients", "disliked_ingredients", "raw_like_count", "raw_dislike_count",
        "conflicting_preference_count", "preference_origin", "demographic_origin",
        "health_status_origin", "rni_origin",
    ])
    task_users.to_parquet(output_dir / "task_users.parquet", index=False)
    task_users.head(100).to_json(
        output_dir / "task_users_sample.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    without_pref = task_users[
        (task_users["liked_ingredients"].map(len) == 0)
        & (task_users["disliked_ingredients"].map(len) == 0)
    ]
    with_like = task_users[task_users["liked_ingredients"].map(len) > 0]
    with_dislike = task_users[task_users["disliked_ingredients"].map(len) > 0]
    all_likes = [item for values in task_users["liked_ingredients"] for item in values]
    all_dislikes = [
        item for values in task_users["disliked_ingredients"] for item in values
    ]
    report = {
        "pipeline_version": "0.1.0",
        "graph_dir": str(graph_dir.resolve()),
        "view_type": "benchmark_user_profile_view",
        "canonical_preference_edge_table": str(
            (graph_dir / "edges_hasPreference.parquet").resolve()
        ),
        "intended_use": (
            "Use this table for Task A/B user-profile prompts and fixed benchmark "
            "sampling. Use the canonical graph edge tables for KG structure, "
            "neighbor queries, propagation, path reasoning, and graph learning."
        ),
        "user_count": int(len(task_users)),
        "users_with_like": int(len(with_like)),
        "users_with_dislike": int(len(with_dislike)),
        "users_without_preferences": int(len(without_pref)),
        "pct_without_preferences": float(len(without_pref) / max(1, len(task_users))),
        "max_likes": max_likes,
        "max_dislikes": max_dislikes,
        "conflicting_user_ingredient_pairs_removed": conflict_pair_count,
        "unique_like_ingredients": int(pd.Series(all_likes).nunique()) if all_likes else 0,
        "unique_dislike_ingredients": (
            int(pd.Series(all_dislikes).nunique()) if all_dislikes else 0
        ),
        "top_likes": (
            {
                str(key): int(value)
                for key, value in pd.Series(all_likes).value_counts().head(30).items()
            }
            if all_likes
            else {}
        ),
        "top_dislikes": (
            {
                str(key): int(value)
                for key, value in pd.Series(all_dislikes)
                .value_counts()
                .head(30)
                .items()
            }
            if all_dislikes
            else {}
        ),
        "notes": [
            "This is a benchmark user-profile view, not a replacement for graph hasPreference facts.",
            "Targets and preferences come from hasNutrientTarget and hasPreference edges.",
            "Only users with all six numeric targets are included.",
            "Like/dislike conflicts are resolved by keeping the dislike.",
            "Per-user preference lists are capped for prompt construction.",
        ],
    }
    (output_dir / "task_users_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
