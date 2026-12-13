from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from .validate_graph import edge_path


NUTRIENT_LIMITS = {
    "nutrient:energy": {"high": 5000.0},
    "nutrient:protein": {"high": 300.0},
    "nutrient:fat": {"high": 400.0},
    "nutrient:carbohydrate": {"high": 1000.0},
    "nutrient:fiber": {"high": 150.0},
    "nutrient:sodium": {"high": 10000.0},
}


def _metadata_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def _scan_nutrient_values(path: Path, value_column: str) -> dict[str, Any]:
    edge_counts = Counter()
    nonpositive = Counter()
    high_outliers = Counter()
    min_values: dict[str, float] = {}
    max_values: dict[str, float] = {}
    rows = 0
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(
        batch_size=50_000, columns=["head_id", "tail_id", value_column]
    ):
        heads = batch.column(0)
        tails = batch.column(1)
        values = batch.column(2)
        for head_scalar, tail_scalar, value_scalar in zip(heads, tails, values):
            rows += 1
            head = str(head_scalar.as_py())
            tail = str(tail_scalar.as_py())
            value = float(value_scalar.as_py())
            edge_counts[head] += 1
            if value <= 0:
                nonpositive[tail] += 1
            if tail not in min_values or value < min_values[tail]:
                min_values[tail] = value
            if tail not in max_values or value > max_values[tail]:
                max_values[tail] = value
            high_limit = NUTRIENT_LIMITS.get(tail, {}).get("high")
            if high_limit is not None and value > high_limit:
                high_outliers[tail] += 1
    per_head_distribution = Counter(edge_counts.values())
    return {
        "rows": rows,
        "unique_heads": len(edge_counts),
        "edges_per_head_distribution": dict(sorted(per_head_distribution.items())),
        "nonpositive_by_nutrient": dict(nonpositive),
        "high_outlier_by_nutrient": dict(high_outliers),
        "min_by_nutrient": min_values,
        "max_by_nutrient": max_values,
    }


def _node_relation_coverage(edge_path: Path) -> dict[str, Any]:
    heads = set()
    tails = set()
    parquet_file = pq.ParquetFile(edge_path)
    for batch in parquet_file.iter_batches(batch_size=100_000, columns=["head_id", "tail_id"]):
        heads.update(str(value.as_py()) for value in batch.column(0))
        tails.update(str(value.as_py()) for value in batch.column(1))
    return {"unique_heads": len(heads), "unique_tails": len(tails)}


def audit_graph_readiness(graph_dir: Path, output_path: Path) -> dict[str, Any]:
    report_path = graph_dir / "graph_build_report.json"
    graph_report = json.loads(report_path.read_text(encoding="utf-8"))

    ingredients = pd.read_parquet(graph_dir / "nodes_ingredients.parquet")
    alignment = pd.read_parquet(graph_dir / "ingredient_usda_alignment.parquet")
    tags = pd.read_parquet(edge_path(graph_dir, "hasNutriTag"))
    complements = pd.read_parquet(graph_dir / "edges_complements.parquet")
    preferences = pd.read_parquet(
        graph_dir / "edges_hasPreference.parquet",
        columns=["head_id", "tail_id", "preference", "ingredient_id"],
    )

    aligned_ids = set(alignment.loc[alignment["alignment_method"] != "none", "ingredient_id"])
    tagged_ids = set(tags["ingredient_id"])
    total_recipe_edges = max(1, int(ingredients["recipe_edge_count"].sum()))
    total_preference_edges = max(1, int(ingredients["preference_edge_count"].sum()))
    ingredient_coverage = {
        "ingredient_count": int(len(ingredients)),
        "aligned_ingredient_count": int(len(aligned_ids)),
        "tagged_ingredient_count": int(len(tagged_ids)),
        "alignment_method_counts": {
            str(key): int(value)
            for key, value in alignment["alignment_method"].value_counts(dropna=False).items()
        },
        "tag_counts": {
            str(key): int(value) for key, value in tags["tag"].value_counts().items()
        },
        "recipe_edge_coverage_aligned": float(
            ingredients.loc[
                ingredients["ingredient_id"].isin(aligned_ids), "recipe_edge_count"
            ].sum()
            / total_recipe_edges
        ),
        "recipe_edge_coverage_tagged": float(
            ingredients.loc[
                ingredients["ingredient_id"].isin(tagged_ids), "recipe_edge_count"
            ].sum()
            / total_recipe_edges
        ),
        "preference_edge_coverage_aligned": float(
            ingredients.loc[
                ingredients["ingredient_id"].isin(aligned_ids), "preference_edge_count"
            ].sum()
            / total_preference_edges
        ),
        "preference_edge_coverage_tagged": float(
            ingredients.loc[
                ingredients["ingredient_id"].isin(tagged_ids), "preference_edge_count"
            ].sum()
            / total_preference_edges
        ),
    }

    preference_per_user = preferences.groupby("head_id").size()
    preference_summary = {
        "edge_count": int(len(preferences)),
        "users_with_preferences": int(preferences["head_id"].nunique()),
        "unique_preference_ingredients": int(preferences["ingredient_id"].nunique()),
        "preference_type_counts": {
            str(key): int(value)
            for key, value in preferences["preference"].value_counts().items()
        },
        "edges_per_user_quantiles": {
            str(q): float(preference_per_user.quantile(q))
            for q in [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
        },
    }

    has_nutrient = _scan_nutrient_values(
        graph_dir / "edges_hasNutrient.parquet", "value"
    )
    has_target = _scan_nutrient_values(
        edge_path(graph_dir, "hasNutrientTarget"), "target_value"
    )

    cooccurrence_coverage = _node_relation_coverage(
        graph_dir / "edges_cooccursWith.parquet"
    )
    complement_coverage = _node_relation_coverage(
        graph_dir / "edges_complements.parquet"
    )
    complement_rule_counts = {
        str(key): int(value)
        for key, value in complements["rule_id"].value_counts().items()
    }

    risks = []
    if ingredient_coverage["tagged_ingredient_count"] < 1_000:
        risks.append(
            {
                "severity": "medium",
                "area": "TaskB_hasTag",
                "issue": "Few ingredients have nutrient tags.",
                "evidence": {
                    "tagged_ingredients": ingredient_coverage["tagged_ingredient_count"],
                    "hasNutriTag_edges": graph_report["edge_counts"].get(
                        "hasNutriTag", graph_report["edge_counts"].get("hasTag")
                    ),
                },
                "recommendation": "Improve ingredient-to-USDA/FNDDS alignment before relying on hasTag-driven ingredient search.",
            }
        )
    if ingredient_coverage["recipe_edge_coverage_tagged"] < 0.40:
        risks.append(
            {
                "severity": "medium",
                "area": "TaskB_hasTag",
                "issue": "Tagged ingredients cover a small share of recipe ingredient occurrences.",
                "evidence": {
                    "recipe_edge_coverage_tagged": ingredient_coverage[
                        "recipe_edge_coverage_tagged"
                    ]
                },
                "recommendation": "Use cooccursWith as the main traversal relation until tag coverage improves.",
            }
        )
    if complement_coverage["unique_heads"] / max(1, int(len(ingredients))) < 0.10:
        risks.append(
            {
                "severity": "medium",
                "area": "TaskB_complements",
                "issue": "Complement edges are dense but concentrated over a small ingredient subset.",
                "evidence": {
                    "unique_complement_heads": complement_coverage["unique_heads"],
                    "ingredient_count": int(len(ingredients)),
                },
                "recommendation": "Use complements as a bonus/synergy feature, not a hard requirement for every generated subgraph.",
            }
        )
    if 5 in has_target["edges_per_head_distribution"]:
        risks.append(
            {
                "severity": "medium",
                "area": "User_targets",
                "issue": "Some users have only five numeric nutrient targets.",
                "evidence": {
                    "edges_per_user_distribution": has_target[
                        "edges_per_head_distribution"
                    ]
                },
                "recommendation": "Repair missing fiber targets before hard six-dimensional evaluation.",
            }
        )
    if has_target["unique_heads"] < int(graph_report["node_counts"].get("User", 0)):
        risks.append(
            {
                "severity": "medium",
                "area": "User_targets",
                "issue": "Not every canonical Food.com user has numeric target edges.",
                "evidence": {
                    "users": graph_report["node_counts"].get("User"),
                    "users_with_targets": has_target["unique_heads"],
                },
                "recommendation": "For TaskA/TaskB, sample users only from the target-complete subset unless missing targets are repaired.",
            }
        )
    if graph_report["edge_counts"].get("hasPreference", 0) > 0:
        risks.append(
            {
                "severity": "medium",
                "area": "User_preferences",
                "issue": "Preferences are synthetic/legacy-derived, not observed Food.com raw attributes.",
                "evidence": {
                    "preference_edges": graph_report["edge_counts"].get("hasPreference"),
                    "users_with_preferences": preference_summary[
                        "users_with_preferences"
                    ],
                },
                "recommendation": "Use preference constraints as synthetic task variables and label them as such in experiment artifacts.",
            }
        )
    if has_nutrient["high_outlier_by_nutrient"]:
        risks.append(
            {
                "severity": "medium",
                "area": "Recipe_nutrition",
                "issue": "Some source-reported recipe nutrient values exceed conservative sanity thresholds.",
                "evidence": has_nutrient["high_outlier_by_nutrient"],
                "recommendation": "Filter or winsorize extreme recipes for TaskA candidate pools.",
            }
        )

    payload = {
        "pipeline_version": "0.1.0",
        "graph_dir": str(graph_dir.resolve()),
        "graph_report": graph_report,
        "ingredient_coverage": ingredient_coverage,
        "preference_summary": preference_summary,
        "hasNutrient_quality": has_nutrient,
        "hasTarget_quality": has_target,
        "relation_coverage": {
            "cooccursWith": cooccurrence_coverage,
            "complements": complement_coverage,
            "complements_rule_counts": complement_rule_counts,
        },
        "risk_register": risks,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload
