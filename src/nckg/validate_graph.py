from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow.parquet as pq
import pyarrow.compute as pc


NODE_FILES = {
    "Recipe": "nodes_recipes.parquet",
    "User": "nodes_users.parquet",
    "Ingredient": "nodes_ingredients.parquet",
    "Nutrient": "nodes_nutrients.parquet",
    "NutrientTag": "nodes_nutrient_tags.parquet",
}

EDGE_FILES = {
    "hasIngredient": "edges_hasIngredient.parquet",
    "hasNutrient": "edges_hasNutrient.parquet",
    "hasNutrientTarget": "edges_hasNutrientTarget.parquet",
    "hasPreference": "edges_hasPreference.parquet",
    "cooccursWith": "edges_cooccursWith.parquet",
    "complements": "edges_complements.parquet",
    "hasNutriTag": "edges_hasNutriTag.parquet",
}
LEGACY_RELATIONS = {"hasNutrientTarget": "hasTarget", "hasNutriTag": "hasTag"}
EDGE_ENDPOINT_TYPES = {
    "hasIngredient": ("recipe", "ingredient"),
    "hasNutrient": ("recipe", "nutrient"),
    "hasNutrientTarget": ("user", "nutrient"),
    "hasPreference": ("user", "ingredient"),
    "cooccursWith": ("ingredient", "ingredient"),
    "complements": ("ingredient", "ingredient"),
    "hasNutriTag": ("ingredient", "nutrient_tag"),
}
MANUSCRIPT_NODES = 773_220
MANUSCRIPT_EDGES = {
    "hasIngredient": 4_025_387,
    "hasNutrient": 2_958_642,
    "hasNutrientTarget": 1_631_442,
    "hasPreference": 592_945,
    "cooccursWith": 25_238,
    "complements": 91_856,
    "hasNutriTag": 12_619,
}


def edge_path(graph_dir: Path, relation: str) -> Path:
    path = graph_dir / EDGE_FILES[relation]
    if not path.exists() and relation in LEGACY_RELATIONS:
        legacy = graph_dir / f"edges_{LEGACY_RELATIONS[relation]}.parquet"
        if legacy.exists():
            return legacy
    return path


def _parquet_rows(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def _edge_violation_count(path: Path, relation: str, report: dict) -> int:
    columns = ["head_id", "tail_id", "relation"]
    head_type, tail_type = EDGE_ENDPOINT_TYPES[relation]
    actual_relation = LEGACY_RELATIONS.get(relation, relation) if path.stem != f"edges_{relation}" else relation
    numeric = {"hasNutrient": "value", "hasNutrientTarget": "target_value",
               "cooccursWith": "ppmi", "complements": "score", "hasNutriTag": "value_per_100g"}
    if relation in numeric:
        columns.append(numeric[relation])
    if relation == "hasPreference":
        columns.append("preference")
    if relation == "cooccursWith":
        columns.append("cooccurrence_count")
    if relation == "hasNutrient" and report.get("recipe_nutrition", {}).get("method") == "ingredient-sum":
        columns.extend(["basis", "calculation_method", "recipe_total", "servings"])

    count = 0
    table = pq.ParquetFile(path)
    for group in table.iter_batches(columns=columns):
        entries = {name: group.column(i) for i, name in enumerate(group.schema.names)}
        head, tail = (pc.cast(entries[key], "string") for key in ("head_id", "tail_id"))
        ok = pc.and_kleene(pc.starts_with(head, head_type + ":"), pc.starts_with(tail, tail_type + ":"))
        ok = pc.and_kleene(ok, pc.equal(pc.cast(entries["relation"], "string"), actual_relation))
        if head_type == tail_type:
            ok = pc.and_kleene(ok, pc.not_equal(head, tail))
        if relation in numeric:
            value = pc.cast(entries[numeric[relation]], "float64")
            minimum = report["cooccurrence"]["ppmi_threshold"] if relation == "cooccursWith" else 0
            ok = pc.and_kleene(ok, pc.and_kleene(pc.is_finite(value), pc.greater_equal(value, minimum)))
            if relation == "hasNutrientTarget":
                ok = pc.and_kleene(ok, pc.greater(value, 0))
        if relation == "cooccursWith":
            ok = pc.and_kleene(ok, pc.greater_equal(entries["cooccurrence_count"], report["cooccurrence"]["min_count"]))
        if relation == "hasPreference":
            sign = pc.cast(entries["preference"], "string")
            ok = pc.and_kleene(ok, pc.or_(pc.equal(sign, "like"), pc.equal(sign, "dislike")))
        if "recipe_total" in columns:
            ok = pc.and_kleene(ok, pc.equal(entries["basis"], "per_serving"))
            ok = pc.and_kleene(ok, pc.equal(entries["calculation_method"], "sum_usda_density_times_grams"))
            total, servings = entries["recipe_total"], entries["servings"]
            ok = pc.and_kleene(ok, pc.and_kleene(pc.is_finite(total), pc.is_finite(servings)))
            ok = pc.and_kleene(ok, pc.greater(servings, 0))
            delta = pc.abs(pc.subtract(pc.multiply(value, servings), total))
            tolerance = pc.multiply(pc.max_element_wise(pc.abs(total), 1.0), 1e-9)
            ok = pc.and_kleene(ok, pc.less_equal(delta, tolerance))
        count += len(group) - (pc.sum(pc.fill_null(ok, False)).as_py() or 0)
    if set(columns) - set(table.schema_arrow.names):
        raise ValueError(f"Missing edge columns for {relation}")
    return count


def _null_count(path: Path, columns: list[str], batch_size: int = 100_000) -> dict[str, int]:
    counts = {column: 0 for column in columns}
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        for column, array in zip(batch.schema.names, batch.columns):
            counts[column] += int(array.null_count)
    return counts


def _load_ids(paths: list[Path]) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=100_000, columns=["node_id"]):
            ids.update(str(value.as_py()) for value in batch.column(0))
    return ids


def _build_node_id_db(paths: list[Path], db_path: Path) -> sqlite3.Connection:
    if db_path.exists():
        db_path.unlink()
    connection = sqlite3.connect(str(db_path))
    connection.execute("CREATE TABLE node_ids (node_id TEXT PRIMARY KEY)")
    insert_sql = "INSERT OR IGNORE INTO node_ids (node_id) VALUES (?)"
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=100_000, columns=["node_id"]):
            connection.executemany(
                insert_sql, ((str(value.as_py()),) for value in batch.column(0))
            )
            connection.commit()
    return connection


def _missing_endpoint_count_db(edge_paths: list[Path], connection: sqlite3.Connection) -> int:
    missing = 0
    cursor = connection.cursor()
    for path in edge_paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=50_000, columns=["head_id", "tail_id"]
        ):
            endpoint_values = [str(value.as_py()) for value in batch.column(0)]
            endpoint_values.extend(str(value.as_py()) for value in batch.column(1))
            unique_values = sorted(set(endpoint_values))
            found: set[str] = set()
            for start in range(0, len(unique_values), 900):
                chunk = unique_values[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                query = f"SELECT node_id FROM node_ids WHERE node_id IN ({placeholders})"
                found.update(row[0] for row in cursor.execute(query, chunk))
            missing_values = set(unique_values) - found
            if missing_values:
                missing += sum(1 for value in endpoint_values if value in missing_values)
    return missing


def _missing_endpoint_count(edge_paths: list[Path], node_ids: set[str]) -> int:
    missing = 0
    for path in edge_paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(
            batch_size=100_000, columns=["head_id", "tail_id"]
        ):
            heads = batch.column(0)
            tails = batch.column(1)
            for head, tail in zip(heads, tails):
                if str(head.as_py()) not in node_ids or str(tail.as_py()) not in node_ids:
                    missing += 1
    return missing


def validate_graph(
    input_dir: Path, output_path: Path, deep: bool = False, require_manuscript_scale: bool = False,
) -> dict[str, Any]:
    report_path = input_dir / "graph_build_report.json"
    if not report_path.exists():
        raise FileNotFoundError(report_path)
    graph_report = json.loads(report_path.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, **details: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), **details})

    observed_node_counts = {}
    for entity_type, filename in NODE_FILES.items():
        path = input_dir / filename
        add_check(f"exists:{filename}", path.exists(), path=str(path))
        if path.exists():
            rows = _parquet_rows(path)
            observed_node_counts[entity_type] = rows
            expected = int(graph_report["node_counts"].get(entity_type, -1))
            add_check(
                f"row_count:{filename}",
                rows == expected,
                expected=expected,
                observed=rows,
            )
            nulls = _null_count(path, ["node_id", "entity_type"])
            add_check(f"required_nulls:{filename}", sum(nulls.values()) == 0, nulls=nulls)

    observed_edge_counts = {}
    for relation, filename in EDGE_FILES.items():
        path = edge_path(input_dir, relation)
        add_check(f"exists:{filename}", path.exists(), path=str(path))
        if path.exists():
            rows = _parquet_rows(path)
            observed_edge_counts[relation] = rows
            counts = graph_report["edge_counts"]
            expected = int(counts.get(relation, counts.get(LEGACY_RELATIONS.get(relation), -1)))
            add_check(
                f"row_count:{filename}",
                rows == expected,
                expected=expected,
                observed=rows,
            )
            nulls = _null_count(path, ["head_id", "tail_id", "relation"])
            add_check(f"required_nulls:{filename}", sum(nulls.values()) == 0, nulls=nulls)
            try:
                violations = _edge_violation_count(path, relation, graph_report)
            except (ValueError, KeyError) as exc:
                add_check(f"edge_contract:{relation}", False, error=str(exc))
            else:
                add_check(f"edge_contract:{relation}", violations == 0, invalid_rows=violations)

    add_check(
        "total_node_count",
        sum(observed_node_counts.values()) == int(graph_report["total_nodes"]),
        expected=int(graph_report["total_nodes"]),
        observed=sum(observed_node_counts.values()),
    )
    add_check(
        "total_edge_count",
        sum(observed_edge_counts.values()) == int(graph_report["total_edges"]),
        expected=int(graph_report["total_edges"]),
        observed=sum(observed_edge_counts.values()),
    )
    manuscript_node_delta = sum(observed_node_counts.values()) - MANUSCRIPT_NODES
    manuscript_edge_deltas = {
        relation: observed_edge_counts.get(relation, 0) - expected
        for relation, expected in MANUSCRIPT_EDGES.items()
    }
    manuscript_scale_matches = manuscript_node_delta == 0 and not any(manuscript_edge_deltas.values())
    if require_manuscript_scale:
        add_check("manuscript_scale", manuscript_scale_matches)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if deep and len(observed_node_counts) == len(NODE_FILES) and len(observed_edge_counts) == len(EDGE_FILES):
        node_paths = [input_dir / filename for filename in NODE_FILES.values()]
        edge_paths = [edge_path(input_dir, name) for name in EDGE_FILES]
        with TemporaryDirectory(dir=output_path.parent) as temp_dir:
            connection = _build_node_id_db(node_paths, Path(temp_dir) / "node_ids.sqlite")
            try:
                distinct_nodes = connection.execute("SELECT COUNT(*) FROM node_ids").fetchone()[0]
                missing_endpoints = _missing_endpoint_count_db(edge_paths, connection)
            finally:
                connection.close()
        add_check(
            "deep:unique_node_ids",
            distinct_nodes == sum(observed_node_counts.values()),
            distinct_ids=distinct_nodes,
        )
        add_check(
            "deep:edge_endpoints_exist",
            missing_endpoints == 0,
            missing_endpoint_count=missing_endpoints,
        )

    payload = {
        "pipeline_version": "0.1.0",
        "input_dir": str(input_dir.resolve()),
        "deep": deep,
        "passed": all(check["passed"] for check in checks),
        "check_count": len(checks),
        "failed_checks": [check for check in checks if not check["passed"]],
        "manuscript_scale": {
            "matches": manuscript_scale_matches,
            "node_delta": manuscript_node_delta,
            "edge_deltas": manuscript_edge_deltas,
        },
        "checks": checks,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload
