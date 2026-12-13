"""Build and verify a small synthetic Nutri20K A/B example."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd

from nckg.build_benchmark import NUTRIENTS, build_benchmark
from nckg.build_graph import build_graph
from nckg.experiments import graph_details, read_index, score_generation, score_ranking
from nckg.ingest_foodcom import NUTRIENT_COLUMNS, ingest_foodcom
from nckg.ingest_rni import ingest_rni
from nckg.ingest_usda import ingest_usda
from nckg.ingest_users import ingest_users
from nckg.prepare_task_users import prepare_task_users
from nckg.validate_graph import validate_graph


DEMO = Path(__file__).resolve().parent
USDA_NUTRIENTS = [
    ("Energy", "KCAL"), ("Protein", "G"), ("Total lipid (fat)", "G"),
    ("Carbohydrate, by difference", "G"), ("Fiber, total dietary", "G"),
    ("Sodium, Na", "MG"), ("Iron, Fe", "MG"), ("Vitamin C, total ascorbic acid", "MG"),
]
SOURCE_LOCATIONS = {
    "foodcom_complete_local_2025": "foodcom",
    "usda_foundation_2025_04": "foundation",
    "usda_sr_legacy_2018_04": "legacy",
    "rni_internal_workbook": "rni.xlsx",
    "legacy_user_profiles": "profiles.jsonl",
}


def write_usda(path, id_file, foods):
    pd.DataFrame({"fdc_id": list(foods)}).to_csv(path / id_file, index=False)
    pd.DataFrame([
        {"fdc_id": fid, "data_type": "synthetic_demo", "description": name,
         "food_category_id": 1, "publication_date": "2018-06-01"}
        for fid, (name, _) in foods.items()
    ]).to_csv(path / "food.csv", index=False)
    pd.DataFrame([
        {"id": i, "name": name, "unit_name": unit}
        for i, (name, unit) in enumerate(USDA_NUTRIENTS, 1)
    ]).to_csv(path / "nutrient.csv", index=False)
    pd.DataFrame([
        {"fdc_id": fid, "nutrient_id": i, "amount": amount}
        for fid, (_, amounts) in foods.items() for i, amount in enumerate(amounts, 1)
    ]).to_csv(path / "food_nutrient.csv", index=False)
    pd.DataFrame({"id": list(foods), "fdc_id": list(foods)}).to_csv(path / "food_portion.csv", index=False)


def write_demo_sources(root, fixture):
    config = root / "config"
    config.mkdir()
    copyfile(DEMO.parent / "config/complementarity_rules.json", config / "complementarity_rules.json")
    registry = config / "sources.json"
    registry.write_text(json.dumps({
        "registry_version": "demo",
        "sources": [{"id": key, "local_path": path} for key, path in SOURCE_LOCATIONS.items()],
    }), encoding="utf-8")
    os.environ["NCKG_SOURCES_FILE"] = str(registry)

    for folder in ("foodcom", "foundation", "legacy"):
        (root / folder).mkdir()
    foods = fixture["ingredient_densities_per_100g"]
    write_usda(root / "foundation", "foundation_food.csv",
               {i: item for i, item in enumerate(foods.items(), 1) if item[0] != "peanuts"})
    write_usda(root / "legacy", "sr_legacy_food.csv", {100: ("peanuts", foods["peanuts"])})

    date = pd.Timestamp("2018-06-01", tz="UTC")
    recipes = []
    for recipe in fixture["recipes"]:
        grams = recipe["grams"]
        amounts = [
            sum(foods[name][i] * mass / 100 for name, mass in grams.items()) / recipe["servings"]
            for i in range(len(NUTRIENTS))
        ]
        source_values = {
            column: amounts[NUTRIENTS.index(f"{name}_{unit}")]
            for column, (name, unit) in NUTRIENT_COLUMNS.items()
        }
        recipes.append({
            "RecipeId": recipe["id"], "Name": recipe["name"], "AuthorId": 9001, "DatePublished": date,
            "RecipeCategory": "main dish", "RecipeIngredientQuantities": [f"{g} g" for g in grams.values()],
            "RecipeIngredientParts": list(grams), "AggregatedRating": 5.0, "ReviewCount": 1,
            "RecipeServings": recipe["servings"], **source_values,
        })
    pd.DataFrame(recipes).to_parquet(root / "foodcom/recipes.parquet", index=False)
    profile = fixture["profile"]
    pd.DataFrame([{"ReviewId": 1, "RecipeId": 101, "AuthorId": profile["user_id"],
                   "Rating": 5, "DateSubmitted": date}]).to_parquet(root / "foodcom/reviews.parquet", index=False)
    pd.DataFrame([
        ["年龄组", "性别", "生理状态", "energy", "protein", "fiber", "fat", "carbohydrate", "Sodium"],
        ["", "", "", "kcal", "g", "g", "g", "g", "mg"],
        ["18~49", "女", "高血压", *(profile["daily_targets"][k] for k in
          ("energy_kcal", "protein_g", "fiber_g", "fat_g", "carbohydrate_g", "sodium_mg"))],
    ]).to_excel(root / "rni.xlsx", header=False, index=False)
    (root / "profiles.jsonl").write_text(json.dumps({
        "user_id": profile["user_id"], "age": profile["age"], "gender": profile["gender"],
        "physiological_state": profile["health_status"],
        "liked_ingredients": [{"name": item} for item in profile["likes"]],
        "disliked_ingredients": [{"name": item} for item in profile["dislikes"]],
    }) + "\n", encoding="utf-8")


def run_demo(root, fixture):
    write_demo_sources(root, fixture)
    processed = root / "data/processed"
    ingest_foodcom(root, processed / "foodcom")
    ingest_usda(root, processed / "usda")
    ingest_rni(root, processed / "rni")
    ingest_users(root, processed / "users")
    graph = processed / "graph"
    build_graph(root, graph, min_cooccurrence_count=1, ppmi_threshold=0, require_complete_user_targets=True)
    validation = validate_graph(graph, root / "graph_validation.json", deep=True)
    if not validation["passed"]:
        raise RuntimeError("Demo graph failed validation")
    users = processed / "task_users"
    prepare_task_users(graph, users)
    results = root / "results"
    report = build_benchmark(root, graph, users / "task_users.parquet", results,
                             task_a_count=1, task_b_count=1)
    cases = {case["task"]: case for case in read_index(results / "evaluation.jsonl").values()}
    a_case, b_case = cases["A"], cases["B"]
    ranking = json.loads((results / "taskA.jsonl").read_text(encoding="utf-8"))["a"]
    _, recipe_nutrition, recipe_ingredients, _ = graph_details(root, graph)
    ranking_check = score_ranking(
        a_case, {"recipe_ids": [item["recipe_id"] for item in ranking]},
        recipe_nutrition, recipe_ingredients,
    )
    densities = {
        name: dict(zip(fixture["density_columns"], amounts))
        for name, amounts in fixture["ingredient_densities_per_100g"].items()
    }
    answer = b_case["reference"]
    verification = score_generation(b_case, answer, densities)
    if (a_case["candidate_ids"] != [101, 102, 103, 104]
            or a_case["reference_ids"] != [101, 102, 104]
            or ranking_check["Nutrition Pass@3"] != 1 or ranking_check["Dislike Violation Rate"] != 0
            or b_case["reference_status"] != "valid" or verification["NPR"] != 1
            or verification["Ingredient Constraint Satisfaction"] != 1
            or any(type(item["amount_g"]) is not int for item in answer["ingredients"])):
        raise RuntimeError("Demo generated an incorrect or noncompliant reference")
    nutrient_errors = {}
    for key, target in b_case["target"].items():
        recomputed = sum(
            densities[item["name"]][key] * item["amount_g"] / 100 for item in answer["ingredients"]
        ) / answer["servings"]
        nutrient_errors[key] = round(100 * abs(recomputed - target) / target, 4)
    return {
        "dataset": "Synthetic demonstration",
        "graph": {
            "validation_passed": True,
            "query_backend": report["query_backend"],
            "demo_min_cooccurrence_count": 1,
            "demo_ppmi_threshold": 0.0,
        },
        "task_a": {"question": a_case["question"], "candidate_ids": a_case["candidate_ids"],
                   "bounds_per_serving": {
                       key: [round(value, 8) if value is not None else None for value in pair]
                       for key, pair in a_case["bounds"].items()
                   },
                   "ranked_recipes": ranking, "all_ranked_recipes_meet_bounds": True},
        "task_b": {"question": b_case["question"], "targets_per_serving": b_case["target"],
                   "recipe": answer, "relative_errors_pct": nutrient_errors,
                   "all_six_targets_within_5_pct": True},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the checked-in demo output")
    parser.add_argument("--output", type=Path, help="Save the verified output as JSON")
    parser.add_argument("--work-dir", type=Path, help="Keep the synthetic graph and QA files in a new directory")
    args = parser.parse_args()
    fixture = json.loads((DEMO / "inputs.json").read_text(encoding="utf-8"))
    if args.work_dir is None:
        with TemporaryDirectory(prefix="nutri20k-demo-") as directory:
            result = run_demo(Path(directory), fixture)
    else:
        directory = args.work_dir.resolve()
        directory.mkdir(parents=True, exist_ok=False)
        result = run_demo(directory, fixture)
    if args.check and result != json.loads((DEMO / "expected_results.json").read_text(encoding="utf-8")):
        raise SystemExit("Demo output differs from the checked-in result")
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
