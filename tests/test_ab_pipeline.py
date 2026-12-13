import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import numpy as np

from nckg import experiments
from nckg.build_benchmark import NUTRIENTS, _optimize_paper_quantities, _paper_subgraph
from nckg.cli import build_parser
from nckg.experiments import read_index, score_generation, score_ranking
from nckg.sources import inspect_sources, load_registry, source_path
from nckg.recipe_composition import explicit_grams


DENSITIES = dict(zip(NUTRIENTS, [200, 20, 15, 40, 6, 200]))
DAILY = dict(zip(NUTRIENTS, [1200, 30 / 0.35, 75, 300, 30, 1000]))
INGREDIENTS = ["salmon", "spinach", "brown rice"]


def write_usda(path, id_file, names, first_id):
    path.mkdir(parents=True)
    ids = list(range(first_id, first_id + len(names)))
    pd.DataFrame({"fdc_id": ids}).to_csv(path / id_file, index=False)
    pd.DataFrame({
        "fdc_id": ids, "data_type": "test", "description": names,
        "food_category_id": 1, "publication_date": "2025-01-01",
    }).to_csv(path / "food.csv", index=False)
    nutrient_names = [
        "Energy", "Protein", "Total lipid (fat)", "Carbohydrate, by difference",
        "Fiber, total dietary", "Sodium, Na", "Iron, Fe", "Vitamin C, total ascorbic acid",
    ]
    pd.DataFrame({
        "id": range(1, 9), "name": nutrient_names,
        "unit_name": ["KCAL", "G", "G", "G", "G", "MG", "MG", "MG"],
    }).to_csv(path / "nutrient.csv", index=False)
    pd.DataFrame([
        {"fdc_id": food, "nutrient_id": i, "amount": value}
        for food, name in zip(ids, names)
        for i, value in enumerate([*DENSITIES.values(), 10 * (name == "spinach"), 20 * (name == "brown rice")], 1)
    ]).to_csv(path / "food_nutrient.csv", index=False)
    pd.DataFrame({"id": ids, "fdc_id": ids}).to_csv(path / "food_portion.csv", index=False)


def write_sources(root, monkeypatch):
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", root / "config")
    monkeypatch.delenv("NCKG_SOURCES_FILE", raising=False)
    for i, source in enumerate(load_registry(root)["sources"]):
        if name := source.get("env_var"):
            filename = Path(source["local_path"]).name
            destination = root / f"s{i}" / filename if filename.endswith((".xlsx", ".jsonl")) else root / f"s{i}"
            monkeypatch.setenv(name, str(destination))
    foodcom = source_path(root, "foodcom_complete_local_2025")
    foodcom.mkdir(parents=True)
    date = pd.Timestamp("2018-06-01", tz="UTC")
    pd.DataFrame([
        {
            "RecipeId": i, "Name": f"Recipe {i}", "AuthorId": 1000, "DatePublished": date,
            "RecipeCategory": "main dish",
            "RecipeIngredientQuantities": ["1"] * 3 if i == 1 else ["50 g"] * (4 if i == 5 else 3),
            "RecipeIngredientParts": INGREDIENTS + (["peanuts"] if i == 5 else []),
            "AggregatedRating": 5.0, "ReviewCount": 2, "Calories": 999, "FatContent": 22.5,
            "SodiumContent": 300, "CarbohydrateContent": 60, "FiberContent": 9,
            "ProteinContent": 30, "RecipeServings": 2 if i == 1 else 1,
        }
        for i in range(1, 6)
    ]).to_parquet(foodcom / "recipes.parquet", index=False)
    pd.DataFrame([
        {"ReviewId": i, "RecipeId": 1, "AuthorId": i, "Rating": 5, "DateSubmitted": date}
        for i in range(1, 61)
    ]).to_parquet(foodcom / "reviews.parquet", index=False)
    write_usda(source_path(root, "usda_foundation_2025_04"), "foundation_food.csv", INGREDIENTS, 10)
    write_usda(source_path(root, "usda_sr_legacy_2018_04"), "sr_legacy_food.csv", ["peanuts"], 20)
    pd.DataFrame([
        {"recipe_id": 1, "ingredient_raw": item, "qty_raw": "1",
         "grams_eff": 100.0, "grams_source": "household", "fdc_id": i}
        for i, item in enumerate(INGREDIENTS, 10)
    ]).to_parquet(root / "mass.parquet", index=False)
    archived_catalog = root / "catalog"
    archived_catalog.mkdir()
    pd.DataFrame([{"fdc_id": 900, "data_type": "survey_fndds_food", "description_norm": "oats",
                   "food_category_id": 1, "publication_date": "2022-10-28"}]).to_parquet(
        archived_catalog / "food_processed.parquet", index=False
    )
    pd.DataFrame([{"fdc_id": 900, "nutrient_id": sid, "amount": mass}
                  for sid, mass in enumerate(DENSITIES.values(), 1)]).to_parquet(
        archived_catalog / "food_nutrient_processed.parquet", index=False
    )
    shutil.copyfile(
        source_path(root, "usda_foundation_2025_04") / "nutrient.csv",
        archived_catalog / "nutrient_catalog_usda_fndds.csv",
    )
    rni = source_path(root, "rni_internal_workbook")
    rni.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        ["年龄组", "性别", "生理状态", "energy", "protein", "fiber", "fat", "carbohydrate", "Sodium"],
        ["", "", "", "kcal", "g", "g", "g", "g", "mg"],
        ["18~49", "男", "健康", 1200, 30 / 0.35, 30, 75, 300, 1000],
    ]).to_excel(rni, header=False, index=False)
    profile_file = source_path(root, "legacy_user_profiles")
    profile_file.parent.mkdir(parents=True, exist_ok=True)
    profiles = [
        {
            "user_id": i, "age": 30 if i < 60 else 17, "gender": "male", "physiological_state": "healthy",
            "nutrition_rni": DAILY if i < 60 else {**DAILY, "fiber_g": float("inf")},
            "liked_ingredients": [{"name": "salmon"}, {"name": "peanuts"}],
            "disliked_ingredients": [{"name": "peanuts"}],
        }
        for i in range(1, 61)
    ]
    profile_file.write_text("\n".join(map(json.dumps, profiles)) + "\n\n", encoding="utf-8")


def test_ab_smoke(tmp_path, monkeypatch):
    write_sources(tmp_path, monkeypatch)
    monkeypatch.setenv("NCKG_PROJECT_ROOT", str(tmp_path))
    parser = build_parser()

    def run(command):
        args = parser.parse_args(command.split())
        assert args.handler(args) == 0

    for source in ("foodcom", "usda --archived-catalog catalog", "rni", "users"):
        run(f"ingest {source}")
    assert all(status.exists for status in inspect_sources(tmp_path) if status.required)
    processed = tmp_path / "data/processed"
    rules = pd.read_parquet(processed / "rni/rni_core_rules.parquet")
    assert len(rules) == 6
    run("build graph --min-cooccurrence-count 1 --ppmi-threshold 0 --require-complete-user-targets "
        "--archived-recipe-grams mass.parquet")
    nutrients = pd.read_parquet(processed / "graph/edges_hasNutrient.parquet")
    energy = nutrients.loc[
        nutrients["head_id"].eq("recipe:1") & nutrients["tail_id"].eq("nutrient:energy")
    ].iloc[0]
    assert energy["value"] == 300 and energy["recipe_total"] == 600 and energy["servings"] == 2
    assert set(nutrients["calculation_method"]) == {"sum_usda_density_times_grams"}
    assert set(nutrients.loc[nutrients["head_id"].eq("recipe:1"), "mass_sources"]) == {"archive_household"}
    archived = pd.read_parquet(processed / "usda/usda_core_nutrients.parquet")
    assert sum(archived["fdc_id"].eq(900)) == 6
    complements = pd.read_parquet(processed / "graph/edges_complements.parquet")
    assert set(zip(complements["head_id"], complements["tail_id"])) == {
        ("ingredient:brown rice", "ingredient:spinach")
    }
    run("validate graph --deep")
    validation = json.loads((tmp_path / "artifacts/graph_validation_report.json").read_text())
    assert validation["passed"], validation["failed_checks"]
    assert validation["manuscript_scale"]["matches"] is False
    run("prepare task-users")
    users = pd.read_parquet(processed / "benchmark/task_users.parquet")
    assert len(users) == 59
    assert all(list(likes) == ["salmon"] for likes in users["liked_ingredients"])
    run("build benchmark --task-a-count 59 --task-b-count 59")
    cases_path = "data/processed/benchmark/qa_v0_1_0/evaluation.jsonl"
    cases = read_index(tmp_path / cases_path)
    assert len(cases) == 118
    a_cases = [case for case in cases.values() if case["task"] == "A"]
    b_cases = [case for case in cases.values() if case["task"] == "B"]
    assert [case["split"] for case in a_cases] == [case["split"] for case in b_cases]
    assert set(a_cases[0]["candidate_ids"]) == {1, 2, 3, 4}
    assert all(case["reference_status"] == "valid" for case in b_cases)
    assert all(type(item["amount_g"]) is int for case in b_cases for item in case["reference"]["ingredients"])
    assert all(not case["calibrated"] for case in cases.values())

    def model_response(request, timeout):
        assert timeout > 0
        request_body = json.loads(request.data)
        messages = request_body["messages"]
        if request_body["model"] == "mock-icl":
            assert len(messages) == 6
            assert all(m["content"] != messages[-1]["content"] for m in messages[1:-1:2])
        if request_body["model"] == "mock-nckg":
            assert "Graph " in messages[-1]["content"]
        answer = (
            {"recipe_ids": [1, 2, 3]} if "Task A" in messages[0]["content"]
            else {"ingredients": [{"name": item, "amount_g": 100} for item in INGREDIENTS], "servings": 2}
        )
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode())

    monkeypatch.setattr(experiments, "urlopen", model_response)
    def bert_score(candidates, references, **options):
        assert len(candidates) == len(references) == 2
        assert options["num_layers"] == 6
        return None, None, np.array([0.8, 0.9])

    monkeypatch.setitem(sys.modules, "bert_score", SimpleNamespace(score=bert_score))
    for setting in ["zero-shot", "icl", "nckg"]:
        common = f"--cases {cases_path} --graph data/processed/graph --limit 2"
        run(f"experiment predict {common} --setting {setting} --model mock-{setting} --output pred.jsonl")
        run(f"experiment evaluate {common} --predictions pred.jsonl --output results.json "
            "--per-case-output metrics.jsonl --bertscore-model mock --bertscore-num-layers 6")
        report = json.loads((tmp_path / "results.json").read_text())["results"]
        assert report["A"]["all"]["n"] == 2 and report["B"]["all"]["n"] == 2
        assert report["A"]["all"]["metrics"]["Nutrition Pass@3"] == 1
        assert report["B"]["all"]["metrics"]["NPR"] == 1
        assert report["B"]["all"]["metrics"]["MARE"] < 1e-9
        assert report["B"]["BERTScore"]["F1"] == pytest.approx(0.85)
        assert len(read_index(tmp_path / "metrics.jsonl")) == 4
    run("build graph --output sparse")
    run("validate graph --input sparse --output sparse/validate.json --deep")
    with pytest.raises(RuntimeError, match="Task B created 0 records"):
        run("build benchmark --task-a-count 0 --task-b-count 4 "
            "--task-b-suitability-threshold 1 --output filtered")
    run("build benchmark --task-a-count 0 --task-b-count 4 --task-b-target-form bounds --output bounded")
    bounded = read_index(tmp_path / "bounded/evaluation.jsonl")
    sample = next(iter(bounded.values()))
    assert sample["bounds"]["sodium_mg"] == [None, 300]
    score = score_generation(sample, sample["reference"], {name: DENSITIES for name in INGREDIENTS})
    assert score["Bound Pass Rate"] == 1 and score["NPR"] is None and score["MARE"] is None


def test_recipe_mass_requires_a_unit():
    assert explicit_grams("½ kg") == 500
    assert explicit_grams("1 1/2 oz") == pytest.approx(42.5242846875)
    assert explicit_grams("2 cups") is None
    assert explicit_grams("1/2") is None


def test_task_b_subgraph_has_a_single_preferred_root():
    densities = {name: DENSITIES for name in ["isolated", "anchor", "a", "b", "c", "disliked"]}
    relations = {"anchor": ["a", "disliked"], "a": ["b"], "b": ["c"], "disliked": ["c"]}
    assert _paper_subgraph(["isolated", "anchor"], ["disliked"], densities, relations, {}) == [
        "anchor", "a", "b",
    ]


def test_greedy_uses_tags_and_updates_selected_quantity():
    density = {item: {key: 100 for key in NUTRIENTS} for item in INGREDIENTS}
    for item in INGREDIENTS[1:]:
        density[item]["protein_g"] = 0
    target = {key: 150 for key in NUTRIENTS}
    target["protein_g"] = 55
    quantities, status = _optimize_paper_quantities(
        INGREDIENTS, target, density, {"protein": [INGREDIENTS[0]]},
    )
    assert status["iterations"] == 1
    assert quantities.tolist() == pytest.approx([55, 50, 50])
    failed, failure = _optimize_paper_quantities(INGREDIENTS, target, density, {})
    assert failed is None and failure["status"] == "no_eligible_tagged_ingredient"
    last, last_status = _optimize_paper_quantities(INGREDIENTS, target, density, {}, max_iter=0)
    assert last.tolist() == [50, 50, 50] and last_status["status"] == "iteration_limit"


def test_invalid_ranking_and_generation_are_in_denominator():
    bounds = {key: (0, 500) for key in NUTRIENTS}
    ranking = score_ranking(
        {"reference_ids": [1, 2, 3], "candidate_ids": [1, 2, 3], "dislikes": ["peanuts"], "bounds": bounds},
        {"recipe_ids": [1, "1", 5]}, {1: DENSITIES}, {5: {"peanuts"}},
    )
    assert ranking["Recall@3"] == pytest.approx(1 / 3)
    assert ranking["Nutrition Pass@3"] == pytest.approx(1 / 3)
    assert ranking["Dislike Violation Rate"] == pytest.approx(1 / 3)
    case = {"likes": ["salmon"], "dislikes": ["peanuts"], "target": DAILY}
    unknown = score_generation(case, {"ingredients": [{"name": "unknown", "amount_g": 50}]}, {})
    assert unknown["Parse Validity Rate"] == 1 and unknown["NPR"] == 0 and unknown["MARE"] is None
    bad = score_generation(case, {"ingredients": [{"name": "salmon", "amount_g": -50}]}, {})
    assert bad["Parse Validity Rate"] == 0 and bad["NPR"] == 0 and bad["MARE"] is None
