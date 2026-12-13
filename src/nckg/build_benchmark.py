from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import numpy as np
import pandas as pd

from .graph_queries import GraphQueries
from .validate_graph import edge_path

TASK_A_COUNT = 1
TASK_B_COUNT = 1
SEED = 42
NUTRIENTS = [
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carbohydrate_g",
    "fiber_g",
    "sodium_mg",
]
NUTRIENT_EDGE_TO_COL = {
    "nutrient:energy": "energy_kcal",
    "nutrient:protein": "protein_g",
    "nutrient:fat": "fat_g",
    "nutrient:carbohydrate": "carbohydrate_g",
    "nutrient:fiber": "fiber_g",
    "nutrient:sodium": "sodium_mg",
}
USDA_NUTRIENT_TO_COL = {
    "energy": "energy_kcal",
    "protein": "protein_g",
    "fat": "fat_g",
    "carbohydrate": "carbohydrate_g",
    "fiber": "fiber_g",
    "sodium": "sodium_mg",
}
NUTRIENT_LABELS = dict(zip(NUTRIENTS, (
    ("energy", "kcal"), ("protein", "g"), ("fat", "g"), ("carbs", "g"),
    ("fiber", "g"), ("sodium", "mg"),
)))

TASK_A_TEMPLATES = [
    "Can you suggest something to eat? To manage my {health}, I need a meal with {targets}. I prefer {likes} and must avoid {dislikes}.",
    "As a patient managing {health}, I require a meal suggestion satisfying {targets}. Please retrieve options with {likes} and exclude {dislikes}.",
    "Rank existing recipes for my {health} profile that meet {targets}. I prefer {likes} and exclude {dislikes}.",
    "My diet restricts me to {targets} due to {health}. Find me a dish with {likes} without any {dislikes}.",
    "Search existing recipes. User Profile: {health}. Constraints: {targets}. Ingredients to include: {likes}. Ingredients to avoid: {dislikes}.",
    "Act as my personal nutritionist. Based on my {health} condition, rank the best recipes that provide {targets}, featuring {likes} but skipping {dislikes}.",
    "I'm looking for a dish that fits my {health} dietary goals. Do you have anything matching {targets}? I enjoy {likes} but exclude {dislikes} please.",
]

TASK_B_TEMPLATES = [
    "I need a custom recipe for my {health}. It must strictly hit {targets}. I'd love it to feature {likes}, but definitely no {dislikes}.",
    "Design a new recipe tailored for {health} management. The output must perfectly match {targets}. Use {likes} and strictly avoid {dislikes}.",
    "Create a creative dish for a {health} diet. Ingredients needed: {likes}. Prohibited: {dislikes}. Exact nutrition targets: {targets}.",
    "Please develop a full recipe from scratch for my {health}. It should meet {targets}. I enjoy {likes}, but exclude {dislikes} entirely.",
    "Generate a recipe where computed nutrition is exactly {targets}. Context: {health}. Primary ingredient: {likes}. Forbidden: {dislikes}.",
    "I'm strictly tracking macros for my {health} profile. Create a new meal plan hitting {targets}, using {likes} but absolutely no {dislikes}.",
    "If I want to maintain {health} with {likes} but no {dislikes}, what new recipe can you generate that provides exactly {targets}?",
]


def _stable_int(*parts: object) -> int:
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:16], 16)


def _clean_health(value: object) -> str:
    text = "healthy" if value is None or pd.isna(value) else str(value)
    return text.replace("_", " ").strip() or "healthy"


def _list_text(values: list[str]) -> str:
    if not values:
        return "no specific ingredient"
    if len(values) == 1:
        return values[0]
    return ", ".join(values[:-1]) + " and " + values[-1]


def _dislike_text(values: list[str]) -> str:
    return _list_text(values) if values else "nothing specific"


def _round_nutrition(values: dict[str, float]) -> dict[str, float]:
    return {key: round(float(values[key]), 1) for key in NUTRIENTS}


def _meal_point(daily_targets: dict[str, float]) -> dict[str, float]:
    factors = {
        "energy_kcal": 0.25,
        "protein_g": 0.35,
        "fat_g": 0.30,
        "carbohydrate_g": 0.20,
        "fiber_g": 0.30,
        "sodium_mg": 0.30,
    }
    return {key: float(daily_targets[key]) * factors[key] for key in NUTRIENTS}


def _task_a_bounds(daily_targets: dict[str, float]) -> dict[str, tuple[float | None, float | None]]:
    return {
        "energy_kcal": (None, float(daily_targets["energy_kcal"]) * 0.35),
        "protein_g": (
            float(daily_targets["protein_g"]) * 0.20,
            float(daily_targets["protein_g"]) * 0.55,
        ),
        "fat_g": (None, float(daily_targets["fat_g"]) * 0.45),
        "carbohydrate_g": (
            float(daily_targets["carbohydrate_g"]) * 0.10,
            float(daily_targets["carbohydrate_g"]) * 0.40,
        ),
        "fiber_g": (float(daily_targets["fiber_g"]) * 0.15, None),
        "sodium_mg": (None, float(daily_targets["sodium_mg"]) * 0.50),
    }


def _range_bounds(point: dict[str, float], tolerance: float = 0.05) -> dict[str, tuple[float, float]]:
    return {
        key: (float(value) * (1.0 - tolerance), float(value) * (1.0 + tolerance))
        for key, value in point.items()
    }


def _targets_text(bounds: dict[str, tuple[float | None, float | None]]) -> str:
    chunks = []
    for key in NUTRIENTS:
        name, unit = NUTRIENT_LABELS[key]
        low, high = bounds[key]
        if low is None:
            chunks.append(f"{name} <= {high:.10g} {unit}")
        elif high is None:
            chunks.append(f"{name} >= {low:.10g} {unit}")
        else:
            chunks.append(f"{name} {low:.10g}-{high:.10g} {unit}")
    return ", ".join(chunks) + " per serving"


def _point_text(target: dict[str, float]) -> str:
    chunks = [f"{name} {target[key]:.10g} {unit}" for key, (name, unit) in NUTRIENT_LABELS.items()]
    return ", ".join(chunks) + " per serving (within 5% for each target)"


def _passes_bounds(nutrition: dict[str, float], bounds: dict[str, tuple[float | None, float | None]]) -> bool:
    for key, (low, high) in bounds.items():
        value = float(nutrition[key])
        if not math.isfinite(value) or value < 0:
            return False
        if low is not None and value < low:
            return False
        if high is not None and value > high:
            return False
    return True


def _bound_score(value: float, low: float | None, high: float | None) -> float:
    value = float(value)
    if low is not None and value < low:
        return max(0.0, 1.0 - (low - value) / max(abs(low), 1e-6))
    if high is not None and value > high:
        return max(0.0, 1.0 - (value - high) / max(abs(high), 1e-6))
    return 1.0


def _nutrition_score(nutrition: dict[str, float], bounds: dict[str, tuple[float | None, float | None]]) -> float:
    return float(np.mean([_bound_score(nutrition[key], *bounds[key]) for key in NUTRIENTS]))


def _relative_error(nutrition: dict[str, float], target: dict[str, float]) -> dict[str, float]:
    return {
        key: abs(float(nutrition[key]) - float(target[key])) / max(abs(float(target[key])), 1e-6)
        for key in NUTRIENTS
    }


def _split_for_user(user_id: int) -> str:
    bucket = _stable_int("user-split", SEED, user_id) % 10
    return "train" if bucket < 8 else "validation" if bucket == 8 else "test"


def _case_metadata(row: Any, task: str, mode: str, question: str) -> dict[str, Any]:
    user_id = int(row.user_id)
    return {
        "id": f"{task}-{_stable_int('case', task, mode, user_id):016x}",
        "split": _split_for_user(user_id),
        "task": task,
        "mode": mode,
        "question": question,
        "likes": list(row.liked_ingredients),
        "dislikes": list(row.disliked_ingredients),
    }


def _load_recipe_tables(graph_dir: Path) -> tuple[
    dict[int, str],
    dict[int, list[str]],
    dict[int, set[str]],
    dict[int, dict[str, float]],
]:
    recipes = pd.read_parquet(
        graph_dir / "nodes_recipes.parquet",
        columns=["source_record_id", "name"],
    )
    recipe_names = {
        int(row.source_record_id): str(row.name)
        for row in recipes.itertuples(index=False)
    }
    ingredients = pd.read_parquet(
        graph_dir / "edges_hasIngredient.parquet",
        columns=["recipe_id", "ingredient_id"],
    )
    recipe_to_ingredients: dict[int, list[str]] = defaultdict(list)
    for row in ingredients.itertuples(index=False):
        recipe_id = int(row.recipe_id)
        ingredient = str(row.ingredient_id)
        recipe_to_ingredients[recipe_id].append(ingredient)
    recipe_to_set = {rid: set(values) for rid, values in recipe_to_ingredients.items()}

    nutrients = pd.read_parquet(
        graph_dir / "edges_hasNutrient.parquet",
        columns=["head_id", "tail_id", "value"],
    )
    nutrients["recipe_id"] = nutrients["head_id"].str.split(":").str[1].astype("int64")
    nutrients["nutrient"] = nutrients["tail_id"].map(NUTRIENT_EDGE_TO_COL)
    pivot = nutrients.pivot_table(index="recipe_id", columns="nutrient", values="value", aggfunc="first")
    pivot = pivot.reindex(columns=NUTRIENTS)
    pivot = pivot[(np.isfinite(pivot) & pivot.ge(0)).all(axis=1) & pivot["energy_kcal"].gt(0)]
    recipe_nutrition = {
        int(recipe_id): {key: float(row[key]) for key in NUTRIENTS}
        for recipe_id, row in pivot.dropna(subset=NUTRIENTS).iterrows()
    }
    return recipe_names, recipe_to_ingredients, recipe_to_set, recipe_nutrition


def _sample_list(values: list[int], n: int, seed: int) -> list[int]:
    if len(values) <= n:
        return list(values)
    rng = random.Random(seed)
    return rng.sample(values, n)


def _rank_task_a_candidates(
    candidate_ids: list[int],
    likes: list[str],
    bounds: dict[str, tuple[float | None, float | None]],
    recipe_to_set: dict[int, set[str]],
    recipe_nutrition: dict[int, dict[str, float]],
    w: float,
) -> list[tuple[int, float, bool]]:
    ranked = []
    like_set = set(likes)
    denom = max(1, len(like_set))
    for recipe_id in candidate_ids:
        nutrition = recipe_nutrition.get(recipe_id)
        ingredients = recipe_to_set.get(recipe_id)
        if not nutrition or not ingredients:
            continue
        sp = len(ingredients & like_set) / denom if like_set else 0.0
        sn = _nutrition_score(nutrition, bounds)
        score = w * sn + (1.0 - w) * sp
        ranked.append((recipe_id, score, _passes_bounds(nutrition, bounds)))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def _build_task_a(
    users: pd.DataFrame,
    recipe_names: dict[int, str],
    recipe_to_ingredients: dict[int, list[str]],
    recipe_to_set: dict[int, set[str]],
    recipe_nutrition: dict[int, dict[str, float]],
    count: int,
    max_candidates: int,
    w: float,
    cases: list[dict[str, Any]],
    queries: GraphQueries,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records = []
    failures = defaultdict(int)
    nutrition_pass_flags = []
    dislike_violations = []
    for row in users.itertuples(index=False):
        if len(records) >= count:
            break
        likes = list(row.liked_ingredients)
        dislikes = list(row.disliked_ingredients)
        if not likes:
            failures["no_likes"] += 1
            continue
        candidates = queries.recipes(likes, dislikes)
        if len(candidates) < 3:
            failures["fewer_than_3_candidates"] += 1
            continue
        candidates = [rid for rid in candidates if rid in recipe_nutrition and recipe_to_set.get(rid)]
        sampled = _sample_list(candidates, max_candidates, _stable_int("taskA", row.user_id, SEED))
        bounds = _task_a_bounds(dict(row.targets))
        ranked = _rank_task_a_candidates(
            sampled, likes, bounds, recipe_to_set, recipe_nutrition, w
        )
        if len(ranked) < 3:
            failures["fewer_than_3_ranked"] += 1
            continue
        ranked = ranked[:3]
        template = TASK_A_TEMPLATES[_stable_int("taskA_template", row.user_id) % len(TASK_A_TEMPLATES)]
        question = template.format(
            health=_clean_health(row.profile_state),
            targets=_targets_text(bounds),
            likes=_list_text(likes),
            dislikes=_dislike_text(dislikes),
        )
        answer = []
        for rank, (recipe_id, _score, _passed) in enumerate(ranked, start=1):
            nutrition_pass_flags.append(float(_passes_bounds(recipe_nutrition[recipe_id], bounds)))
            dislike_violations.append(float(bool(recipe_to_set.get(recipe_id, set()) & set(dislikes))))
            answer.append(
                {
                    "rank": rank,
                    "recipe_id": recipe_id,
                    "name": recipe_names.get(recipe_id, f"recipe {recipe_id}"),
                    "ingredients": recipe_to_ingredients.get(recipe_id, [])[:30],
                    "nutrition": _round_nutrition(recipe_nutrition[recipe_id]),
                }
            )
        records.append({"q": question, "a": answer})
        cases.append({
            **_case_metadata(row, "A", "paper", question),
            "candidate_ids": sorted(sampled),
            "reference_ids": [recipe_id for recipe_id, _, _ in ranked],
            "bounds": bounds,
            "calibrated": False,
        })
    report = {
        "requested": count,
        "created": len(records),
        "w": w,
        "max_candidates": max_candidates,
        "generation_metric_precheck": {
            "Nutrition Pass@3": float(np.mean(nutrition_pass_flags)) if nutrition_pass_flags else 0.0,
            "Dislike Violation Rate": float(np.mean(dislike_violations)) if dislike_violations else 0.0,
        },
        "failures": dict(failures),
    }
    return records, report


def _load_density_tables(project_root: Path, graph_dir: Path) -> tuple[
    dict[str, dict[str, float]],
    dict[str, list[str]],
    dict[str, list[tuple[str, float]]],
    dict[str, int],
]:
    alignment = pd.read_parquet(graph_dir / "ingredient_usda_alignment.parquet")
    alignment = alignment[pd.notna(alignment["fdc_id"])].copy()
    alignment["fdc_id"] = alignment["fdc_id"].astype("int64")
    usda = pd.read_parquet(
        project_root / "data" / "processed" / "usda" / "usda_core_nutrients.parquet",
        columns=["fdc_id", "nutrient", "amount"],
    )
    usda["column"] = usda["nutrient"].map(USDA_NUTRIENT_TO_COL)
    pivot = usda.pivot_table(index="fdc_id", columns="column", values="amount", aggfunc="first")
    pivot = pivot.reindex(columns=NUTRIENTS)
    merged = alignment.merge(pivot.reset_index(), on="fdc_id", how="left")
    density = {}
    for row in merged.dropna(subset=NUTRIENTS).itertuples(index=False):
        values = {key: float(getattr(row, key)) for key in NUTRIENTS}
        if values["energy_kcal"] <= 0 or any(not math.isfinite(v) or v < 0 for v in values.values()):
            continue
        density[str(row.ingredient_id)] = values

    tags_df = pd.read_parquet(edge_path(graph_dir, "hasNutriTag"), columns=["ingredient_id", "nutrient"])
    tag_map: dict[str, list[str]] = defaultdict(list)
    for row in tags_df.itertuples(index=False):
        ingredient = str(row.ingredient_id)
        if ingredient in density:
            tag_map[str(row.nutrient)].append(ingredient)

    co = pd.read_parquet(
        graph_dir / "edges_cooccursWith.parquet",
        columns=["head_id", "tail_id", "confidence"],
    )
    co_map: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for row in co.itertuples(index=False):
        head = str(row.head_id).split("ingredient:", 1)[-1]
        tail = str(row.tail_id).split("ingredient:", 1)[-1]
        if head in density and tail in density:
            co_map[head].append((tail, float(row.confidence)))
    for key in list(co_map):
        co_map[key].sort(key=lambda item: (-item[1], item[0]))

    ingredients = pd.read_parquet(
        graph_dir / "nodes_ingredients.parquet",
        columns=["ingredient_id", "recipe_count"],
    )
    frequency = {
        str(row.ingredient_id): int(row.recipe_count)
        for row in ingredients.itertuples(index=False)
        if str(row.ingredient_id) in density
    }
    for nutrient in tag_map:
        tag_map[nutrient].sort(key=lambda item: (-frequency.get(item, 0), item))
    return density, tag_map, co_map, frequency


def _build_complement_map(graph_dir: Path, density: dict[str, dict[str, float]]) -> dict[str, list[str]]:
    comp = pd.read_parquet(graph_dir / "edges_complements.parquet", columns=["head_id", "tail_id"])
    mapping: dict[str, list[str]] = defaultdict(list)
    for row in comp.itertuples(index=False):
        head = str(row.head_id).split("ingredient:", 1)[-1]
        tail = str(row.tail_id).split("ingredient:", 1)[-1]
        if head in density and tail in density:
            mapping[head].append(tail)
    for key in list(mapping):
        mapping[key] = sorted(set(mapping[key]))
    return mapping


def _paper_subgraph(
    likes: list[str],
    dislikes: list[str],
    density: dict[str, dict[str, float]],
    complements: dict[str, list[str]],
    cooccurs: dict[str, list[tuple[str, float]]],
    queries: GraphQueries | None = None,
) -> list[str]:
    blocked = set(dislikes)
    roots = dict.fromkeys(item for item in likes if item in density and item not in blocked)
    for root in roots:
        selected = [root]
        frontier = [root]
        for _ in range(2):
            if not frontier:
                break
            next_frontier = []
            edges = set(queries.neighbors(frontier, dislikes)) if queries is not None else None
            for item in frontier:
                neighbors = [
                    ("complements", name) for name in complements.get(item, [])
                ] + [("cooccursWith", name) for name, _ in cooccurs.get(item, [])]
                for relation, neighbor in neighbors:
                    if edges is not None and (item, relation, neighbor) not in edges:
                        continue
                    if neighbor in density and neighbor not in blocked and neighbor not in selected:
                        selected.append(neighbor)
                        next_frontier.append(neighbor)
                        if len(selected) == 6:
                            return selected
            frontier = next_frontier
        if len(selected) >= 3:
            return selected
    return []


def _optimize_paper_quantities(
    items: list[str], target: dict[str, float], density: dict[str, dict[str, float]],
    tag_map: dict[str, list[str]], max_iter: int = 100, tolerance: float = 0.05,
    bounds: dict[str, tuple[float | None, float | None]] | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if not 3 <= len(items) <= 6:
        return None, {"status": "invalid_ingredient_count"}
    targets = np.array([target.get(key, np.nan) for key in NUTRIENTS], dtype=float)
    if not np.all(np.isfinite(targets)) or np.any(targets <= 0):
        return None, {"status": "invalid_point_targets"}
    system = np.array([[density[item][key] for key in NUTRIENTS] for item in items]).T / 100
    quantities = np.full(len(items), 50.0)
    energy = float(system[0] @ quantities)
    if energy <= 0 or not math.isfinite(energy):
        return None, {"status": "invalid_initial_energy"}
    quantities *= targets[0] / energy
    if bounds is None:
        lower = upper = targets
    else:
        lower = np.array([bounds[key][0] if bounds[key][0] is not None else -np.inf for key in NUTRIENTS])
        upper = np.array([bounds[key][1] if bounds[key][1] is not None else np.inf for key in NUTRIENTS])
        tolerance = 0.0
    alpha = 1.0
    for step in range(max_iter + 1):
        values = system @ quantities
        desired = np.clip(values, lower, upper)
        deficits = desired - values
        errors = np.abs(deficits) / np.where(desired > 0, desired, targets)
        if not np.all(np.isfinite(errors)):
            return None, {"status": "nonfinite_nutrient_error", "iterations": step}
        j = int(np.argmax(errors))
        error = float(errors[j])
        if error <= tolerance + 1e-12:
            return quantities, {"status": "converged_greedy", "iterations": step, "max_relative_error": error}
        if step == max_iter:
            return quantities, {"status": "iteration_limit", "iterations": step, "max_relative_error": error}
        signed_deficit = deficits[j]
        tagged = set(tag_map.get(NUTRIENTS[j].rsplit("_", 1)[0], []))
        eligible = [i for i, item in enumerate(items) if item in tagged and system[j, i] > 0
                    and (signed_deficit > 0 or quantities[i] > 0)]
        if not eligible:
            return None, {"status": "no_eligible_tagged_ingredient", "iterations": step, "max_relative_error": error}
        i = max(eligible, key=lambda i: (system[j, i], -i))
        quantities[i] = max(0.0, quantities[i] + alpha * signed_deficit / system[j, i])
        alpha *= 0.95
    raise AssertionError("iteration limit not handled")


def _nutrition_from_quantities(items: list[str], q: np.ndarray, density: dict[str, dict[str, float]]) -> dict[str, float]:
    result = {key: 0.0 for key in NUTRIENTS}
    for ingredient, grams in zip(items, q):
        for key in NUTRIENTS:
            result[key] += density[ingredient][key] * float(grams) / 100.0
    return result


def _ingredient_role(item: str) -> str:
    text = item.lower()
    if any(term in text for term in ["salt", "soy sauce", "hoisin", "worcestershire", "seasoning", "ketchup", "sugar", "syrup", "molass", "vinegar", "tartar", "broth", "stock", "salsa", "relish", "dressing", "marinade", "chutney", "starch", "juice"]):
        return "condiment"
    if any(term in text for term in ["powder", "extract", "spice", "pepper", "cumin", "cinnamon", "oregano", "basil", "parsley", "dill", "thyme", "rosemary", "nutmeg", "tarragon", "allspice", "paprika", "clove", "clov", "garlic", "ginger", "marjoram", "sage", "cilantro", "coriander", "chive", "bay leaf", "mustard", "curry", "cardamom"]):
        return "seasoning"
    if any(term in text for term in ["oil", "butter", "mayonnaise", "cream", "cheese", "nut", "seed", "avocado"]):
        return "fat"
    if any(term in text for term in ["chicken", "beef", "salmon", "tuna", "shrimp", "tofu", "egg", "turkey", "pork", "lamb", "fish", "bean", "sausage", "ham", "bacon"]):
        return "protein"
    if any(term in text for term in ["rice", "oat", "flour", "pasta", "potato", "quinoa", "bread", "tortilla", "noodle", "corn"]):
        return "starch"
    if any(term in text for term in ["spinach", "broccoli", "carrot", "tomato", "onion", "celery", "green", "pepper", "zucchini", "mushroom", "pumpkin"]):
        return "vegetable"
    if any(term in text for term in ["apple", "banana", "berry", "blueberry", "strawberry", "pear", "peach", "plum", "pineapple"]):
        return "fruit"
    return "other"


def _is_good_name_part(item: str) -> bool:
    text = item.lower()
    if any(term in text for term in [
        "starch",
        "juice",
        "extract",
        "powder",
        "oil",
        "butter",
        "margarine",
        "sugar",
        "syrup",
        "broth",
        "stock",
        "sauce",
        "vinegar",
        "salt",
        "pepper",
        "seasoning",
    ]):
        return False
    return _ingredient_role(item) in {"protein", "starch", "vegetable", "fruit"}


def _recipe_name(items: list[str], category: str = "") -> str:
    name_parts = [item for item in items if _is_good_name_part(item)]
    if not name_parts:
        name_parts = [item for item in items if _ingredient_role(item) not in {"condiment", "seasoning"}]
    primary = (name_parts[0] if name_parts else items[0]).title()
    secondary = ""
    for item in name_parts[1:]:
        if item.title() != primary:
            secondary = item.title()
            break
    text = " ".join(items).lower()
    cat = category.lower()
    if "salad" in cat or any(item in text for item in ["lettuce", "spinach", "cucumber", "greens"]):
        style = "Salad"
    elif "soup" in cat or "broth" in text:
        style = "Soup"
    elif any(item in text for item in ["pasta", "noodle"]):
        style = "Pasta"
    elif any(item in text for item in ["rice", "quinoa", "oat", "grain"]):
        style = "Grain Bowl"
    elif any(item in text for item in ["bread", "tortilla", "wrap"]):
        style = "Wrap"
    elif "breakfast" in cat or "oat" in text:
        style = "Breakfast Plate"
    elif any(item in text for item in ["flour", "pumpkin"]):
        style = "Bake"
    else:
        style = "Skillet"
    if secondary and secondary != primary:
        return f"{primary} and {secondary} {style}"
    return f"{primary} {style}"


def _build_task_b(
    users: pd.DataFrame,
    graph_dir: Path,
    project_root: Path,
    count: int,
    cases: list[dict[str, Any]],
    queries: GraphQueries,
    target_form: str = "point",
    eligible: Callable[[Any, GraphQueries], bool] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    density, tag_map, co_map, _ = _load_density_tables(project_root, graph_dir)
    comp_map = _build_complement_map(graph_dir, density)
    records = []
    failures = defaultdict(int)
    optimization_status = defaultdict(int)
    direct_rni_target_count = 0
    npr_flags = []
    mare_values = []
    ingredient_constraint_flags = []
    parse_validity_flags = []
    skeleton_status = defaultdict(int)
    for row in users.itertuples(index=False):
        if len(records) >= count:
            break
        if eligible is not None and not eligible(row, queries):
            continue
        likes = list(row.liked_ingredients)
        dislikes = list(row.disliked_ingredients)
        target = {key: float(f"{value:.10g}") for key, value in _meal_point(dict(row.targets)).items()}
        bounds = None
        if target_form == "bounds":
            bounds = _range_bounds(target)
            bounds["sodium_mg"] = (None, target["sodium_mg"])
            bounds["fiber_g"] = (target["fiber_g"], None)
        target_text = _point_text(target) if bounds is None else _targets_text(bounds)
        template = TASK_B_TEMPLATES[_stable_int("taskB_template", row.user_id) % len(TASK_B_TEMPLATES)]

        def record_failure(status: str) -> None:
            failures[status] += 1
            question = template.format(
                health=_clean_health(row.profile_state), targets=target_text,
                likes=_list_text(likes), dislikes=_dislike_text(dislikes),
            )
            records.append({"q": question, "a": {"error": "FAIL"}})
            npr_flags.append(0.0)
            ingredient_constraint_flags.append(0.0)
            parse_validity_flags.append(0.0)
            cases.append({**_case_metadata(row, "B", "paper", question), "target": target,
                          "reference_status": status, "reference": None,
                          "bounds": bounds, "calibrated": False})

        items = _paper_subgraph(likes, dislikes, density, comp_map, co_map, queries)
        status = "paper_subgraph" if len(items) >= 3 else "subgraph_too_small" if likes else "no_likes"
        skeleton_status[status] += 1
        if len(items) < 3:
            record_failure(status)
            continue
        q, opt = _optimize_paper_quantities(items, target, density, tag_map, bounds=bounds)
        optimization_status[opt["status"]] += 1
        if q is None:
            record_failure(opt["status"])
            continue
        rounded_amounts = [round(float(amount)) for amount in q]
        kept = [(item, amount) for item, amount in zip(items, rounded_amounts) if amount > 0]
        items = [item for item, _ in kept]
        if not kept:
            record_failure("no_positive_ingredient_after_optimization")
            continue
        nutrition = _nutrition_from_quantities(items, np.array([amount for _, amount in kept]), density)
        direct_rni_target_count += 1
        prompt_relative_errors = _relative_error(nutrition, target)
        passed = (
            _passes_bounds(nutrition, bounds) if bounds is not None
            else max(prompt_relative_errors.values()) <= 0.05 + 1e-9
        )
        npr_flags.append(float(passed))
        if bounds is None:
            mare_values.append(float(np.mean(list(prompt_relative_errors.values()))))
        ingredient_constraint_flags.append(
            float(bool(set(likes) & set(items)) and not bool(set(dislikes) & set(items)))
        )
        parse_validity_flags.append(1.0)
        question = template.format(
            health=_clean_health(row.profile_state),
            targets=target_text,
            likes=_list_text(likes),
            dislikes=_dislike_text(dislikes),
        )
        recipe_name = _recipe_name(items)
        answer = {
            "recipe": recipe_name,
            "servings": 1,
            "ingredients": [
                {"name": item, "amount_g": amount}
                for item, amount in kept
            ],
            "nutrition": _round_nutrition(nutrition),
        }
        records.append({"q": question, "a": answer})
        reference_valid = passed and bool(set(likes) & set(items)) and not set(dislikes) & set(items)
        reference_status = "valid" if reference_valid else opt["status"]
        if not reference_valid and reference_status == "converged_greedy":
            reference_status = "constraint_violation_after_serialization"
        cases.append({**_case_metadata(row, "B", "paper", question), "likes": likes,
                      "target": target, "bounds": bounds,
                      "reference_status": reference_status, "reference": answer,
                      "reference_satisfies_constraints": reference_valid, "calibrated": False})
    report = {
        "requested": count,
        "created": len(records),
        "direct_rni_target_count": direct_rni_target_count,
        "optimization_status": dict(optimization_status),
        "skeleton_status": dict(skeleton_status),
        "generation_metric_precheck": {
            ("Bound Pass Rate" if target_form == "bounds" else "NPR"): float(np.mean(npr_flags)) if npr_flags else 0.0,
            "MARE": float(np.mean(mare_values)) if mare_values else None,
            "MARE_valid_rows": len(mare_values),
            "Ingredient Constraint Satisfaction": (
                float(np.mean(ingredient_constraint_flags)) if ingredient_constraint_flags else 0.0
            ),
            "Parse Validity Rate": float(np.mean(parse_validity_flags)) if parse_validity_flags else 0.0,
            "BERTScore": "retained_for_model_evaluation_not_computed_during_benchmark_generation",
        },
        "failures": dict(failures),
        "density_ingredient_count": len(density),
    }
    return records, report


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def build_benchmark(
    project_root: Path,
    graph_dir: Path,
    user_view: Path,
    output_dir: Path,
    task_a_count: int = TASK_A_COUNT,
    task_b_count: int = TASK_B_COUNT,
    max_candidates: int = 100,
    task_b_threshold: float | None = None,
    task_b_target_form: str = "point",
) -> dict[str, Any]:
    if min(task_a_count, task_b_count) < 0 or not 3 <= max_candidates <= 100:
        raise ValueError("Record counts must be nonnegative and max_candidates must be 3–100")
    if task_b_target_form not in {"point", "bounds"}:
        raise ValueError("Unknown Task B target form")
    if task_b_threshold is not None and not 0 <= task_b_threshold <= 1:
        raise ValueError("Task B's suitability threshold must be between zero and one")
    output_dir.mkdir(parents=True, exist_ok=True)
    users = pd.read_parquet(user_view)
    if users["user_id"].duplicated().any():
        raise ValueError("Task user view contains duplicate user IDs")
    users = users[users["targets"].map(lambda values: isinstance(values, dict) and all(
        type(values.get(key)) in {int, float} and math.isfinite(values[key]) and values[key] > 0
        for key in NUTRIENTS
    ))]
    users = users.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    users_with_likes = users[users["liked_ingredients"].map(len) > 0].reset_index(drop=True)
    users_with_likes_and_dislikes = users[
        (users["liked_ingredients"].map(len) > 0)
        & (users["disliked_ingredients"].map(len) > 0)
    ].reset_index(drop=True)
    task_users = (
        users_with_likes_and_dislikes
        if len(users_with_likes_and_dislikes) >= task_a_count + task_b_count
        else users_with_likes
    )

    recipe_names, recipe_to_ingredients, recipe_to_set, recipe_nutrition = _load_recipe_tables(graph_dir)
    weight = 0.7
    cases: list[dict[str, Any]] = []
    graph_report = json.loads((graph_dir / "graph_build_report.json").read_text(encoding="utf-8"))
    graph_size = graph_report["total_edges"]
    with TemporaryDirectory(dir=output_dir) as directory:
        queries = None
        try:
            queries = GraphQueries(graph_dir, Path(directory) / "store" if graph_size > 100_000 else None)
            task_a, task_a_report = _build_task_a(
                task_users, recipe_names, recipe_to_ingredients, recipe_to_set,
                recipe_nutrition, task_a_count, max_candidates, weight, cases, queries,
            )
            def below_suitability_threshold(row, graph_queries):
                likes, dislikes = list(row.liked_ingredients), list(row.disliked_ingredients)
                candidates = [rid for rid in graph_queries.recipes(likes, dislikes) if rid in recipe_nutrition]
                sampled = _sample_list(candidates, max_candidates, _stable_int("taskA", row.user_id, SEED))
                ranking = _rank_task_a_candidates(
                    sampled, likes, _task_a_bounds(dict(row.targets)), recipe_to_set, recipe_nutrition, weight
                )
                return not ranking or ranking[0][1] < task_b_threshold

            task_b, task_b_report = _build_task_b(
                task_users, graph_dir, project_root, task_b_count, cases, queries, task_b_target_form,
                below_suitability_threshold if task_b_threshold is not None else None,
            )
        finally:
            del queries
    if len(task_a) != task_a_count:
        raise RuntimeError(f"Task A created {len(task_a)} records, expected {task_a_count}")
    if len(task_b) != task_b_count:
        raise RuntimeError(f"Task B created {len(task_b)} records, expected {task_b_count}")

    _write_jsonl(output_dir / "taskA.jsonl", task_a)
    _write_jsonl(output_dir / "taskB.jsonl", task_b)
    combined = [{"task": "A", **record} for record in task_a] + [
        {"task": "B", **record} for record in task_b
    ]
    _write_jsonl(output_dir / "all.jsonl", combined)
    _write_jsonl(output_dir / "evaluation.jsonl", cases)
    report = {
        "pipeline_version": "0.1.0",
        "seed": SEED,
        "mode": "paper",
        "query_backend": "sparql",
        "graph_dir": str(graph_dir.resolve()),
        "user_view": str(user_view.resolve()),
        "outputs": {
            "taskA": str((output_dir / "taskA.jsonl").resolve()),
            "taskB": str((output_dir / "taskB.jsonl").resolve()),
            "all": str((output_dir / "all.jsonl").resolve()),
            "evaluation": str((output_dir / "evaluation.jsonl").resolve()),
        },
        "counts": {
            "taskA": len(task_a),
            "taskB": len(task_b),
            "total": len(combined),
            **{split: sum(case["split"] == split for case in cases) for split in ("train", "validation", "test")},
        },
        "user_sampling": {
            "eligible_with_likes": int(len(users_with_likes)),
            "eligible_with_likes_and_dislikes": int(len(users_with_likes_and_dislikes)),
            "used_pool": (
                "likes_and_dislikes"
                if len(users_with_likes_and_dislikes) >= task_a_count + task_b_count
                else "likes_only_fallback"
            ),
        },
        "taskA": {
            "metrics_retained": [
                "NDCG@3",
                "Recall@3",
                "Nutrition Pass@3",
                "Dislike Violation Rate",
            ],
            **task_a_report,
        },
        "taskB": {
            "suitability_threshold": task_b_threshold,
            "target_form": task_b_target_form,
            "metrics_retained": [
                "NPR",
                "MARE",
                "Ingredient Constraint Satisfaction",
                "Parse Validity Rate",
                "BERTScore",
            ],
            **task_b_report,
        },
        "format": {
            "jsonl": True,
            "compact_one_line_per_pair": True,
            "main_records_omit_template_ids": True,
        },
    }
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
