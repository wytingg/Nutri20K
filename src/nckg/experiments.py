from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .build_benchmark import (
    NUTRIENTS, NUTRIENT_LABELS, _build_complement_map, _load_density_tables, _load_recipe_tables,
    _paper_subgraph, _passes_bounds, _stable_int,
)
from .build_graph import normalize_ingredient_name


def read_index(path: Path) -> dict[str, dict]:
    records = {}
    with path.open(encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            record_id = obj.get("id") if isinstance(obj, dict) else None
            if not isinstance(record_id, str) or not record_id or record_id in records:
                raise ValueError(f"{path}:{line_number}: expected a unique nonempty id")
            records[record_id] = obj
    return records


def select_cases(cases: dict[str, dict], split: str, task: str, limit: int | None = None) -> list[dict]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    selected = [case for case in cases.values() if case["split"] == split
                and (task == "all" or case["task"] == task)]
    if not selected:
        raise ValueError(f"No {task} cases in {split} split")
    if limit is not None and task == "all":
        task_a = [row for row in selected if row["task"] == "A"]
        task_b = [row for row in selected if row["task"] == "B"]
        return task_a[:limit] + task_b[:limit]
    return selected[:limit]


def decode_answer(value: Any) -> dict | None:
    if isinstance(value, str):
        lines = value.strip().splitlines()
        if len(lines) >= 3 and lines[0].lower() in {"```", "```json"} and lines[-1] == "```":
            value = "\n".join(lines[1:-1])
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _recipe_id(value: Any) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        try:
            return int(value)
        except ValueError:
            pass
    return None


def score_ranking(case: dict, value: Any, nutrition: dict[int, dict], ingredients: dict[int, set]) -> dict:
    answer = decode_answer(value)
    submitted = answer.get("recipe_ids") if answer else None
    reference = case["reference_ids"]
    grades = {rid: len(reference) - i for i, rid in enumerate(reference)}
    allowed = set(case["candidate_ids"])
    forbidden = set(case["dislikes"])
    seen = set()
    hits = passing = excluded = 0
    dcg = 0.0
    for rank, raw_id in enumerate(submitted[:3] if isinstance(submitted, list) else [], 1):
        rid = _recipe_id(raw_id)
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        excluded += bool(forbidden.intersection(ingredients.get(rid, set())))
        if rid not in allowed:
            continue
        relevance = grades.get(rid, 0)
        if relevance:
            hits += 1
            dcg += (2**relevance - 1) / math.log2(rank + 1)
        if rid in nutrition and _passes_bounds(nutrition[rid], case["bounds"]):
            passing += 1
    ideal = sum((2**grade - 1) / math.log2(rank + 1)
                for rank, grade in enumerate(sorted(grades.values(), reverse=True)[:3], 1))
    return {"NDCG@3": dcg / ideal if ideal else 0.0,
            "Recall@3": hits / len(reference) if reference else 0.0,
            "Nutrition Pass@3": passing / 3, "Dislike Violation Rate": excluded / 3}


def score_generation(case: dict, value: Any, densities: dict[str, dict]) -> dict:
    bounds = case.get("bounds")
    result = {"NPR": None if bounds else 0.0, "MARE": None,
              "Bound Pass Rate": 0.0 if bounds else None, "Ingredient Constraint Satisfaction": 0.0,
              "Parse Validity Rate": 0.0, "nutrition_verifiable": False}
    answer = decode_answer(value)
    if not answer or not isinstance(answer.get("ingredients"), list) or not answer["ingredients"]:
        return result
    servings = answer.get("servings", 1)
    if type(servings) is not int or servings <= 0:
        return result
    amounts = {}
    for ingredient in answer["ingredients"]:
        if not isinstance(ingredient, dict) or not isinstance(ingredient.get("name"), str):
            return result
        name = normalize_ingredient_name(ingredient["name"])
        grams = ingredient.get("amount_g")
        if not name or type(grams) not in {float, int}:
            return result
        try:
            grams = float(grams)
        except OverflowError:
            return result
        if not math.isfinite(grams) or grams <= 0:
            return result
        amounts[name] = amounts.get(name, 0.0) + grams
    result["Parse Validity Rate"] = 1.0
    likes, dislikes = set(case["likes"]), set(case["dislikes"])
    result["Ingredient Constraint Satisfaction"] = float(
        (not likes or bool(likes.intersection(amounts))) and not dislikes.intersection(amounts)
    )
    if not amounts.keys() <= densities.keys() or any(not math.isfinite(g) for g in amounts.values()):
        return result
    target = case["target"]
    if any(not math.isfinite(target[key]) or target[key] <= 0 for key in NUTRIENTS):
        raise ValueError(f"Invalid positive-point target in {case['id']}")
    nutrient_totals = {key: sum((grams / 100 / servings) * densities[name][key]
                                for name, grams in amounts.items()) for key in NUTRIENTS}
    if any(not math.isfinite(total) for total in nutrient_totals.values()):
        return result
    if bounds:
        result.update({"Bound Pass Rate": float(_passes_bounds(nutrient_totals, bounds)),
                       "nutrition_verifiable": True})
        return result
    deviations = [abs(nutrient_totals[key] - target[key]) / target[key] for key in NUTRIENTS]
    if any(not math.isfinite(value) for value in deviations):
        return result
    result.update(NPR=float(max(deviations) <= 0.05 + 1e-9),
                  MARE=sum(value / len(deviations) for value in deviations),
                  nutrition_verifiable=True)
    return result


def _recipe_text(answer: dict) -> str:
    if isinstance(answer.get("reference_text"), str):
        return answer["reference_text"]
    if isinstance(answer.get("text"), str):
        return answer["text"]
    names = [f"{item['name']} {item['amount_g']} g" for item in answer["ingredients"]]
    return " ".join([str(answer.get("recipe", "")), *names]).strip()


def evaluate_cases(
    selected: list[dict], predictions: dict[str, dict], nutrition: dict, ingredients: dict,
    densities: dict, bertscore_model: str | None = None,
    bertscore_num_layers: int | None = None, case_metrics: list[dict] | None = None,
) -> dict:
    rows: dict[str, list[tuple[dict, dict]]] = {"A": [], "B": []}
    bert_pairs = []
    details = {}
    for case in selected:
        prediction = predictions.get(case["id"], {})
        answer = prediction.get("prediction")
        if case["task"] == "A":
            scores = score_ranking(case, answer, nutrition, ingredients)
        else:
            scores = score_generation(case, answer, densities)
            if bertscore_model and scores["Parse Validity Rate"] and case.get("reference"):
                bert_pairs.append((case["id"], _recipe_text(decode_answer(answer)),
                                   _recipe_text(case["reference"])))
        rows[case["task"]].append((case, scores))
        if case_metrics is not None:
            row = {"id": case["id"], "task": case["task"], "calibrated": case["calibrated"],
                   "prediction_missing": case["id"] not in predictions,
                   "reference_status": case.get("reference_status", "valid"), **scores}
            details[case["id"]] = row
            case_metrics.append(row)

    report = {}
    for task, task_rows in rows.items():
        if not task_rows:
            continue
        for group, group_rows in (("all", task_rows),
                                  ("direct_target", [x for x in task_rows if not x[0]["calibrated"]])):
            count = len(group_rows)
            scores = [score for _, score in group_rows]
            metrics = {}
            for name in task_rows[0][1]:
                values = [float(score[name]) for score in scores if score[name] is not None]
                metrics[name] = sum(values) / len(values) if values else None
            report.setdefault(task, {})[group] = {"n": count,
                "missing_predictions": sum(case["id"] not in predictions for case, _ in group_rows),
                "calibrated_n": sum(case["calibrated"] for case, _ in group_rows), "metrics": metrics}
            if task == "B":
                report[task][group]["MARE_n"] = sum(s["MARE"] is not None for s in scores)
                report[task][group]["missing_reference_n"] = sum(not c.get("reference") for c, _ in group_rows)
    if bert_pairs:
        from bert_score import score

        ids, candidates, references = zip(*bert_pairs)
        options = {"model_type": bertscore_model, "verbose": False}
        if bertscore_num_layers is not None:
            options["num_layers"] = bertscore_num_layers
        _, _, f1 = score(list(candidates), list(references), **options)
        report["B"]["BERTScore"] = {
            "F1": float(f1.mean()), "n": len(bert_pairs), "model": bertscore_model,
            "num_layers": bertscore_num_layers,
        }
        if case_metrics is not None:
            for record_id, value in zip(ids, f1.tolist(), strict=True):
                details[record_id]["BERTScore F1"] = value
    return report


def chat_completion(endpoint: str, model: str, timeout: float) -> Callable[[list[dict], int, int], str]:
    address = urlsplit(endpoint)
    if address.username or address.password or not address.hostname or (
        address.scheme != "https" and not (
            address.scheme == "http" and address.hostname in {"localhost", "127.0.0.1", "::1"}
        )
    ):
        raise ValueError("Use an HTTPS endpoint or an HTTP localhost endpoint")
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("NCKG_MODEL_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"

    def complete(messages: list[dict], max_tokens: int, seed: int) -> str:
        request = Request(endpoint, headers=headers, data=json.dumps(dict(
            model=model, messages=messages, temperature=0, max_tokens=max_tokens, seed=seed,
        )).encode("utf-8"))
        try:
            with urlopen(request, timeout=timeout) as response:
                answer = json.load(response)["choices"][0]["message"]["content"]
        except HTTPError as exc:
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}") from exc
        except (URLError, TimeoutError, ValueError, IndexError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Model endpoint request failed: {type(exc).__name__}") from exc
        if not isinstance(answer, str):
            raise RuntimeError("Model endpoint response lacks text content")
        return answer

    return complete


def run_predictions(
    selected: list[dict], training: list[dict], setting: str, details: Callable[[dict, bool], str],
    complete: Callable[[list[dict], int, int], str], max_tokens: int, seed: int,
) -> list[dict]:
    results = []
    pools = {task: [r for r in training if r["task"] == task and r["split"] == "train"
                    and not r["calibrated"] and (task == "A" or (
                        r.get("reference") and r.get("reference_satisfies_constraints", True)
                    ))] for task in ("A", "B")}
    for case in selected:
        task = case["task"]
        system = ('Return JSON only. For Task A use {"recipe_ids":[id1,id2,id3]} with IDs from '
                  'the candidate list.' if task == "A" else
                  'Return JSON only with recipe, servings, and ingredients. Each ingredient '
                  'must give a name and a positive integer amount_g. Use one serving unless specified.')
        messages = [{"role": "system", "content": system}]
        if setting == "icl":
            if case["split"] == "train":
                raise ValueError("ICL experiment targets must be in validation or test")
            pool = [demo for demo in pools[task] if demo["question"] != case["question"]]
            if len(pool) < 2:
                raise ValueError(f"ICL requires two eligible training examples for task {task}")
            for demo in random.Random(_stable_int(seed, case["id"])).sample(pool, 2):
                answer = {"recipe_ids": demo["reference_ids"]} if task == "A" else demo["reference"]
                messages.extend([{"role": "user", "content": details(demo, False)},
                                 {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}])
        messages.append({"role": "user", "content": details(case, setting == "nckg")})
        results.append({"id": case["id"], "prediction": complete(messages, max_tokens, seed)})
    return results


def graph_details(project_root: Path, graph_dir: Path):
    names, _, ingredient_sets, nutrition = _load_recipe_tables(graph_dir)
    density, tags, cooccurs, _ = _load_density_tables(project_root, graph_dir)
    complements = _build_complement_map(graph_dir, density)

    def details(case: dict, include_graph: bool) -> str:
        chunks = [case["question"]]
        if case["task"] == "A":
            candidates = [{"id": rid, "name": names.get(rid, f"recipe {rid}"),
                           "ingredients": sorted(ingredient_sets.get(rid, []))}
                          for rid in case["candidate_ids"]]
            chunks.append("Candidate recipes: " + json.dumps(candidates, ensure_ascii=False))
            if include_graph:
                facts = [
                    [f"recipe:{rid}", "hasIngredient", f"ingredient:{name}"]
                    for rid in case["candidate_ids"] for name in sorted(ingredient_sets.get(rid, []))
                ]
                facts.extend([
                    f"recipe:{rid}", "hasNutrient", key, value, NUTRIENT_LABELS[key][1], "per_serving",
                ] for rid in case["candidate_ids"] for key, value in nutrition.get(rid, {}).items())
                chunks.append("Graph statements: " + json.dumps(facts, ensure_ascii=False))
        elif include_graph:
            neighbors = _paper_subgraph(case["likes"], case["dislikes"], density, complements, cooccurs)
            facts = {name: density[name] for name in neighbors}
            chunks.append("Graph ingredient nutrient values per 100 g: " + json.dumps(facts))
            selected = set(neighbors)
            relations = []
            for name in neighbors:
                relations.extend([name, "complements", other] for other in complements.get(name, []) if other in selected)
                relations.extend([name, "cooccursWith", other] for other, _ in cooccurs.get(name, []) if other in selected)
            for nutrient, tagged in sorted(tags.items()):
                relations.extend([name, "hasNutriTag", f"high_{nutrient}"] for name in tagged if name in selected)
            chunks.append("Graph statements: " + json.dumps(relations, ensure_ascii=False))
        return "\n".join(chunks)

    return details, nutrition, ingredient_sets, density
