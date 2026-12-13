# Nutri20K

Nutri20K implements nutrition-centric graph construction, recipe retrieval
(Task A), and ingredient quantity determination (Task B).

The pipeline links recipe ingredients, nutrition facts, user preferences,
and nutrient targets. It uses the graph to retrieve suitable existing recipes
and construct ingredient quantities for a new recipe. Nutrients are checked
on a per-serving basis using six fields: energy, protein, fat, carbohydrate,
dietary fiber, and sodium.

## Installation

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux,
or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the package:

```sh
python -m pip install -e .
```

## Run the demo

```sh
python demo/run_demo.py --check
```

The demo runs the A/B pipeline on six synthetic recipes and one synthetic
profile. It imports the inputs, builds and validates the graph, generates
both reference answers, and checks their nutrition against the task
constraints. The `--check` option compares the generated answers with the
recorded demo output.

To inspect the intermediate files, pass a new working directory:

```sh
python demo/run_demo.py --check --work-dir demo-runs/example
```

| Path inside the working directory | Contents |
| --- | --- |
| `data/processed/graph/` | Parquet node and edge tables, ingredient alignment, and graph build report |
| `graph_validation.json` | Graph schema and endpoint checks |
| `data/processed/task_users/task_users.parquet` | Profile and constraint fields consumed by the benchmark builder |
| `results/taskA.jsonl` | Retrieval question and ranked recipe answer |
| `results/taskB.jsonl` | Generation question, ingredient weights, and computed nutrition |
| `results/evaluation.jsonl` | Candidate IDs, evaluation targets, and reference status |
| `results/benchmark_report.json` | Construction counts and validation summaries |

[Demo instructions](demo/README.md) · [Demo output](demo/expected_results.json)

### Expected result

Task A returns recipe IDs **101, 102, and 104** in that order. Recipe 105
contains peanuts and is excluded. Recipe 103 exceeds the per-serving
energy bound of 448 kcal and ranks below the top three.

Task B generates **104 g chicken breast, 112 g quinoa, and 104 g spinach**
for one serving. All six nutrients meet the ±5% tolerance when recomputed
from the saved whole-gram quantities. The maximum relative error is **3.10%**.

| Nutrient | Target per serving | Demo result per serving |
| --- | ---: | ---: |
| Energy (kcal) | 320.0 | 329.9 |
| Protein (g) | 40.0 | 40.2 |
| Fat (g) | 6.2 | 6.3 |
| Carbohydrate (g) | 27.5 | 27.6 |
| Dietary fiber (g) | 5.5 | 5.4 |
| Sodium (mg) | 166.5 | 167.0 |

The table rounds displayed values to one decimal place. The evaluator uses
the quantities and nutrient densities when checking tolerance.

## Graph and tasks

1. **Import.** Normalize recipe and review tables, ingredient nutrient
   densities, RNI rules, and profile preferences.
2. **Build.** Construct the five entity types and seven relations listed
   in the [graph schema](config/schema.json). Recipe nutrition is obtained
   by summing ingredient contributions and dividing by the serving count.
3. **Validate.** Check relation types, endpoints, edge values, and
   consistency between whole-recipe and per-serving nutrient values.
4. **Retrieve.** Task A applies preference and exclusion filters in SPARQL,
   samples up to 100 eligible recipe candidates, and ranks by nutrition fit
   and preference fit using weights of 0.7 and 0.3.
5. **Generate.** Task B expands an ingredient subgraph up to two hops from
   a preferred ingredient. It initializes amounts at 50 g, scales them
   to match energy, and iteratively adjusts the ingredient amounts against
   the largest relative nutrient deviation. It recomputes nutrition after
   rounding quantities to whole grams.

Ingredient co-occurrence uses positive pointwise mutual information (PPMI).
The demo uses a minimum co-occurrence count of 1 and a PPMI threshold of 0
for its six-recipe graph. The graph builder defaults are 10 and 2.

## Evaluation

| Task | Metric | Meaning |
| --- | --- | --- |
| A | NDCG@3 | Graded rank agreement with the reference ordering |
| A | Recall@3 | Fraction of reference recipes returned in the top three |
| B | Nutrition Pass Rate | Fraction of outputs within 5% of all six positive point targets |
| B | Mean Absolute Relative Error | Mean per-nutrient relative deviation for outputs with computable nutrition |
| B | Bound Pass Rate | Fraction of bounded-target outputs meeting the specified intervals or one-sided limits |

The evaluator also records parse validity and ingredient-constraint
satisfaction. See [pipeline and metrics](docs/pipeline.md).

## Repository layout

| Path | Contents |
| --- | --- |
| [src/nckg/](src/nckg/) | Source importers, graph construction, edge verification, SPARQL, benchmark construction, and metric computation |
| [config/](config/) | Graph schema, complementarity rules, and external input layout |
| [demo/](demo/) | Synthetic inputs, runnable demonstration, and expected output |
| [tests/](tests/) | Unit and end-to-end tests |
| [docs/](docs/) | [Pipeline and metrics](docs/pipeline.md) |
| [data/](data/) | [Demo input formats](data/README.md) |
| [.github/workflows/](.github/workflows/) | Continuous integration |

Selected entry points:

| Stage | Source |
| --- | --- |
| Recipe, nutrient, and profile import | [Food.com](src/nckg/ingest_foodcom.py), [USDA](src/nckg/ingest_usda.py), [RNI](src/nckg/ingest_rni.py), [users](src/nckg/ingest_users.py) |
| Graph construction and validation | [build_graph.py](src/nckg/build_graph.py), [validate_graph.py](src/nckg/validate_graph.py) |
| SPARQL candidate queries | [graph_queries.py](src/nckg/graph_queries.py) |
| Reference answer construction | [build_benchmark.py](src/nckg/build_benchmark.py) |
| Prediction parsing and scoring | [experiments.py](src/nckg/experiments.py) |

## Test

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
```

If the demo reports that a work directory already exists, choose a fresh path.
Use `python -m pip show nckg` to confirm installation in the active
environment when Python cannot import the package.
