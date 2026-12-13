# Nutri20K demo

From the repository root, after installing the package:

```sh
python demo/run_demo.py --check
```

The runner builds a graph from [synthetic inputs](inputs.json), verifies
its nodes and edges, executes Tasks A and B, and compares the result with
[the expected output](expected_results.json).

- **Task A** returns recipes 101, 102, and 104. Recipe 105 is excluded because
  it contains peanuts. Recipe 103 exceeds the 448 kcal per-serving bound
  and ranks below the top three.
- **Task B** returns 104 g of chicken breast, 112 g of quinoa, and 104 g of
  spinach. The six recalculated nutrient values are within 5% of their
  targets. The largest relative error is 3.10%.

To keep the synthetic inputs, Parquet graph, validation report, and QA
files for inspection, provide a new work directory:

```sh
python demo/run_demo.py --check --work-dir demo-runs/example
```

The demo uses a minimum co-occurrence count of 1 and a PPMI threshold of
0 for its six-recipe graph. The graph builder defaults to 10 and 2.
