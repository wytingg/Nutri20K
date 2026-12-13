from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

from .audit_users import audit_user_profiles
from .audit_graph_readiness import audit_graph_readiness
from .build_graph import build_graph
from .build_benchmark import TASK_A_COUNT, TASK_B_COUNT, build_benchmark
from .ingest_foodcom import ingest_foodcom
from .ingest_rni import ingest_rni
from .ingest_usda import ingest_usda
from .ingest_users import ingest_users
from .experiments import chat_completion, evaluate_cases, graph_details, read_index, run_predictions, select_cases
from .prepare_task_users import prepare_task_users
from .sources import inspect_sources, write_inventory
from .validate_graph import validate_graph


def project_root() -> Path:
    configured = os.environ.get("NCKG_PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "config" / "sources.json").exists():
        return cwd
    return Path(__file__).resolve().parents[2]


def format_size(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def doctor_command(_args: argparse.Namespace) -> int:
    root = project_root()
    statuses = inspect_sources(root, with_hashes=False)
    required = [status for status in statuses if status.required]
    missing = [status.source_id for status in required if not status.exists]
    packages = {}
    for name in ("nckg", "numpy", "openpyxl", "pandas", "pyarrow", "pyoxigraph"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    python_supported = sys.version_info >= (3, 11)
    packages_installed = all(version != "not-installed" for version in packages.values())
    print("NCKG environment check")
    print(f"Project root: {root}")
    print(
        f"Python: {sys.version.split()[0]} "
        f"({'supported' if python_supported else 'unsupported; require >=3.11'})"
    )
    print("Packages: " + ", ".join(f"{name}={version}" for name, version in packages.items()))
    print(f"Code installation: {'OK' if python_supported and packages_installed else 'NOT READY'}")
    if missing:
        print("Full-data pipeline: NOT READY")
        print("Unavailable required sources: " + ", ".join(missing))
        print("This is expected for a code-only clone; see data/README.md.")
    else:
        print("Full-data pipeline: READY")
    return 0 if python_supported and packages_installed else 3


def sources_verify(args: argparse.Namespace) -> int:
    statuses = inspect_sources(project_root(), with_hashes=args.hash)
    print(f"{'SOURCE':34} {'REQ':3} {'STATUS':8} {'SIZE':>11}  PATH")
    print("-" * 110)
    missing_required = 0
    for status in statuses:
        state = "present" if status.exists else "invalid" if status.issues else "missing"
        if status.required and not status.exists:
            missing_required += 1
        print(
            f"{status.source_id:34} "
            f"{('yes' if status.required else 'no'):3} "
            f"{state:8} {format_size(status.size_bytes):>11}  {status.path}"
        )
        if status.sha256:
            print(f"{'':60}sha256={status.sha256}")
        for label, file_hash in status.file_hashes.items():
            print(f"{'':60}{label} sha256={file_hash}")
        for issue in status.issues:
            print(f"{'':60}{issue}")
    print()
    print(
        f"Summary: {len(statuses) - sum(not s.exists for s in statuses)}/"
        f"{len(statuses)} sources present; "
        f"{missing_required} required sources unavailable."
    )
    return 2 if missing_required else 0


def sources_manifest(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    write_inventory(project_root(), output, with_hashes=not args.no_hash)
    print(f"Wrote source inventory: {output}")
    return 0


def ingest_usda_command(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    report = ingest_usda(
        project_root(), output, project_root() / args.archived_catalog if args.archived_catalog else None,
        project_root() / args.supporting_source if args.supporting_source else None,
    )
    print(f"Wrote canonical USDA tables: {output}")
    print(
        f"Foods={report['food_count']:,}; "
        f"core facts={report['core_nutrient_fact_count']:,}; "
        f"all six nutrients={report['foods_with_all_six']:,}."
    )
    return 0


def ingest_rni_command(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    report = ingest_rni(project_root(), output)
    print(f"Wrote canonical RNI rules: {output}")
    print(
        f"Source rows={report['source_rows']:,}; "
        f"core rules={report['core_rule_count']:,}; "
        f"quality issues={report['quality_issue_count']:,}; "
        f"citation review required={report['citation_review_required']:,}."
    )
    return 0


def ingest_foodcom_command(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    report = ingest_foodcom(project_root(), output)
    print(f"Wrote canonical Food.com tables: {output}")
    print(
        f"Recipes={report['recipe_count']:,}; "
        f"reviews={report['review_count']:,}; "
        f"users={report['unique_user_id_count']:,}; "
        f"recipe nutrients={report['recipe_nutrient_fact_count']:,}."
    )
    return 0


def ingest_users_command(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    report = ingest_users(project_root(), output, args.target_source, args.resample_demographics)
    print(f"Wrote canonical user/profile tables: {output}")
    print(
        f"Food.com users={report['foodcom_user_count']:,}; "
        f"legacy profiles={report['legacy_profile_count']:,}; "
        f"missing profiles={report['users_missing_legacy_profile']:,}; "
        f"numeric targets={report['numeric_has_target_edge_count']:,}."
    )
    return 0


def build_graph_command(args: argparse.Namespace) -> int:
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root() / output
    report = build_graph(
        project_root(),
        output,
        min_cooccurrence_count=args.min_cooccurrence_count,
        ppmi_threshold=args.ppmi_threshold,
        max_complement_ingredients_per_tag=args.max_complement_ingredients_per_tag,
        recipe_quality_filter=args.recipe_quality_filter,
        require_complete_user_targets=args.require_complete_user_targets,
        tag_quantile=args.tag_quantile,
        recipe_nutrition=args.recipe_nutrition,
        recipe_grams=project_root() / args.recipe_grams if args.recipe_grams else None,
        archived_recipe_grams=project_root() / args.archived_recipe_grams if args.archived_recipe_grams else None,
        allow_archive_defaults=args.allow_archive_defaults,
    )
    print(f"Wrote NCKG graph tables: {output}")
    print(
        f"Nodes={report['total_nodes']:,}; "
        f"edges={report['total_edges']:,}; "
        f"ingredients={report['node_counts']['Ingredient']:,}; "
        f"cooccursWith={report['edge_counts']['cooccursWith']:,}; "
        f"complements={report['edge_counts']['complements']:,}."
    )
    return 0


def build_benchmark_command(args: argparse.Namespace) -> int:
    graph_dir = Path(args.graph)
    user_view = Path(args.users)
    output_dir = Path(args.output)
    if not graph_dir.is_absolute():
        graph_dir = project_root() / graph_dir
    if not user_view.is_absolute():
        user_view = project_root() / user_view
    if not output_dir.is_absolute():
        output_dir = project_root() / output_dir
    report = build_benchmark(
        project_root(),
        graph_dir,
        user_view,
        output_dir,
        task_a_count=args.task_a_count,
        task_b_count=args.task_b_count,
        max_candidates=args.max_candidates,
        task_b_threshold=args.task_b_suitability_threshold,
        task_b_target_form=args.task_b_target_form,
    )
    print(f"Wrote benchmark QA pairs: {output_dir}")
    print(
        f"TaskA={report['counts']['taskA']:,}; "
        f"TaskB={report['counts']['taskB']:,}; "
        f"total={report['counts']['total']:,}; "
        f"train={report['counts']['train']:,}; "
        f"TaskA w={report['taskA']['w']:.2f}."
    )
    return 0


def validate_graph_command(args: argparse.Namespace) -> int:
    input_dir = Path(args.input)
    output_path = Path(args.output)
    if not input_dir.is_absolute():
        input_dir = project_root() / input_dir
    if not output_path.is_absolute():
        output_path = project_root() / output_path
    report = validate_graph(input_dir, output_path, deep=args.deep,
                            require_manuscript_scale=args.require_manuscript_scale)
    print(f"Wrote graph validation report: {output_path}")
    print(
        f"Passed={report['passed']}; "
        f"checks={report['check_count']}; "
        f"failed={len(report['failed_checks'])}."
    )
    return 0 if report["passed"] else 3


def prepare_task_users_command(args: argparse.Namespace) -> int:
    graph_dir = Path(args.graph)
    output_dir = Path(args.output)
    if not graph_dir.is_absolute():
        graph_dir = project_root() / graph_dir
    if not output_dir.is_absolute():
        output_dir = project_root() / output_dir
    report = prepare_task_users(
        graph_dir,
        output_dir,
        max_likes=args.max_likes,
        max_dislikes=args.max_dislikes,
    )
    print(f"Wrote task-ready user profiles: {output_dir}")
    print(
        f"Users={report['user_count']:,}; "
        f"without preferences={report['users_without_preferences']:,} "
        f"({report['pct_without_preferences']:.2%}); "
        f"conflicts removed={report['conflicting_user_ingredient_pairs_removed']:,}."
    )
    return 0


def audit_users_command(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_absolute():
        input_path = project_root() / input_path
    if not output_path.is_absolute():
        output_path = project_root() / output_path
    report = audit_user_profiles(input_path, output_path)
    print(f"Wrote user-profile audit: {output_path}")
    print(
        f"Lines={report['line_count']:,}; "
        f"valid JSON={report['valid_json_count']:,}; "
        f"unique users={report['unique_user_id_count']:,}; "
        f"difference from paper={report['difference_from_paper_claim']:,}."
    )
    return 0


def audit_graph_readiness_command(args: argparse.Namespace) -> int:
    input_dir = Path(args.input)
    output_path = Path(args.output)
    if not input_dir.is_absolute():
        input_dir = project_root() / input_dir
    if not output_path.is_absolute():
        output_path = project_root() / output_path
    report = audit_graph_readiness(input_dir, output_path)
    print(f"Wrote graph readiness audit: {output_path}")
    print(
        f"Risks={len(report['risk_register'])}; "
        f"tagged ingredients={report['ingredient_coverage']['tagged_ingredient_count']:,}; "
        f"tagged recipe-edge coverage={report['ingredient_coverage']['recipe_edge_coverage_tagged']:.3f}."
    )
    return 0


def _experiment_path(value: str) -> Path:
    return project_root() / Path(value)


def experiment_command(args: argparse.Namespace) -> int:
    cases = read_index(_experiment_path(args.cases))
    selected = select_cases(cases, args.split, args.task, args.limit)
    output = _experiment_path(args.output)
    output_cases = getattr(args, "per_case_output", None)
    per_case_path = _experiment_path(output_cases) if output_cases else None
    paths = [output.resolve()]
    paths.extend(_experiment_path(getattr(args, key)).resolve()
                 for key in ("cases", "predictions") if hasattr(args, key))
    if per_case_path is not None:
        paths.append(per_case_path.resolve())
    if len(paths) != len(set(paths)):
        raise ValueError("Experiment input and output paths must be distinct")
    details, nutrition, ingredients, densities = graph_details(project_root(), _experiment_path(args.graph))
    if args.experiment_command == "predict":
        if args.max_tokens < 1 or args.timeout <= 0:
            raise ValueError("max-tokens and timeout must be positive")
        complete = chat_completion(args.endpoint, args.model, args.timeout)
        predictions = run_predictions(selected, list(cases.values()), args.setting, details,
                                      complete, args.max_tokens, args.seed)
        metadata = {"model": args.model, "setting": args.setting, "seed": args.seed,
                    "max_tokens": args.max_tokens}
        content = "".join(json.dumps({**row, **metadata}, ensure_ascii=False) + "\n" for row in predictions)
    else:
        predictions = read_index(_experiment_path(args.predictions))
        if extra := predictions.keys() - cases.keys():
            raise ValueError(f"Prediction IDs absent from benchmark: {len(extra)}")
        metadata_keys = ("model", "setting", "seed", "max_tokens")
        metadata_values = {tuple(row.get(k) for k in metadata_keys) for row in predictions.values()}
        if len(metadata_values) > 1:
            raise ValueError("Evaluate one model and prompt configuration per prediction file")
        if args.bertscore_num_layers is not None and (
            not args.bertscore_model or args.bertscore_num_layers < 0
        ):
            raise ValueError("BERTScore layer count requires a model and must be nonnegative")
        case_metrics = [] if per_case_path is not None else None
        report = evaluate_cases(
            selected, predictions, nutrition, ingredients, densities, args.bertscore_model,
            args.bertscore_num_layers, case_metrics,
        )
        content = json.dumps({"split": args.split, "task": args.task,
                              "run": dict(zip(metadata_keys, next(iter(metadata_values), ()))),
                              "results": report}, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if per_case_path is not None:
            per_case_content = "".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in case_metrics
            )
            per_case_path.parent.mkdir(parents=True, exist_ok=True)
            per_case_path.write_text(per_case_content, encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")
    print(f"Experiment {args.experiment_command}: {len(selected)} cases -> {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nckg")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the installation and data availability.")
    doctor.set_defaults(handler=doctor_command)
    sources = commands.add_parser("sources")
    source_commands = sources.add_subparsers(dest="source_command", required=True)

    verify = source_commands.add_parser("verify")
    verify.add_argument("--hash", action="store_true")
    verify.set_defaults(handler=sources_verify)

    manifest = source_commands.add_parser("manifest")
    manifest.add_argument("--output", required=True)
    manifest.add_argument("--no-hash", action="store_true")
    manifest.set_defaults(handler=sources_manifest)

    ingest = commands.add_parser("ingest")
    ingest_commands = ingest.add_subparsers(dest="ingest_command", required=True)
    usda = ingest_commands.add_parser("usda")
    usda.add_argument("--output", default="data/processed/usda")
    usda.add_argument("--archived-catalog", help="Directory containing the historical USDA/FNDDS catalog")
    usda.add_argument("--supporting-source", help="Directory containing the historical USDA food and nutrient CSV files")
    usda.set_defaults(handler=ingest_usda_command)
    rni = ingest_commands.add_parser("rni")
    rni.add_argument("--output", default="data/processed/rni")
    rni.set_defaults(handler=ingest_rni_command)
    foodcom = ingest_commands.add_parser("foodcom")
    foodcom.add_argument("--output", default="data/processed/foodcom")
    foodcom.set_defaults(handler=ingest_foodcom_command)
    users = ingest_commands.add_parser("users")
    users.add_argument("--output", default="data/processed/users")
    users.add_argument("--target-source", choices=["workbook", "archived"], default="workbook")
    users.add_argument("--resample-demographics", action="store_true")
    users.set_defaults(handler=ingest_users_command)

    build = commands.add_parser("build")
    build_commands = build.add_subparsers(dest="build_command", required=True)
    graph = build_commands.add_parser("graph")
    graph.add_argument("--output", default="data/processed/graph")
    graph.add_argument("--min-cooccurrence-count", type=int, default=10)
    graph.add_argument("--ppmi-threshold", type=float, default=2.0)
    graph.add_argument("--max-complement-ingredients-per-tag", type=int, default=100)
    graph.add_argument("--recipe-quality-filter", action="store_true")
    graph.add_argument("--require-complete-user-targets", action="store_true")
    graph.add_argument("--tag-quantile", type=float, default=0.75)
    graph.add_argument("--recipe-nutrition", choices=["ingredient-sum", "source-reported"], default="ingredient-sum")
    graph.add_argument("--recipe-grams", help="CSV or Parquet with recipe_id, position, ingredient_id, grams")
    graph.add_argument("--archived-recipe-grams", help="Legacy ingredients_with_grams.parquet")
    graph.add_argument("--allow-archive-defaults", action="store_true", help="Include marked legacy default masses")
    graph.set_defaults(handler=build_graph_command)
    benchmark = build_commands.add_parser("benchmark")
    benchmark.add_argument("--graph", default="data/processed/graph")
    benchmark.add_argument("--users", default="data/processed/benchmark/task_users.parquet")
    benchmark.add_argument("--output", default="data/processed/benchmark/qa_v0_1_0")
    benchmark.add_argument("--task-a-count", type=int, default=TASK_A_COUNT)
    benchmark.add_argument("--task-b-count", type=int, default=TASK_B_COUNT)
    benchmark.add_argument("--max-candidates", type=int, default=100)
    benchmark.add_argument("--task-b-suitability-threshold", type=float)
    benchmark.add_argument("--task-b-target-form", choices=["point", "bounds"], default="point")
    benchmark.set_defaults(handler=build_benchmark_command)

    validate = commands.add_parser("validate")
    validate_commands = validate.add_subparsers(
        dest="validate_command", required=True
    )
    validate_graph_parser = validate_commands.add_parser("graph")
    validate_graph_parser.add_argument("--input", default="data/processed/graph")
    validate_graph_parser.add_argument(
        "--output", default="artifacts/graph_validation_report.json"
    )
    validate_graph_parser.add_argument("--deep", action="store_true")
    validate_graph_parser.add_argument("--require-manuscript-scale", action="store_true")
    validate_graph_parser.set_defaults(handler=validate_graph_command)

    prepare = commands.add_parser("prepare")
    prepare_commands = prepare.add_subparsers(dest="prepare_command", required=True)
    task_users = prepare_commands.add_parser("task-users")
    task_users.add_argument("--graph", default="data/processed/graph")
    task_users.add_argument("--output", default="data/processed/benchmark")
    task_users.add_argument("--max-likes", type=int, default=2)
    task_users.add_argument("--max-dislikes", type=int, default=1)
    task_users.set_defaults(handler=prepare_task_users_command)

    audit = commands.add_parser("audit")
    audit_commands = audit.add_subparsers(dest="audit_command", required=True)
    users = audit_commands.add_parser("users")
    users.add_argument("--input", default="data/private/user_profiles.jsonl")
    users.add_argument("--output", default="artifacts/user_profile_audit.json")
    users.set_defaults(handler=audit_users_command)
    graph_readiness = audit_commands.add_parser("graph-readiness")
    graph_readiness.add_argument("--input", default="data/processed/graph")
    graph_readiness.add_argument(
        "--output", default="artifacts/graph_readiness_audit.json"
    )
    graph_readiness.set_defaults(handler=audit_graph_readiness_command)

    experiment = commands.add_parser("experiment", help="Run inference or score Task A/B predictions.")
    experiment_commands = experiment.add_subparsers(dest="experiment_command", required=True)
    predict = experiment_commands.add_parser("predict")
    evaluate = experiment_commands.add_parser("evaluate")
    for command in (predict, evaluate):
        command.add_argument("--cases", required=True, help="Benchmark evaluation.jsonl")
        command.add_argument("--graph", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--split", choices=["train", "validation", "test"], default="test")
        command.add_argument("--task", choices=["A", "B", "all"], default="all")
        command.add_argument("--limit", type=int, help="Maximum selected cases per task")
        command.set_defaults(handler=experiment_command)
    predict.add_argument("--setting", choices=["zero-shot", "icl", "nckg"], required=True)
    predict.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    predict.add_argument("--model", required=True)
    predict.add_argument("--max-tokens", type=int, default=1024)
    predict.add_argument("--seed", type=int, default=42)
    predict.add_argument("--timeout", type=float, default=180)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--bertscore-model", help="Optional model path or ID for BERTScore F1")
    evaluate.add_argument("--bertscore-num-layers", type=int, help="Layer count for a custom checkpoint")
    evaluate.add_argument("--per-case-output", help="Optional JSONL scores for analysis")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sys.exit(args.handler(args))


if __name__ == "__main__":
    main()
