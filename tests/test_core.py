from __future__ import annotations

import json
from pathlib import Path

from nckg.build_benchmark import (
    TASK_A_TEMPLATES,
    TASK_B_TEMPLATES,
    _bound_score,
    _recipe_name,
)
from nckg.sources import load_registry, source_path


def test_each_task_has_seven_question_templates() -> None:
    assert len(TASK_A_TEMPLATES) == 7
    assert len(TASK_B_TEMPLATES) == 7


def test_recipe_name_contains_ingredients() -> None:
    name = _recipe_name(["salmon", "brown rice", "spinach"], "main dish")
    assert "Salmon" in name and "Brown Rice" in name


def test_nutrition_score_penalizes_out_of_bound_values() -> None:
    assert _bound_score(300, None, 400) == 1
    assert _bound_score(440, None, 400) < 1
    assert _bound_score(5, 6, None) < 1


def test_registry_has_no_absolute_default_paths(monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("NCKG_SOURCES_FILE", str(root / "config/sources.json"))
    registry = load_registry(root)
    assert registry["sources"]
    assert all(not Path(item["local_path"]).is_absolute() for item in registry["sources"])


def test_source_environment_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("NCKG_SOURCES_FILE", raising=False)
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    registry = {
        "registry_version": "test",
        "sources": [
            {
                "id": "demo",
                "required": True,
                "access": "local",
                "local_path": "data/raw/demo",
                "env_var": "NCKG_TEST_DEMO",
            }
        ],
    }
    (root / "config" / "sources.json").write_text(json.dumps(registry), encoding="utf-8")
    override = tmp_path / "external" / "demo"
    monkeypatch.setenv("NCKG_TEST_DEMO", str(override))
    assert source_path(root, "demo") == override.resolve()
