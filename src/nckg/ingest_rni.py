from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from .sources import source_path


CORE_COLUMNS = {
    "energy": ("energy", "kcal"),
    "protein": ("protein", "g"),
    "fiber": ("fiber", "g"),
    "fat": ("fat", "g"),
    "carbohydrate": ("carbohydrate", "g"),
    "Sodium": ("sodium", "mg"),
}
RULE_FIELDS = [
    "rule_id", "age_group_raw", "age_min_years", "age_max_years", "age_rule", "sex",
    "state", "state_kind", "nutrient", "value", "unit", "target_basis", "limit_type",
    "source_id", "source_record_id", "source_field", "citation_status", "pipeline_version",
]

SEX_MAP = {"男": "male", "女": "female"}
STATE_MAP = {
    "健康": ("healthy", "health_status"),
    "糖尿病": ("diabetes", "health_status"),
    "痛风": ("gout", "health_status"),
    "高血压": ("hypertension", "health_status"),
    "高血脂": ("hyperlipidemia", "health_status"),
    "孕早期": ("pregnancy_early", "physiological_state"),
    "孕中期": ("pregnancy_mid", "physiological_state"),
    "孕晚期": ("pregnancy_late", "physiological_state"),
    "哺乳期": ("lactation", "physiological_state"),
}


def parse_age_group(value: object) -> tuple[float | None, float | None, str]:
    raw = str(value).strip().replace("～", "~")
    numbers = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", raw)]
    if "~" in raw and len(numbers) >= 2:
        return numbers[0], numbers[1], "closed_range"
    if raw.endswith("-") or raw.endswith("~"):
        return (numbers[0] if numbers else None), None, "lower_bounded"
    if len(numbers) == 1:
        return numbers[0], numbers[0], "exact_age"
    return None, None, "unparsed"


def ingest_rni(project_root: Path, output_dir: Path) -> dict:
    workbook_path = source_path(project_root, "rni_internal_workbook")
    if not workbook_path.exists():
        raise FileNotFoundError(workbook_path)

    raw = pd.read_excel(workbook_path, sheet_name="Sheet1", header=None)
    if len(raw) < 2:
        raise ValueError("RNI workbook must contain header and unit rows")
    headers = raw.iloc[0].tolist()
    units = raw.iloc[1].tolist()
    data = raw.iloc[2:].copy()
    data.columns = headers
    data = data.reset_index(drop=True)
    missing = {"年龄组", "性别", "生理状态", *CORE_COLUMNS} - set(headers)
    if missing:
        raise ValueError(f"Missing RNI workbook columns: {sorted(missing)}")

    records = []
    quality_issues = []
    for row_index, row in data.iterrows():
        source_row = row_index + 3
        age_min, age_max, age_rule = parse_age_group(row["年龄组"])
        raw_sex = str(row["性别"]).strip()
        raw_state = str(row["生理状态"]).strip()
        sex = SEX_MAP.get(raw_sex)
        state_info = STATE_MAP.get(raw_state)
        if sex is None:
            quality_issues.append(
                {"source_row": source_row, "issue": "unknown_sex", "value": raw_sex}
            )
        if state_info is None:
            quality_issues.append(
                {
                    "source_row": source_row,
                    "issue": "unknown_state",
                    "value": raw_state,
                }
            )
            state, state_kind = raw_state, "unknown"
        else:
            state, state_kind = state_info
        if age_rule == "unparsed":
            quality_issues.append(
                {
                    "source_row": source_row,
                    "issue": "unparsed_age_group",
                    "value": str(row["年龄组"]),
                }
            )

        for source_column, (nutrient, expected_unit) in CORE_COLUMNS.items():
            raw_value = row.get(source_column)
            value = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
            if not math.isfinite(value) or value <= 0:
                quality_issues.append(
                    {
                        "source_row": source_row,
                        "issue": "missing_or_non_numeric_target",
                        "value": str(raw_value),
                        "nutrient": nutrient,
                    }
                )
                continue
            source_col_index = headers.index(source_column)
            source_unit = str(units[source_col_index]).strip()
            if source_unit.lower() != expected_unit.lower():
                quality_issues.append(
                    {
                        "source_row": source_row,
                        "issue": "unexpected_unit",
                        "value": source_unit,
                        "nutrient": nutrient,
                    }
                )
                continue
            records.append(
                {
                    "rule_id": f"rni:{source_row}:{nutrient}",
                    "age_group_raw": str(row["年龄组"]).strip(),
                    "age_min_years": age_min,
                    "age_max_years": age_max,
                    "age_rule": age_rule,
                    "sex": sex,
                    "state": state,
                    "state_kind": state_kind,
                    "nutrient": nutrient,
                    "value": float(value),
                    "unit": expected_unit,
                    "target_basis": "daily",
                    "limit_type": "unspecified",
                    "source_id": "rni_internal_workbook",
                    "source_record_id": str(source_row),
                    "source_field": source_column,
                    "citation_status": "needs_source_review",
                    "pipeline_version": "0.1.0",
                }
            )

    rules = pd.DataFrame.from_records(records, columns=RULE_FIELDS)
    issues = pd.DataFrame(quality_issues)
    output_dir.mkdir(parents=True, exist_ok=True)
    rules.to_parquet(output_dir / "rni_core_rules.parquet", index=False)
    rules.to_csv(output_dir / "rni_core_rules.csv", index=False, encoding="utf-8")
    issues.to_csv(output_dir / "rni_quality_issues.csv", index=False, encoding="utf-8")

    overlaps = []
    distinct_groups = (
        rules[
            [
                "age_group_raw",
                "age_min_years",
                "age_max_years",
                "sex",
                "state",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    for (sex, state), group in distinct_groups.groupby(["sex", "state"]):
        bounded = group.dropna(subset=["age_min_years", "age_max_years"]).sort_values(
            "age_min_years"
        )
        previous = None
        for current in bounded.itertuples(index=False):
            if previous is not None and current.age_min_years <= previous.age_max_years:
                if current.age_group_raw != previous.age_group_raw:
                    overlaps.append(
                        {
                            "sex": sex,
                            "state": state,
                            "left": previous.age_group_raw,
                            "right": current.age_group_raw,
                        }
                    )
            previous = current

    report = {
        "pipeline_version": "0.1.0",
        "source_rows": int(len(data)),
        "core_rule_count": int(len(rules)),
        "quality_issue_count": int(len(issues)),
        "citation_review_required": int(
            (rules["citation_status"] == "needs_source_review").sum()
        ),
        "age_overlap_count": len(overlaps),
        "age_overlaps": overlaps,
        "states": sorted(rules["state"].dropna().unique().tolist()),
    }
    (output_dir / "rni_ingest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
