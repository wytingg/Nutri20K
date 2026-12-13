from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import pandas as pd


AGE_BANDS = [(18, 29), (30, 50), (50, 64), (65, 74), (75, 90)]
AGE_WEIGHTS = [0.25, 0.35, 0.25, 0.10, 0.05]
HEALTH_STATES = ["healthy", "diabetes", "hypertension", "hyperlipidemia", "gout"]
MATERNAL_STATES = ["pregnancy_early", "pregnancy_mid", "pregnancy_late", "lactation"]
HEALTH_WEIGHTS = {
    ("young", "male"): [0.65, 0.08, 0.15, 0.10, 0.02],
    ("young", "female"): [0.70, 0.06, 0.12, 0.10, 0.02],
    ("middle", "male"): [0.35, 0.18, 0.30, 0.12, 0.05],
    ("middle", "female"): [0.40, 0.15, 0.28, 0.15, 0.02],
    ("older", "male"): [0.20, 0.22, 0.40, 0.13, 0.05],
    ("older", "female"): [0.25, 0.20, 0.38, 0.15, 0.02],
}


def sample_profile(rng: random.Random) -> tuple[int, str, str]:
    low, high = rng.choices(AGE_BANDS, weights=AGE_WEIGHTS)[0]
    age = rng.randint(low, high)
    sex = rng.choice(("male", "female"))
    if sex == "female" and 20 <= age <= 40:
        states = HEALTH_STATES[:-1] + MATERNAL_STATES
        weights = ([0.70, 0.05, 0.10, 0.05, 0.03, 0.02, 0.02, 0.03] if age < 30 else
                   [0.55, 0.12, 0.18, 0.08, 0.02, 0.015, 0.015, 0.02])
    else:
        band = "older" if age >= 65 else "middle" if age >= 40 else "young"
        states, weights = HEALTH_STATES, HEALTH_WEIGHTS[(band, sex)]
    return age, sex, rng.choices(states, weights=weights)[0]


class ProfileRules:
    def __init__(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Run `nckg ingest rni` first: {path}")
        table = pd.read_parquet(path)
        self.rules = defaultdict(list)
        table["source_row"] = table["source_record_id"].astype(int)
        for row_id, group in table.groupby("source_row", sort=True):
            entry = group.iloc[0]
            self.rules[(entry["sex"], entry["state"])].append((
                entry["age_min_years"], entry["age_max_years"], row_id,
                {(row.nutrient, row.unit): row.value for row in group.itertuples(index=False)},
            ))

    def match(self, age, sex, state) -> tuple[dict, int | None, str | None]:
        if not isinstance(age, (int, float)):
            return {}, None, None
        if state in MATERNAL_STATES:
            age = 30
            sex = "female"
        for candidate_state in dict.fromkeys((state, "healthy")):
            for low, high, row_id, values in self.rules.get((sex, candidate_state), []):
                if pd.notna(low) and low <= age and (pd.isna(high) or age <= high):
                    return values, row_id, candidate_state
        return {}, None, None
