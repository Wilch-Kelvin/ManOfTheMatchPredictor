"""Tests for team-name cleaning, the structure checks and the built CSV itself."""

import pandas as pd
import pytest

from pipeline.build_dataset import DATASET_PATH, LABEL, clean_team_name
from pipeline.team_stats import STAT_COLUMNS
from pipeline.validate import structural_problems


@pytest.mark.parametrize(
    "raw, clean",
    [("Spain Women's", "Spain"), ("Cameroon W", "Cameroon"), ("WNT Finland", "Finland"),
     ("Korea Republic", "South Korea"), ("Wales", "Wales")],
)
def test_clean_team_name(raw, clean):
    assert clean_team_name(raw) == clean


def tiny_match(label_a=1, label_b=0):
    base = {column: 1.0 for column in STAT_COLUMNS}
    rows = []
    for team, opponent, label in (("A", "B", label_a), ("B", "A", label_b)):
        row = {"match_id": "T-001", "team": team, "opponent": opponent, LABEL: label,
               "team_score": 1.0, **base}
        row.update({f"opp_{c}": 1.0 for c in STAT_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows)


def test_structural_checks_pass_on_a_valid_match():
    assert structural_problems(tiny_match()) == []


def test_structural_checks_catch_two_award_teams():
    assert "some matches do not have exactly one award team" in structural_problems(tiny_match(1, 1))


@pytest.mark.skipif(not DATASET_PATH.exists(), reason="run `python -m pipeline.build_dataset` first")
def test_built_dataset_is_valid_and_complete():
    frame = pd.read_csv(DATASET_PATH)
    assert structural_problems(frame) == []
    assert frame["match_id"].nunique() == 492
    assert frame[LABEL].sum() == 492
