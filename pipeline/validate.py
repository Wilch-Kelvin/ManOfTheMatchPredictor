"""Check the combined dataset and compare it with the original 2018/2022 file.

Run from the project folder after building:

    python -m pipeline.validate

It stops with an error if a structural rule is broken (the same rules the
notebook asserts), then writes data/validation_report.md with:
- how often the new labels agree with the original labels, and every
  disagreement, so each one can be checked by hand;
- how closely the StatsBomb statistics track FIFA's published statistics.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

from .build_dataset import DATA_DIR, DATASET_PATH, LABEL
from .team_stats import STAT_COLUMNS

ORIGINAL_PATH = Path(__file__).resolve().parent.parent / "world_cup_team_statistics.csv"
REPORT_PATH = DATA_DIR / "validation_report.md"

# New column -> column in the original FIFA-based file.
FIFA_EQUIVALENTS: List[Tuple[str, str]] = [
    ("goals", "Goal Scored"),
    ("possession_pct", "Ball Possession %"),
    ("attempts", "Attempts"),
    ("on_target", "On-Target"),
    ("off_target", "Off-Target"),
    ("blocked", "Blocked"),
    ("corners", "Corners"),
    ("offsides", "Offsides"),
    ("free_kicks", "Free Kicks"),
    ("saves", "Saves"),
    ("passes", "Passes"),
    ("pass_accuracy_pct", "Pass Accuracy %"),
    ("fouls_committed", "Fouls Committed"),
    ("yellow_cards", "Yellow Card"),
    ("red_cards", "Red"),
    ("own_goals", "Own goals"),
]


def structural_problems(frame: pd.DataFrame) -> List[str]:
    """Rules every match must follow. Returns a list of broken rules (empty = fine)."""
    problems: List[str] = []
    per_match = frame.groupby("match_id").agg(rows=(LABEL, "size"), winners=(LABEL, "sum"))
    if not (per_match["rows"] == 2).all():
        problems.append("some matches do not have exactly two rows")
    if not (per_match["winners"] == 1).all():
        problems.append("some matches do not have exactly one award team")
    if not frame[LABEL].isin([0, 1]).all():
        problems.append("label has values other than 0 and 1")

    pairs = frame.merge(frame, on="match_id", suffixes=("", "_other"))
    pairs = pairs[pairs["team"] != pairs["team_other"]]
    if len(pairs) != len(frame):
        problems.append("a match lists the same team twice")
    if not (pairs["opponent"] == pairs["team_other"]).all():
        problems.append("team/opponent columns do not mirror each other")
    for column in STAT_COLUMNS:
        mine = pairs[f"opp_{column}"].fillna(-1)
        theirs = pairs[f"{column}_other"].fillna(-1)
        if not (mine == theirs).all():
            problems.append(f"opp_{column} does not equal the other row's {column}")
    if not (frame["goals"] == frame["team_score"]).all():
        problems.append("goals counted from events differ from the official score")
    return problems


def compare_with_original(frame: pd.DataFrame) -> List[str]:
    original = pd.read_csv(ORIGINAL_PATH, encoding="utf-8-sig").rename(
        columns={"Date": "match_date", "Team": "team", "Opponent": "opponent"}
    )
    world_cups = frame[frame["tournament"].isin(["WC2018", "WC2022"])]
    joined = world_cups.merge(original, on=["match_date", "team", "opponent"], how="inner")

    lines = ["## Labels compared with the original file", ""]
    lines += [f"Rows matched to the original: {len(joined)} of {len(world_cups)}.", ""]
    lines += ["| Year | Matches | Same award team | Different |", "|---|---|---|---|"]
    for year, group in joined.groupby("year_x"):
        differ = int((group[LABEL] != group["Man of the Match"]).sum() // 2)
        matches = len(group) // 2
        lines.append(f"| {year} | {matches} | {matches - differ} | {differ} |")

    winners = joined[(joined[LABEL] == 1) & (joined["Man of the Match"] == 0)]
    lines += ["", "Every disagreement (new label first):", ""]
    lines += ["| Date | Match | New: award winner (team) | Original said |", "|---|---|---|---|"]
    for _, row in winners.iterrows():
        lines.append(
            f"| {row.match_date} | {row.team} v {row.opponent} | {row.award_player} ({row.team}) "
            f"| {row.opponent} |"
        )

    lines += ["", "## StatsBomb statistics compared with FIFA's (2018 only)", ""]
    lines += [
        "Same match, same team, two publishers. `corr` near 1 means the two",
        "sources rank teams the same way even where the counting rules differ.",
        "",
        "| New column | FIFA column | corr | mean (new) | mean (FIFA) |",
        "|---|---|---|---|---|",
    ]
    fifa_2018 = joined[joined["year_x"] == 2018]
    for new, old in FIFA_EQUIVALENTS:
        a = fifa_2018[new].astype(float)
        b = pd.to_numeric(fifa_2018[old], errors="coerce")
        lines.append(f"| {new} | {old} | {a.corr(b):.3f} | {a.mean():.2f} | {b.mean():.2f} |")
    return lines


def main() -> None:
    frame = pd.read_csv(DATASET_PATH)
    problems = structural_problems(frame)
    if problems:
        raise SystemExit("Dataset failed checks:\n- " + "\n- ".join(problems))
    lines = [
        "# Validation report",
        "",
        "Written by `python -m pipeline.validate`. Do not edit by hand.",
        "",
        f"Structural checks: **all passed** on {frame['match_id'].nunique()} matches / {len(frame)} rows.",
        "",
    ]
    lines += compare_with_original(frame)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"All checks passed. Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
