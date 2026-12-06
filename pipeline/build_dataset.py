"""Build the combined dataset: `data/motm_dataset.csv`.

Run from the project folder:

    python -m pipeline.build_dataset

Steps, per tournament:
1. List its matches from StatsBomb and download each match's events and
   line-ups (cached in data/cache/).
2. Compute the same statistics for both teams of every match (team_stats.py).
3. Read the official Player of the Match for every match from Wikipedia and
   find which team the winner played for (potm_labels.py).
4. Write two rows per match (one per team), label 1 on the award team's row.

Anything that cannot be matched automatically is listed in
data/build_report.md, and can be fixed by hand in
data/labels/manual_overrides.csv (with a source for every entry).
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .potm_labels import AwardRecord, LineupPlayer, MatchedAward, match_award, parse_awards
from .sources import statsbomb_json, wikipedia_url, wikipedia_wikitext
from .team_stats import STAT_COLUMNS, compute_team_stats
from .tournaments import TOURNAMENTS, Tournament

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "motm_dataset.csv"
LABELS_PATH = DATA_DIR / "labels" / "player_of_the_match.csv"
OVERRIDES_PATH = DATA_DIR / "labels" / "manual_overrides.csv"
REPORT_PATH = DATA_DIR / "build_report.md"

LABEL = "man_of_the_match"


def clean_team_name(statsbomb_name: str) -> str:
    """Drop StatsBomb's women's-team markers ('Spain Women's', 'Cameroon W',
    'WNT Finland'): the `gender` column already carries that information, and
    one name per country makes the team column readable across tournaments."""
    name = statsbomb_name.replace(" Women's", "").strip()
    name = re.sub(r"^WNT\s+", "", name)
    name = re.sub(r"\s+W$", "", name)
    # StatsBomb spells the same country two ways across its men's and women's data.
    return TEAM_ALIASES.get(name, name)


TEAM_ALIASES = {"Korea Republic": "South Korea"}


def _lineup_players(match: Dict[str, Any]) -> List[LineupPlayer]:
    match_date = date.fromisoformat(match["match_date"])
    players: List[LineupPlayer] = []
    for team in statsbomb_json("lineups", str(match["match_id"])):
        for player in team["lineup"]:
            players.append(
                LineupPlayer(
                    match_id=match["match_id"],
                    match_date=match_date,
                    team=team["team_name"],
                    name=player["player_name"],
                    nickname=player.get("player_nickname"),
                )
            )
    return players


def _prefetch(matches: List[Dict[str, Any]]) -> None:
    """Download events and line-ups in parallel; later reads hit the cache."""

    def fetch(match_id: int) -> None:
        statsbomb_json("events", str(match_id))
        statsbomb_json("lineups", str(match_id))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, [m["match_id"] for m in matches]))


def _went_to_shootout(events: List[Dict[str, Any]]) -> bool:
    return any(event.get("period") == 5 for event in events)


def match_rows(tournament: Tournament, match: Dict[str, Any], number: int) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Two dataset rows for one match, plus any data-quality warnings."""
    events = statsbomb_json("events", str(match["match_id"]))
    home = match["home_team"]["home_team_name"]
    away = match["away_team"]["away_team_name"]
    stats = compute_team_stats(events, home, away)
    shootout = _went_to_shootout(events)
    official = {home: match["home_score"], away: match["away_score"]}

    warnings: List[str] = []
    for team in (home, away):
        if int(stats[team]["goals"]) != official[team]:
            warnings.append(
                f"{tournament.key} {home} v {away}: events give {team} "
                f"{int(stats[team]['goals'])} goals, official score says {official[team]}"
            )

    rows: List[Dict[str, Any]] = []
    for team, opponent in ((home, away), (away, home)):
        row: Dict[str, Any] = {
            "match_id": f"{tournament.key}-{number:03d}",
            "statsbomb_match_id": match["match_id"],
            "tournament": tournament.key,
            "competition": tournament.name,
            "year": tournament.year,
            "gender": tournament.gender,
            "stage": match["competition_stage"]["name"],
            "match_date": match["match_date"],
            "team": clean_team_name(team),
            "opponent": clean_team_name(opponent),
            "is_home": int(team == home),
            "team_score": official[team],
            "opponent_score": official[opponent],
            "went_to_shootout": int(shootout),
        }
        for column in STAT_COLUMNS:
            row[column] = stats[team][column]
        for column in STAT_COLUMNS:
            row[f"opp_{column}"] = stats[opponent][column]
        row["_statsbomb_team"] = team  # used to attach the label, dropped later
        rows.append(row)
    return rows, warnings


def _read_overrides() -> Dict[int, Dict[str, str]]:
    if not OVERRIDES_PATH.exists():
        return {}
    with OVERRIDES_PATH.open(newline="", encoding="utf-8") as handle:
        return {int(row["statsbomb_match_id"]): row for row in csv.DictReader(handle)}


def collect_awards(
    tournament: Tournament, matches: List[Dict[str, Any]]
) -> Tuple[Dict[int, MatchedAward], List[str]]:
    """Match every Wikipedia award of a tournament to a StatsBomb match and team."""
    players_by_date: Dict[date, List[LineupPlayer]] = defaultdict(list)
    for match in matches:
        for player in _lineup_players(match):
            players_by_date[player.match_date].append(player)

    records: List[AwardRecord] = []
    for page in tournament.wiki_pages:
        records.extend(parse_awards(wikipedia_wikitext(page), page))

    awards: Dict[int, MatchedAward] = {}
    problems: List[str] = []
    for record in records:
        matched = match_award(record, players_by_date)
        if matched is None:
            problems.append(
                f"{tournament.key}: could not place award '{record.player}' ({record.country}) "
                f"on {record.match_date} from [{record.page}]({wikipedia_url(record.page)})"
            )
            continue
        previous = awards.get(matched.match_id)
        if previous and previous.team != matched.team:
            problems.append(f"{tournament.key}: two different award teams for match {matched.match_id}")
            continue
        awards[matched.match_id] = matched
    return awards, problems


def build_tournament(tournament: Tournament) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    matches = statsbomb_json(f"matches/{tournament.sb_competition_id}", str(tournament.sb_season_id))
    matches.sort(key=lambda m: (m["match_date"], m["kick_off"] or "", m["match_id"]))
    _prefetch(matches)

    awards, problems = collect_awards(tournament, matches)
    overrides = _read_overrides()

    rows: List[Dict[str, Any]] = []
    labels: List[Dict[str, Any]] = []
    for number, match in enumerate(matches, start=1):
        match_rows_, warnings = match_rows(tournament, match, number)
        problems.extend(warnings)
        award = awards.get(match["match_id"])
        override = overrides.get(match["match_id"])

        award_team: Optional[str] = None
        if override:
            award_team = override["statsbomb_team"]
            label_info = {
                "award_player": override["award_player"],
                "award_country_on_page": "",
                "label_source": override["source_url"],
                "label_method": "manual override: " + override.get("note", ""),
            }
        elif award:
            award_team = award.team
            label_info = {
                "award_player": award.statsbomb_player,
                "award_country_on_page": award.record.country,
                "label_source": wikipedia_url(award.record.page),
                "label_method": (
                    f"matched to line-up (name score {award.score}/3)"
                    if award.score
                    else "matched by country (name spelled differently in StatsBomb)"
                ),
            }
        else:
            home = match["home_team"]["home_team_name"]
            away = match["away_team"]["away_team_name"]
            problems.append(f"{tournament.key}: no award found for {home} v {away} on {match['match_date']} (match left out)")
            continue

        for row in match_rows_:
            row[LABEL] = int(row["_statsbomb_team"] == award_team)
            row["award_team"] = clean_team_name(award_team)
            row.update(label_info)
            row["stats_source"] = "StatsBomb Open Data (events)"
            del row["_statsbomb_team"]
        rows.extend(match_rows_)
        labels.append({"match_id": match_rows_[0]["match_id"], "statsbomb_match_id": match["match_id"],
                       "match_date": match["match_date"], "home": clean_team_name(match["home_team"]["home_team_name"]),
                       "away": clean_team_name(match["away_team"]["away_team_name"]),
                       "award_team": clean_team_name(award_team), **label_info})
    return rows, labels, problems


def write_report(frame: pd.DataFrame, problems: List[str]) -> None:
    per_tournament = frame.groupby("tournament", sort=False).agg(
        matches=("match_id", "nunique"), rows=("match_id", "size")
    )
    lines = [
        "# Build report",
        "",
        "Written by `python -m pipeline.build_dataset`. Do not edit by hand.",
        "",
        f"- Matches: **{frame['match_id'].nunique()}**",
        f"- Rows (two per match): **{len(frame)}**",
        f"- Columns: **{frame.shape[1]}**",
        "",
        "## Matches per tournament",
        "",
        "| Tournament | Matches | Rows |",
        "|---|---|---|",
    ]
    lines += [f"| {key} | {row.matches} | {row.rows} |" for key, row in per_tournament.iterrows()]
    lines += ["", "## Problems found while building", ""]
    lines += [f"- {problem}" for problem in problems] or ["- None."]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(only: Optional[List[str]] = None) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    labels: List[Dict[str, Any]] = []
    problems: List[str] = []
    for tournament in TOURNAMENTS:
        if only and tournament.key not in only:
            continue
        print(f"Building {tournament.key} ...", flush=True)
        t_rows, t_labels, t_problems = build_tournament(tournament)
        rows += t_rows
        labels += t_labels
        problems += t_problems

    frame = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(DATASET_PATH, index=False)
    pd.DataFrame(labels).to_csv(LABELS_PATH, index=False)
    write_report(frame, problems)
    print(f"Wrote {len(frame)} rows ({frame['match_id'].nunique()} matches) to {DATASET_PATH}")
    print(f"{len(problems)} problem(s) listed in {REPORT_PATH}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", help="tournament keys to build, e.g. WC2018 EURO2024")
    build(parser.parse_args().only)


if __name__ == "__main__":
    main()
