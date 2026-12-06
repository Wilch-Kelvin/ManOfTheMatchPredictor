"""Turn one match's StatsBomb events into one row of statistics per team.

Every function here is pure: it takes plain Python data (the parsed event
JSON) and returns plain data. Nothing is downloaded or written here, which is
why these functions can be unit tested with tiny hand-made event lists.

Why we compute the statistics ourselves instead of copying FIFA's numbers:
FIFA, UEFA, CONMEBOL and CAF all publish match statistics with slightly
different definitions (for example FIFA 2022 split possession into "in
contest"). If each tournament came from its own publisher, the model would
partly learn *which publisher* a row came from. Computing every statistic from
one event feed (StatsBomb) with one set of rules makes the 10 tournaments
comparable.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional

Event = Dict[str, Any]
TeamStats = Dict[str, float]

# Period 5 is the penalty shoot-out. Shoot-out kicks are not part of open play,
# so they are kept out of every statistic except the two shoot-out columns.
SHOOTOUT_PERIOD = 5

ON_TARGET_OUTCOMES = {"Goal", "Saved", "Saved To Post", "Saved to Post"}
BLOCKED_OUTCOMES = {"Blocked"}
# Everything else (Off T, Wayward, Post, Saved Off Target) counts as off target.

SAVE_TYPES = {
    "Shot Saved",
    "Shot Saved to Post",
    "Penalty Saved",
    "Penalty Saved to Post",
    "Save",
}

# The columns produced for every team, in output order. Keeping the list in
# one place means the builder, the tests and the docs cannot drift apart.
STAT_COLUMNS: List[str] = [
    "goals",
    "own_goals",
    "possession_pct",
    "attempts",
    "on_target",
    "off_target",
    "blocked",
    "xg",
    "corners",
    "offsides",
    "free_kicks",
    "saves",
    "passes",
    "passes_completed",
    "pass_accuracy_pct",
    "key_passes",
    "crosses",
    "dribbles_completed",
    "tackles",
    "interceptions",
    "pressures",
    "ball_recoveries",
    "clearances",
    "fouls_committed",
    "yellow_cards",
    "second_yellow_cards",
    "red_cards",
    "first_goal_minute",
    "shootout_goals",
]


def _name(event: Event, *path: str) -> Optional[str]:
    """Read a nested `{"name": ...}` field, e.g. _name(e, "shot", "outcome")."""
    node: Any = event
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node.get("name") if isinstance(node, dict) else None


def _team(event: Event) -> Optional[str]:
    return _name(event, "team")


def _is_open_play(event: Event) -> bool:
    return event.get("period") != SHOOTOUT_PERIOD


def _card_of(event: Event) -> Optional[str]:
    """Cards are attached to fouls or to 'Bad Behaviour' events."""
    return _name(event, "foul_committed", "card") or _name(event, "bad_behaviour", "card")


def possession_shares(events: Iterable[Event]) -> Dict[str, float]:
    """Share of on-ball time per team, as a percentage that sums to 100.

    StatsBomb tags every event with the team in possession and a duration.
    Summing durations per possession team approximates ball-in-play time,
    which is what FIFA's possession figure measures too.
    """
    seconds: Dict[str, float] = defaultdict(float)
    for event in events:
        if not _is_open_play(event):
            continue
        owner = _name(event, "possession_team")
        duration = event.get("duration") or 0.0
        if owner and duration > 0:
            seconds[owner] += float(duration)
    total = sum(seconds.values())
    if total == 0:
        return {}
    return {team: 100.0 * value / total for team, value in seconds.items()}


def empty_stats() -> TeamStats:
    stats: TeamStats = {column: 0.0 for column in STAT_COLUMNS}
    stats["first_goal_minute"] = float("nan")  # no goal = missing, not minute 0
    return stats


def _add_shot(stats: TeamStats, event: Event) -> None:
    outcome = _name(event, "shot", "outcome")
    stats["attempts"] += 1
    stats["xg"] += float(event.get("shot", {}).get("statsbomb_xg") or 0.0)
    if outcome in ON_TARGET_OUTCOMES:
        stats["on_target"] += 1
    elif outcome in BLOCKED_OUTCOMES:
        stats["blocked"] += 1
    else:
        stats["off_target"] += 1
    if _name(event, "shot", "type") == "Free Kick":
        stats["free_kicks"] += 1


def _add_pass(stats: TeamStats, event: Event) -> None:
    detail = event.get("pass", {})
    pass_type = _name(event, "pass", "type")
    outcome = _name(event, "pass", "outcome")
    stats["passes"] += 1
    if outcome is None:  # StatsBomb leaves outcome empty for a completed pass
        stats["passes_completed"] += 1
    if outcome == "Pass Offside":
        stats["offsides"] += 1
    if pass_type == "Corner":
        stats["corners"] += 1
    if pass_type == "Free Kick":
        stats["free_kicks"] += 1
    if detail.get("shot_assist") or detail.get("goal_assist"):
        stats["key_passes"] += 1
    if detail.get("cross"):
        stats["crosses"] += 1


def _add_card(stats: TeamStats, card: str) -> None:
    if card == "Yellow Card":
        stats["yellow_cards"] += 1
    elif card == "Second Yellow":
        stats["second_yellow_cards"] += 1
    elif card == "Red Card":
        stats["red_cards"] += 1


def _add_event(stats: TeamStats, event: Event) -> None:
    """Update one team's counters with one open-play event."""
    kind = _name(event, "type")
    if kind == "Shot":
        _add_shot(stats, event)
    elif kind == "Pass":
        _add_pass(stats, event)
    elif kind == "Offside":
        stats["offsides"] += 1
    elif kind == "Goal Keeper" and _name(event, "goalkeeper", "type") in SAVE_TYPES:
        stats["saves"] += 1
    elif kind == "Dribble" and _name(event, "dribble", "outcome") == "Complete":
        stats["dribbles_completed"] += 1
    elif kind == "Duel" and _name(event, "duel", "type") == "Tackle":
        stats["tackles"] += 1
    elif kind == "Interception":
        stats["interceptions"] += 1
    elif kind == "Pressure":
        stats["pressures"] += 1
    elif kind == "Ball Recovery":
        stats["ball_recoveries"] += 1
    elif kind == "Clearance":
        stats["clearances"] += 1
    elif kind == "Foul Committed":
        stats["fouls_committed"] += 1
    elif kind == "Own Goal Against":
        stats["own_goals"] += 1

    card = _card_of(event)
    if card:
        _add_card(stats, card)


def _goal_minutes(events: List[Event], team: str, opponent: str) -> List[int]:
    """Minutes at which `team` scored, including own goals by the opponent."""
    minutes: List[int] = []
    for event in events:
        if not _is_open_play(event):
            continue
        kind = _name(event, "type")
        scorer = _team(event)
        if kind == "Shot" and scorer == team and _name(event, "shot", "outcome") == "Goal":
            minutes.append(int(event.get("minute", 0)))
        elif kind == "Own Goal Against" and scorer == opponent:
            minutes.append(int(event.get("minute", 0)))
    return minutes


def _shootout_goals(events: List[Event], team: str) -> int:
    return sum(
        1
        for event in events
        if event.get("period") == SHOOTOUT_PERIOD
        and _name(event, "type") == "Shot"
        and _team(event) == team
        and _name(event, "shot", "outcome") == "Goal"
    )


def compute_team_stats(events: List[Event], home: str, away: str) -> Dict[str, TeamStats]:
    """Return `{team_name: stats}` for the two teams of one match.

    `home` and `away` are StatsBomb team names exactly as they appear in the
    events. Goals are counted from the events (shots + opponent own goals) so
    the builder can cross-check them against the official score.
    """
    stats = {home: empty_stats(), away: empty_stats()}
    for event in events:
        team = _team(event)
        if team in stats and _is_open_play(event):
            _add_event(stats[team], event)

    shares = possession_shares(events)
    for team, opponent in ((home, away), (away, home)):
        row = stats[team]
        minutes = _goal_minutes(events, team, opponent)
        row["goals"] = float(len(minutes))
        row["first_goal_minute"] = float(min(minutes)) if minutes else float("nan")
        row["possession_pct"] = round(shares.get(team, 0.0), 2)
        row["pass_accuracy_pct"] = (
            round(100.0 * row["passes_completed"] / row["passes"], 2) if row["passes"] else 0.0
        )
        row["xg"] = round(row["xg"], 3)
        row["shootout_goals"] = float(_shootout_goals(events, team))
    return stats
