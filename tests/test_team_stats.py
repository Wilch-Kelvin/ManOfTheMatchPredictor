"""Unit tests for pipeline/team_stats.py, using tiny hand-made event lists."""

import math

from pipeline.team_stats import STAT_COLUMNS, compute_team_stats, possession_shares

HOME, AWAY = "Home FC", "Away FC"


def ev(kind, team, period=1, minute=10, possession_team=None, duration=0.0, **detail):
    """Build one StatsBomb-shaped event with only the fields the code reads."""
    event = {
        "type": {"name": kind},
        "team": {"name": team},
        "period": period,
        "minute": minute,
        "possession_team": {"name": possession_team or team},
        "duration": duration,
    }
    event.update(detail)
    return event


def shot(team, outcome, period=1, minute=10, xg=0.1, shot_type="Open Play"):
    return ev("Shot", team, period, minute,
              shot={"outcome": {"name": outcome}, "statsbomb_xg": xg, "type": {"name": shot_type}})


def test_every_stat_column_is_present_for_both_teams():
    stats = compute_team_stats([], HOME, AWAY)
    assert set(stats) == {HOME, AWAY}
    assert set(stats[HOME]) == set(STAT_COLUMNS)


def test_shot_outcomes_are_split_into_on_off_and_blocked():
    events = [
        shot(HOME, "Goal", minute=5),
        shot(HOME, "Saved"),
        shot(HOME, "Off T"),
        shot(HOME, "Post"),
        shot(HOME, "Blocked"),
    ]
    home = compute_team_stats(events, HOME, AWAY)[HOME]
    assert home["attempts"] == 5
    assert home["on_target"] == 2
    assert home["off_target"] == 2  # a shot off the post did not need saving
    assert home["blocked"] == 1
    assert home["goals"] == 1
    assert home["first_goal_minute"] == 5
    assert math.isclose(home["xg"], 0.5)


def test_shootout_kicks_are_kept_out_of_open_play_stats():
    events = [shot(HOME, "Goal", period=5), shot(HOME, "Saved", period=5), shot(AWAY, "Goal", period=5)]
    stats = compute_team_stats(events, HOME, AWAY)
    assert stats[HOME]["attempts"] == 0
    assert stats[HOME]["goals"] == 0
    assert stats[HOME]["shootout_goals"] == 1
    assert stats[AWAY]["shootout_goals"] == 1


def test_an_own_goal_counts_for_the_other_team():
    events = [ev("Own Goal Against", AWAY, minute=30)]
    stats = compute_team_stats(events, HOME, AWAY)
    assert stats[HOME]["goals"] == 1
    assert stats[HOME]["first_goal_minute"] == 30
    assert stats[AWAY]["own_goals"] == 1
    assert stats[AWAY]["goals"] == 0


def test_no_goal_means_first_goal_minute_is_missing_not_zero():
    assert math.isnan(compute_team_stats([], HOME, AWAY)[HOME]["first_goal_minute"])


def test_passes_corners_offsides_and_accuracy():
    events = [
        ev("Pass", HOME, **{"pass": {}}),
        ev("Pass", HOME, **{"pass": {"outcome": {"name": "Incomplete"}}}),
        ev("Pass", HOME, **{"pass": {"type": {"name": "Corner"}, "shot_assist": True}}),
        ev("Pass", HOME, **{"pass": {"outcome": {"name": "Pass Offside"}}}),
    ]
    home = compute_team_stats(events, HOME, AWAY)[HOME]
    assert home["passes"] == 4
    assert home["passes_completed"] == 2
    assert home["pass_accuracy_pct"] == 50.0
    assert home["corners"] == 1
    assert home["key_passes"] == 1
    assert home["offsides"] == 1


def test_cards_from_fouls_and_bad_behaviour():
    events = [
        ev("Foul Committed", AWAY, foul_committed={"card": {"name": "Yellow Card"}}),
        ev("Bad Behaviour", AWAY, bad_behaviour={"card": {"name": "Second Yellow"}}),
        ev("Foul Committed", AWAY, foul_committed={"card": {"name": "Red Card"}}),
    ]
    away = compute_team_stats(events, HOME, AWAY)[AWAY]
    assert away["fouls_committed"] == 2
    assert (away["yellow_cards"], away["second_yellow_cards"], away["red_cards"]) == (1, 1, 1)


def test_saves_count_goalkeeper_save_events_only():
    events = [
        ev("Goal Keeper", AWAY, goalkeeper={"type": {"name": "Shot Saved"}}),
        ev("Goal Keeper", AWAY, goalkeeper={"type": {"name": "Penalty Saved"}}),
        ev("Goal Keeper", AWAY, goalkeeper={"type": {"name": "Shot Faced"}}),
    ]
    assert compute_team_stats(events, HOME, AWAY)[AWAY]["saves"] == 2


def test_possession_is_share_of_on_ball_time_and_sums_to_100():
    events = [
        ev("Pass", HOME, duration=30.0),
        ev("Carry", AWAY, duration=10.0),
        ev("Pass", HOME, period=5, duration=500.0),  # shoot-out time is ignored
    ]
    shares = possession_shares(events)
    assert shares == {HOME: 75.0, AWAY: 25.0}
