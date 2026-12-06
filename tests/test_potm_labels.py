"""Unit tests for pipeline/potm_labels.py: parsing Wikipedia and matching players."""

from datetime import date

from pipeline.potm_labels import (
    AwardRecord,
    LineupPlayer,
    match_award,
    name_match_score,
    normalise_name,
    parse_awards,
)

PAGE = """
Intro text that mentions the man of the match in prose (must be ignored).
<section begin="C1" />{{Football box
|date={{Start date|2022|11|22|df=y}}
|team1={{fb-rt|ARG}}
|team2={{fb|KSA}}
}}
lineups...
'''Man of the Match:'''
<br />[[Mohammed Al-Owais]] (Saudi Arabia)<ref>{{cite web |url=https://fifa.com/x}}</ref>

<onlyinclude>{{#invoke:Football box|main|section=A1
|date       = {{Start date|2024|6|14|df=y}}
|team1={{fb-rt|GER}}
}}
'''Player of the Match:'''<br />[[Teboho Mokoena (soccer, born 1997)|Teboho Mokoena]] ([[South Africa national soccer team|South Africa]])
"""


def test_parse_awards_reads_one_award_per_match_block():
    records = parse_awards(PAGE, "Test page")
    assert [(r.match_date, r.player, r.country) for r in records] == [
        (date(2022, 11, 22), "Mohammed Al-Owais", "Saudi Arabia"),
        (date(2024, 6, 14), "Teboho Mokoena", "South Africa"),
    ]
    # The disambiguation in the link target is removed.
    assert records[1].link_target == "Teboho Mokoena"


def test_block_without_award_is_skipped():
    page = "{{Football box\n|date={{Start date|2022|12|9|df=y}}\n}}\nno award here"
    assert parse_awards(page, "p") == []


def test_normalise_name_strips_accents_and_punctuation():
    assert normalise_name("Luka Modrić") == "luka modric"
    assert normalise_name("Jean-Michaël Seri") == "jean michael seri"


def player(name, nickname=None, team="Croatia", match_id=1, day=1):
    return LineupPlayer(match_id, date(2022, 12, day), team, name, nickname)


def test_name_match_score_levels():
    assert name_match_score(["Lionel Messi"], player("Lionel Andrés Messi Cuccittini", "Lionel Messi")) == 3
    assert name_match_score(["Kylian Mbappé"], player("Kylian Mbappé Lottin")) == 2
    assert name_match_score(["Beth Mead"], player("Bethany Mead")) == 1
    assert name_match_score(["Harry Kane"], player("Luka Modrić")) == 0


def record(name, country, day=1):
    return AwardRecord(date(2022, 12, day), name, name, country, "page")


def test_match_award_finds_the_players_match_and_team():
    players = {date(2022, 12, 1): [player("Luka Modrić", team="Croatia", match_id=7),
                                   player("Neymar da Silva Santos Júnior", "Neymar", team="Brazil", match_id=7)]}
    matched = match_award(record("Neymar", "Brazil"), players)
    assert matched is not None
    assert (matched.match_id, matched.team, matched.score) == (7, "Brazil", 3)


def test_match_award_looks_one_day_later_for_utc_dates():
    # Wikipedia says the 1st (local time), StatsBomb stored the 2nd (UTC).
    players = {date(2022, 12, 2): [player("Alexis Alejandro Sánchez Sánchez", "Alexis Sánchez", team="Chile", day=2)]}
    matched = match_award(record("Alexis Sánchez", "Chile", day=1), players)
    assert matched is not None and matched.team == "Chile"


def test_match_award_falls_back_to_country_when_name_is_spelled_differently():
    players = {date(2022, 12, 1): [player("Stanley Bobo Nwabali", team="Nigeria", match_id=3),
                                   player("Ronwen Williams", team="South Africa", match_id=3)]}
    matched = match_award(record("Stanley Nwabili", "Nigeria"), players)
    assert matched is not None
    assert (matched.team, matched.score) == ("Nigeria", 0)


def test_match_award_refuses_to_guess_between_two_equal_matches():
    players = {date(2022, 12, 1): [player("John Smith", team="A", match_id=1),
                                   player("John Smith", team="B", match_id=2)]}
    assert match_award(record("John Smith", ""), players) is None
