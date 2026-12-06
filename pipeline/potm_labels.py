"""Read official Player of the Match awards from Wikipedia match pages and
attach each award to a StatsBomb match and team.

Why Wikipedia: each tournament's governing body (FIFA, UEFA, CONMEBOL, CAF)
announces its Player of the Match on its own site in its own format. The
Wikipedia group and knockout pages copy those announcements into one
consistent template, one block per match, each with a citation back to the
official source. That gives one parser for all 10 tournaments.

Why we match on the player, not the country name: country names differ
between sources ("Korea Republic" vs "South Korea", "Côte d'Ivoire" vs
"Ivory Coast"). A player's name only has to be found in one of the two
StatsBomb line-ups of a match played that day, which identifies both the
match and the team at once. The country in brackets is kept as a cross-check.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

# A new match block starts at each Football box template, in either syntax.
BOX_START = re.compile(r"\{\{\s*(?:#invoke:\s*)?Football box", re.IGNORECASE)
BOX_DATE = re.compile(r"\|\s*date\s*=\s*\{\{\s*Start date\s*\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", re.IGNORECASE)
AWARD_LABEL = re.compile(r"'''\s*(?:Man|Player|Woman|Star) of the Match\s*:?\s*'''\s*:?", re.IGNORECASE)
WIKI_LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


@dataclass(frozen=True)
class AwardRecord:
    """One award as written on a Wikipedia page, before matching."""

    match_date: date
    player: str  # the name as displayed on the page
    link_target: str  # the article the name links to (often the fuller name)
    country: str  # the country in brackets after the name
    page: str


@dataclass(frozen=True)
class LineupPlayer:
    match_id: int
    match_date: date
    team: str
    name: str
    nickname: Optional[str]


def strip_markup(text: str) -> str:
    """Turn `[[A|B]]` into `B`, `[[A]]` into `A` and drop other markup."""
    text = WIKI_LINK.sub(lambda m: m.group(2) or m.group(1), text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("'''", "").replace("''", "")
    return re.sub(r"\s+", " ", text).strip()


def _parse_award_text(after_label: str) -> Optional[Tuple[str, str, str]]:
    """Read `<br />[[Target|Name]] (Country)` that follows the award label."""
    text = re.sub(r"<ref[^>]*/>", "", after_label)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"^\s*(?:<br\s*/?>|\s)*", "", text, flags=re.IGNORECASE)
    link = WIKI_LINK.match(text)
    if link:
        target = link.group(1).strip()
        player = (link.group(2) or target).strip()
        rest = text[link.end():]
    else:
        plain = re.match(r"([^(\n<|{]+)", text)
        if not plain or not plain.group(1).strip():
            return None
        player = target = plain.group(1).strip()
        rest = text[plain.end():]
    country_match = re.match(r"\s*\((.*?)\)\s*(?:\n|$|<|\|)", rest, flags=re.DOTALL)
    country = strip_markup(country_match.group(1)) if country_match else ""
    return player, re.sub(r"\s*\(.*\)$", "", target), country


def parse_awards(wikitext: str, page: str) -> List[AwardRecord]:
    """Find every (match date, award winner) pair on one Wikipedia page.

    The page is cut into blocks, one per Football box. A block's date comes
    from its box; its award is the first bold "... of the Match" label inside
    the block (the label sits in the line-up section under the box).
    """
    starts = [m.start() for m in BOX_START.finditer(wikitext)]
    records: List[AwardRecord] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(wikitext)
        block = wikitext[start:end]
        date_match = BOX_DATE.search(block)
        label = AWARD_LABEL.search(block)
        if not date_match or not label:
            continue
        parsed = _parse_award_text(block[label.end():label.end() + 600])
        if not parsed:
            continue
        year, month, day = (int(part) for part in date_match.groups())
        player, target, country = parsed
        records.append(AwardRecord(date(year, month, day), player, target, country, page))
    return records


def normalise_name(name: str) -> str:
    """Lower-case, strip accents and punctuation: 'Luka Modrić' -> 'luka modric'."""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    ascii_only = ascii_only.replace("ø", "o").replace("ð", "d").replace("ß", "ss").replace("æ", "ae")
    cleaned = re.sub(r"[^a-z ]+", " ", ascii_only.lower().replace("-", " "))
    return re.sub(r"\s+", " ", cleaned).strip()


def name_match_score(wiki_names: Sequence[str], player: LineupPlayer) -> int:
    """How well a Wikipedia name fits a StatsBomb player (0 = not at all).

    3: identical to the StatsBomb name or nickname.
    2: every word of the Wikipedia name appears in the StatsBomb full name
       (Wikipedia 'Kylian Mbappé' vs StatsBomb 'Kylian Mbappé Lottin').
    1: same surname and same first initial.
    """
    sb_forms = [normalise_name(n) for n in (player.name, player.nickname) if n]
    sb_tokens = set(" ".join(sb_forms).split())
    best = 0
    for raw in wiki_names:
        wiki = normalise_name(raw)
        if not wiki:
            continue
        tokens = wiki.split()
        if wiki in sb_forms:
            return 3
        if set(tokens) <= sb_tokens:
            best = max(best, 2)
        elif len(tokens) == 1 and tokens[0] in sb_tokens:
            best = max(best, 1)  # mononyms such as 'Guima' or 'Otávio'
        elif len(tokens) > 1 and tokens[-1] in sb_tokens and any(
            form.startswith(tokens[0][0]) for form in sb_forms
        ):
            best = max(best, 1)
    return best


@dataclass(frozen=True)
class MatchedAward:
    record: AwardRecord
    match_id: int
    team: str
    statsbomb_player: str
    score: int


def same_country(country: str, statsbomb_team: str) -> bool:
    """'United States' matches StatsBomb's 'United States Women's'."""
    team = normalise_name(statsbomb_team.replace(" Women's", ""))
    return bool(country) and normalise_name(country) == team


def _nearby_players(record: AwardRecord, players_by_date: Dict[date, List[LineupPlayer]]) -> List[Tuple[int, LineupPlayer]]:
    """Players from matches on the award date or the day either side.

    Why +/- 1 day: StatsBomb stores some dates in UTC while Wikipedia uses
    the local date, so a 21:00 kick-off in the USA (Copa América 2024) is
    'tomorrow' in StatsBomb. A team never plays on two consecutive days, so
    the wider window cannot pick up a second match of the same team.
    """
    found: List[Tuple[int, LineupPlayer]] = []
    for offset in (0, -1, 1):
        for player in players_by_date.get(record.match_date + timedelta(days=offset), []):
            found.append((abs(offset), player))
    return found


def match_award(
    record: AwardRecord,
    players_by_date: Dict[date, List[LineupPlayer]],
) -> Optional[MatchedAward]:
    """Find the one line-up player the award refers to.

    Every nearby player gets a rank of (name score, country agrees, same
    date). The best rank must belong to exactly one (match, team), otherwise
    the award is reported as ambiguous instead of guessed.

    If no name fits at all (spelling differences such as 'Nwabili' vs
    'Nwabali', or a player who changed surname), fall back to the country in
    brackets: if exactly one nearby match involves that country, use it.
    That case is marked with name score 0 so it can be audited.
    """
    nearby = _nearby_players(record, players_by_date)
    ranked: List[Tuple[Tuple[int, int, int], LineupPlayer]] = []
    for distance, player in nearby:
        score = name_match_score((record.player, record.link_target), player)
        if score:
            rank = (score, int(same_country(record.country, player.team)), -distance)
            ranked.append((rank, player))

    if ranked:
        top = max(rank for rank, _ in ranked)
        best = {(p.match_id, p.team): p for rank, p in ranked if rank == top}
        if len(best) != 1:
            return None
        (match_id, team), player = next(iter(best.items()))
        return MatchedAward(record, match_id, team, player.nickname or player.name, top[0])

    by_country = {(p.match_id, p.team) for _, p in nearby if same_country(record.country, p.team)}
    if len(by_country) != 1:
        return None
    match_id, team = next(iter(by_country))
    return MatchedAward(record, match_id, team, record.player, 0)
