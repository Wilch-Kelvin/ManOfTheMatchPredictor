"""The 10 tournaments that make up the combined dataset.

A tournament is included only if BOTH of these are true:
1. StatsBomb Open Data has event data for every match of it (so the match
   statistics can be computed the same way for all rows), and
2. the organiser named an official Player of the Match for every match (so
   the label means the same thing for all rows).

That rule is why, for example, the 1958-1990 World Cups (no award) and club
competitions (no single official award) are left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Tournament:
    key: str  # short id used in match ids, e.g. "WC2018"
    name: str
    year: int
    gender: str  # "male" or "female", matching the original `category` column
    organiser: str  # who chose the award winner
    sb_competition_id: int
    sb_season_id: int
    wiki_pages: Tuple[str, ...]


def _pages(base: str, groups: str) -> Tuple[str, ...]:
    """Wikipedia keeps each group, the knockout rounds and the final on separate pages."""
    group_pages = tuple(f"{base} Group {letter}" for letter in groups)
    return group_pages + (f"{base} knockout stage", f"{base} final")


TOURNAMENTS: List[Tournament] = [
    Tournament("WC2018", "FIFA World Cup", 2018, "male", "FIFA", 43, 3, _pages("2018 FIFA World Cup", "ABCDEFGH")),
    Tournament("WC2022", "FIFA World Cup", 2022, "male", "FIFA", 43, 106, _pages("2022 FIFA World Cup", "ABCDEFGH")),
    Tournament("EURO2020", "UEFA European Championship", 2021, "male", "UEFA", 55, 43, _pages("UEFA Euro 2020", "ABCDEF")),
    Tournament("EURO2024", "UEFA European Championship", 2024, "male", "UEFA", 55, 282, _pages("UEFA Euro 2024", "ABCDEF")),
    Tournament("COPA2024", "Copa América", 2024, "male", "CONMEBOL", 223, 282, _pages("2024 Copa América", "ABCD")),
    Tournament("AFCON2023", "Africa Cup of Nations", 2024, "male", "CAF", 1267, 107, _pages("2023 Africa Cup of Nations", "ABCDEF")),
    Tournament("WWC2019", "FIFA Women's World Cup", 2019, "female", "FIFA", 72, 30, _pages("2019 FIFA Women's World Cup", "ABCDEF")),
    Tournament("WWC2023", "FIFA Women's World Cup", 2023, "female", "FIFA", 72, 107, _pages("2023 FIFA Women's World Cup", "ABCDEFGH")),
    Tournament("WEURO2022", "UEFA Women's Championship", 2022, "female", "UEFA", 53, 106, _pages("UEFA Women's Euro 2022", "ABCD")),
    Tournament("WEURO2025", "UEFA Women's Championship", 2025, "female", "UEFA", 53, 315, _pages("UEFA Women's Euro 2025", "ABCD")),
]
