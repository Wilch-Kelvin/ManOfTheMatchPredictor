# The combined Man of the Match dataset

**Author:** Kelvin Wilch

This document explains the dataset in `data/motm_dataset.csv`: what is in it,
where every part came from, how it was built, and **why** each decision was
made. It is written so that someone marking the project, or me in six months,
can check every step.

## Contents

1. [Summary](#1-summary)
2. [Why a new dataset was needed](#2-why-a-new-dataset-was-needed)
3. [Sources: what was used and what was rejected](#3-sources-what-was-used-and-what-was-rejected)
4. [Which tournaments are included, and why](#4-which-tournaments-are-included-and-why)
5. [How the dataset is built](#5-how-the-dataset-is-built)
6. [Decision log](#6-decision-log)
7. [Quality checks and what they found](#7-quality-checks-and-what-they-found)
8. [Column reference](#8-column-reference)
9. [Using the dataset for machine learning](#9-using-the-dataset-for-machine-learning)
10. [Limitations](#10-limitations)
11. [Files](#11-files)
12. [Credits and licences](#12-credits-and-licences)
13. [New concepts used here](#13-new-concepts-used-here)

## 1. Summary

| | Original dataset | Combined dataset |
|---|---|---|
| File | `world_cup_team_statistics.csv` | `data/motm_dataset.csv` |
| Tournaments | 2 (men's World Cups 2018, 2022) | 10 (men's and women's, 4 confederations) |
| Matches | 128 | **492** |
| Rows (two per match) | 256 | **984** |
| Statistics per team | 19 shared columns | 29, plus the opponent's 29 on the same row |
| Label | FIFA Man of the Match (team) | Official Player of the Match (team), same meaning |
| Statistics source | FIFA (2018) and FIFA (2022), different methods | StatsBomb events, **one method for every row** |

The question the model answers has not changed:

> For a finished match, given both teams' statistics, **which of the two teams**
> did the official Player of the Match come from?

Everything is in **one CSV file**, so a model can be trained from a single
`pd.read_csv("data/motm_dataset.csv")`.

## 2. Why a new dataset was needed

The original dataset has 128 matches. Because both rows of a match are two
views of one decision, 128 is the real sample size, not 256. With a 20% test
set that is 26 test matches, so **one match is worth almost 4 percentage
points** of accuracy. Two models that differ by one or two matches cannot be
told apart, and results jump around depending on which matches land in the
test set.

A quick check with the same simple model (logistic regression on the
difference between the two teams' statistics, goals excluded, 5-fold
cross-validation split by match):

| Data | Matches | Match accuracy | Spread between folds |
|---|---|---|---|
| World Cups 2018 + 2022 only | 128 | 73.4% | ± 8.2 points |
| All 10 tournaments | 492 | 83.3% | ± 2.6 points |

The larger dataset gives both a better model and a much more **stable**
estimate (the spread shrinks to about a third). This was a quick check, not
the final experiment; the notebook does the full evaluation (99 test matches,
plus leave-one-tournament-out) and its results are summarised in README.md.

## 3. Sources: what was used and what was rejected

### Used

| Source | What it provides | Why it was chosen |
|---|---|---|
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | Every on-ball event (passes, shots, tackles, cards...) for every match of the 10 tournaments, plus line-ups | Free, published on GitHub for research and education, and complete for whole tournaments. One provider with one set of definitions for all 492 matches. |
| Wikipedia tournament pages (group, knockout and final pages) | The official Player of the Match for each match, with a citation to FIFA / UEFA / CONMEBOL / CAF | The organisers publish the award in different places and formats; Wikipedia records all of them in one template, and each entry cites the official announcement. |
| `world_cup_team_statistics.csv` (my original file) | 2018 and 2022 labels and FIFA statistics | Used to **check** the new dataset, not as a source of rows (see decision D1). |

### Rejected (from the list of candidate sources)

| Candidate | Why it was not used |
|---|---|
| FIFA World Cup 2026 (Kaggle) | No Man of the Match column, and StatsBomb has no 2026 events yet, so its statistics would come from a different provider. Could be added later as a separate test set. |
| World Cups 1930–2022 (Kaggle) | Results and line-ups only, no match statistics, and the official award only exists from 2002. Nothing to train on. |
| API-Football | Its "best player" is a rating, not the official award, so the label would mean something different. The free tier is 100 requests a day. |
| Sofascore, WhoScored, Premier League site | Their terms of service forbid scraping, WhoScored actively blocks it, and their "man of the match" is a formula rating or a fan vote, not an official award. |
| `World Cup 2018 Dataset.csv` (attached) | It describes each team **before** the 2018 tournament (FIFA rank, past titles, head-to-head history), not what happened in a match. It exists for one tournament only. Kept in `data/original/` for reference. |
| `Fifa_world_cup_matches.csv` (attached) | FIFA's 2022 match statistics. Kept in `data/original/`. Not used as rows because the other 8 tournaments cannot have the same FIFA-specific columns (e.g. "line breaks", "offers to receive"). |

## 4. Which tournaments are included, and why

A tournament is included only if **both** of these hold:

1. StatsBomb has event data for **every** match of it, so every row's
   statistics are computed the same way.
2. The organiser named an official Player of the Match for **every** match,
   so the label means the same thing on every row.

| Key | Tournament | Played | Gender | Award given by | Matches |
|---|---|---|---|---|---|
| WC2018 | FIFA World Cup | 2018 | male | FIFA | 64 |
| WC2022 | FIFA World Cup | 2022 | male | FIFA | 64 |
| EURO2020 | UEFA European Championship | 2021 | male | UEFA | 51 |
| EURO2024 | UEFA European Championship | 2024 | male | UEFA | 51 |
| COPA2024 | Copa América | 2024 | male | CONMEBOL | 32 |
| AFCON2023 | Africa Cup of Nations | 2024 | male | CAF | 52 |
| WWC2019 | FIFA Women's World Cup | 2019 | female | FIFA | 52 |
| WWC2023 | FIFA Women's World Cup | 2023 | female | FIFA | 64 |
| WEURO2022 | UEFA Women's Championship | 2022 | female | UEFA | 31 |
| WEURO2025 | UEFA Women's Championship | 2025 | female | UEFA | 31 |
| | | | | **Total** | **492** |

StatsBomb also has club competitions (e.g. Champions League) and older World
Cups (1958–1990). They fail rule 2 (no official per-match award in the
data period, or not for every match), so they are left out.

## 5. How the dataset is built

The code is in `pipeline/`. Each file has one job:

| File | Job |
|---|---|
| `tournaments.py` | The list of 10 tournaments: StatsBomb ids and Wikipedia page names. |
| `sources.py` | Downloads files and caches them in `data/cache/` (compressed), so a rebuild is fast and works offline. |
| `team_stats.py` | Turns one match's events into one row of statistics per team. Pure functions, no downloads. |
| `potm_labels.py` | Reads the award from Wikipedia and finds the player in the StatsBomb line-ups. Pure functions. |
| `build_dataset.py` | Runs the steps below and writes the CSV and the build report. |
| `validate.py` | Checks the result and compares it with the original file. |

Steps for each tournament:

1. **List the matches** from StatsBomb and download each match's events and
   line-ups.
2. **Compute statistics** for both teams from the events (same rules for
   every match, see the [column reference](#8-column-reference)).
3. **Read the awards**: each Wikipedia page is cut into one block per match.
   The block's date comes from its match box and the award from the bold
   "Man of the Match:" / "Player of the Match:" line.
4. **Attach each award to a match and team**: the award winner's name is
   looked up among the players in the line-ups of matches played that day.
   Finding the player identifies both the match and the team.
5. **Write two rows per match**, label `1` on the award team's row and `0` on
   the other.

### How to rebuild

```bash
source ../env/bin/activate           # the project's virtual environment
pip install -r requirements.txt
python -m pipeline.build_dataset     # about 2 minutes the first time, seconds after
python -m pipeline.validate          # stops with an error if any check fails
python -m pytest                     # unit tests
```

`python -m pipeline.build_dataset --only WC2018 EURO2024` builds a subset.

## 6. Decision log

Each decision, the reason for it, and what it costs.

**D1. Rebuild 2018 and 2022 from StatsBomb instead of reusing the FIFA rows.**
If 128 matches had FIFA statistics and 364 had StatsBomb statistics, the two
providers' different counting rules would become a hidden signal: a model
could partly learn *which provider* a row came from. Using one provider for
every row removes that. *Cost:* the FIFA-only columns are lost (`Distance
Covered`, FIFA's line-break metrics). The original file is still used to
check the new one (section 7).

**D2. Compute the statistics from raw events.**
StatsBomb publishes events, not totals. Writing the counting rules ourselves
(in `team_stats.py`) means every rule is visible and unit tested, e.g.
"a shot that hits the post is off target", "a completed pass is a pass with
no outcome".

**D3. The label is the official award only.**
Ratings (WhoScored, Sofascore) and fan votes (Premier League) measure
something else. Mixing them would give the model three different targets.
Every label here was chosen by the tournament organiser.

**D4. Find the award winner in the line-ups, not by country name.**
Country names differ between sources ("Korea Republic" / "South Korea",
"Ivory Coast" / "Côte d'Ivoire", "Cape Verde" / "Cape Verde Islands"). A
player's name only has to be found among the ~50 players who played that
day. The country written next to the name is kept in `award_country_on_page`
as a cross-check, and it agreed with the team for every label.

**D5. Look one day either side of the date.**
StatsBomb stores some kick-off dates in UTC while Wikipedia uses local time,
so an evening match in the USA (Copa América 2024) is dated the next day in
StatsBomb. A team never plays on two consecutive days, so the wider window
cannot pick the wrong match of the same team.

**D6. Refuse to guess.**
If a name fits two matches equally well, the award is reported as a problem
instead of being assigned. Four winners whose names are spelled differently
in StatsBomb (Nwabili/Nwabali, Angeldahl/Angeldal, Guima/Guimarães, and Sophia
Smith, who now plays as Sophia Wilson) were placed by their country instead,
which is safe because only one match that day involved that country. They are
marked `matched by country` in `label_method`.

**D7. One manual label, with its reasoning written down.**
Wikipedia's block for Netherlands v Argentina (2022 quarter-final) has no
award line. The same page says Lionel Messi won five Player of the Match
awards at that World Cup; the other four are already labelled, so this
match is the fifth. The entry is in `data/labels/manual_overrides.csv` with
its source and reasoning. It is the only hand-entered label.

**D8. Penalty shoot-outs are kept out of the match statistics.**
A shoot-out is not open play. Its kicks would inflate attempts, on-target
shots and saves. Shoot-out goals get their own column, `shootout_goals`.

**D9. Every row also carries the opponent's statistics (`opp_` columns).**
The award is decided by comparing the two teams, so the most useful features
are differences ("had 5 more shots than the opponent"). With both sides on
one row, a feature like `attempts - opp_attempts` is one line of pandas, and
the model can be built from a single file.

**D10. Include the women's tournaments, with a `gender` column.**
The question and the award are identical, and including them adds 178
matches. The `gender` column (named `category` in the original file) lets the
notebook report results separately or train on one gender only.

**D11. `year` is the year the tournament was played.**
Euro 2020 was played in 2021 and AFCON 2023 in early 2024. The tournament's
official name is kept in `tournament`; `year` is when the matches happened.

**D12. One name per country.**
StatsBomb marks women's teams differently ("Spain Women's", "Cameroon W",
"WNT Finland") and spells South Korea two ways. These are cleaned so a
country has one name (and South Korea matches the original file).

**D13. Missing means missing.**
A team that did not score has no first-goal minute. That is stored as empty
(`NaN`), not `0`, because 0 would mean "scored in the first minute".

## 7. Quality checks and what they found

Full output: `data/build_report.md` and `data/validation_report.md`.

**Structure (checked automatically, the build fails otherwise).** Every match
has exactly two rows and exactly one award team; the team and opponent
columns mirror each other; every `opp_` column equals the other row's value.

**Goals.** For all 492 matches, the goals counted from the events equal the
official final score. This is a strong sign the event data is complete.

**Labels against the original file.**

| Year | Matches | Same award team | Different |
|---|---|---|---|
| 2018 | 64 | 58 | 6 |
| 2022 | 64 | 64 | 0 |

The 6 differences are all in 2018, and in each one the **new label is
correct**. They are well-documented awards: Mohamed El Shenawy (Egypt v
Uruguay), Amine Harit (Morocco v Iran), Cristiano Ronaldo's hat-trick
(Portugal v Spain), Hirving Lozano's winner (Mexico v Germany), Milan Badelj
(Croatia v Iceland) and Kasper Schmeichel's three penalty saves (Denmark v
Croatia). So the original 2018 file had about **9% wrong labels**, which also
means the earlier results were measured against some wrong answers.

**Statistics against FIFA's (2018).** Same matches, two providers:

| Statistic | Correlation | Note |
|---|---|---|
| goals, own goals, red cards | 1.00 | identical |
| passes, on target, attempts, possession, corners, saves | 0.97–0.99 | same picture, small counting differences |
| offsides, blocked, fouls, yellow cards | 0.94–0.96 | |
| pass accuracy, off target | 0.89–0.90 | StatsBomb is stricter about what counts as a completed pass |
| free kicks | 0.81 | FIFA counts free kicks *awarded*; here it is free kicks *taken* as a pass or shot |

**Label matching quality** (`label_method` column):

| How the award was placed | Matches |
|---|---|
| exact name match (3/3) | 455 |
| all words of the name found (2/3) | 24 |
| surname + first initial (1/3) | 8 |
| by country (name spelled differently) | 4 |
| manual, with written reasoning | 1 |

All 13 matches below 2/3 were checked by hand and are correct.

## 8. Column reference

Each row is **one team in one match**. 79 columns.

### Identifiers and context (not model inputs)

| Column | Meaning |
|---|---|
| `match_id` | `<tournament>-<number>`, e.g. `WC2018-001`. Same on both rows of a match. **Use this to split data.** |
| `statsbomb_match_id` | StatsBomb's id, to trace a row back to the raw events |
| `tournament`, `competition`, `year`, `gender`, `stage`, `match_date` | Which match this is |
| `team`, `opponent` | Country names |
| `is_home` | 1 if StatsBomb lists this team first. Tournaments are mostly at neutral venues, so this means little |

### Score columns (they reveal the result: see section 9)

| Column | Meaning |
|---|---|
| `team_score`, `opponent_score` | Official score after extra time, not counting a shoot-out |
| `goals` | Goals counted from events (always equals `team_score`) |
| `own_goals` | Own goals this team's players scored (they count for the opponent) |
| `first_goal_minute` | Minute of this team's first goal; empty if it did not score |
| `went_to_shootout`, `shootout_goals` | Whether there was a penalty shoot-out, and this team's goals in it |

### Match statistics (open play, shoot-out excluded)

| Column | Meaning |
|---|---|
| `possession_pct` | Share of on-ball time, 0–100; the two teams sum to 100 |
| `attempts` | All shots |
| `on_target` | Shots that scored or were saved |
| `off_target` | Shots that missed, including hitting the post |
| `blocked` | Shots blocked by an outfield player |
| `xg` | Expected goals: the summed chance quality of all shots (StatsBomb's model) |
| `corners`, `offsides`, `free_kicks` | Corners taken, offsides (pass offside + offside events), free kicks taken |
| `saves` | Saves by this team's goalkeeper |
| `passes`, `passes_completed`, `pass_accuracy_pct` | All passes, completed passes, and completed / all × 100 |
| `key_passes` | Passes that led straight to a shot |
| `crosses` | Crossed passes |
| `dribbles_completed` | Successful take-ons |
| `tackles`, `interceptions`, `pressures`, `ball_recoveries`, `clearances` | Defensive actions |
| `fouls_committed`, `yellow_cards`, `second_yellow_cards`, `red_cards` | Discipline |

### Opponent statistics

`opp_<column>` for every column in the two tables above: the same value as
the other row of the match.

### Label and label audit trail

| Column | Meaning |
|---|---|
| `man_of_the_match` | **The label.** 1 = the award winner played for this team, 0 = for the opponent |
| `award_team`, `award_player` | Who won it (contains the answer, never a model input) |
| `award_country_on_page` | The country written next to the name on Wikipedia (cross-check) |
| `label_source` | The page the award was read from |
| `label_method` | How the award was matched to the team (section 7) |
| `stats_source` | Always `StatsBomb Open Data (events)` |

## 9. Using the dataset for machine learning

**The label is balanced by design:** each match has one `1` and one `0`.

**Split by `match_id`, never by row.** The two rows of a match mirror each
other. If one is in training and the other in testing, the model has seen the
answer. `GroupKFold` or `GroupShuffleSplit` with `groups=df["match_id"]` does
this. The notebook's `split_by_match` function works this way and
stratifies by `tournament`.

**Pick one team per match.** Score both rows and choose the higher score,
exactly as the notebook's `match_predictions` does.

**Columns that leak the result.** The award usually goes to the side that won,
so these make the task much easier and should be left out of the main
("how did the team play?") model, just as `Goal Scored` was before:
`goals`, `team_score`, `opponent_score`, `own_goals`, `first_goal_minute`,
`shootout_goals` (and their `opp_` versions).

**`xg` is a judgement call.** It is not the score, but it measures chance
quality, which is closely related to goals. The notebook treats it as a score
column.

**Shots on target + saves rebuild the score.** A team's goals are roughly its
shots on target minus the ones the other goalkeeper saved, so
`(on_target - opp_on_target) + (saves - opp_saves)` equals the goal
difference in 83% of rows (correlation 0.98). A model that is meant to be
goal-free has to drop `saves` (or `on_target`) too. The notebook shows this in
its section 5.5.

**Never use as inputs:** `man_of_the_match`, `award_*`, `label_*`, `match_id`,
`statsbomb_match_id`, `team`, `opponent`, `match_date`, `stats_source`.

**Good extra experiments the larger dataset now allows:**

- *Leave one tournament out*: train on 9, test on the 10th. Shows whether the
  model works on a competition it has never seen.
- *Men's vs women's*: train on one, test on the other.
- *Feature engineering*: `attempts - opp_attempts` etc. In the quick check in
  section 2, difference features were used.

Starting point:

```python
import pandas as pd

df = pd.read_csv("data/motm_dataset.csv")
LEAKS = ["goals", "team_score", "opponent_score", "own_goals", "first_goal_minute", "shootout_goals"]
STATS = ["possession_pct", "attempts", "on_target", "off_target", "blocked", "corners",
         "offsides", "free_kicks", "saves", "passes", "pass_accuracy_pct", "key_passes",
         "crosses", "dribbles_completed", "tackles", "interceptions", "pressures",
         "ball_recoveries", "clearances", "fouls_committed", "yellow_cards", "red_cards"]
X = pd.DataFrame({f"{c}_diff": df[c] - df[f"opp_{c}"] for c in STATS})
y = df["man_of_the_match"]
groups = df["match_id"]
```

## 10. Limitations

- **492 matches is still a modest dataset.** It is about four times the
  original and enough for logistic regression, random forests and gradient
  boosting, but not for deep learning.
- **Different competitions, different award panels.** FIFA, UEFA, CONMEBOL
  and CAF each choose their winner their own way. The award means the same
  thing ("best player of the match") but the judges differ. Leave-one-
  tournament-out testing shows how much that matters.
- **No physical data.** Distance covered and sprints are not in StatsBomb's
  open events, so those FIFA columns are gone.
- **Statistics differ slightly from official figures.** They are computed
  from events (section 7), so they will not match the numbers on FIFA's or
  UEFA's websites exactly. They are consistent across all rows, which is what
  matters for the model.
- **Labels rely on Wikipedia copying the official announcements.** Each entry
  cites the official source, the 2022 labels matched an independent file
  perfectly, and the 2018 differences were in Wikipedia's favour. Mistakes
  are still possible; `label_source` makes each one checkable.
- **Possession is approximate.** It is the share of on-ball time from event
  durations (correlation 0.98 with FIFA's figure).

## 11. Files

| Path | What it is |
|---|---|
| `data/motm_dataset.csv` | **The dataset.** 984 rows × 79 columns |
| `data/labels/player_of_the_match.csv` | One row per match: who won the award, where it was read, how it was matched |
| `data/labels/manual_overrides.csv` | The one hand-entered label, with its reasoning |
| `data/build_report.md` | Matches per tournament and any build problems (currently none) |
| `data/validation_report.md` | Structural checks and the comparison with the original file |
| `data/original/` | The two files supplied at the start, kept unchanged for reference |
| `data/cache/` | Downloaded raw data (about 130 MB). Safe to delete; it is re-downloaded on the next build |
| `pipeline/` | The code that builds and checks the dataset |
| `tests/` | Unit tests (`python -m pytest`) |
| `world_cup_team_statistics.csv` | The original 128-match dataset, unchanged |

## 12. Credits and licences

- Match events: **StatsBomb Open Data**, used under its user agreement, which
  allows research and education use with attribution: *"Data provided by
  StatsBomb"*. Credit StatsBomb in the project report and slides.
- Award winners: **Wikipedia** tournament pages (CC BY-SA), which cite the
  official FIFA, UEFA, CONMEBOL and CAF announcements.

## 13. New concepts used here

- **Event data:** instead of totals ("12 shots"), a list of every action in a
  match with who, when, where and how it ended. Totals are computed from it,
  so the counting rules are under our control.
- **Data provenance:** recording where every value came from
  (`label_source`, `stats_source`, `label_method`) so any row can be traced
  and checked.
- **Source bias / confounding:** if different rows come from different
  providers, the model can learn the provider instead of the football. One
  source for all statistics avoids it.
- **Entity matching:** deciding that two differently written records refer to
  the same thing (a Wikipedia name and a StatsBomb player). Here it is done
  with name scores and a rule to refuse ambiguous cases instead of guessing.
- **Label noise:** wrong labels in training or test data. The 6 corrected
  2018 labels are an example; they cap how accurate any model can look.
- **Grouped splitting:** keeping related rows (both teams of a match) on the
  same side of a train/test split so the test set really is unseen.
- **Leave-one-group-out evaluation:** testing on a whole tournament the model
  never saw, to measure how well it generalises to a new competition.
