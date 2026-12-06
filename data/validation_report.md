# Validation report

Written by `python -m pipeline.validate`. Do not edit by hand.

Structural checks: **all passed** on 492 matches / 984 rows.

## Labels compared with the original file

Rows matched to the original: 256 of 256.

| Year | Matches | Same award team | Different |
|---|---|---|---|
| 2018 | 64 | 58 | 6 |
| 2022 | 64 | 64 | 0 |

Every disagreement (new label first):

| Date | Match | New: award winner (team) | Original said |
|---|---|---|---|
| 2018-06-15 | Egypt v Uruguay | Mohamed El Shenawy (Egypt) | Uruguay |
| 2018-06-15 | Morocco v Iran | Amine Harit (Morocco) | Iran |
| 2018-06-15 | Portugal v Spain | Cristiano Ronaldo (Portugal) | Spain |
| 2018-06-17 | Mexico v Germany | Hirving Lozano (Mexico) | Germany |
| 2018-06-26 | Croatia v Iceland | Milan Badelj (Croatia) | Iceland |
| 2018-07-01 | Denmark v Croatia | Kasper Schmeichel (Denmark) | Croatia |

## StatsBomb statistics compared with FIFA's (2018 only)

Same match, same team, two publishers. `corr` near 1 means the two
sources rank teams the same way even where the counting rules differ.

| New column | FIFA column | corr | mean (new) | mean (FIFA) |
|---|---|---|---|---|
| goals | Goal Scored | 1.000 | 1.32 | 1.32 |
| possession_pct | Ball Possession % | 0.976 | 50.00 | 50.00 |
| attempts | Attempts | 0.980 | 13.02 | 12.59 |
| on_target | On-Target | 0.982 | 3.80 | 3.91 |
| off_target | Off-Target | 0.889 | 5.65 | 5.27 |
| blocked | Blocked | 0.945 | 3.57 | 3.36 |
| corners | Corners | 0.975 | 4.52 | 4.72 |
| offsides | Offsides | 0.956 | 1.30 | 1.34 |
| free_kicks | Free Kicks | 0.809 | 10.18 | 14.89 |
| saves | Saves | 0.972 | 2.62 | 2.73 |
| passes | Passes | 0.988 | 491.26 | 462.65 |
| pass_accuracy_pct | Pass Accuracy % | 0.898 | 78.16 | 82.55 |
| fouls_committed | Fouls Committed | 0.945 | 14.66 | 13.55 |
| yellow_cards | Yellow Card | 0.939 | 1.60 | 1.74 |
| red_cards | Red | 1.000 | 0.02 | 0.02 |
| own_goals | Own goals | 1.000 | 0.09 | 0.09 |
