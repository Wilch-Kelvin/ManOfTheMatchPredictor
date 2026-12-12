# Man of the Match team predictor

**Author:** Kelvin Wilch

A machine learning project that answers one question:

> For each finished international tournament match, look at both teams' match statistics and pick **which of the two teams** the official Player of the Match came from.

It does not name the player, it does not forecast before kick-off, and it does not ask "did the winning team get the award?". Who won is never part of the label.

This file explains the whole project: what is in it, how to run it, and what every part of the notebook does and why. The model lives in one notebook, `MOTM_predictor.ipynb`, and follows the same five phases as this guide. How the dataset was built is explained separately in [DATASET.md](DATASET.md).

## Contents

1. [Project files](#project-files)
2. [How to run it](#how-to-run-it)
3. [The data](#the-data)
4. [Phase 1: Data audit](#phase-1-data-audit)
5. [Phase 2: Features and split](#phase-2-features-and-split)
6. [Phase 3: Baseline](#phase-3-baseline)
7. [Phase 4: Training and tuning](#phase-4-training-and-tuning)
8. [Phase 5: Evaluation](#phase-5-evaluation)
9. [Results](#results)
10. [Compared with the first version](#compared-with-the-first-version)
11. [Limitations](#limitations)
12. [Function reference](#function-reference)
13. [Glossary](#glossary)

## Project files

| File | What it is |
|---|---|
| `MOTM_predictor.ipynb` | The model: data checks, features, baseline, models, evaluation and conclusions. Every section starts with a note on what it does and why, and every code cell has inline comments. |
| `motm_dataset.csv` | **The dataset the notebook uses:** 492 matches from 10 tournaments, 984 team rows, 79 columns. It sits next to the notebook so both can be uploaded to one Colab folder. `python -m pipeline.build_dataset` writes a fresh copy to `data/motm_dataset.csv`. |
| `DATASET.md` | How the dataset was built, where every column comes from, and the reason for every decision. |
| `pipeline/` | The code that builds and checks the dataset (`python -m pipeline.build_dataset`, `python -m pipeline.validate`). |
| `tests/` | Unit tests for the dataset pipeline (`python -m pytest`). |
| `data/original/`, `world_cup_team_statistics.csv` | The files the project started from, kept for reference and for the comparison in DATASET.md. |
| `README.md` | This guide. |

## How to run it

You need Python 3.9 or newer.

```bash
# 1. Create and activate a virtual environment (once)
python3 -m venv env
source env/bin/activate

# 2. Install the libraries
pip install -r requirements.txt

# 3. Open the notebook, then choose "Run All"
jupyter notebook MOTM_predictor.ipynb
```

The notebook loads `motm_dataset.csv` by a relative path, so run it from the project folder (in Colab, upload the notebook and the CSV to the same folder). A full run takes about ten seconds. Every random step uses the seed `42`, so the numbers are the same on every run.

To run it without opening a browser:

```bash
jupyter nbconvert --to notebook --execute --inplace MOTM_predictor.ipynb
```

If any `assert` or "Self-check" cell fails, the run stops with an error at that cell. That is deliberate: see [Self-checks](#self-checks).

The dataset is already in the repository. Rebuilding it is only needed to change it: see DATASET.md, section 5.

## The data

`motm_dataset.csv` combines 10 tournaments, men's and women's:

| Tournament | Matches | | Tournament | Matches |
|---|---|---|---|---|
| World Cup 2018 | 64 | | Women's World Cup 2019 | 52 |
| World Cup 2022 | 64 | | Women's World Cup 2023 | 64 |
| Euro 2020 | 51 | | Women's Euro 2022 | 31 |
| Euro 2024 | 51 | | Women's Euro 2025 | 31 |
| Copa América 2024 | 32 | | | |
| Africa Cup of Nations 2023 | 52 | | **Total** | **492** |

Each match appears as **two rows**, one per team. The two rows mirror each other: if one says `team = Russia, opponent = Saudi Arabia`, the other says `team = Saudi Arabia, opponent = Russia`. Each row also carries the opponent's statistics, in columns that start with `opp_`.

The label column is `man_of_the_match`:

- `1` on the row of the team that supplied the award winner;
- `0` on the other row.

So each match has exactly one `1` and one `0`, and the label is balanced (492 of each) by construction.

**The key idea of the project:** the real sample size is **492 matches**, not 984 independent rows. The two rows of a match are two views of one decision. Because of that, the data is *split* by match, *cross-validated* by match and *scored* by match.

| Group of columns | Examples | Used as model input? |
|---|---|---|
| Match statistics | `attempts`, `on_target`, `possession_pct`, `passes` | Yes, as team-minus-opponent differences |
| Score columns | `goals`, `own_goals`, `shootout_goals`, `xg` | Only in the "with goals" feature set |
| The label | `man_of_the_match` | Never. It is the answer key. |
| Award details | `award_team`, `award_player` | Never. They contain the answer. |
| Identifiers | `team`, `opponent`, `match_date`, `match_id`, `tournament` | No. They say who played, not how. |
| Source notes | `label_source`, `label_method`, `stats_source` | No. Kept for auditing only. |

**Why this dataset and not the original 128-match file:** with 26 test matches, one match was worth almost 4 percentage points, so no comparison could be trusted. Building the new file also showed that 6 of the 64 labels for 2018 in the original file were wrong. The full story is in DATASET.md.

## Phase 1: Data audit

**Goal:** prove the file has the shape the rest of the project assumes, before any modelling.

### 1.1 Load and look

`pd.read_csv` reads the file into a table. The cell prints the shape (`(984, 79)`), the number of matches (492), the matches per tournament and the label counts (492 ones, 492 zeros).

### 1.2 Structure checks

A series of `assert` statements. Each one states a rule and stops the notebook if the rule is broken:

```python
match_check = df.groupby("match_id").agg(
    rows=(TARGET, "size"),                  # how many rows the match has
    positive_labels=(TARGET, "sum"),        # how many of them are labelled 1
    tournaments=("tournament", "nunique"),  # how many different tournaments appear
)
assert (match_check["rows"] == 2).all()             # exactly two teams per match
assert (match_check["positive_labels"] == 1).all()  # exactly one team supplied the winner
```

It also checks that the key columns have no gaps, that the label is only ever 0 or 1, that no team appears twice in a match, that the two rows of every match name each other as opponent, and that each row's `opp_` statistics are the other row's own statistics.

**Why:** if one match had a missing row or two winners, the match-level scoring later would be wrong without any visible error. An assert turns a silent problem into a loud one.

### 1.3 Missing values, sources and differences between tournaments

The cell counts the gaps per column, confirms that every row has the same statistics source, shows how each label was matched to its team, compares a few statistics across tournaments, and shows how often the award went to the side that scored more, per gender.

**What it found:**

- The only gaps are expected ones: `first_goal_minute` is empty for the 301 team rows that did not score. No statistic has a gap.
- Every row was counted from StatsBomb events with the same rules, so the problem of the first version (2018 and 2022 measuring possession differently) is gone.
- 455 of the 492 labels were matched by an exact name, 32 by a close name, 4 by country and 1 by hand.
- The women's game looks a little different: lower pass accuracy (71 to 75% against 78 to 83%), and the award goes to the side that scored more more often (82% against 70%).

## Phase 2: Features and split

### 2.1 Feature lists

A "feature" is an input column. Each statistic is turned into a **difference** between the team and its opponent:

```python
for stat in STATS:
    df[f"{stat}_diff"] = df[stat] - df[f"opp_{stat}"]
```

**Why differences:** the award is a comparison between the two teams, so what matters is "5 more shots than the opponent", not "12 shots". The two rows of a match become exact mirrors (+5 and −5), which an assert checks. And 27 differences are fewer inputs than 54 raw columns.

The notebook then defines two lists:

```python
FEATURES_WITH_GOALS = [f"{stat}_diff" for stat in STATS]   # 27 columns
SCORE_LEAK_COLUMNS = ["goals_diff", "own_goals_diff", "shootout_goals_diff", "xg_diff"]
FEATURES_NO_GOALS = [c for c in FEATURES_WITH_GOALS if c not in SCORE_LEAK_COLUMNS]  # 23
```

**Why two lists:** the award usually goes to the side that scored more, so goals nearly reveal the answer. A model that sees goals mostly learns "who scored more".

| Feature set | Columns | What it tests |
|---|---|---|
| with goals | all 27 | How well the award can be predicted with everything available |
| no goals | 23 (the 27 minus the four score columns) | Whether **how a team played** predicts the award |

The **no-goals** model is the main one, because it asks the more interesting question. `xg` (expected goals) goes with the score columns because it measures chance quality and tracks the scoreline closely. (Section 5.5 shows that this is still not enough to keep the score out.)

Left out of both sets: `passes_completed` (already covered by `passes` and `pass_accuracy_pct`) and `first_goal_minute` (empty for teams that did not score, and part of the scoreline).

### 2.2 The split by match

```python
def split_by_match(frame, test_size=0.20, random_state=RANDOM_STATE):
    match_meta = frame[["match_id", "tournament"]].drop_duplicates("match_id")
    train_ids, test_ids = train_test_split(
        match_meta["match_id"], test_size=test_size,
        random_state=random_state, stratify=match_meta["tournament"],
    )
    train = frame[frame["match_id"].isin(train_ids)].copy()
    test = frame[frame["match_id"].isin(test_ids)].copy()
    return train, test
```

How it works, step by step:

1. Make a table with one line per match (its id and its tournament).
2. Split the list of **match ids** 80/20, not the rows.
3. Pull back the team rows for each side. Both rows of a match share its id, so they land on the same side.

| | Matches | Team rows |
|---|---|---|
| Training | 393 | 786 |
| Test | 99 | 198 |

**Why split by match:** the two rows of a match mirror each other. If one went to training and the other to testing, the model would have seen the opponent's side of a test match, which is peeking at the answer.

**Why `stratify` by tournament:** it keeps each tournament's share equal on both sides (for example 13 test matches from each World Cup and 6 from each Women's Euro), so the test set cannot end up mostly one competition by chance.

A country can appear on both sides (Brazil in a training match and a different Brazil match in the test set). That is fine. It is the *match* that must not be shared.

**What 99 test matches means:** one match is worth about **1 percentage point** of accuracy (it was 3.85 with the old file). A gap of one or two matches is still noise, but a gap of five or more means something.

## Phase 3: Baseline

### 3.1 Scoring one pick per match

The question is "which of the two teams?", so there must be exactly one pick per match. `match_predictions` enforces that:

1. Attach one score to every team row.
2. Sort inside each match by score, highest first (an exact tie goes to the alphabetically first team, so the result never changes between runs).
3. Keep the top row of each match as the pick.
4. Find the true answer (the row labelled 1) and compare.

It returns one row per match with `predicted_team`, `selected_score`, `actual_team`, `tournament`, `gender` and `correct`. `match_accuracy` is the share of `correct` matches.

**Why not ordinary row accuracy:** scoring rows one at a time allows impossible answers, such as predicting `1` for both teams of a match. Comparing the two scores inside a match forces exactly one winner.

Every method, the baseline and all the models, is graded by these same two functions.

### 3.2 The baseline rule

A hand-written rule with **no training**:

1. the team with more **goals**;
2. if level, the team with more **shots on target**;
3. if still level, the team with more **possession**;
4. if still level, a **coin flip with a fixed seed**.

```python
ranked = ranked.sort_values(["match_id", *BASELINE_ORDER, "_coin"])
picked_rows = ranked.groupby("match_id")["_row"].last().to_numpy()
```

Sorting by several columns compares them one after another, the way a dictionary sorts words letter by letter. After the sort, the last row of each match is the team that ranks highest, so that row is the pick. The function returns `1` for the picked row and `0` for the other, which `match_predictions` can grade like any model's scores.

**Why a baseline:** an accuracy number means nothing on its own. The baseline is the yardstick. It is not a training stage and it learns nothing. A model earns its place only if it beats the rule. Random picking would get about 50%.

The tie-break chain belongs to the baseline only. The models learn for themselves how much each statistic matters.

`drawn_match_ids` returns the matches where both teams scored the same number of goals (after extra time; a shoot-out does not count). Those are the matches goals cannot decide.

### 3.3 Baseline on the training matches

The rule is right on **85.2%** of the 393 training matches, and on **41 of the 88** drawn ones, which is a coin flip. There are now enough draws (88 against 20 before) to test whether a model can do better when the score is level. The rule's test score is computed in Phase 5, on the same matches as the models and with draws included.

## Phase 4: Training and tuning

### 4.1 The three models

They run from simple to more flexible, to test whether extra flexibility helps.

| Model | How it decides | Preparation steps |
|---|---|---|
| Logistic regression | A weighted sum of the statistics, squashed into a probability between 0 and 1 | imputer, scaler |
| Decision tree | A chain of yes/no questions about the statistics | imputer |
| KNN (k-nearest neighbours) | The `k` most similar training rows vote | imputer, scaler |

Each model is a scikit-learn `Pipeline`: a chain of preparation steps followed by the model.

- **`SimpleImputer(strategy="median")`** fills any missing value with the column's median. There are no gaps today, but the step keeps the model from crashing if one appears.
- **`StandardScaler`** subtracts each column's mean and divides by its spread, so all statistics are on a similar scale. It works per column.
  - KNN **needs** it: it measures distances, and passes (hundreds) would drown out cards (0 to 3).
  - Logistic regression **wants** it: its penalty then treats every statistic fairly, and the weights can be compared.
  - The tree **does not need** it: rescaling a column moves a threshold but does not change the split.

**Why the steps sit inside the pipeline:** they are then fitted only on the rows the model is training on. Fitting a scaler on all the data would leak a little information from the rows being scored.

`positive_scores` returns each row's score for label `1`. It looks up which output column belongs to label `1` instead of assuming it is the second one.

### 4.2 The settings to try

A setting ("hyperparameter") controls how flexible a model is. Too rigid and the model misses real patterns. Too flexible and it memorises the training matches (overfits).

| Model | Setting | Values tried | Meaning |
|---|---|---|---|
| Logistic regression | `C` | 0.01, 0.1, 1, 10, 100 | Small `C` = simpler. `C` is any positive number; it is the model's *output* that lies between 0 and 1. |
| Decision tree | `max_depth` | 2, 3, 4, 5, 6 | How many questions in a row |
| Decision tree | `min_samples_leaf` | 2, 5, 10 | Fewest rows allowed in a final group |
| KNN | `n_neighbors` | 3, 5, 7, 9, 11, 13, 15 | How many neighbours vote (odd, to avoid tied votes) |

`simplicity_key` returns a sort key where lower means simpler: smaller `C`, shallower tree with larger leaves, larger `k`. It is used only to break an exact tie.

### 4.3 Grouped 5-fold cross-validation with `GridSearchCV`

Cross-validation (CV) chooses settings **without touching the test set**. The notebook uses scikit-learn's `GridSearchCV`, which runs k-fold CV for every setting in the grid:

1. Divide the 393 training matches into 5 folds of about 79 matches. Both rows of a match stay in the same fold (`GroupKFold`, with `groups=match_id`).
2. Hold out one fold and train on the other four.
3. Rotate until every fold has been held out once.
4. Average the 5 scores. That is the setting's CV score.
5. Refit the winning setting on all 393 training matches.

```python
search = GridSearchCV(
    estimator=build_models()[model_name],
    param_grid=GRIDS[model_name],
    cv=GroupKFold(n_splits=5),
    scoring=make_match_scorer(train),
    refit=simplest_best_index(model_name),
    return_train_score=True,
)
search.fit(train[features], train[TARGET], groups=train["match_id"])
```

Compared with the class version (`cv=5, scoring="accuracy"`):

| Argument | Here | Why |
|---|---|---|
| `cv` | `GroupKFold(5)` with `groups=match_id` | Plain k-fold could split a match's two rows across folds. |
| `scoring` | `make_match_scorer(train)` | Grades one pick per match, the same measure as the final results. The scorer finds each row's match through the row index. |
| `refit` | `simplest_best_index(model_name)` | Highest CV score; an exact tie goes to the simpler setting (smaller `C`, shallower tree with larger leaves, larger `k`). |
| `return_train_score` | `True` | Also records the score on the training folds, for the overfitting check in 4.6. |

`GroupKFold` has no randomness, so every model and every setting is checked on the same folds. A self-check cell repeats one setting's 5 rounds by hand (fresh `clone` per fold, train on four, score the fifth) and confirms `GridSearchCV` gets the same 5 scores. That is 5 + 15 + 7 = 27 settings, each trained 5 times, per feature set.

**Why not tune on the test set:** choosing settings by test score would be tuning to the test matches, and they would stop being a fair exam.

### 4.4 and 4.5 Running it

The search runs twice, once per feature set. `best_estimator_` is each model's winner, already refitted on all training matches. The model with the best CV score in each set is recorded in `selected` **before** the test matches are looked at.

| Feature set | Model | Best setting | CV mean | CV std | Training folds |
|---|---|---|---|---|---|
| with goals | Decision tree | `max_depth = 6`, `min_samples_leaf = 5` | 0.898 | 0.024 | 0.919 |
| with goals | Logistic regression | `C = 100` | 0.878 | 0.032 | 0.920 |
| with goals | KNN | `k = 15` | 0.789 | 0.039 | 0.823 |
| no goals | Logistic regression | `C = 1` | 0.830 | 0.025 | 0.881 |
| no goals | Decision tree | `max_depth = 6`, `min_samples_leaf = 10` | 0.825 | 0.062 | 0.867 |
| no goals | KNN | `k = 15` | 0.649 | 0.035 | 0.696 |

The decision tree is selected for the with-goals set and **logistic regression (no goals)** is the main model.

`cv_std` is the spread between the 5 folds. It is not a confidence interval. Each fold now has about 79 matches, so one match moves a fold's score by about 1 point (it was 5 with the old file), and the spreads are 0.02 to 0.06 instead of 0.11 to 0.16.

### 4.6 Overfitting check

A figure plots, for the no-goals set, each model's training-fold score against its CV score across its settings:

- **Logistic regression:** `C = 0.01` underfits (0.745 training, 0.715 CV). Above `C = 1` the training score keeps rising while the CV score slips, so CV's choice of `C = 1` sits at the peak. Between `C = 0.1` and `100` the CV score barely moves (0.81 to 0.83).
- **Decision tree:** the scores rise together up to depth 3, then the gap opens (0.867 against 0.825 at depth 6).
- **KNN:** CV stays at 0.61 to 0.65 for every `k`; a smaller `k` only raises the training score. With 23 features, the "nearest" neighbours are not very near.

## Phase 5: Evaluation

This is the first and only time the 99 test matches are used. Whatever the numbers are, nothing is adjusted afterwards.

### 5.1 The results table

The baseline and all six tuned models are graded on the same 99 matches. `match_predictions` makes one pick per match; `picked_labels` turns the picks back into a 0/1 label per team row; `summarise` turns each method into one table line with the classification metrics: match accuracy, precision, recall, F1, ROC-AUC, log loss (cross-entropy) and the Brier score (the MSE of the predicted probabilities). Each model is given exactly the feature columns it was trained on.

MAE, MSE, RMSE and R² are regression metrics: they measure errors on a predicted number. The target here is a class, so they do not apply; the Brier score is their classification counterpart.

Because every method picks exactly one team per match, a wrong match always adds one false positive **and** one false negative. So precision, recall and F1 all equal match accuracy, and the cell checks this with `assert`. The baseline has no probabilities, so ROC-AUC, log loss and the Brier score are left empty for it.

### 5.2 Confusion matrices

The confusion matrices of the baseline and of the two CV-selected models, over the 198 test team rows. The off-diagonal cells are always equal (one false positive and one false negative per wrong match). A second table shows why the models are not graded with plain `predict()`: at a 0.5 threshold the no-goals tree labels both teams, or neither, as the award side in 12 of the 99 test matches. Logistic regression and KNN never do, because they give mirrored rows mirrored probabilities (*p* and 1 − *p*).

### 5.3 Training, cross-validation and test accuracy

Each model's match accuracy on the training matches it was fitted on, its CV score and its test score, as a table and a figure. The trees show the largest drop from training to test (11 points without goals: high variance). KNN is low everywhere (high bias). CV was within about 2 points of the test score for logistic regression and KNN but overrated the tree by 6 to 7 points.

### 5.4 ROC curves

The ROC curve of each model on the 198 test team rows, with its AUC. Without goals: logistic regression 0.939, the tree 0.860, KNN 0.724.

### 5.5 By tournament, by gender and on draws

`breakdown` gives each method's share of correct picks for women's matches, men's matches and the 25 drawn test matches. A second table counts correct picks per tournament (6 to 13 test matches each, so these are hints only).

### 5.6 The main model's mistakes

The cell lists the test matches the main model picked wrongly. `selected_score` ranks the two teams within a match. It is not a calibrated probability: each row is scored separately, so the two scores in a match do not have to add up to 1.

### 5.7 Which statistics mattered

Two views, both measured on **training data only**, shown as tables and as a bar chart:

- **Permutation importance:** shuffle one statistic's column and measure how much the model's score drops. A bigger drop means the model relied on it more. Each statistic is shuffled 20 times and the drops are averaged.
- **Logistic regression weights:** the number each scaled statistic is multiplied by. Positive pushes towards "the award came from this team", negative pushes away.

This part is exploratory. Statistics that move together (attempts, shots on target, corners) share importance between them, and a weight shows an association, not a cause.

### 5.8 Do the goals sneak back in?

The two strongest statistics in 5.7 are shots on target and saves. A team's goals are roughly its shots on target minus the ones the other goalkeeper saved, so:

> goal difference ≈ `on_target_diff` + `saves_diff`

The cell measures this: the rebuilt goal difference has a correlation of **0.976** with the real one and is **exactly equal in 83% of rows**. So the no-goals model can still see the score, just not in a column called goals. The first version had the same hole (it also used `On-Target` and `Saves`); with 26 test matches it was not visible.

### 5.9 Leave one tournament out

For each tournament, the main model (with the setting CV chose) is trained on the other 9 and scored on all matches of the one left out. The baseline is scored on the same matches. This tests whether what the model learned **transfers** to a competition it has never seen, with a different award panel. It runs after the final results, changes no settings, and scores each match exactly once.

## Results

### Test set (99 matches)

| Method | Train | CV (± fold spread) | Test | ROC-AUC | Log loss | Brier |
|---|---|---|---|---|---|---|
| Baseline rule | 0.852 | n/a | 84/99 (0.848) | n/a | n/a | n/a |
| Logistic regression, with goals | 0.913 | 0.878 ± 0.032 | **88/99 (0.889)** | **0.949** | 0.346 | **0.093** |
| Decision tree, with goals (selected by CV) | 0.913 | 0.898 ± 0.024 | 83/99 (0.838) | 0.943 | 0.618 | 0.094 |
| KNN, with goals | 0.822 | 0.789 ± 0.039 | 78/99 (0.788) | 0.906 | 0.435 | 0.138 |
| Logistic regression, no goals (**main model**) | 0.870 | 0.830 ± 0.025 | 84/99 (0.848) | 0.939 | **0.318** | 0.101 |
| Decision tree, no goals | 0.865 | 0.825 ± 0.062 | 75/99 (0.758) | 0.860 | 1.115 | 0.151 |
| KNN, no goals | 0.695 | 0.649 ± 0.035 | 65/99 (0.657) | 0.724 | 0.613 | 0.212 |

Train, CV and test are match accuracy. Precision, recall and F1 equal the test accuracy for every method (one pick per match). Lower is better for log loss and the Brier score; always answering 0.5 would score 0.693 and 0.25.

### Breakdown (share of matches picked correctly)

| Method | Women's | Men's | Draws (25) |
|---|---|---|---|
| Baseline rule | 0.889 | 0.825 | 0.48 |
| Logistic regression (with goals) | 0.944 | 0.857 | 0.64 |
| Decision tree (with goals) | 0.806 | 0.857 | 0.48 |
| KNN (with goals) | 0.806 | 0.778 | 0.44 |
| Logistic regression (no goals) | 0.889 | 0.825 | 0.48 |
| Decision tree (no goals) | 0.750 | 0.762 | 0.40 |
| KNN (no goals) | 0.778 | 0.587 | 0.44 |

### Leave one tournament out (main model against the baseline)

| Held-out tournament | Matches | Main model | Baseline |
|---|---|---|---|
| World Cup 2018 | 64 | 0.797 | 0.828 |
| World Cup 2022 | 64 | 0.859 | 0.906 |
| Euro 2020 | 51 | 0.765 | 0.882 |
| Euro 2024 | 51 | 0.882 | 0.843 |
| Copa América 2024 | 32 | 0.844 | 0.781 |
| Africa Cup of Nations 2023 | 52 | 0.712 | 0.788 |
| Women's World Cup 2019 | 52 | 0.942 | 0.904 |
| Women's World Cup 2023 | 64 | 0.906 | 0.828 |
| Women's Euro 2022 | 31 | 0.806 | 0.871 |
| Women's Euro 2025 | 31 | 0.871 | 0.871 |
| **All (weighted by matches)** | **492** | **0.839** | **0.851** |

### What the results say

1. **One model beat the baseline, but CV did not pick it.** Logistic regression with goals got 88 of 99, four more than the rule: the first time any model in this project has beaten the baseline. CV selected the decision tree for that set (83/99), and the rule is to trust CV, not the test set.
2. **The main model ties the baseline, and 5.8 explains why.** Without goals, logistic regression got 84 of 99, exactly the rule's score, because shots on target and saves together rebuild the goal difference.
3. **Simple beats flexible.** Without goals, logistic regression (84) beat the tree (75) and KNN (65). The tree overfits (11 points lost from training to test) and KNN underfits (about 0.65 to 0.70 everywhere).
4. **Logistic regression gives the most trustworthy probabilities:** the lowest log loss and Brier score in both feature sets. The trees' leaves give near-certain probabilities that are sometimes wrong, which cross-entropy punishes hard (log loss 1.115 without goals, worse than always answering 0.5).
5. **Draws are still the hard part.** On the 25 drawn test matches the rule and the main model each got 12. Only logistic regression with goals did better (16).
6. **The model transfers about as well as the rule.** Leave-one-tournament-out: 83.9% against 85.1%. It beat the rule on 4 tournaments, tied 1 and lost 5; it struggled most on the Africa Cup of Nations (71%) and Euro 2020 (77%).
7. **Women's matches are easier to call** (89% against 83% for the main model), because there the award goes to the side that scored more more often.

### What the main model leaned on

| Statistic (difference) | Permutation importance | Weight |
|---|---|---|
| Shots on target | 0.380 (highest) | +5.745 (largest positive) |
| Saves | 0.209 | +4.951 |
| Attempts | 0.100 | +1.430 |
| Key passes | 0.083 | +1.251 |
| Off target | 0.064 | −1.176 (largest negative) |
| Blocked | 0.044 | −0.980 |
| Possession | 0.041 | −0.848 |

Attempts, on target, off target and blocked add up (attempts = on + off + blocked), so their weights have to be read together: more shots is good, but *missed* shots count for less than shots on target. The negative possession weight does not mean having the ball hurts a team; among teams with the same shots, the one with more possession was less often the award side.

## Compared with the first version

| | First version | This version |
|---|---|---|
| Data | 2 World Cups, 128 matches, two FIFA sources | 10 tournaments, 492 matches, one source |
| Matches (train / test) | 102 / 26 | 393 / 99 |
| One test match is worth | 3.85 points | 1.01 points |
| Wrong labels | 6 in 2018, not known at the time | corrected |
| Features | 19 raw team statistics | 27 team-minus-opponent differences |
| Baseline (test) | 21/26 (80.8%) | 84/99 (84.8%) |
| Main model, no goals (test) | 18/26 (69.2%) | 84/99 (84.8%) |
| Best model with goals (test) | 19/26 (73.1%) | 88/99 (88.9%) |
| CV fold spread (no goals) | 0.11 to 0.16 | 0.02 to 0.06 |

## Limitations

- **The no-goals model is not goal-free.** Shots on target and saves rebuild the scoreline (5.8). Its result measures "statistics including a disguised score", not "how a team played".
- **Different award panels.** FIFA, UEFA, CONMEBOL and CAF choose the winner their own way, and leave-one-tournament-out accuracy ranges from 71% to 94%.
- **Statistics are computed from events.** They differ slightly from official website figures, but they are consistent across all rows (DATASET.md, section 7).
- **No physical data.** Distance covered is not in StatsBomb's open data.
- **After the match, team only.** The model needs full-time statistics and picks the team, not the player.

**Next step:** a truly goal-free feature set that also drops `saves_diff` (or `on_target_diff`), to answer "does how a team played predict the award?" honestly.

## Function reference

All of these are defined in the notebook, in the phase shown.

| Function | Phase | What it does |
|---|---|---|
| `split_by_match(frame)` | 2 | Splits whole matches 80/20, stratified by tournament. Returns `(train, test)`. |
| `match_predictions(frame, scores)` | 3 | Picks the higher-scoring team per match and grades it. One row per match. |
| `match_accuracy(frame, scores)` | 3 | Share of matches picked correctly. |
| `baseline_scores(frame, seed)` | 3 | The hand-written rule: 1 for the team it picks, 0 for the other. |
| `drawn_match_ids(frame)` | 3 | Ids of matches where the goals were level. |
| `build_models()` | 4 | The three untrained pipelines. |
| `positive_scores(fitted, features)` | 4 | A fitted model's score for label 1 on each row. |
| `simplicity_key(model_name, params)` | 4 | Sort key where lower means simpler. Breaks CV ties. |
| `simplest_best_index(model_name)` | 4 | The `refit` rule for `GridSearchCV`: best CV score, ties to the simpler setting. |
| `make_match_scorer(frame)` | 4 | A `GridSearchCV` scorer that grades one pick per match. |
| `tune(model_name, train, features)` | 4 | Grid-searches one model with grouped 5-fold CV and refits the winner. Returns the fitted `GridSearchCV`. |
| `search_table(model_name, search)` | 4 | One row per setting: CV mean, CV spread, training score, fold scores. |
| `complexity_curve(model_name, search)` | 4 | Training and CV score along a model's main setting, for the overfitting figure. |
| `picked_labels(frame, comparison)` | 5 | Turns one pick per match into a 0/1 label per team row, for scikit-learn's metrics. |
| `summarise(name, frame, scores, comparison, has_probabilities)` | 5 | One line of the results table, with the classification metrics. |
| `breakdown(comparison)` | 5 | Share of correct picks per gender and on draws. |

Constants: `DATASET_PATH`, `TARGET`, `RANDOM_STATE`, `MODEL_COLORS`, `BASELINE_COLOR`, `TEXT_COLOR`, `STATS`, `FEATURES_WITH_GOALS`, `SCORE_LEAK_COLUMNS`, `FEATURES_NO_GOALS`, `FEATURE_SETS`, `BASELINE_ORDER`, `GRIDS`.

### Self-checks

Four cells titled "Self-check" run the functions on tiny hand-made matches where the right answer is known in advance. The helpers `tiny_match` and `tiny_frame` build those matches.

| Self-check | What it proves |
|---|---|
| Match-level scoring | One pick per match, graded correctly; ties go alphabetically; a wrong number of scores raises an error |
| Baseline rule | Each tie-break step works in order; the coin flip is repeatable and picks exactly one team; row order does not matter |
| Grids, pipelines and the tie rule | Every model has a grid; the scaler is in logistic regression and KNN but not the tree; the simplicity order is right; an exact CV tie goes to the simpler setting |
| GridSearchCV against the rounds by hand | For one setting, `GridSearchCV` gives the same 5 fold scores as training and scoring each fold by hand, and no match is split across a fold |

If a check fails, the notebook stops there, so a mistake in a function cannot quietly reach the results.

The dataset pipeline has its own unit tests in `tests/` (`python -m pytest`).

## Glossary

| Term | Meaning |
|---|---|
| Feature | An input column the model learns from |
| Difference feature | A team's statistic minus its opponent's, e.g. `attempts_diff` |
| Label / target | The answer column (`man_of_the_match`) |
| Training set | The matches the model learns from (393) |
| Test set | The matches held back for the final, one-time exam (99) |
| Data leakage | Information about the answer reaching the model when it should not |
| Proxy leak | A leak through other columns that together rebuild the answer, like shots on target + saves rebuilding goals |
| Baseline | A simple rule with no training, used as the bar to beat |
| Hyperparameter | A setting chosen before training, such as `C`, `max_depth` or `k` |
| Overfitting | Memorising the training data instead of learning a pattern that carries over |
| Cross-validation | Scoring a setting by training and checking on rotating parts of the training set |
| Fold | One of the parts the training set is divided into for cross-validation |
| Stratify | Keeping each group's share (here: each tournament's) the same on both sides of a split |
| Leave one group out | Testing on a whole group (here: a tournament) the model never trained on |
| Pipeline | Preparation steps and a model chained into one object |
| GridSearchCV | scikit-learn's tool that cross-validates every setting in a grid and refits the best one |
| Confusion matrix | A 2×2 count of true positives, false positives, false negatives and true negatives |
| Precision | Of the rows predicted positive, the share that really are |
| Recall | Of the real positives, the share that were found |
| F1 score | The balance (harmonic mean) of precision and recall |
| ROC curve / AUC | True-positive rate against false-positive rate over every threshold; the area under it (0.5 = coin flip, 1 = perfect) |
| Log loss | Cross-entropy: how much probability the model gave the wrong answer, punishing confident mistakes hard |
| Brier score | The mean squared error of the predicted probabilities against the 0/1 labels |
| Bias / variance | Bias: error from a model too simple to fit the pattern (underfitting). Variance: error from a model that changes a lot with the training data (overfitting) |
| Imputer | A step that fills in missing values |
| Scaling | Putting every column on a similar scale (subtract the mean, divide by the spread) |
| Permutation importance | How much a model's score drops when one column is shuffled |
| Match accuracy | The share of matches where the picked team supplied the Player of the Match |
