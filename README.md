# FIFA World Cup 2026 — Prediction Model

A machine-learning pipeline that predicts the **2026 FIFA World Cup** (48 teams,
hosted by Canada, Mexico & the USA). It learns from 150+ years of international
results, rates every nation with a World-Football-Elo system, trains a
**double-Poisson goal model**, and then **Monte-Carlo simulates** the real
12-group draw and knockout bracket tens of thousands of times to produce each
team's odds of advancing, reaching each round, and winning the cup.

> Predictions are made **strictly pre-tournament**: the model never trains on
> any match played on/after the opening day (11 June 2026), so the forecast is
> honest and fully reproducible.

## Example output

Simulating 20,000 tournaments (`python main.py predict`):

```
  #  team                   grp    Elo     SF  Final    Win
  ------------------------------------------------------------
   1  Spain                    H   2186  48.5%  36.4%  26.2%
   2  Argentina                J   2152  35.8%  25.1%  16.9%
   3  England                  L   2070  29.6%  18.5%   9.1%
   4  France                   I   2094  25.1%  15.4%   7.8%
   5  Brazil                   C   2037  24.2%  12.5%   5.3%
   ...
```

![Championship odds](outputs/championship_odds.png)

## How it works

```
 historical results ──► Elo ratings ──► features ──► Poisson goal model
 (1872–2026, public)    (per match)     (+ form)     (gradient boosted)
                                                            │
        2026 draw ──► 48×48 expected-goals matrix ◄─────────┘
                              │
                              ▼
                    Monte-Carlo simulation  ──►  per-team probabilities
              (groups + best-thirds + knockout bracket)
```

1. **Data** (`fifa2026/data.py`) — downloads every men's international from the
   public [`martj42/international_results`](https://github.com/martj42/international_results)
   dataset and caches it under `data/raw/`.
2. **Elo** (`fifa2026/elo.py`) — World-Football-Elo ratings updated game-by-game
   in chronological order (margin-of-victory and competition-importance
   weighted). Because ratings only ever reflect *prior* games, they are safe to
   use as model features with no look-ahead leakage.
3. **Features & model** (`fifa2026/features.py`, `fifa2026/model.py`) — each
   match becomes two rows (one per attacking side). A
   `HistGradientBoostingRegressor` with a **Poisson loss** predicts a team's
   expected goals from the Elo gap, venue, competition importance and recent
   scoring/conceding form. Two predictions per fixture give independent Poisson
   goal distributions → win/draw/loss and full scoreline probabilities.
4. **Evaluation** (`fifa2026/evaluate.py`) — a time-based back-test (train on
   pre-2022, test on everything since, incl. the 2022 World Cup) reporting
   **accuracy, log-loss and RPS** against an Elo-only baseline.
5. **Simulation** (`fifa2026/tournament.py`, `fifa2026/simulate.py`) — the goal
   model is queried once for all 48×48 matchups, then a fully vectorised NumPy
   Monte-Carlo plays every group game and knockout tie for all simulations at
   once (group tie-breaks, the 8 best third-placed teams, and the knockout
   bracket all modelled).

## Quick start

```bash
pip install -r requirements.txt

python main.py all                 # download → train → evaluate → predict
# or step by step:
python main.py download            # fetch ~3.7 MB of historical data
python main.py train               # build Elo + train the goal model (~5 s)
python main.py evaluate            # back-test vs the Elo baseline
python main.py predict --sims 50000
```

Outputs land in `outputs/`:
- `predictions.csv` — full per-team probability table
- `championship_odds.png` — title-odds bar chart

## Back-test results

Trained on matches before 2022-01-01, tested on ~4,600 later internationals:

| metric    | goal model | Elo baseline |
|-----------|-----------:|-------------:|
| accuracy  | **0.603**  | 0.601        |
| log loss  | **0.877**  | 0.880        |
| RPS       | **0.344**  | 0.345        |

The gradient-boosted goal model edges the Elo-only baseline on every metric.
The gap is deliberately modest — the Elo difference is genuinely the dominant
signal in football, and form/non-linearity add a small, consistent improvement.
An RPS around 0.34 is competitive with published international-football models.

## Configuration

Everything tunable lives in [`fifa2026/config.py`](fifa2026/config.py):

- **`GROUPS`** — the 12-group official 2026 Final Draw (5 Dec 2025).
- **`OFFICIAL_TO_DATASET`** — name map (e.g. *Korea Republic → South Korea*).
- **`HOSTS` / `HOST_ELO_BONUS`** — host-nation strength bump (set to `0` to
  disable).
- **`WORLD_CUP_START`** — the pre-tournament cut-off date.
- **Elo constants** (`ELO_K`, `ELO_HOME_ADVANTAGE`, `TOURNAMENT_WEIGHT`).
- **`BRACKET_*`** — the knockout tree (see below).

### A note on the knockout bracket

The bracket (`BRACKET_R32` … `BRACKET_FINAL`) is a faithful, *balanced*
realisation of the published 48-team format: 12 group winners + 12 runners-up +
8 best third-placed teams, with group winners given the advantaged path. The
exact mapping of *which* third-placed group fills *which* slot follows FIFA's
official lookup table, which is not reproduced byte-for-byte here. The bracket
is plain data, so you can paste in the official slotting and the simulator will
consume it unchanged. Headline title odds are robust to this detail; it mainly
affects which specific teams could meet early.

## Comparing against reality

The upstream dataset is updated live, so once 2026 matches appear you can pull
the actual results for a post-hoc check:

```python
from fifa2026 import data
data.load_actual_world_cup_2026()   # real 2026 WC games already in the data
```

## Project layout

```
fifa2026/
  config.py       paths, constants, the 2026 draw & bracket
  data.py         download / clean historical results
  elo.py          World-Football-Elo engine
  features.py     feature engineering (Elo gap, venue, form, importance)
  model.py        double-Poisson goal model + scoreline maths
  evaluate.py     time-based back-test (accuracy / log-loss / RPS)
  tournament.py   team indexing, host-adjusted Elo, 48×48 lambda matrix
  simulate.py     vectorised Monte-Carlo of the whole tournament
  report.py       console summary + chart
main.py           CLI (download | train | evaluate | predict | all)
tests/            smoke tests (no network needed)
```

## Tests

```bash
python tests/test_smoke.py        # or: python -m pytest tests/ -q
```

## Limitations & ideas

- Independent (double) Poisson ignores in-match score correlation; a
  **bivariate Poisson** or **Dixon–Coles** low-score correction would refine
  draw/0-0 probabilities.
- No squad/injury, fatigue, or travel-distance features — only results-derived
  signals.
- Elo-based shootout coin-flips for knockout draws.
- The model is slightly concentrated on the top Elo seed; isotonic/Platt
  **probability calibration** on the back-test would temper favourites.

## Data & license

- Match data: [`martj42/international_results`](https://github.com/martj42/international_results)
  (CC BY 4.0).
- Code: MIT (see `LICENSE`).
