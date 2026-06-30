"""Feature engineering for the double-Poisson goal model.

Every historical match becomes **two** training rows -- one from each team's
attacking perspective -- because we model *goals scored by a team* against an
opponent.  At prediction time the same row layout is reused, which keeps train
and inference perfectly consistent.

Feature vector (per attacking team in a match):

    elo_att      attacker's pre-match Elo
    elo_def      defender's pre-match Elo
    elo_diff     elo_att - elo_def
    venue        +1 attacker at home, -1 away, 0 neutral
    importance   competition weight (World-Cup-level == high)
    att_gf       attacker's recent goals-scored form (rolling mean)
    att_ga       attacker's recent goals-conceded form
    def_gf       defender's recent goals-scored form
    def_ga       defender's recent goals-conceded form
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from . import config
from .elo import tournament_weight

FORM_WINDOW = 10
DEFAULT_FORM = 1.25  # neutral prior (~average international goals per side)

FEATURE_COLUMNS = [
    "elo_att", "elo_def", "elo_diff", "venue", "importance",
    "att_gf", "att_ga", "def_gf", "def_ga",
]


def _rolling_mean(history: deque, default: float) -> float:
    return float(np.mean(history)) if history else default


def build_training_frame(
    df_with_elo: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """Turn the Elo-annotated results into a long, model-ready frame.

    Returns
    -------
    (frame, final_form)
        ``frame`` has the feature columns plus a ``goals`` target and a
        ``date`` column.  ``final_form`` maps each dataset team name to its
        most recent ``(gf_mean, ga_mean)`` so predictions reuse identical form
        features.
    """
    gf_hist: dict[str, deque] = {}
    ga_hist: dict[str, deque] = {}

    rows: list[dict] = []

    cols = df_with_elo[
        ["date", "home_team", "away_team", "home_score", "away_score",
         "tournament", "neutral", "elo_home", "elo_away"]
    ].to_dict("records")

    for r in cols:
        home, away = r["home_team"], r["away_team"]
        gh, ga = int(r["home_score"]), int(r["away_score"])
        imp = tournament_weight(r["tournament"])
        neutral = bool(r["neutral"])

        h_gf = _rolling_mean(gf_hist.get(home, ()), DEFAULT_FORM)
        h_ga = _rolling_mean(ga_hist.get(home, ()), DEFAULT_FORM)
        a_gf = _rolling_mean(gf_hist.get(away, ()), DEFAULT_FORM)
        a_ga = _rolling_mean(ga_hist.get(away, ()), DEFAULT_FORM)

        home_venue = 0 if neutral else 1
        away_venue = 0 if neutral else -1

        # Home team attacking.
        rows.append({
            "date": r["date"], "att_team": home, "def_team": away,
            "elo_att": r["elo_home"], "elo_def": r["elo_away"],
            "elo_diff": r["elo_home"] - r["elo_away"],
            "venue": home_venue, "importance": imp,
            "att_gf": h_gf, "att_ga": h_ga, "def_gf": a_gf, "def_ga": a_ga,
            "goals": gh,
        })
        # Away team attacking.
        rows.append({
            "date": r["date"], "att_team": away, "def_team": home,
            "elo_att": r["elo_away"], "elo_def": r["elo_home"],
            "elo_diff": r["elo_away"] - r["elo_home"],
            "venue": away_venue, "importance": imp,
            "att_gf": a_gf, "att_ga": a_ga, "def_gf": h_gf, "def_ga": h_ga,
            "goals": ga,
        })

        # Update rolling history *after* reading it (no leakage).
        for team, scored, conceded in ((home, gh, ga), (away, ga, gh)):
            gf_hist.setdefault(team, deque(maxlen=FORM_WINDOW)).append(scored)
            ga_hist.setdefault(team, deque(maxlen=FORM_WINDOW)).append(conceded)

    frame = pd.DataFrame(rows)

    final_form = {}
    for team in set(gf_hist) | set(ga_hist):
        final_form[team] = (
            _rolling_mean(gf_hist.get(team, ()), DEFAULT_FORM),
            _rolling_mean(ga_hist.get(team, ()), DEFAULT_FORM),
        )
    return frame, final_form


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Extract the model input matrix from a feature frame."""
    return frame[FEATURE_COLUMNS].to_numpy(dtype=float)


def make_feature_row(
    elo_att: float,
    elo_def: float,
    venue: int,
    importance: float,
    att_form: tuple[float, float],
    def_form: tuple[float, float],
) -> np.ndarray:
    """Build a single inference row in the exact ``FEATURE_COLUMNS`` order."""
    att_gf, att_ga = att_form
    def_gf, def_ga = def_form
    return np.array([[
        elo_att, elo_def, elo_att - elo_def, venue, importance,
        att_gf, att_ga, def_gf, def_ga,
    ]], dtype=float)
