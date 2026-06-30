"""World-Football-Elo rating engine.

Ratings are updated match-by-match in chronological order, so the rating
attached to any match only ever reflects games played *before* it -- there is
no look-ahead leakage when these are later used as model features.
"""

from __future__ import annotations

import pandas as pd

from . import config


def tournament_weight(name: str) -> float:
    """Importance multiplier for a competition name (substring match)."""
    if not isinstance(name, str):
        return config.TOURNAMENT_WEIGHT["_default"]
    low = name.lower()
    for key, weight in config.TOURNAMENT_WEIGHT.items():
        if key == "_default":
            continue
        if key.lower() in low:
            return weight
    return config.TOURNAMENT_WEIGHT["_default"]


def _goal_multiplier(goal_diff: int) -> float:
    """Margin-of-victory multiplier (World Football Elo formula)."""
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def expected_score(elo_a: float, elo_b: float, home_adv: float = 0.0) -> float:
    """Probability that A (optionally with home advantage) beats B."""
    return 1.0 / (1.0 + 10.0 ** (-((elo_a + home_adv) - elo_b) / 400.0))


def compute(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run Elo over the whole frame.

    Returns
    -------
    (df_with_elo, final_ratings)
        ``df_with_elo`` is the input frame plus ``elo_home`` / ``elo_away``
        columns holding each side's rating *immediately before* the match.
        ``final_ratings`` maps every team to its rating after the last game.
    """
    ratings: dict[str, float] = {}
    elo_home = []
    elo_away = []

    home_teams = df["home_team"].to_numpy()
    away_teams = df["away_team"].to_numpy()
    hs = df["home_score"].to_numpy()
    as_ = df["away_score"].to_numpy()
    neutral = df["neutral"].to_numpy()
    tourns = df["tournament"].to_numpy()

    for i in range(len(df)):
        home, away = home_teams[i], away_teams[i]
        eh = ratings.get(home, config.ELO_START)
        ea = ratings.get(away, config.ELO_START)

        elo_home.append(eh)
        elo_away.append(ea)

        ha = 0.0 if neutral[i] else config.ELO_HOME_ADVANTAGE
        we = expected_score(eh, ea, ha)

        gd = int(hs[i]) - int(as_[i])
        if gd > 0:
            w = 1.0
        elif gd == 0:
            w = 0.5
        else:
            w = 0.0

        k = config.ELO_K * tournament_weight(tourns[i]) * _goal_multiplier(gd)
        delta = k * (w - we)

        ratings[home] = eh + delta
        ratings[away] = ea - delta

    out = df.copy()
    out["elo_home"] = elo_home
    out["elo_away"] = elo_away
    return out, ratings


def ratings_for_teams(ratings: dict[str, float],
                      officials: list[str]) -> dict[str, float]:
    """Pull final ratings for a list of *official* 2026 team names."""
    return {
        team: ratings.get(config.dataset_name(team), config.ELO_START)
        for team in officials
    }
