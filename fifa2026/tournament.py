"""2026 tournament scaffolding: team indexing, strengths and the lambda matrix.

The 48 teams are given integer indices once; every downstream array is keyed
by that index for speed.  ``build_lambda_matrix`` asks the goal model for the
expected goals of every ordered pair of teams *once*, so the Monte-Carlo step
never has to call the model again -- it just samples Poisson variates from a
48x48 lookup table, which makes tens of thousands of tournaments cheap.
"""

from __future__ import annotations

import numpy as np

from . import config
from .model import GoalModel


class Teams:
    """Bidirectional mapping between official team names and integer indices."""

    def __init__(self, officials: list[str]):
        self.names = list(officials)
        self.index = {name: i for i, name in enumerate(self.names)}
        self.n = len(self.names)

    def idx(self, name: str) -> int:
        return self.index[name]

    def group_indices(self) -> dict[str, list[int]]:
        return {
            letter: [self.idx(t) for t in teams]
            for letter, teams in config.GROUPS.items()
        }


def effective_elo(ratings: dict[str, float], teams: Teams) -> np.ndarray:
    """Final Elo per team index, with the configurable host bonus applied."""
    elo = np.empty(teams.n, dtype=float)
    for name in teams.names:
        base = ratings.get(config.dataset_name(name), config.ELO_START)
        if name in config.HOSTS:
            base += config.HOST_ELO_BONUS
        elo[teams.idx(name)] = base
    return elo


def build_lambda_matrix(
    gm: GoalModel,
    elo: np.ndarray,
    teams: Teams,
) -> np.ndarray:
    """Return ``lam`` where ``lam[i, j]`` = expected goals of i against j.

    All World Cup ties are treated as neutral-venue, World-Cup-importance
    matches; host advantage is already folded into ``elo``.
    """
    importance = config.TOURNAMENT_WEIGHT["FIFA World Cup"]
    form = {
        name: gm.final_form.get(config.dataset_name(name),
                                (1.25, 1.25))
        for name in teams.names
    }
    form_by_idx = [form[name] for name in teams.names]

    n = teams.n
    lam = np.empty((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                lam[i, j] = 0.0
                continue
            lam[i, j] = gm.lambdas_for_match(
                att_elo=elo[i],
                def_elo=elo[j],
                att_form=form_by_idx[i],
                def_form=form_by_idx[j],
                venue=0,
                importance=importance,
            )
    return lam


# Round-robin pairings for a 4-team group (local indices).
GROUP_PAIRINGS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
