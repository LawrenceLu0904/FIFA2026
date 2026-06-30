"""The double-Poisson goal model.

A single gradient-boosted regressor with a Poisson loss predicts the *expected
goals* a team scores given the feature row.  For a fixture A-vs-B we query it
twice (A attacking B, then B attacking A) to get ``lambda_a`` and
``lambda_b``; treating the two scorelines as independent Poisson variables
yields win/draw/loss probabilities and a full scoreline distribution -- exactly
what the tournament simulator needs for goal-difference tie-breaks and
knockout games.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config, features


class GoalModel:
    """Predicts expected goals for a (attacker, defender) feature row."""

    def __init__(self, regressor: HistGradientBoostingRegressor | None = None):
        self.regressor = regressor
        # Reference data captured at fit time, used to build inference rows.
        self.final_form: dict[str, tuple[float, float]] = {}
        self.final_elo: dict[str, float] = {}
        self.max_lambda = 6.0  # clamp to keep Poisson sane

    # ------------------------------------------------------------------ fit
    def fit(self, frame: pd.DataFrame, recency_halflife_years: float = 6.0):
        """Train on a feature frame (must include ``goals`` and ``date``)."""
        X = features.feature_matrix(frame)
        y = frame["goals"].to_numpy(dtype=float)

        # Weight recent matches more heavily.
        ref = frame["date"].max()
        age_years = (ref - frame["date"]).dt.days.to_numpy() / 365.25
        weights = 0.5 ** (age_years / recency_halflife_years)

        self.regressor = HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.05,
            max_iter=500,
            max_leaf_nodes=31,
            min_samples_leaf=150,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=config.RANDOM_SEED,
        )
        self.regressor.fit(X, y, sample_weight=weights)
        return self

    # -------------------------------------------------------------- predict
    def predict_lambda(self, X: np.ndarray) -> np.ndarray:
        lam = self.regressor.predict(X)
        return np.clip(lam, 0.02, self.max_lambda)

    def lambdas_for_match(
        self,
        att_elo: float,
        def_elo: float,
        att_form: tuple[float, float],
        def_form: tuple[float, float],
        venue: int = 0,
        importance: float = None,
    ) -> float:
        """Expected goals for one direction of a fixture."""
        if importance is None:
            importance = config.TOURNAMENT_WEIGHT["FIFA World Cup"]
        row = features.make_feature_row(
            att_elo, def_elo, venue, importance, att_form, def_form
        )
        return float(self.predict_lambda(row)[0])

    # ----------------------------------------------------------- persistence
    def save(self, path: str = config.MODEL_PATH) -> None:
        import joblib

        joblib.dump(
            {
                "regressor": self.regressor,
                "final_form": self.final_form,
                "final_elo": self.final_elo,
                "max_lambda": self.max_lambda,
            },
            path,
        )

    @classmethod
    def load(cls, path: str = config.MODEL_PATH) -> "GoalModel":
        import joblib

        blob = joblib.load(path)
        m = cls(blob["regressor"])
        m.final_form = blob["final_form"]
        m.final_elo = blob["final_elo"]
        m.max_lambda = blob.get("max_lambda", 6.0)
        return m


# ----------------------------------------------------------------------------
# Pure-function helpers that turn two expected-goal values into probabilities.
# ----------------------------------------------------------------------------
def score_matrix(lam_a: float, lam_b: float, max_goals: int = 10) -> np.ndarray:
    """Joint probability of every scoreline up to ``max_goals`` each."""
    pa = poisson.pmf(np.arange(max_goals + 1), lam_a)
    pb = poisson.pmf(np.arange(max_goals + 1), lam_b)
    return np.outer(pa, pb)


def outcome_probs(lam_a: float, lam_b: float,
                  max_goals: int = 10) -> tuple[float, float, float]:
    """(P(A win), P(draw), P(B win)) from two expected-goal values."""
    m = score_matrix(lam_a, lam_b, max_goals)
    p_draw = float(np.trace(m))
    p_a = float(np.tril(m, -1).sum())   # a_goals > b_goals
    p_b = float(np.triu(m, 1).sum())    # b_goals > a_goals
    total = p_a + p_draw + p_b
    return p_a / total, p_draw / total, p_b / total
