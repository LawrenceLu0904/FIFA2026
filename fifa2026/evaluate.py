"""Time-based back-test of the goal model against an Elo-only baseline.

We train on everything before a cut-off date and score the model on the
held-out, more recent matches (which include the 2022 World Cup and the whole
2026 qualifying cycle).  Three metrics are reported:

* **Accuracy** of the most-likely outcome,
* **Log loss** (penalises over-confident wrong calls),
* **RPS** -- the Ranked Probability Score, the standard ordinal metric for
  win/draw/loss football forecasts (lower is better).

The baseline is a multinomial logistic layer fitted on the Elo difference and
venue alone, which isolates the value added by the gradient-boosted goal model
and its form features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

from . import data, elo, features, model as model_mod


def ranked_probability_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean RPS for ordered 3-class outcomes (0=home, 1=draw, 2=away)."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    cum_p = np.cumsum(probs, axis=1)
    cum_o = np.cumsum(onehot, axis=1)
    # Sum of squared diffs over the first r-1 cumulative categories.
    return float(np.mean(np.sum((cum_p - cum_o)[:, :-1] ** 2, axis=1)))


def _labels(home_goals: np.ndarray, away_goals: np.ndarray) -> np.ndarray:
    lab = np.where(home_goals > away_goals, 0,
                   np.where(home_goals == away_goals, 1, 2))
    return lab.astype(int)


def backtest(cutoff: str = "2022-01-01", verbose: bool = True) -> dict:
    """Run the back-test and return a metrics dict."""
    df = data.load_results(pre_tournament_only=True)
    df_elo, _ = elo.compute(df)
    frame, _ = features.build_training_frame(df_elo)

    # Even rows = home attacking, odd rows = away attacking (same match order).
    home_rows = frame.iloc[0::2].reset_index(drop=True)
    away_rows = frame.iloc[1::2].reset_index(drop=True)

    dates = home_rows["date"]
    cutoff_ts = pd.Timestamp(cutoff)
    train_match = dates < cutoff_ts
    test_match = ~train_match

    labels = _labels(home_rows["goals"].to_numpy(),
                     away_rows["goals"].to_numpy())

    # ---- goal model -------------------------------------------------------
    train_frame = frame[frame["date"] < cutoff_ts]
    gm = model_mod.GoalModel().fit(train_frame)

    lam_home = gm.predict_lambda(features.feature_matrix(home_rows[test_match]))
    lam_away = gm.predict_lambda(features.feature_matrix(away_rows[test_match]))
    model_probs = np.array([
        model_mod.outcome_probs(la, lb) for la, lb in zip(lam_home, lam_away)
    ])

    # ---- Elo baseline -----------------------------------------------------
    base_X = home_rows[["elo_diff", "venue"]].to_numpy(dtype=float)
    base_clf = LogisticRegression(max_iter=1000, C=1.0)
    base_clf.fit(base_X[train_match.to_numpy()], labels[train_match.to_numpy()])
    base_probs_all = base_clf.predict_proba(base_X[test_match.to_numpy()])
    # Align columns to (home, draw, away) regardless of class order.
    base_probs = np.zeros_like(model_probs)
    for j, cls in enumerate(base_clf.classes_):
        base_probs[:, cls] = base_probs_all[:, j]

    y_test = labels[test_match.to_numpy()]

    def metrics(probs: np.ndarray) -> dict:
        preds = probs.argmax(axis=1)
        return {
            "accuracy": accuracy_score(y_test, preds),
            "log_loss": log_loss(y_test, probs, labels=[0, 1, 2]),
            "rps": ranked_probability_score(probs, y_test),
        }

    result = {
        "cutoff": cutoff,
        "n_train_matches": int(train_match.sum()),
        "n_test_matches": int(test_match.sum()),
        "model": metrics(model_probs),
        "elo_baseline": metrics(base_probs),
    }

    if verbose:
        _print_report(result)
    return result


def _print_report(r: dict) -> None:
    print(f"\n  Back-test (train < {r['cutoff']}, test >= {r['cutoff']})")
    print(f"  train matches: {r['n_train_matches']:,}   "
          f"test matches: {r['n_test_matches']:,}\n")
    header = f"  {'metric':<12}{'goal model':>14}{'elo baseline':>16}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for key, label, better in [
        ("accuracy", "accuracy", "higher"),
        ("log_loss", "log loss", "lower"),
        ("rps", "RPS", "lower"),
    ]:
        m = r["model"][key]
        b = r["elo_baseline"][key]
        flag = ""
        if better == "higher":
            flag = "  *" if m > b else ""
        else:
            flag = "  *" if m < b else ""
        print(f"  {label:<12}{m:>14.4f}{b:>16.4f}{flag}")
    print("\n  (* = goal model better; lower is better for log loss & RPS)")
