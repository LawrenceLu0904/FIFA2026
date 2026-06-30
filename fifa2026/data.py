"""Download, cache and clean the historical international-results dataset."""

from __future__ import annotations

import os
import urllib.request

import pandas as pd

from . import config


def download(force: bool = False) -> None:
    """Fetch the raw CSVs into ``data/raw`` (skipped if already present)."""
    targets = [
        (config.RESULTS_URL, config.RESULTS_CSV),
        (config.SHOOTOUTS_URL, config.SHOOTOUTS_CSV),
    ]
    for url, path in targets:
        if os.path.exists(path) and not force:
            print(f"  [data] cached: {os.path.relpath(path, config.ROOT_DIR)}")
            continue
        print(f"  [data] downloading {url}")
        urllib.request.urlretrieve(url, path)
        size = os.path.getsize(path)
        print(f"  [data] saved {os.path.relpath(path, config.ROOT_DIR)} "
              f"({size/1e6:.1f} MB)")


def load_results(pre_tournament_only: bool = True) -> pd.DataFrame:
    """Load and clean the results table.

    Returns a frame sorted by date with columns::

        date, home_team, away_team, home_score, away_score,
        tournament, neutral

    Parameters
    ----------
    pre_tournament_only:
        Drop every match played on or after ``config.WORLD_CUP_START`` so the
        model never trains on the tournament it is asked to predict.
    """
    if not os.path.exists(config.RESULTS_CSV):
        download()

    df = pd.read_csv(config.RESULTS_CSV)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop rows with missing essentials.
    df = df.dropna(subset=["date", "home_team", "away_team",
                           "home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)

    # Normalise the neutral flag to a real bool.
    if df["neutral"].dtype != bool:
        df["neutral"] = (
            df["neutral"].astype(str).str.upper().isin(["TRUE", "1", "YES"])
        )

    df = df.sort_values("date").reset_index(drop=True)

    if pre_tournament_only:
        cutoff = pd.Timestamp(config.WORLD_CUP_START)
        df = df[df["date"] < cutoff].reset_index(drop=True)

    return df[["date", "home_team", "away_team", "home_score",
               "away_score", "tournament", "neutral"]]


def load_actual_world_cup_2026() -> pd.DataFrame:
    """Return any 2026 World Cup matches already in the dataset.

    Useful for *post-hoc* comparison of the pre-tournament predictions against
    what actually happened.  Empty if the dataset has not reached the
    tournament yet.
    """
    df = pd.read_csv(config.RESULTS_CSV)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    mask = (df["date"] >= pd.Timestamp(config.WORLD_CUP_START)) & (
        df["tournament"].str.contains("FIFA World Cup", case=False, na=False)
    ) & (~df["tournament"].str.contains("qualification", case=False, na=False))
    return df[mask].sort_values("date").reset_index(drop=True)


def coverage_report(df: pd.DataFrame) -> None:
    """Print a short summary of which 2026 teams appear in the data."""
    seen = set(df["home_team"]) | set(df["away_team"])
    missing = []
    for official in config.all_teams():
        if config.dataset_name(official) not in seen:
            missing.append(official)
    print(f"  [data] {len(df):,} matches, "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    if missing:
        print(f"  [data] WARNING: no history for: {', '.join(missing)}")
    else:
        print("  [data] all 48 qualified teams have match history")
