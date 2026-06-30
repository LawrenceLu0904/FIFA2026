"""Vectorised Monte-Carlo simulation of the 48-team 2026 World Cup.

All ``n_sims`` tournaments are advanced in lock-step using NumPy arrays of
shape ``(n_sims,)``: every group game and knockout tie is sampled for all
simulations at once.  With the pre-computed lambda matrix this runs tens of
thousands of full tournaments in a couple of seconds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .tournament import Teams, GROUP_PAIRINGS


# Composite sort key so a single descending argsort reproduces the FIFA
# ordering: points, then goal difference, then goals for, then a random
# tie-break.  The multipliers keep each criterion strictly dominant.
def _rank_key(points, gd, gf, rng):
    rand = rng.random(points.shape)
    return (points * 1e9) + ((gd + 1000.0) * 1e5) + (gf * 1e2) + rand


def _play_knockout(home_idx, away_idx, lam, elo, rng):
    """Resolve a knockout tie for every simulation; return winner indices."""
    lam_h = lam[home_idx, away_idx]
    lam_a = lam[away_idx, home_idx]
    gh = rng.poisson(lam_h)
    ga = rng.poisson(lam_a)
    home_win = gh > ga
    winner = np.where(home_win, home_idx, away_idx)

    draw = gh == ga
    d = np.nonzero(draw)[0]
    if d.size:
        eh = elo[home_idx[d]]
        ea = elo[away_idx[d]]
        p_home = 1.0 / (1.0 + 10.0 ** (-(eh - ea) / 400.0))
        r = rng.random(d.size)
        winner[d] = np.where(r < p_home, home_idx[d], away_idx[d])
    return winner


def simulate(
    lam: np.ndarray,
    elo: np.ndarray,
    teams: Teams,
    n_sims: int = config.DEFAULT_N_SIMS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Run the Monte-Carlo and return a per-team probability table."""
    rng = np.random.default_rng(seed)
    n = n_sims
    group_idx = teams.group_indices()
    letters = list(config.GROUPS.keys())

    # Per-team advancement counters.
    reach_ko = np.zeros(teams.n)      # escaped the group
    reach_r16 = np.zeros(teams.n)     # won Round of 32
    reach_qf = np.zeros(teams.n)
    reach_sf = np.zeros(teams.n)
    reach_final = np.zeros(teams.n)
    champion = np.zeros(teams.n)
    win_group = np.zeros(teams.n)

    winners: dict[str, np.ndarray] = {}
    runnersup: dict[str, np.ndarray] = {}
    thirds_team = np.empty((n, len(letters)), dtype=int)
    thirds_pts = np.empty((n, len(letters)))
    thirds_gd = np.empty((n, len(letters)))
    thirds_gf = np.empty((n, len(letters)))

    # ---- group stage -----------------------------------------------------
    for gi, letter in enumerate(letters):
        gteams = np.array(group_idx[letter])          # 4 global indices
        points = np.zeros((n, 4))
        gd = np.zeros((n, 4))
        gf = np.zeros((n, 4))

        for a, b in GROUP_PAIRINGS:
            ia, ib = gteams[a], gteams[b]
            ga = rng.poisson(lam[ia, ib], size=n)
            gb = rng.poisson(lam[ib, ia], size=n)
            a_win = ga > gb
            b_win = gb > ga
            draw = ~(a_win | b_win)
            points[:, a] += np.where(a_win, 3, np.where(draw, 1, 0))
            points[:, b] += np.where(b_win, 3, np.where(draw, 1, 0))
            gd[:, a] += ga - gb
            gd[:, b] += gb - ga
            gf[:, a] += ga
            gf[:, b] += gb

        key = _rank_key(points, gd, gf, rng)          # (n, 4)
        order = np.argsort(-key, axis=1)              # best -> worst
        rows = np.arange(n)

        first = gteams[order[:, 0]]
        second = gteams[order[:, 1]]
        third_local = order[:, 2]

        winners[letter] = first
        runnersup[letter] = second
        win_group[:] += np.bincount(first, minlength=teams.n)

        thirds_team[:, gi] = gteams[third_local]
        thirds_pts[:, gi] = points[rows, third_local]
        thirds_gd[:, gi] = gd[rows, third_local]
        thirds_gf[:, gi] = gf[rows, third_local]

    # ---- pick the 8 best third-placed teams ------------------------------
    third_key = _rank_key(thirds_pts, thirds_gd, thirds_gf, rng)   # (n, 12)
    rank_t = np.argsort(-third_key, axis=1)
    qualifies = np.zeros((n, len(letters)), dtype=bool)
    np.put_along_axis(qualifies, rank_t[:, :config.N_BEST_THIRDS], True, axis=1)
    # Qualifying group indices in ascending group order, per simulation.
    order_asc = np.argsort(~qualifies, axis=1, kind="stable")
    slot_groups = order_asc[:, :config.N_BEST_THIRDS]              # (n, 8)
    rows = np.arange(n)
    third_slot_team = [
        thirds_team[rows, slot_groups[:, k]]
        for k in range(config.N_BEST_THIRDS)
    ]

    # ---- resolve Round-of-32 slots ---------------------------------------
    third_counter = 0
    results: dict[int, np.ndarray] = {}

    def resolve(slot):
        nonlocal third_counter
        typ, ref = slot
        if typ == "1":
            return winners[ref]
        if typ == "2":
            return runnersup[ref]
        team = third_slot_team[third_counter]
        third_counter += 1
        return team

    for mid, home_slot, away_slot in config.BRACKET_R32:
        h = resolve(home_slot)
        a = resolve(away_slot)
        reach_ko += np.bincount(h, minlength=teams.n)
        reach_ko += np.bincount(a, minlength=teams.n)
        results[mid] = _play_knockout(h, a, lam, elo, rng)

    # ---- later rounds ----------------------------------------------------
    def play_round(bracket, reach_counter):
        for mid, src_a, src_b in bracket:
            h = results[src_a]
            a = results[src_b]
            reach_counter += np.bincount(h, minlength=teams.n)
            reach_counter += np.bincount(a, minlength=teams.n)
            results[mid] = _play_knockout(h, a, lam, elo, rng)

    play_round(config.BRACKET_R16, reach_r16)
    play_round(config.BRACKET_QF, reach_qf)
    play_round(config.BRACKET_SF, reach_sf)

    # Final.
    fid, sa, sb = config.BRACKET_FINAL
    h, a = results[sa], results[sb]
    reach_final += np.bincount(h, minlength=teams.n)
    reach_final += np.bincount(a, minlength=teams.n)
    final_winner = _play_knockout(h, a, lam, elo, rng)
    champion += np.bincount(final_winner, minlength=teams.n)

    # ---- assemble the probability table ----------------------------------
    table = pd.DataFrame({
        "team": teams.names,
        "group": [_group_of(name) for name in teams.names],
        "confederation": [config.CONFEDERATION.get(name, "") for name in teams.names],
        "elo": elo,
        "P_win_group": win_group / n,
        "P_advance": reach_ko / n,
        "P_round16": reach_r16 / n,
        "P_quarter": reach_qf / n,
        "P_semi": reach_sf / n,
        "P_final": reach_final / n,
        "P_champion": champion / n,
    })
    return table.sort_values("P_champion", ascending=False).reset_index(drop=True)


def _group_of(name: str) -> str:
    for letter, members in config.GROUPS.items():
        if name in members:
            return letter
    return "?"
