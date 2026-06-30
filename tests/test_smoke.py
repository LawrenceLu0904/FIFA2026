"""Lightweight smoke tests that don't need the network or a trained model.

Run with:  python -m pytest tests/ -q   (or)   python tests/test_smoke.py
"""

from __future__ import annotations

import numpy as np

from fifa2026 import config, elo, model as model_mod, simulate, tournament


def test_groups_well_formed():
    assert len(config.GROUPS) == 12
    teams = config.all_teams()
    assert len(teams) == 48
    assert len(set(teams)) == 48  # no duplicates
    for members in config.GROUPS.values():
        assert len(members) == 4


def test_bracket_is_a_complete_tree():
    # 16 R32 ties consume 12 winners, 12 runners-up and 8 thirds = 32 slots.
    winners = runners = thirds = 0
    for _mid, hs, as_ in config.BRACKET_R32:
        for slot in (hs, as_):
            winners += slot[0] == "1"
            runners += slot[0] == "2"
            thirds += slot[0] == "3"
    assert winners == 12
    assert runners == 12
    assert thirds == config.N_BEST_THIRDS == 8

    # Every later-round match references two earlier match ids that exist.
    known = {mid for mid, _, _ in config.BRACKET_R32}
    for bracket in (config.BRACKET_R16, config.BRACKET_QF, config.BRACKET_SF):
        for mid, a, b in bracket:
            assert a in known and b in known
            known.add(mid)
    fid, a, b = config.BRACKET_FINAL
    assert a in known and b in known


def test_outcome_probs_normalised():
    p_a, p_d, p_b = model_mod.outcome_probs(1.6, 1.1)
    assert abs(p_a + p_d + p_b - 1.0) < 1e-9
    assert p_a > p_b  # stronger expected goals should win more often


def test_elo_expected_score_monotonic():
    assert elo.expected_score(1800, 1500) > 0.5
    assert elo.expected_score(1500, 1800) < 0.5


def test_simulation_runs_and_normalises():
    # Tiny synthetic run with a flat lambda matrix and random Elo.
    teams = tournament.Teams(config.all_teams())
    rng = np.random.default_rng(0)
    lam = np.full((teams.n, teams.n), 1.2)
    np.fill_diagonal(lam, 0.0)
    elo_arr = rng.normal(1600, 120, size=teams.n)

    table = simulate.simulate(lam, elo_arr, teams, n_sims=300, seed=1)
    assert len(table) == 48
    # Exactly one champion per simulation, 32 advance, etc.
    assert abs(table["P_champion"].sum() - 1.0) < 1e-6
    assert abs(table["P_advance"].sum() - 32.0) < 1e-6
    assert abs(table["P_final"].sum() - 2.0) < 1e-6
    assert abs(table["P_win_group"].sum() - 12.0) < 1e-6


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("All smoke tests passed.")
