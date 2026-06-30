"""Pretty-printing and plotting of the simulation results."""

from __future__ import annotations

import os

import pandas as pd

from . import config


def _pct(x: float) -> str:
    if x >= 0.995:
        return ">99%"
    if x < 0.005:
        return "<1%"
    return f"{x*100:4.1f}%"


def print_summary(table: pd.DataFrame, top: int = 16) -> None:
    """Print the title race and per-group qualification odds."""
    print("\n" + "=" * 64)
    print("  FIFA WORLD CUP 2026 -- title contenders")
    print("=" * 64)
    print(f"  {'#':>2}  {'team':<22}{'grp':>4}{'Elo':>7}"
          f"{'SF':>7}{'Final':>7}{'Win':>7}")
    print("  " + "-" * 60)
    for i, row in table.head(top).iterrows():
        print(f"  {i+1:>2}  {row['team']:<22}{row['group']:>4}"
              f"{row['elo']:>7.0f}{_pct(row['P_semi']):>7}"
              f"{_pct(row['P_final']):>7}{_pct(row['P_champion']):>7}")

    print("\n" + "=" * 64)
    print("  Group-stage qualification (P advance to knockout)")
    print("=" * 64)
    for letter, members in config.GROUPS.items():
        sub = table[table["group"] == letter].sort_values(
            "P_advance", ascending=False)
        line = ", ".join(
            f"{r['team']} {_pct(r['P_advance'])}" for _, r in sub.iterrows()
        )
        print(f"  Group {letter}: {line}")


def plot_top(table: pd.DataFrame, top: int = 16) -> str | None:
    """Save a horizontal bar chart of championship odds; return its path."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    sub = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(sub["team"], sub["P_champion"] * 100, color="#2a6f97")
    ax.set_xlabel("Probability of winning the World Cup (%)")
    ax.set_title("FIFA World Cup 2026 -- model championship odds")
    for y, v in enumerate(sub["P_champion"] * 100):
        ax.text(v + 0.1, y, f"{v:.1f}%", va="center", fontsize=8)
    fig.tight_layout()
    path = os.path.join(config.OUTPUTS_DIR, "championship_odds.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
