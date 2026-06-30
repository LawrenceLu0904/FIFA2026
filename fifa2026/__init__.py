"""FIFA World Cup 2026 prediction model.

A self-contained pipeline that:

1. downloads the full history of men's international football,
2. builds World-Football-Elo ratings for every nation,
3. trains a double-Poisson goal model (gradient-boosted, Poisson loss),
4. back-tests it against the Elo baseline (RPS / log-loss / accuracy), and
5. Monte-Carlo simulates the 48-team 2026 tournament to produce each team's
   probability of winning the group, reaching each round, and lifting the cup.
"""

__version__ = "1.0.0"
