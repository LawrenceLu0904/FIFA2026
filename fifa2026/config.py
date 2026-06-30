"""Project-wide configuration for the FIFA World Cup 2026 prediction model.

Everything that a user might reasonably want to tweak lives here:

* filesystem paths,
* the cut-off date that keeps the model strictly *pre-tournament*,
* the Elo tuning constants,
* the 48 qualified teams and the 12-group draw,
* the name map between the official 2026 spellings and the names used by
  the historical results dataset,
* the knockout-stage bracket template.

The values below reflect the official Final Draw held on 5 December 2025 in
Washington, D.C.  Group compositions are taken from that draw.  The knockout
bracket follows the published 48-team format (12 group winners + 12
runners-up + 8 best third-placed teams).  See ``BRACKET`` for the exact slot
layout and how to replace it with the official allocation table.
"""

from __future__ import annotations

import os

# --------------------------------------------------------------------------
# Filesystem layout
# --------------------------------------------------------------------------
PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")

for _d in (RAW_DIR, MODELS_DIR, OUTPUTS_DIR):
    os.makedirs(_d, exist_ok=True)

# --------------------------------------------------------------------------
# Data sources (public, no authentication required)
#   martj42/international_results -- every men's international since 1872.
# --------------------------------------------------------------------------
DATA_BASE_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master"
)
RESULTS_URL = f"{DATA_BASE_URL}/results.csv"
SHOOTOUTS_URL = f"{DATA_BASE_URL}/shootouts.csv"

RESULTS_CSV = os.path.join(RAW_DIR, "results.csv")
SHOOTOUTS_CSV = os.path.join(RAW_DIR, "shootouts.csv")

# Persisted model artifacts.
MODEL_PATH = os.path.join(MODELS_DIR, "goal_model.joblib")

# --------------------------------------------------------------------------
# Temporal scope
# --------------------------------------------------------------------------
# The tournament kicks off on 11 June 2026.  To keep the predictor honest and
# reproducible we never let it see a match played on or after this date when
# training or when seeding the teams' strengths -- otherwise it would be
# "predicting" games it has already been trained on.
WORLD_CUP_START = "2026-06-11"

# Only train the goal model on reasonably modern football.  Elo, by contrast,
# is always built from the full history so ratings are well burned-in.
TRAIN_FROM_YEAR = 1996

# --------------------------------------------------------------------------
# Elo configuration (World Football Elo style)
# --------------------------------------------------------------------------
ELO_START = 1500.0          # rating assigned the first time a team is seen
ELO_HOME_ADVANTAGE = 65.0   # rating points added to the home side (0 if neutral)

# Base K-factor multiplied by the per-tournament weight below.
ELO_K = 10.0

# Importance weight per competition.  Keys are matched as case-insensitive
# substrings of the dataset's ``tournament`` column; the first match wins, and
# anything unmatched falls back to ``_default`` (friendly level).
TOURNAMENT_WEIGHT = {
    "FIFA World Cup qualification": 4.0,
    "FIFA World Cup": 6.0,
    "Confederations Cup": 5.0,
    "UEFA Euro qualification": 3.5,
    "UEFA Euro": 5.0,
    "UEFA Nations League": 3.5,
    "Copa América": 5.0,
    "African Cup of Nations qualification": 3.0,
    "African Cup of Nations": 4.5,
    "AFC Asian Cup qualification": 3.0,
    "AFC Asian Cup": 4.5,
    "CONCACAF": 3.5,
    "Gold Cup": 4.0,
    "Nations League": 3.5,
    "qualification": 3.0,
    "_default": 1.5,         # friendlies and everything else
}

# --------------------------------------------------------------------------
# Host nations (small, configurable strength bump for 2026)
# --------------------------------------------------------------------------
HOSTS = ("United States", "Mexico", "Canada")
# Extra Elo points granted to the hosts when seeding the tournament, reflecting
# crowd/travel advantage.  Set to 0.0 to treat hosts as fully neutral.
HOST_ELO_BONUS = 35.0

# --------------------------------------------------------------------------
# Name mapping: official 2026 spelling -> name used in the results dataset.
# Only teams whose spellings differ need an entry.
# --------------------------------------------------------------------------
OFFICIAL_TO_DATASET = {
    "Korea Republic": "South Korea",
    "IR Iran": "Iran",
    "Türkiye": "Turkey",
    "Czechia": "Czech Republic",
    "Côte d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Cabo Verde": "Cape Verde",
    # These already match the dataset but are listed for clarity:
    # "United States", "Curaçao", "Bosnia and Herzegovina" ...
}

# --------------------------------------------------------------------------
# The 12 groups (official 2026 Final Draw).  Names use the official 2026
# spelling; use ``dataset_name`` from this module to translate.
# --------------------------------------------------------------------------
GROUPS = {
    "A": ["Mexico", "South Africa", "Korea Republic", "Czechia"],
    "B": ["Canada", "Switzerland", "Qatar", "Bosnia and Herzegovina"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["United States", "Paraguay", "Australia", "Türkiye"],
    "E": ["Germany", "Curaçao", "Côte d'Ivoire", "Ecuador"],
    "F": ["Netherlands", "Japan", "Tunisia", "Sweden"],
    "G": ["Belgium", "Egypt", "IR Iran", "New Zealand"],
    "H": ["Spain", "Cabo Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Norway", "Iraq"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "Colombia", "Uzbekistan", "Congo DR"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

# Confederation of each qualified nation (handy for reports / sanity checks).
CONFEDERATION = {
    # CONMEBOL
    "Argentina": "CONMEBOL", "Brazil": "CONMEBOL", "Colombia": "CONMEBOL",
    "Ecuador": "CONMEBOL", "Paraguay": "CONMEBOL", "Uruguay": "CONMEBOL",
    # UEFA
    "Austria": "UEFA", "Belgium": "UEFA", "Bosnia and Herzegovina": "UEFA",
    "Croatia": "UEFA", "Czechia": "UEFA", "England": "UEFA", "France": "UEFA",
    "Germany": "UEFA", "Netherlands": "UEFA", "Norway": "UEFA",
    "Portugal": "UEFA", "Scotland": "UEFA", "Spain": "UEFA", "Sweden": "UEFA",
    "Switzerland": "UEFA", "Türkiye": "UEFA",
    # CAF
    "Algeria": "CAF", "Cabo Verde": "CAF", "Congo DR": "CAF",
    "Côte d'Ivoire": "CAF", "Egypt": "CAF", "Ghana": "CAF", "Morocco": "CAF",
    "Senegal": "CAF", "South Africa": "CAF", "Tunisia": "CAF",
    # AFC
    "Australia": "AFC", "Iraq": "AFC", "IR Iran": "AFC", "Japan": "AFC",
    "Jordan": "AFC", "Korea Republic": "AFC", "Qatar": "AFC",
    "Saudi Arabia": "AFC", "Uzbekistan": "AFC",
    # CONCACAF
    "Canada": "CONCACAF", "Mexico": "CONCACAF", "United States": "CONCACAF",
    "Curaçao": "CONCACAF", "Haiti": "CONCACAF", "Panama": "CONCACAF",
    # OFC
    "New Zealand": "OFC",
}


def dataset_name(official: str) -> str:
    """Translate an official 2026 team name to the historical-dataset spelling."""
    return OFFICIAL_TO_DATASET.get(official, official)


def all_teams() -> list[str]:
    """Return the 48 qualified teams (official spelling), in group order."""
    teams: list[str] = []
    for group in GROUPS.values():
        teams.extend(group)
    return teams


# --------------------------------------------------------------------------
# Knockout bracket template (48-team format).
# --------------------------------------------------------------------------
# The Round of 32 is made of 16 ties.  Each tie references two *slots*:
#   ("1", "A")            -> winner of Group A
#   ("2", "B")            -> runner-up of Group B
#   ("3", ("A","B",...))  -> a best-third team allocated from one of the listed
#                            groups (see fifa2026.tournament for the allocator)
#
# The published format pairs the 12 group winners and 12 runners-up so that
# eight winners meet a best-third side, four winners meet a runner-up, and the
# remaining eight runners-up meet each other.  Slots are arranged into a fixed
# single-elimination tree, so a team's whole path is known from its group
# finish.  This default is a faithful, *balanced* realisation of those rules;
# it is not guaranteed to be byte-identical to FIFA's official third-place
# lookup table.  To use the exact official bracket, edit ``BRACKET`` below --
# the simulation engine consumes it generically.
#
# Each entry: (match_id, home_slot, away_slot).  Round of 32 match ids 73..88.
THIRDS_POOL = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")

BRACKET_R32 = [
    (73, ("2", "A"), ("2", "B")),
    (74, ("1", "E"), ("3", THIRDS_POOL)),
    (75, ("1", "F"), ("2", "C")),
    (76, ("1", "C"), ("2", "F")),
    (77, ("1", "I"), ("3", THIRDS_POOL)),
    (78, ("2", "K"), ("2", "L")),
    (79, ("1", "A"), ("3", THIRDS_POOL)),
    (80, ("1", "L"), ("2", "J")),
    (81, ("2", "D"), ("2", "G")),
    (82, ("1", "H"), ("3", THIRDS_POOL)),
    (83, ("1", "J"), ("2", "I")),
    (84, ("1", "B"), ("3", THIRDS_POOL)),
    (85, ("1", "K"), ("3", THIRDS_POOL)),
    (86, ("2", "E"), ("2", "H")),
    (87, ("1", "D"), ("3", THIRDS_POOL)),
    (88, ("1", "G"), ("3", THIRDS_POOL)),
]

# How the later rounds are wired together by match id.  Winner of the first
# listed match plays winner of the second.  This is a standard balanced tree.
BRACKET_R16 = [
    (89, 73, 74),
    (90, 75, 76),
    (91, 77, 78),
    (92, 79, 80),
    (93, 81, 82),
    (94, 83, 84),
    (95, 85, 86),
    (96, 87, 88),
]
BRACKET_QF = [
    (97, 89, 90),
    (98, 91, 92),
    (99, 93, 94),
    (100, 95, 96),
]
BRACKET_SF = [
    (101, 97, 98),
    (102, 99, 100),
]
BRACKET_FINAL = (103, 101, 102)

# Number of best third-placed teams that advance.
N_BEST_THIRDS = 8

# --------------------------------------------------------------------------
# Simulation defaults
# --------------------------------------------------------------------------
DEFAULT_N_SIMS = 20000
RANDOM_SEED = 1926  # year of the first World Cup; deterministic by default
