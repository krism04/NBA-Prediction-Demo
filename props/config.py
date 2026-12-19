"""Settings in one place. Change numbers here, not inside the model code."""
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SITE_DATA = ROOT / "site" / "data"
PRED_DIR = DATA / "predictions"

GAMES_CSV = DATA / "games.csv"          # one row per game
LOGS_CSV = DATA / "gamelogs.csv"        # one row per player per game
EVAL_CSV = DATA / "eval.csv"            # live predictions vs. results
BACKTEST_CSV = DATA / "backtest.csv"    # historical walk-forward check
STATE_JSON = DATA / "state.json"        # which scheduled runs already happened

ET = ZoneInfo("America/New_York")

# The 30 NBA teams as ESPN abbreviates them (filters out All-Star / exhibition teams).
NBA_TEAMS = {
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GS",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NO", "NY",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SA", "TOR", "UTAH", "WSH",
}

STATS = ("pts", "reb")

# --- Minutes model ---------------------------------------------------------
MIN_WINDOW = 20        # team games looked at for expected minutes
MIN_HALF_LIFE = 8      # recent games count more: weight halves every 8 games
TEAM_MINUTES = 240.0   # 5 players x 48 minutes
MAX_MINUTES = 42.0
DEFAULT_B2B = 0.97     # minutes multiplier on the 2nd night of a back-to-back

# --- Scoring / rebounding rates -------------------------------------------
RATE_WINDOW = 40       # games played looked at for per-minute rates
RATE_HALF_LIFE = 15
RATE_PRIOR_MINUTES = 60.0   # how strongly rates are pulled toward the long-run rate
OPP_WEIGHT = 0.5            # how much of the opponent's tendency to apply
OPP_WINDOW = 20

# --- Teammate out (with/without) ------------------------------------------
WOWY_MIN_TEAMMATE_MINUTES = 20.0  # only teammates who play this much matter
WOWY_SHRINK_GAMES = 8.0           # small samples get pulled toward "no change"

# --- Simulation ------------------------------------------------------------
N_SIMS = 2000
DEFAULT_MARGIN_SD = 12.0     # spread of final margins around the point spread
BLOWOUT_START = 14.0         # margin where starters begin losing minutes
DEFAULT_BLOWOUT_BETA = 0.35  # minutes lost per point of margin beyond that
STARTER_MINUTES = 26.0
MIN_SITE_MINUTES = 6.0       # players projected below this are left off the site

# --- Schedule (Eastern time) ----------------------------------------------
MORNING_HOURS = range(3, 8)    # a 3 AM run that GitHub delays still counts
EVENING_HOURS = range(18, 22)  # same for 6 PM

# Seasons start in October; used for a first-time history download.
DEFAULT_BACKFILL_START = "2024-10-22"
