"""Reading and writing the history files in data/."""
from __future__ import annotations

import json

import pandas as pd

from .config import DATA, GAMES_CSV, LOGS_CSV, STATE_JSON

GAME_COLS = ["game_id", "date", "start_utc", "season", "season_type", "completed", "state",
             "home", "away", "home_name", "away_name", "home_score", "away_score",
             "spread_home", "total"]
LOG_COLS = ["game_id", "date", "season", "team", "opp", "home", "player_id", "player", "pos",
            "starter", "dnp", "reason", "minutes", "pts", "reb", "fga", "fta"]


def load_games() -> pd.DataFrame:
    if GAMES_CSV.exists():
        return pd.read_csv(GAMES_CSV, dtype={"game_id": str})
    return pd.DataFrame(columns=GAME_COLS)


def load_logs() -> pd.DataFrame:
    if LOGS_CSV.exists():
        df = pd.read_csv(LOGS_CSV, dtype={"game_id": str, "player_id": str, "reason": str})
        df["reason"] = df["reason"].fillna("")
        return df
    return pd.DataFrame(columns=LOG_COLS)


def save_games(new_rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    old = load_games()
    new = pd.DataFrame(new_rows, columns=GAME_COLS) if not isinstance(new_rows, pd.DataFrame) else new_rows
    if new.empty:
        return old
    df = pd.concat([old, new], ignore_index=True) if not old.empty else new
    df = df.drop_duplicates("game_id", keep="last").sort_values(["date", "game_id"])
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(GAMES_CSV, index=False)
    return df


def save_logs(new_rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    old = load_logs()
    new = pd.DataFrame(new_rows, columns=LOG_COLS) if not isinstance(new_rows, pd.DataFrame) else new_rows
    if new.empty:
        return old
    df = pd.concat([old, new], ignore_index=True) if not old.empty else new
    df = df.drop_duplicates(["game_id", "player_id"], keep="last").sort_values(["date", "game_id", "team"])
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_csv(LOGS_CSV, index=False)
    return df


def load_state() -> dict:
    if STATE_JSON.exists():
        return json.loads(STATE_JSON.read_text())
    return {}


def save_state(state: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    STATE_JSON.write_text(json.dumps(state, indent=2))
