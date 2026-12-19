"""Pull finished games (box scores) and today's slate (spreads, injuries) from ESPN."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import espn, store


def _dates(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def ingest_dates(start: date, end: date, verbose: bool = True) -> int:
    """Download every completed game between start and end (inclusive). Returns games added."""
    have_logs = set(store.load_logs()["game_id"].astype(str))
    added = 0
    for d in _dates(start, end):
        ds = d.strftime("%Y%m%d")
        try:
            games = espn.parse_scoreboard(espn.fetch_scoreboard(ds), ds)
        except RuntimeError as e:
            print(f"  ! {d}: {e}")
            continue
        store.save_games(games)
        box_rows = []
        for g in games:
            if not g["completed"] or g["game_id"] in have_logs:
                continue
            rows = espn.parse_boxscore(espn.fetch_summary(g["game_id"]), g)
            espn.check_structure(rows, g)
            box_rows.extend(rows)
            have_logs.add(g["game_id"])
            added += 1
        store.save_logs(box_rows)
        if verbose and games:
            print(f"  {d}: {len(games)} games, {sum(1 for g in games if g['completed'])} final")
    return added


def update_results(through: date, lookback_days: int = 3) -> int:
    """Catch up from the last stored date (re-checking a few days back for late finals)."""
    logs = store.load_logs()
    if logs.empty:
        raise SystemExit("No history yet. Run the one-time backfill first (see README).")
    last = date.fromisoformat(str(logs["date"].max()))
    return ingest_dates(last - timedelta(days=lookback_days), through)


def slate(d: date) -> pd.DataFrame:
    """Today's games with spread/total, before tip-off."""
    ds = d.strftime("%Y%m%d")
    games = espn.parse_scoreboard(espn.fetch_scoreboard(ds), ds)
    # If the scoreboard is missing a line, the game summary's pickcenter often has it.
    for g in games:
        if g["spread_home"] is None and not g["completed"]:
            try:
                js = espn.fetch_summary(g["game_id"])
                m, t = espn.parse_spread(js.get("pickcenter"), g["home"], g["away"])
                g["spread_home"], g["total"] = m, t if t is not None else g["total"]
            except RuntimeError:
                pass
    store.save_games(games)
    return pd.DataFrame(games)


def injuries(slate_df: pd.DataFrame) -> list[dict]:
    names = {}
    for _, g in slate_df.iterrows():
        names[g["home_name"]] = g["home"]
        names[g["away_name"]] = g["away"]
    try:
        return espn.parse_injuries(espn.fetch_injuries(), names)
    except RuntimeError as e:
        print(f"  ! injury report unavailable: {e}")
        return []
