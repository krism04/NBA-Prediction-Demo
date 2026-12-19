"""Extra context for the dashboard: defense vs. position and the model's track record."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config as C
from .model import _pos_group

GROUPS = ("G", "F", "C")
DEF_WINDOW = 20  # each team's last 20 games


def _letter(rank: int, n: int = 30) -> str:
    """Rank 1 = gives up the most (best matchup for an over)."""
    q = (rank - 1) / max(n, 1)
    return "A" if q < 0.2 else "B" if q < 0.4 else "C" if q < 0.6 else "D" if q < 0.8 else "F"


def defense_table(logs: pd.DataFrame, target: date) -> dict:
    """For every team: points/rebounds allowed per game, overall and to guards/forwards/centers,
    with ranks (1 = allows the most) and a letter grade from an over bettor's point of view."""
    t = target.isoformat()
    lg = logs[(logs["date"] < t) & (logs["date"] >= (target - timedelta(days=150)).isoformat())]
    played = lg[lg["minutes"] > 0].assign(pg=lambda d: d["pos"].map(_pos_group))
    if played.empty:
        return {}
    # League per-48 rate by position (what an average defense allows).
    league = {}
    for g, d in played.groupby("pg"):
        m = d["minutes"].sum()
        for s in C.STATS:
            league[(g, s)] = d[s].sum() / m * 48 if m else np.nan

    rows = {}
    for team, d in played.groupby("opp"):
        gids = d.drop_duplicates("game_id").sort_values("date")["game_id"].tail(DEF_WINDOW)
        d = d[d["game_id"].isin(gids)]
        n = len(gids)
        r = {"games": int(n)}
        for s in C.STATS:
            r[s] = {"per_game": float(d[s].sum() / n)}
            for g in GROUPS:
                dg = d[d["pg"] == g]
                m = dg["minutes"].sum()
                rate = dg[s].sum() / m * 48 if m > 0 else np.nan
                r[s][g] = {"per_game": float(dg[s].sum() / n),
                           "vs_league": float(rate / league[(g, s)] - 1) if m > 0 and league.get((g, s)) else 0.0}
        rows[team] = r

    teams = list(rows)
    for s in C.STATS:
        order = sorted(teams, key=lambda k: -rows[k][s]["per_game"])
        for i, k in enumerate(order):
            rows[k][s]["rank"] = i + 1
            rows[k][s]["grade"] = _letter(i + 1, len(teams))
        for g in GROUPS:
            order = sorted(teams, key=lambda k: -rows[k][s][g]["vs_league"])
            for i, k in enumerate(order):
                rows[k][s][g]["rank"] = i + 1
                rows[k][s][g]["grade"] = _letter(i + 1, len(teams))
    # Round for the JSON.
    for r in rows.values():
        for s in C.STATS:
            r[s]["per_game"] = round(r[s]["per_game"], 1)
            for g in GROUPS:
                r[s][g]["per_game"] = round(r[s][g]["per_game"], 1)
                r[s][g]["vs_league"] = round(r[s][g]["vs_league"], 3)
    return rows


def player_accuracy() -> dict:
    """How close the projection has been for each player (backtest + live grading).
    Returns {player_id: {stat: {n, mae, bias, grade}}}. Grade is relative to other
    players: A = the model's most accurate 20% of players for that stat."""
    frames = [pd.read_csv(f, dtype={"player_id": str}) for f in (C.BACKTEST_CSV, C.EVAL_CSV) if f.exists()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df = df[df["main"] == 1].drop_duplicates(["date", "player_id", "stat"], keep="last")
    df = df.assign(err=(df["mean"] - df["actual"]))
    out = {}
    for st, d in df.groupby("stat"):
        g = d.groupby("player_id").agg(n=("err", "size"), mae=("err", lambda e: e.abs().mean()),
                                       bias=("err", "mean"), avg=("actual", "mean"))
        # Error relative to the player's typical output, so a 30-ppg scorer isn't
        # punished for bigger raw misses than a bench player.
        g["rel"] = g["mae"] / np.sqrt(g["avg"].clip(lower=1))
        ok = g[g["n"] >= 8]
        if not ok.empty:
            pct = ok["rel"].rank(pct=True)
            grades = pd.cut(pct, [0, .2, .4, .6, .8, 1.0], labels=list("ABCDF"), include_lowest=True)
            g.loc[ok.index, "grade"] = grades.astype(str)
        for pid, r in g.iterrows():
            out.setdefault(pid, {})[st] = {
                "n": int(r["n"]), "mae": round(float(r["mae"]), 1), "bias": round(float(r["bias"]), 1),
                "grade": r.get("grade") if isinstance(r.get("grade"), str) else None}
    return out
