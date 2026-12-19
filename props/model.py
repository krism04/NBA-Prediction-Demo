"""The projection model.

For each player on tonight's slate:
  1. Expected minutes (recent minutes, coach DNPs count as 0, back-to-backs,
     then the team is re-balanced to 240 minutes after removing players ruled out).
  2. Points and rebounds per minute (recent games weighted more, pulled toward a
     longer-run rate so hot/cold streaks don't swing it too far).
  3. Adjustments: game environment (Vegas team total, or opponent defense when
     there is no line) and teammates ruled out (how this player's rate changed
     in past games without that teammate, shrunk when the sample is small).
  4. Monte Carlo: each simulated game draws a final margin (blowouts cut starter
     minutes), a shared pace shock, the player's minutes, and then a count from an
     over-dispersed distribution. Players in the same game share the margin and
     pace draws, which is what makes same-game parlay math possible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config as C
from .espn import is_out


# --------------------------------------------------------------------------- utilities
def _decay_weights(n: int, half_life: float) -> np.ndarray:
    """Weights for n games ordered oldest -> newest; newest gets weight 1."""
    age = np.arange(n)[::-1]
    return 0.5 ** (age / half_life)


def _pos_group(pos: str) -> str:
    pos = str(pos or "").upper()
    if "C" in pos:
        return "C"
    if "G" in pos and "F" not in pos:
        return "G"
    return "F"


def _coach_dnp(reason: str) -> bool:
    return "COACH" in str(reason).upper()


@dataclass
class Context:
    """Everything the model learned from history before the target date."""
    logs: pd.DataFrame
    by_player: dict
    team_games: dict          # team -> list of (date, game_id) oldest->newest
    league_rate: dict         # stat -> per-minute rate
    pos_rate: dict            # (pos_group, stat) -> per-minute rate
    opp_factor: dict          # (opp, stat) -> multiplier
    team_pts: dict            # team -> recent average points scored
    league_total: float
    vegas_total: float        # average posted game total recently (same scale as tonight's line)
    phi: dict                 # stat -> dispersion (variance / mean)
    played_sets: dict = field(default_factory=dict)   # (team, player_id) -> set(game_id)


def build_context(logs: pd.DataFrame, target: date, lookback_days: int = 420,
                  games: pd.DataFrame | None = None) -> Context:
    t = target.isoformat()
    start = (target - timedelta(days=lookback_days)).isoformat()
    lg = logs[(logs["date"] < t) & (logs["date"] >= start)].copy()
    lg["minutes"] = lg["minutes"].astype(float)
    lg = lg.sort_values(["date", "game_id"])
    played = lg[lg["minutes"] > 0]

    by_player = {pid: df for pid, df in lg.groupby("player_id", sort=False)}

    team_games = {}
    for team, df in lg.drop_duplicates(["team", "game_id"]).groupby("team"):
        team_games[team] = list(zip(df["date"], df["game_id"]))

    # League and position per-minute rates (last ~120 days for freshness).
    recent = played[played["date"] >= (target - timedelta(days=120)).isoformat()]
    if recent["minutes"].sum() < 2000:
        recent = played
    mins = recent["minutes"].sum() or 1.0
    league_rate = {s: recent[s].sum() / mins for s in C.STATS}
    recent = recent.assign(pg=recent["pos"].map(_pos_group))
    pos_rate = {}
    for pg, df in recent.groupby("pg"):
        m = df["minutes"].sum()
        for s in C.STATS:
            pos_rate[(pg, s)] = df[s].sum() / m if m > 500 else league_rate[s]

    # Opponent factor: what players score/rebound per minute against this team,
    # over its last OPP_WINDOW games, relative to league average.
    opp_factor = {}
    for opp, df in played.groupby("opp"):
        gids = df.drop_duplicates("game_id")["game_id"].tolist()[-C.OPP_WINDOW:]
        d = df[df["game_id"].isin(gids)]
        m = d["minutes"].sum()
        for s in C.STATS:
            ratio = (d[s].sum() / m) / league_rate[s] if m > 0 and league_rate[s] > 0 else 1.0
            # Shrink small samples toward 1.
            k = len(gids) / (len(gids) + 5)
            opp_factor[(opp, s)] = 1 + C.OPP_WEIGHT * k * (ratio - 1)

    # Team scoring (for comparing to tonight's Vegas implied total).
    team_pts = {}
    tg = played.groupby(["team", "game_id", "date"], as_index=False)["pts"].sum().sort_values("date")
    for team, df in tg.groupby("team"):
        team_pts[team] = df["pts"].tail(20).mean()
    league_total = 2 * float(np.mean(list(team_pts.values()))) if team_pts else 228.0
    vegas_total = league_total
    if games is not None and not games.empty and "total" in games:
        g = games[(games["date"] < t) & (games["date"] >= (target - timedelta(days=60)).isoformat())]
        tot = pd.to_numeric(g["total"], errors="coerce").dropna()
        if len(tot) >= 30:
            vegas_total = float(tot.mean())

    # Dispersion: how noisy is a player's count given his minutes?
    phi = {}
    for s in C.STATS:
        rate = played.groupby("player_id").apply(
            lambda d: d[s].sum() / max(d["minutes"].sum(), 1), include_groups=False)
        e = played["player_id"].map(rate) * played["minutes"]
        ok = e > 1
        val = float(((played.loc[ok, s] - e[ok]) ** 2).sum() / e[ok].sum()) if ok.sum() > 200 else np.nan
        default = 2.0 if s == "pts" else 1.3
        phi[s] = float(np.clip(val if np.isfinite(val) else default, 1.05, 4.0))

    played_sets = {}
    for (team, pid), df in played.groupby(["team", "player_id"]):
        played_sets[(team, pid)] = set(df["game_id"])

    return Context(lg, by_player, team_games, league_rate, pos_rate, opp_factor,
                   team_pts, league_total, vegas_total, phi, played_sets)


# --------------------------------------------------------------------------- per-player pieces
def expected_minutes(pdf: pd.DataFrame) -> tuple[float, float, float]:
    """(minutes when available, minutes SD, share of recent games started)."""
    rows = pdf[(pdf["minutes"] > 0) | pdf["reason"].map(_coach_dnp)].tail(C.MIN_WINDOW)
    if rows.empty:
        return 0.0, 4.0, 0.0
    w = _decay_weights(len(rows), C.MIN_HALF_LIFE)
    m = rows["minutes"].to_numpy(float)
    mu = float(np.average(m, weights=w))
    sd = float(np.sqrt(np.average((m - mu) ** 2, weights=w))) if len(rows) > 2 else 5.0
    starts = float(pdf["starter"].tail(5).mean()) if len(pdf) else 0.0
    return mu, float(np.clip(sd, 2.5, 8.0)), starts


def per_minute_rate(pdf: pd.DataFrame, stat: str, prior: float) -> float:
    rows = pdf[pdf["minutes"] > 0].tail(C.RATE_WINDOW)
    if rows.empty:
        return prior
    w = _decay_weights(len(rows), C.RATE_HALF_LIFE)
    num = float(np.sum(w * rows[stat].to_numpy(float)))
    den = float(np.sum(w * rows["minutes"].to_numpy(float)))
    return (num + prior * C.RATE_PRIOR_MINUTES) / (den + C.RATE_PRIOR_MINUTES)


def long_run_rate(pdf: pd.DataFrame, stat: str, pos_prior: float) -> float:
    rows = pdf[pdf["minutes"] > 0]
    m = rows["minutes"].sum()
    if m < 300:
        # Blend whatever we have with the position average.
        return (rows[stat].sum() + pos_prior * 300) / (m + 300)
    return rows[stat].sum() / m


def wowy_multiplier(ctx: Context, team: str, pid: str, out_pid: str, stat: str):
    """How this player's per-minute rate changed in past games without a teammate.
    Returns (multiplier, games without) using this team's games only."""
    games = [g for _, g in ctx.team_games.get(team, [])][-82:]
    mine = ctx.played_sets.get((team, pid), set())
    theirs = ctx.played_sets.get((team, out_pid), set())
    pdf = ctx.by_player[pid]
    pdf = pdf[(pdf["team"] == team) & (pdf["minutes"] > 0) & pdf["game_id"].isin(games)]
    with_ = pdf[pdf["game_id"].isin(theirs)]
    without = pdf[~pdf["game_id"].isin(theirs) & pdf["game_id"].isin(mine)]
    n = len(without)
    if n == 0 or with_["minutes"].sum() < 60 or without["minutes"].sum() < 30:
        return 1.0, n
    r_with = with_[stat].sum() / with_["minutes"].sum()
    r_without = without[stat].sum() / without["minutes"].sum()
    if r_with <= 0:
        return 1.0, n
    k = n / (n + C.WOWY_SHRINK_GAMES)
    return float(np.clip(1 + k * (r_without / r_with - 1), 0.8, 1.35)), n


# --------------------------------------------------------------------------- roster for one team
def team_projection(ctx: Context, team: str, opp: str, target: date, out_ids: set,
                    out_names: set, statuses: dict, b2b: bool) -> list[dict]:
    games = ctx.team_games.get(team, [])
    recent10 = {g for _, g in games[-10:]}
    recent20 = {g for _, g in games[-20:]}
    players = []
    for pid, pdf in ctx.by_player.items():
        if pdf["team"].iloc[-1] != team:
            continue  # most recent appearance was for another team
        played_recent = pdf[(pdf["minutes"] > 0) & pdf["game_id"].isin(recent10)]
        if played_recent.empty:
            continue
        name = pdf["player"].iloc[-1]
        mu, sd, starts = expected_minutes(pdf)
        info = {
            "player_id": pid, "player": name, "team": team, "opp": opp,
            "pos": pdf["pos"].iloc[-1], "exp_min_base": mu, "min_sd": sd, "starter_share": starts,
            "status": statuses.get(pid) or statuses.get(name.lower(), ""),
            "out": pid in out_ids or name.lower() in out_names,
            "recent_share": pdf["game_id"].isin(recent20).sum() / max(len(recent20), 1),
        }
        players.append(info)

    active = [p for p in players if not p["out"]]
    out_players = [p for p in players if p["out"]]

    # Minutes: back-to-back, then re-balance the active players to 240.
    for p in active:
        p["exp_min"] = p["exp_min_base"] * (C.DEFAULT_B2B if b2b else 1.0)
    total = sum(p["exp_min"] for p in active)
    if total > 0:
        target_total = C.TEAM_MINUTES
        for _ in range(4):
            free = [p for p in active if p["exp_min"] < C.MAX_MINUTES - 1e-6]
            fixed = sum(p["exp_min"] for p in active if p not in free)
            ft = sum(p["exp_min"] for p in free)
            if ft <= 0:
                break
            scale = (target_total - fixed) / ft
            # Only scale up by up to 25% (blowing out a deep bench is unrealistic).
            scale = float(np.clip(scale, 0.85, 1.25))
            for p in free:
                p["exp_min"] = min(p["exp_min"] * scale, C.MAX_MINUTES)
            if abs(sum(p["exp_min"] for p in active) - target_total) < 0.5:
                break

    # Teammates out who were real rotation players and had been playing recently
    # (if a guy has been out for weeks, recent rates already reflect his absence).
    key_out = [o for o in out_players
               if o["exp_min_base"] >= C.WOWY_MIN_TEAMMATE_MINUTES and o["recent_share"] >= 0.6]

    for p in active:
        pdf = ctx.by_player[p["player_id"]]
        pg = _pos_group(p["pos"])
        p["notes"] = []
        for s in C.STATS:
            prior = long_run_rate(pdf, s, ctx.pos_rate.get((pg, s), ctx.league_rate[s]))
            rate = per_minute_rate(pdf, s, prior)
            mult = 1.0
            for o in key_out:
                m, n = wowy_multiplier(ctx, team, p["player_id"], o["player_id"], s)
                if abs(m - 1) >= 0.02:
                    p["notes"].append(f"{o['player']} out: {s} rate {m - 1:+.0%} ({n} g without)")
                mult *= m
            p[f"rate_{s}"] = rate
            p[f"wowy_{s}"] = float(np.clip(mult, 0.75, 1.5))
    for o in key_out:
        o["notes"] = []
    return active, out_players


# --------------------------------------------------------------------------- simulation
def _environment(ctx: Context, team: str, opp: str, is_home: bool, spread_home, total):
    env = {}
    implied = None
    if total is not None and np.isfinite(total) and spread_home is not None and np.isfinite(spread_home):
        implied = total / 2 + (spread_home / 2 if is_home else -spread_home / 2)
    base = ctx.team_pts.get(team)
    if implied is not None and base:
        # Compare tonight's implied total to this team's normal scoring, each relative
        # to its own league average (so the Vegas scale and box-score scale can differ).
        rel_tonight = implied / (ctx.vegas_total / 2)
        rel_normal = base / (ctx.league_total / 2)
        env["pts"] = float(np.clip(1 + 0.8 * (rel_tonight / rel_normal - 1), 0.85, 1.15))
    else:
        env["pts"] = ctx.opp_factor.get((opp, "pts"), 1.0)
    env["reb"] = ctx.opp_factor.get((opp, "reb"), 1.0)
    if total is not None and np.isfinite(total) and ctx.vegas_total:
        env["reb"] *= float(np.clip((total / ctx.vegas_total) ** 0.5, 0.95, 1.05))
    return env, implied


def simulate_game(ctx: Context, game: dict, rosters: dict, rng: np.random.Generator,
                  n_sims: int) -> dict:
    """rosters: team -> list of active player dicts. Returns sims dict and summaries."""
    spread = game.get("spread_home")
    spread = float(spread) if spread is not None and pd.notna(spread) else 0.0
    total = game.get("total")
    total = float(total) if total is not None and pd.notna(total) else None
    margin = rng.normal(spread, C.DEFAULT_MARGIN_SD, n_sims)           # home - away
    pace = rng.lognormal(-0.05 ** 2 / 2, 0.05, n_sims)                  # shared by both teams
    out = {"players": [], "sims": {}}
    for team, players in rosters.items():
        is_home = team == game["home"]
        opp = game["away"] if is_home else game["home"]
        env, implied = _environment(ctx, team, opp, is_home, spread, total)
        team_margin = margin if is_home else -margin
        lead = np.abs(team_margin)
        for p in players:
            if p["exp_min"] < 1:
                continue
            em = p["exp_min"]
            noise = rng.normal(0, p["min_sd"], n_sims)
            blow = np.zeros(n_sims)
            if em >= C.STARTER_MINUTES:
                blow = C.DEFAULT_BLOWOUT_BETA * np.maximum(0, lead - C.BLOWOUT_START) * (em / 36)
            elif em < 18:
                blow = -0.5 * C.DEFAULT_BLOWOUT_BETA * np.maximum(0, lead - C.BLOWOUT_START)
            mins = np.clip(em + noise - blow, 0, 48)
            res = {"minutes": mins}
            for s in C.STATS:
                form = rng.lognormal(-0.1 ** 2 / 2, 0.10, n_sims)
                mu = p[f"rate_{s}"] * p[f"wowy_{s}"] * env[s] * mins * pace * form
                phi = ctx.phi[s]
                mu = np.maximum(mu, 1e-6)
                nb_n = mu / (phi - 1)
                draws = rng.negative_binomial(nb_n, 1 / phi)
                res[s] = draws.astype(np.int16)
            p["env_pts"], p["env_reb"], p["implied_team_pts"] = env["pts"], env["reb"], implied
            out["sims"][p["player_id"]] = res
            out["players"].append(p)
    return out


def project_slate(logs: pd.DataFrame, slate: pd.DataFrame, injuries: list[dict], target: date,
                  n_sims: int = C.N_SIMS, seed: int | None = None, ctx: Context | None = None,
                  out_override: dict | None = None, games: pd.DataFrame | None = None):
    """Returns (list of player projection dicts, {game_id: sims}).
    out_override: team -> set(player_id) to force out (used by the backtest)."""
    ctx = ctx or build_context(logs, target, games=games)
    rng = np.random.default_rng(seed if seed is not None else int(target.strftime("%Y%m%d")))
    out_ids, out_names, statuses = set(), set(), {}
    for r in injuries:
        if r.get("player_id"):
            statuses[str(r["player_id"])] = r["status"]
        statuses[str(r["player"]).lower()] = r["status"]
        if is_out(r["status"]):
            if r.get("player_id"):
                out_ids.add(str(r["player_id"]))
            out_names.add(str(r["player"]).lower())
    yday = (target - timedelta(days=1)).isoformat()

    projections, sims = [], {}
    for _, g in slate.iterrows():
        g = g.to_dict()
        rosters, outs = {}, []
        for team, opp in ((g["home"], g["away"]), (g["away"], g["home"])):
            b2b = any(d == yday for d, _ in ctx.team_games.get(team, []))
            ids = out_ids | (out_override or {}).get(team, set())
            active, out_players = team_projection(ctx, team, opp, target, ids, out_names, statuses, b2b)
            for p in active:
                p["b2b"] = b2b
            rosters[team] = active
            outs.extend(out_players)
        res = simulate_game(ctx, g, rosters, rng, n_sims)
        for p in res["players"]:
            p["game_id"] = g["game_id"]
            p["home"] = int(p["team"] == g["home"])
        projections.extend(res["players"])
        sims[g["game_id"]] = {"sims": res["sims"], "outs": outs, "game": g}
    return projections, sims, ctx


def pmf_from_sims(x: np.ndarray, max_val: int | None = None) -> np.ndarray:
    max_val = int(x.max()) if max_val is None else max_val
    counts = np.bincount(np.clip(x, 0, max_val).astype(int), minlength=max_val + 1)
    return counts / counts.sum()


def prob_over(x: np.ndarray, line: float) -> float:
    return float((x > line).mean())
