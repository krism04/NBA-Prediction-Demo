"""Fake-but-realistic league for testing everything without internet.

Generates a season of box scores where we KNOW the true player rates, so the
backtest can show whether the model's probabilities are honest.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import NBA_TEAMS

FIRST = ["Jalen", "Marcus", "Devin", "Tyrese", "Darius", "Andre", "Malik", "Cam", "Jaylen", "Isaiah",
         "Keon", "Trey", "Miles", "Josh", "Aaron", "Bennett", "Coby", "Dante", "Elijah", "Grant"]
LAST = ["Walker", "Brooks", "Carter", "Hayes", "Mitchell", "Coleman", "Reed", "Price", "Fields", "Bishop",
        "Holland", "Graves", "Sutton", "Barnes", "Lowry", "Payne", "Quinn", "Rivers", "Stone", "Vaughn"]
POS = ["PG", "SG", "SF", "PF", "C", "G", "SF", "PF", "C", "SG", "F", "PG", "C"]
MIN_TEMPLATE = [35, 33, 32, 30, 28, 24, 21, 18, 15, 12, 8, 5, 3]


def make_league(seed: int = 7):
    rng = np.random.default_rng(seed)
    teams = sorted(NBA_TEAMS)
    players, pid = [], 4_000_000
    for t in teams:
        strength = rng.normal(0, 4)
        for i in range(13):
            pos = POS[i]
            big = pos in ("C", "PF")
            pts_rate = rng.uniform(0.55, 0.95) if i < 3 else rng.uniform(0.3, 0.65)
            reb_rate = rng.uniform(0.25, 0.42) if big else rng.uniform(0.09, 0.22)
            players.append(dict(player_id=str(pid), player=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                                team=t, pos=pos, min_mean=MIN_TEMPLATE[i] + rng.normal(0, 2),
                                pts_rate=pts_rate, reb_rate=reb_rate, strength=strength,
                                usage_bump=rng.uniform(0.0, 0.15) if i < 6 else 0.0))
            pid += 1
    return pd.DataFrame(players)


def make_season(start: date, days: int, seed: int = 7):
    rng = np.random.default_rng(seed + 1)
    league = make_league(seed)
    teams = sorted(league["team"].unique())
    strength = league.groupby("team")["strength"].first().to_dict()
    injured_until = {}  # player_id -> date
    games, logs, gid = [], [], 401_700_000
    played_yday = set()
    for k in range(days):
        d = start + timedelta(days=k)
        ds = d.isoformat()
        avail = [t for t in teams if t not in played_yday or rng.random() < 0.3]
        rng.shuffle(avail)
        n_games = min(len(avail) // 2, int(rng.integers(4, 12)))
        today = set()
        for j in range(n_games):
            home, away = avail[2 * j], avail[2 * j + 1]
            today |= {home, away}
            spread = round((strength[home] - strength[away] + 2.5) * 2) / 2
            total = round(rng.normal(228, 6) * 2) / 2
            margin = rng.normal(spread, 12)
            pace = rng.lognormal(0, 0.05) * total / 228
            gid += 1
            g = dict(game_id=str(gid), date=ds, start_utc=f"{ds}T00:00Z", season=start.year + 1,
                     season_type=2, completed=True, state="post", home=home, away=away,
                     home_name=home, away_name=away, home_score=None, away_score=None,
                     spread_home=spread, total=total)
            score = {}
            for team, opp, is_home in ((home, away, 1), (away, home, 0)):
                roster = league[league.team == team]
                out = set()
                for _, p in roster.iterrows():
                    if injured_until.get(p.player_id, d - timedelta(days=1)) >= d:
                        out.add(p.player_id)
                    elif rng.random() < 0.025:
                        injured_until[p.player_id] = d + timedelta(days=int(rng.integers(0, 12)))
                        out.add(p.player_id)
                bump = roster[roster.player_id.isin(out) & (roster.min_mean > 20)]
                team_margin = margin if is_home else -margin
                tot = 0
                for _, p in roster.iterrows():
                    row = dict(game_id=str(gid), date=ds, season=start.year + 1, team=team, opp=opp,
                               home=is_home, player_id=p.player_id, player=p.player, pos=p.pos,
                               starter=int(p.min_mean > 27), dnp=0, reason="", minutes=0.0,
                               pts=0, reb=0, fga=0, fta=0)
                    if p.player_id in out:
                        row.update(dnp=1, reason="OUT")
                        logs.append(row)
                        continue
                    extra_min = 0.0 if bump.empty else 0.12 * bump.min_mean.sum() * (p.min_mean / 240) * 1.6
                    m = p.min_mean + extra_min + rng.normal(0, 4)
                    lead = abs(team_margin)
                    if p.min_mean > 26:
                        m -= 0.35 * max(0, lead - 14) * p.min_mean / 36
                    elif p.min_mean < 18:
                        m += 0.2 * max(0, lead - 14)
                    m = float(np.clip(m, 0, 46))
                    if m < 1.5 and p.min_mean < 8:
                        row.update(dnp=1, reason="DNP-COACH'S DECISION")
                        logs.append(row)
                        continue
                    usage = 1 + (p.usage_bump * len(bump))
                    env = (1 + 0.6 * (strength[team] - strength[opp]) / 100) * pace
                    mu_p = p.pts_rate * usage * env * m * rng.lognormal(0, 0.1)
                    mu_r = p.reb_rate * (1 + 0.5 * p.usage_bump * len(bump)) * m * pace * rng.lognormal(0, 0.1)
                    pts = rng.negative_binomial(max(mu_p, 1e-3) / 1.0, 0.5)  # phi = 2
                    reb = rng.negative_binomial(max(mu_r, 1e-3) / 0.3, 1 / 1.3)
                    row.update(minutes=round(m, 2), pts=int(pts), reb=int(reb))
                    tot += pts
                    logs.append(row)
                score[team] = tot
            g["home_score"], g["away_score"] = score[home], score[away]
            games.append(g)
        played_yday = today
    # Injury report for the day after the last simulated day
    nxt = start + timedelta(days=days)
    inj = [dict(team=league.set_index("player_id").team[p], player_id=p,
                player=league.set_index("player_id").player[p], status="Out", comment="")
           for p, until in injured_until.items() if until >= nxt]
    return pd.DataFrame(games), pd.DataFrame(logs), league, inj


def demo_slate(league: pd.DataFrame, d: date, n_games: int = 8, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = sorted(league.team.unique())
    rng.shuffle(teams)
    strength = league.groupby("team")["strength"].first().to_dict()
    rows = []
    for j in range(n_games):
        home, away = teams[2 * j], teams[2 * j + 1]
        rows.append(dict(game_id=str(402_000_000 + j), date=d.isoformat(),
                         start_utc=f"{(d + timedelta(days=1)).isoformat()}T{('00:00', '00:30', '01:00', '02:30')[j % 4]}Z",
                         season=d.year, season_type=2, completed=False, state="pre",
                         home=home, away=away, home_name=home, away_name=away,
                         home_score=None, away_score=None,
                         spread_home=round((strength[home] - strength[away] + 2.5) * 2) / 2,
                         total=round(float(rng.normal(228, 6)) * 2) / 2))
    return pd.DataFrame(rows)
