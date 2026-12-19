"""Grading: did the model's 70% calls hit about 70% of the time?

* `grade_date` runs every morning on the previous night's final predictions.
* `backtest` replays past dates, using only data from before each date, so you
  get a calibration read on day one instead of waiting weeks.
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import config as C
from .model import build_context, project_slate, pmf_from_sims

OFFSETS = {"pts": (-4, -2, 0, 2, 4), "reb": (-2, -1, 0, 1, 2)}


def _graded_rows(pmf, actual: int, stat: str) -> list[tuple]:
    pmf = np.asarray(pmf, float)
    over = 1 - np.cumsum(pmf)  # over[k] = P(X > k) = P(X >= k + 0.5)
    # Main line = the half-point line closest to 50/50 (what a book would post).
    k0 = int(np.argmin(np.abs(over - 0.5)))
    rows = []
    for off in OFFSETS[stat]:
        k = k0 + off
        if k < 0:
            continue
        p = float(over[k]) if k < len(over) else 0.0
        if 0.03 <= p <= 0.97:
            rows.append((k + 0.5, round(p, 4), int(actual > k + 0.5), int(off == 0)))
    return rows


def grade_predictions(pred: dict, logs_day: pd.DataFrame, source: str) -> pd.DataFrame:
    actual = logs_day[logs_day["minutes"] > 0].set_index("player_id")
    rows = []
    for p in pred["players"]:
        if p["id"] not in actual.index:
            continue  # didn't play -> void, like a sportsbook
        a = actual.loc[p["id"]]
        if isinstance(a, pd.DataFrame):
            a = a.iloc[0]
        for st in C.STATS:
            for line, prob, hit, main in _graded_rows(p[st]["pmf"], int(a[st]), st):
                rows.append(dict(date=pred["date"], source=source, player_id=p["id"], player=p["name"],
                                 stat=st, line=line, p_over=prob, hit=hit, main=main,
                                 mean=p[st]["mean"], actual=int(a[st])))
    return pd.DataFrame(rows)


def grade_date(d: date, logs: pd.DataFrame) -> int:
    f = C.PRED_DIR / f"{d.isoformat()}.json"
    if not f.exists():
        return 0
    day = logs[logs["date"] == d.isoformat()]
    if day.empty:
        return 0
    df = grade_predictions(json.loads(f.read_text()), day, "live")
    if df.empty:
        return 0
    old = pd.read_csv(C.EVAL_CSV) if C.EVAL_CSV.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old["date"] != d.isoformat()]
    pd.concat([old, df], ignore_index=True).to_csv(C.EVAL_CSV, index=False)
    return len(df)


def backtest(logs: pd.DataFrame, games: pd.DataFrame, end: date, days: int, n_sims: int = 1500,
             verbose: bool = True) -> pd.DataFrame:
    start = end - timedelta(days=days)
    dates = sorted(d for d in games["date"].unique() if start.isoformat() <= d <= end.isoformat())
    out = []
    for ds in dates:
        d = date.fromisoformat(ds)
        day_games = games[(games["date"] == ds) & (games["completed"].astype(str).str.lower() == "true")]
        day_logs = logs[logs["date"] == ds]
        if day_games.empty or day_logs.empty:
            continue
        ctx = build_context(logs, d, games=games)
        # Who was out that night = listed but didn't play for a reason other than coach's decision.
        dnp = day_logs[(day_logs["minutes"] <= 0) & ~day_logs["reason"].str.upper().str.contains("COACH")]
        outs = {t: set(df["player_id"]) for t, df in dnp.groupby("team")}
        proj, sims, _ = project_slate(logs, day_games, [], d, n_sims=n_sims, ctx=ctx, out_override=outs)
        pred = {"date": ds, "players": []}
        for p in proj:
            if p["exp_min"] < C.MIN_SITE_MINUTES:
                continue
            s = sims[p["game_id"]]["sims"][p["player_id"]]
            pred["players"].append({"id": p["player_id"], "name": p["player"],
                                    **{st: {"mean": float(s[st].mean()), "pmf": pmf_from_sims(s[st]).tolist()}
                                       for st in C.STATS}})
        g = grade_predictions(pred, day_logs, "backtest")
        out.append(g)
        if verbose:
            print(f"  backtest {ds}: {len(pred['players'])} players graded")
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    df.to_csv(C.BACKTEST_CSV, index=False)
    return df


def _buckets(df: pd.DataFrame) -> list[dict]:
    edges = np.arange(0.0, 1.0001, 0.1)
    df = df.assign(b=pd.cut(df["p_over"], edges, include_lowest=True))
    res = []
    for b, g in df.groupby("b", observed=True):
        if len(g) < 5:
            continue
        res.append({"lo": round(b.left, 2), "hi": round(b.right, 2), "n": int(len(g)),
                    "pred": round(float(g["p_over"].mean()), 4), "actual": round(float(g["hit"].mean()), 4)})
    return res


def _summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0}
    out = {"n": int(len(df)), "dates": int(df["date"].nunique()),
           "first": str(df["date"].min()), "last": str(df["date"].max()),
           "brier": round(float(((df["p_over"] - df["hit"]) ** 2).mean()), 4),
           "buckets": _buckets(df), "by_stat": {}}
    # Baseline: Brier score of always saying the average hit rate (lower is better).
    base = df["hit"].mean()
    out["brier_baseline"] = round(float(((base - df["hit"]) ** 2).mean()), 4)
    for st, g in df.groupby("stat"):
        main = g[g["main"] == 1]
        out["by_stat"][st] = {
            "n": int(len(g)), "buckets": _buckets(g),
            "mae": round(float((main["mean"] - main["actual"]).abs().mean()), 2) if len(main) else None,
            "bias": round(float((main["mean"] - main["actual"]).mean()), 2) if len(main) else None,
        }
    # The picks you'd actually play: 60%+ on either side.
    strong = df[(df["p_over"] >= 0.6) | (df["p_over"] <= 0.4)]
    if len(strong):
        conf = np.where(strong["p_over"] >= 0.6, strong["p_over"], 1 - strong["p_over"])
        won = np.where(strong["p_over"] >= 0.6, strong["hit"], 1 - strong["hit"])
        out["strong"] = {"n": int(len(strong)), "pred": round(float(conf.mean()), 4),
                         "actual": round(float(won.mean()), 4)}
    return out


def write_calibration(out_dir=C.SITE_DATA) -> dict:
    res = {}
    for name, f in (("live", C.EVAL_CSV), ("backtest", C.BACKTEST_CSV)):
        df = pd.read_csv(f) if f.exists() else pd.DataFrame()
        res[name] = _summary(df) if not df.empty else {"n": 0}
        if name == "live" and not df.empty:
            recent = df[df["date"] >= (date.fromisoformat(df["date"].max()) - timedelta(days=30)).isoformat()]
            res["live_30d"] = _summary(recent)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calibration.json").write_text(json.dumps(res, separators=(",", ":")))
    return res
