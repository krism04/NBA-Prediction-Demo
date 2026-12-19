"""Turn projections + simulations into the JSON files the dashboard reads."""
from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .model import _pos_group, pmf_from_sims
from .scouting import defense_table, player_accuracy


def _r(x, k=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)


def player_history(logs: pd.DataFrame, pid: str, n: int = 82) -> dict:
    df = logs[(logs["player_id"] == pid) & (logs["minutes"] > 0)]
    if df.empty:
        return {"date": [], "opp": [], "min": [], "pts": [], "reb": []}
    season = df["season"].max()
    df = df[df["season"] == season].tail(n)
    return {"date": df["date"].tolist(), "opp": df["opp"].tolist(),
            "min": [round(float(m), 1) for m in df["minutes"]],
            "pts": df["pts"].astype(int).tolist(), "reb": df["reb"].astype(int).tolist()}


def write_outputs(projections: list[dict], sims: dict, logs: pd.DataFrame, target: date,
                  run: str, out_dir=C.SITE_DATA, demo: bool = False, keep_prediction: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sims_dir = out_dir / "sims"
    if sims_dir.exists():
        shutil.rmtree(sims_dir)
    sims_dir.mkdir()

    games = []
    for gid, g in sims.items():
        gm = g["game"]
        games.append({
            "game_id": gid, "home": gm["home"], "away": gm["away"],
            "start_utc": gm.get("start_utc"),
            "spread_home": _r(gm.get("spread_home"), 1) if pd.notna(gm.get("spread_home")) else None,
            "total": _r(gm.get("total"), 1) if pd.notna(gm.get("total")) else None,
            "outs": sorted({f"{o['player']} ({o['team']})" for o in g["outs"]}),
        })

    acc = player_accuracy()
    players = []
    for p in projections:
        if p["exp_min"] < C.MIN_SITE_MINUTES:
            continue
        s = sims[p["game_id"]]["sims"][p["player_id"]]
        entry = {
            "id": p["player_id"], "name": p["player"], "team": p["team"], "opp": p["opp"],
            "home": p["home"], "game_id": p["game_id"], "pos": p["pos"],
            "status": p.get("status") or "", "b2b": bool(p.get("b2b")),
            "notes": p.get("notes", []),
            "min": _r(float(np.mean(s["minutes"])), 1),
            "implied_team_pts": _r(p.get("implied_team_pts"), 1),
            "pg": _pos_group(p["pos"]),
            "acc": acc.get(p["player_id"], {}),
            "hist": player_history(logs, p["player_id"]),
        }
        for st in C.STATS:
            x = s[st]
            pmf = pmf_from_sims(x)
            entry[st] = {
                "mean": _r(x.mean(), 2), "median": _r(np.median(x), 1), "sd": _r(x.std(), 2),
                "p10": int(np.percentile(x, 10)), "p90": int(np.percentile(x, 90)),
                "pmf": [round(float(v), 4) for v in pmf],
            }
        players.append(entry)

    # Raw simulations for the parlay builder (one file per game, loaded on demand).
    for gid, g in sims.items():
        payload = {"n": None, "players": {}}
        for pid, s in g["sims"].items():
            if pid not in {pl["id"] for pl in players}:
                continue
            payload["n"] = len(s["pts"])
            payload["players"][pid] = {st: s[st].astype(int).tolist() for st in C.STATS}
        (sims_dir / f"{gid}.json").write_text(json.dumps(payload, separators=(",", ":")))

    slate = {
        "date": target.isoformat(), "run": run, "demo": demo,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "games": sorted(games, key=lambda g: g["start_utc"] or ""),
        "defense": defense_table(logs, target),
        "players": sorted(players, key=lambda p: -p["pts"]["mean"]),
    }
    (out_dir / "slate.json").write_text(json.dumps(slate, separators=(",", ":")))
    if keep_prediction:
        C.PRED_DIR.mkdir(parents=True, exist_ok=True)
        slim = {"date": slate["date"], "run": run, "players": [
            {"id": p["id"], "name": p["name"], "team": p["team"],
             **{st: {"mean": p[st]["mean"], "pmf": p[st]["pmf"]} for st in C.STATS}} for p in players]}
        (C.PRED_DIR / f"{target.isoformat()}.json").write_text(json.dumps(slim, separators=(",", ":")))
    return slate


def write_empty(target: date, run: str, message: str, out_dir=C.SITE_DATA):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "slate.json").write_text(json.dumps({
        "date": target.isoformat(), "run": run, "games": [], "players": [], "message": message,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes")}))
