"""Download and parse ESPN's public NBA data (scores, box scores, injuries, spreads).

ESPN does not document these endpoints, so every parser below is defensive: it
skips anything it can't read instead of crashing, and `check_structure` raises a
clear error if ESPN changes the layout.
"""
from __future__ import annotations

import re
import time

import requests

from .config import NBA_TEAMS

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
_session = requests.Session()
_session.headers.update({"User-Agent": "Mozilla/5.0 (personal NBA research script)"})


def get_json(url: str, params: dict | None = None, tries: int = 4, pause: float = 0.35) -> dict:
    last = None
    for attempt in range(tries):
        try:
            r = _session.get(url, params=params, timeout=25)
            if r.status_code == 200:
                time.sleep(pause)  # be polite
                return r.json()
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException as e:  # network hiccup
            last = str(e)
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"ESPN request failed ({last}): {url} {params}")


def fetch_scoreboard(date_str: str) -> dict:
    """date_str is YYYYMMDD (Eastern date)."""
    return get_json(f"{BASE}/scoreboard", {"dates": date_str, "limit": 100})


def fetch_summary(game_id: str) -> dict:
    return get_json(f"{BASE}/summary", {"event": game_id})


def fetch_injuries() -> dict:
    return get_json(f"{BASE}/injuries")


# --------------------------------------------------------------------------- helpers
def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def parse_minutes(s) -> float:
    if s is None:
        return 0.0
    s = str(s).strip()
    if not s or s in {"--", "-"}:
        return 0.0
    if ":" in s:
        m, sec = s.split(":", 1)
        return (_num(m, 0) or 0) + (_num(sec, 0) or 0) / 60
    return _num(s, 0.0) or 0.0


def _made_att(s):
    """'7-15' -> (7, 15)."""
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(s or ""))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def parse_spread(odds_list, home_abbr: str, away_abbr: str):
    """Returns (expected home margin, game total). Positive margin = home favored."""
    if not odds_list:
        return None, None
    o = odds_list[0] or {}
    total = _num(o.get("overUnder"))
    details = str(o.get("details") or "").strip().upper()
    if details in {"EVEN", "PK", "PICK"}:
        return 0.0, total
    m = re.match(r"([A-Z]+)\s*([-+]?\d+(?:\.\d+)?)", details)
    if m:
        abbr, val = m.group(1), abs(float(m.group(2)))
        if abbr == home_abbr.upper():
            return val, total
        if abbr == away_abbr.upper():
            return -val, total
    # Fallback: some responses mark the favorite instead.
    home_odds, away_odds = o.get("homeTeamOdds") or {}, o.get("awayTeamOdds") or {}
    spread = _num(o.get("spread"))
    if spread is not None:
        if home_odds.get("favorite"):
            return abs(spread), total
        if away_odds.get("favorite"):
            return -abs(spread), total
    return None, total


# --------------------------------------------------------------------------- scoreboard
def parse_scoreboard(js: dict, date_str: str) -> list[dict]:
    games = []
    for ev in js.get("events", []) or []:
        comp = (ev.get("competitions") or [{}])[0]
        sides = {}
        for c in comp.get("competitors", []) or []:
            t = c.get("team") or {}
            sides[c.get("homeAway")] = {
                "id": str(t.get("id")),
                "abbr": str(t.get("abbreviation") or "").upper(),
                "name": t.get("displayName") or "",
                "score": _num(c.get("score")),
            }
        if "home" not in sides or "away" not in sides:
            continue
        h, a = sides["home"], sides["away"]
        if h["abbr"] not in NBA_TEAMS or a["abbr"] not in NBA_TEAMS:
            continue  # All-Star or exhibition
        stype = ((comp.get("status") or ev.get("status") or {}).get("type") or {})
        season = ev.get("season") or {}
        if season.get("type") == 1:
            continue  # preseason
        margin, total = parse_spread(comp.get("odds"), h["abbr"], a["abbr"])
        games.append({
            "game_id": str(ev.get("id")),
            "date": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
            "start_utc": ev.get("date"),
            "season": season.get("year"),
            "season_type": season.get("type"),
            "completed": bool(stype.get("completed")),
            "state": stype.get("state"),
            "home": h["abbr"], "away": a["abbr"],
            "home_name": h["name"], "away_name": a["name"],
            "home_score": h["score"], "away_score": a["score"],
            "spread_home": margin, "total": total,
        })
    return games


# --------------------------------------------------------------------------- box score
def parse_boxscore(js: dict, game: dict) -> list[dict]:
    rows = []
    for tb in (js.get("boxscore") or {}).get("players", []) or []:
        team = str((tb.get("team") or {}).get("abbreviation") or "").upper()
        if team not in (game["home"], game["away"]):
            continue
        home = team == game["home"]
        opp = game["away"] if home else game["home"]
        blocks = tb.get("statistics") or []
        if not blocks:
            continue
        block = blocks[0]
        labels = [str(x).upper() for x in block.get("labels", []) or []]
        idx = {lab: i for i, lab in enumerate(labels)}
        for a in block.get("athletes", []) or []:
            ath = a.get("athlete") or {}
            stats = a.get("stats") or []
            dnp = bool(a.get("didNotPlay")) or not stats
            row = {
                "game_id": game["game_id"], "date": game["date"], "season": game["season"],
                "team": team, "opp": opp, "home": int(home),
                "player_id": str(ath.get("id")), "player": ath.get("displayName") or "",
                "pos": ((ath.get("position") or {}).get("abbreviation") or ""),
                "starter": int(bool(a.get("starter"))),
                "dnp": int(dnp), "reason": str(a.get("reason") or "").strip(),
                "minutes": 0.0, "pts": 0, "reb": 0, "fga": 0, "fta": 0,
            }
            if not dnp and {"MIN", "PTS", "REB"} <= idx.keys():
                def g(lab):
                    i = idx.get(lab)
                    return stats[i] if i is not None and i < len(stats) else None
                row["minutes"] = round(parse_minutes(g("MIN")), 2)
                row["pts"] = int(_num(g("PTS"), 0))
                row["reb"] = int(_num(g("REB"), 0))
                row["fga"] = _made_att(g("FG"))[1]
                row["fta"] = _made_att(g("FT"))[1]
                if row["minutes"] <= 0:
                    row["dnp"] = 1
            rows.append(row)
    return rows


def check_structure(box_rows: list[dict], game: dict) -> None:
    if not box_rows:
        raise RuntimeError(
            f"Could not read the box score for game {game['game_id']} ({game['away']} @ {game['home']}). "
            "ESPN may have changed its data layout; espn.parse_boxscore needs updating.")


# --------------------------------------------------------------------------- injuries
def _athlete_id(ath: dict):
    if ath.get("id"):
        return str(ath["id"])
    for link in ath.get("links", []) or []:
        m = re.search(r"/id/(\d+)", str(link.get("href", "")))
        if m:
            return m.group(1)
    return None


def parse_injuries(js: dict, name_to_abbr: dict[str, str]) -> list[dict]:
    """name_to_abbr maps full team names (e.g. 'Milwaukee Bucks') to abbreviations."""
    out = []
    for team in js.get("injuries", []) or []:
        tname = team.get("displayName") or ""
        abbr = name_to_abbr.get(tname)
        for inj in team.get("injuries", []) or []:
            ath = inj.get("athlete") or {}
            if not abbr:
                abbr = str(((ath.get("team") or {}).get("abbreviation")) or "").upper() or None
            status = str(inj.get("status") or ((inj.get("details") or {}).get("fantasyStatus") or {}).get("description") or "")
            out.append({
                "team": abbr, "player_id": _athlete_id(ath), "player": ath.get("displayName") or "",
                "status": status.strip(), "comment": (inj.get("shortComment") or "").strip(),
            })
    return [r for r in out if r["team"]]


def is_out(status: str) -> bool:
    s = status.lower()
    return s.startswith("out") or "suspend" in s or s == "o"
