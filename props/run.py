"""Command line entry point.

  python -m props.run auto              # what GitHub Actions calls (decides morning/evening)
  python -m props.run morning           # results + grading + early projections
  python -m props.run evening           # refresh with injuries + lines
  python -m props.run backfill --start 2024-10-22
  python -m props.run backtest --days 45
  python -m props.run demo              # offline test with a fake league
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta

from . import config as C
from . import evaluate, ingest, output, store
from .model import project_slate


def now_et() -> datetime:
    return datetime.now(C.ET)


def _mark_ran() -> None:
    """Tell GitHub Actions this run produced a new site (so it should publish)."""
    f = os.environ.get("GITHUB_OUTPUT")
    if f:
        with open(f, "a") as fh:
            fh.write("ran=true\n")


def project_today(today: date, run: str) -> None:
    evaluate.write_calibration()
    _mark_ran()
    sl = ingest.slate(today)
    sl = sl[~sl["completed"]] if not sl.empty else sl
    if sl.empty:
        output.write_empty(today, run, "No NBA games today.")
        print("No games today.")
        return
    inj = ingest.injuries(sl)
    logs = store.load_logs()
    proj, sims, _ = project_slate(logs, sl, inj, today, games=store.load_games())
    slate = output.write_outputs(proj, sims, logs, today, run)
    print(f"Projected {len(slate['players'])} players across {len(slate['games'])} games.")


def morning(today: date) -> None:
    yday = today - timedelta(days=1)
    print(f"[morning] updating results through {yday}")
    n = ingest.update_results(yday)
    print(f"  added {n} games")
    logs = store.load_logs()
    graded = evaluate.grade_date(yday, logs)
    print(f"  graded {graded} lines from {yday}")
    project_today(today, "morning")


def evening(today: date) -> None:
    print(f"[evening] refreshing {today} with injuries and lines")
    project_today(today, "evening")


def auto() -> None:
    t = now_et()
    today = t.date()
    state = store.load_state()
    if t.hour in C.MORNING_HOURS and state.get("morning") != today.isoformat():
        morning(today)
        state["morning"] = today.isoformat()
    elif t.hour in C.EVENING_HOURS and state.get("evening") != today.isoformat():
        evening(today)
        state["evening"] = today.isoformat()
    else:
        print(f"Nothing to do at {t:%Y-%m-%d %H:%M} ET (other daylight-saving copy of the schedule, "
              "or this run already happened).")
        return
    store.save_state(state)


def backfill(start: date, end: date) -> None:
    print(f"Downloading every game from {start} to {end}. This takes a while (~15 min per season).")
    n = ingest.ingest_dates(start, end)
    print(f"Done: {n} games added.")


def check() -> None:
    """Quick test that ESPN is reachable and its data still parses."""
    from . import espn
    d = now_et().date() - timedelta(days=1)
    for back in range(0, 10):
        ds = (d - timedelta(days=back)).strftime("%Y%m%d")
        games = espn.parse_scoreboard(espn.fetch_scoreboard(ds), ds)
        done = [g for g in games if g["completed"]]
        if done:
            g = done[0]
            rows = espn.parse_boxscore(espn.fetch_summary(g["game_id"]), g)
            espn.check_structure(rows, g)
            top = sorted([r for r in rows if not r["dnp"]], key=lambda r: -r["pts"])[:3]
            print(f"OK: {g['away']} @ {g['home']} on {g['date']} (spread {g['spread_home']}, total {g['total']})")
            for r in top:
                print(f"   {r['player']} ({r['team']}): {r['minutes']:.0f} min, {r['pts']} pts, {r['reb']} reb")
            inj = espn.fetch_injuries()
            print(f"OK: injury report has {sum(len(t.get('injuries', [])) for t in inj.get('injuries', []))} entries")
            return
    raise SystemExit("No completed games found in the last 10 days (offseason?).")


def run_backtest(days: int) -> None:
    logs, games = store.load_logs(), store.load_games()
    end = date.fromisoformat(str(logs["date"].max()))
    df = evaluate.backtest(logs, games, end, days)
    cal = evaluate.write_calibration()
    _mark_ran()
    _print_cal(cal.get("backtest", {}))
    print(f"{len(df)} graded lines written to {C.BACKTEST_CSV}")


def _print_cal(c: dict) -> None:
    if not c.get("n"):
        print("No graded lines.")
        return
    print(f"\nCalibration over {c['n']} lines ({c['dates']} dates). Brier {c['brier']} "
          f"(always-guess-average baseline {c['brier_baseline']}; lower is better)")
    print("  model said   hit    lines")
    for b in c["buckets"]:
        print(f"  {b['pred']:>8.0%}   {b['actual']:>5.0%}   {b['n']:>6}")
    if "strong" in c:
        s = c["strong"]
        print(f"  60%+ picks: model avg {s['pred']:.1%}, actually hit {s['actual']:.1%} (n={s['n']})")
    for st, v in c["by_stat"].items():
        print(f"  {st}: avg miss {v['mae']} per game, bias {v['bias']:+}")


def demo(days: int = 110, backtest_days: int = 30) -> None:
    """Fake league -> history files in data/demo -> backtest -> projections for a fake slate."""
    from . import demo as D
    root = C.ROOT / "data" / "demo"
    root.mkdir(parents=True, exist_ok=True)
    # Point all file paths at the demo folder so real data is never touched.
    C.GAMES_CSV, C.LOGS_CSV = root / "games.csv", root / "gamelogs.csv"
    C.EVAL_CSV, C.BACKTEST_CSV, C.PRED_DIR = root / "eval.csv", root / "backtest.csv", root / "predictions"
    for mod in (store, evaluate, output):
        for k in ("GAMES_CSV", "LOGS_CSV", "EVAL_CSV", "BACKTEST_CSV", "PRED_DIR"):
            if hasattr(mod, k):
                setattr(mod, k, getattr(C, k))
    start = date(2025, 10, 21)
    games, logs, league, inj = D.make_season(start, days)
    games.to_csv(C.GAMES_CSV, index=False)
    logs.to_csv(C.LOGS_CSV, index=False)
    logs, games = store.load_logs(), store.load_games()
    end = start + timedelta(days=days - 1)
    print(f"Fake season: {len(games)} games, {len(logs)} player rows. Backtesting last {backtest_days} days...")
    evaluate.backtest(logs, games, end, backtest_days, verbose=False)
    cal = evaluate.write_calibration()
    _print_cal(cal["backtest"])
    today = end + timedelta(days=1)
    sl = D.demo_slate(league, today)
    proj, sims, _ = project_slate(logs, sl, inj, today, games=games)
    slate = output.write_outputs(proj, sims, logs, today, "evening", demo=True, keep_prediction=False)
    print(f"Demo slate: {len(slate['players'])} players, {len(slate['games'])} games -> site/data/")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="props")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auto")
    sub.add_parser("check")
    m = sub.add_parser("morning"); m.add_argument("--date")
    e = sub.add_parser("evening"); e.add_argument("--date")
    b = sub.add_parser("backfill")
    b.add_argument("--start", default=C.DEFAULT_BACKFILL_START)
    b.add_argument("--end")
    bt = sub.add_parser("backtest"); bt.add_argument("--days", type=int, default=45)
    dm = sub.add_parser("demo"); dm.add_argument("--days", type=int, default=110)
    a = ap.parse_args(argv)

    today = now_et().date()
    if a.cmd == "auto":
        auto()
    elif a.cmd == "morning":
        morning(date.fromisoformat(a.date) if a.date else today)
    elif a.cmd == "evening":
        evening(date.fromisoformat(a.date) if a.date else today)
    elif a.cmd == "backfill":
        backfill(date.fromisoformat(a.start), date.fromisoformat(a.end) if a.end else today - timedelta(days=1))
    elif a.cmd == "check":
        check()
    elif a.cmd == "backtest":
        run_backtest(a.days)
    elif a.cmd == "demo":
        demo(a.days)


if __name__ == "__main__":
    sys.exit(main())
