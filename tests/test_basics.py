import numpy as np

from props import espn
from props.evaluate import _graded_rows


def test_minutes():
    assert espn.parse_minutes("34:30") == 34.5
    assert espn.parse_minutes("28") == 28
    assert espn.parse_minutes("--") == 0


def test_spread_parsing():
    odds = [{"details": "MIL -5.5", "overUnder": 228.5}]
    assert espn.parse_spread(odds, "MIL", "BOS") == (5.5, 228.5)
    assert espn.parse_spread(odds, "BOS", "MIL") == (-5.5, 228.5)
    assert espn.parse_spread([{"details": "EVEN", "overUnder": 220}], "A", "B") == (0.0, 220)


def test_boxscore_parsing():
    js = {"boxscore": {"players": [{"team": {"abbreviation": "MIL"}, "statistics": [{
        "labels": ["MIN", "PTS", "FG", "3PT", "FT", "REB", "AST"],
        "athletes": [
            {"athlete": {"id": "1", "displayName": "A", "position": {"abbreviation": "F"}},
             "starter": True, "stats": ["36", "31", "12-20", "1-3", "6-9", "11", "6"]},
            {"athlete": {"id": "2", "displayName": "B"}, "didNotPlay": True, "reason": "DNP-COACH'S DECISION", "stats": []},
        ]}]}]}}
    g = {"game_id": "9", "date": "2026-01-01", "season": 2026, "home": "MIL", "away": "BOS"}
    rows = espn.parse_boxscore(js, g)
    assert rows[0]["pts"] == 31 and rows[0]["reb"] == 11 and rows[0]["fga"] == 20
    assert rows[1]["dnp"] == 1


def test_grading_lines():
    pmf = np.zeros(40); pmf[20] = 0.5; pmf[25] = 0.5
    rows = _graded_rows(pmf, 24, "pts")
    main = [r for r in rows if r[3] == 1][0]
    assert main[0] in (20.5, 21.5, 22.5, 23.5, 24.5) and abs(main[1] - 0.5) < 1e-9
