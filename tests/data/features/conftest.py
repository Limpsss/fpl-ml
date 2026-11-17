import numpy as np
import pandas as pd
import pytest

from fpl_ml.data.features.history import build_player_gameweeks, required_columns


@pytest.fixture
def make_fixtures():
    """Factory for one player's fixture rows (one row per fixture played, 0-minute rows included).

    minutes_by_gw maps a gameweek to the minutes of each of its fixtures:
        {1: [90], 2: [0], 4: [90, 45]}  ->  GW1 normal, GW2 benched, GW3 blank, GW5 double
    A gameweek that isn't in the dict is a blank for this player (no rows).
    """
    def _make(minutes_by_gw: dict[int, list[int]], *, player_id: int = 1, season_start: int = 2024) -> pd.DataFrame:
        fixtures = pd.DataFrame([
            {"gameweek": gameweek, "minutes": minutes}
            for gameweek, fixture_minutes in minutes_by_gw.items()
            for minutes in fixture_minutes
        ])
        # Every column build_player_gameweeks needs starts at 0; only the minutes vary.
        # Game ids are set, so both sources count as having covered every game.
        every_required_column = {column: 0 for column in required_columns() if column not in fixtures}
        return fixtures.assign(**every_required_column).assign(
            whoscored_game_id=1,
            understat_match_id=1,
            stable_player_id=player_id,
            season=f"{season_start}-{(season_start + 1) % 100:02d}",
            season_start=season_start,
            appearance=(fixtures["minutes"] > 0).astype(int),
            whoscored_started=(fixtures["minutes"] >= 46).astype(int),
            played_60_min=(fixtures["minutes"] >= 60).astype(int),
            total_points=0,
            yellow_cards=0,
            red_cards=0,
            value=50,
            selected=1000,
            transfers_in=0,
            transfers_out=0,
            transfers_balance=0,
        )
    return _make


@pytest.fixture
def season_fixtures(make_fixtures) -> pd.DataFrame:
    """One player's season at fixture level: GW4 and GW9 are blank, GW5 and GW8 are doubles."""
    return make_fixtures({
        1: [90],
        2: [60],
        3: [0],
        # GW4 blank
        5: [90, 45],
        6: [30],
        7: [90],
        8: [90, 90],
        # GW9 blank
        10: [15],
    })


@pytest.fixture
def player_gws(season_fixtures) -> pd.DataFrame:
    """The same season as the pipeline sees it: one row per player-gameweek, blanks have no row.

    gameweek               1   2   3   5    6   7   8    10
    gameweek_minutes      90  60   0  135  30  90  180   15
    gameweek_fixture_count 1   1   1   2    1   1   2     1
    """
    return build_player_gameweeks(season_fixtures)
