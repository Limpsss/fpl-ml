import numpy as np
import pandas as pd
import pytest

from fpl_ml.data.features.history import (
    GROUP_COLUMNS,
    PLAYER_GW_COLUMNS,
    build_player_gameweeks,
    gw,
    lag,
    lag_within_season,
    lagged_rolling_sum,
    lagged_season_sum,
    per_fixture,
)

NAN = np.nan
COLUMN = "gameweek_minutes"

# The season in conftest.py as player-gameweeks (blank GW4 and GW9 have no row):
#   gameweek               1   2   3   5    6   7   8    10
#   gameweek_minutes      90  60   0  135  30  90  180   15     (GW5 and GW8 are doubles)
#   gameweek_fixture_count 1   1   1   2    1   1   2     1
FIRST_DOUBLE_GW_ROW = 3


def assert_values(actual: pd.Series, expected: list, like: pd.DataFrame) -> None:
    """Compare with the expected values, NaN == NaN, on the index of `like`."""
    pd.testing.assert_series_equal(
        actual, pd.Series(expected, index=like.index, dtype="float64"), check_names=False
    )


@pytest.fixture
def two_players(make_fixtures) -> pd.DataFrame:
    """Player 1 minutes [90, 80], player 2 minutes [10, 20] in GW1-2 of the same season."""
    fixtures = pd.concat([
        make_fixtures({1: [90], 2: [80]}, player_id=1),
        make_fixtures({1: [10], 2: [20]}, player_id=2),
    ], ignore_index=True)
    return build_player_gameweeks(fixtures)


@pytest.fixture
def two_seasons(make_fixtures) -> pd.DataFrame:
    """One player: GW37-38 of 2023-24 (minutes 70, 80), then GW1-2 of 2024-25 (minutes 90, 60)."""
    fixtures = pd.concat([
        make_fixtures({37: [70], 38: [80]}, season_start=2023),
        make_fixtures({1: [90], 2: [60]}, season_start=2024),
    ], ignore_index=True)
    return build_player_gameweeks(fixtures)


# --- the simulated season -------------------------------------------------------------

def test_season_has_blank_and_double_gameweeks(player_gws):
    assert player_gws["gameweek"].tolist() == [1, 2, 3, 5, 6, 7, 8, 10]
    assert player_gws["gameweek_fixture_count"].tolist() == [1, 1, 1, 2, 1, 1, 2, 1]
    assert player_gws["gameweek_minutes"].tolist() == [90, 60, 0, 135, 30, 90, 180, 15]


def test_player_gameweeks_are_sorted_whatever_the_fixture_order(season_fixtures, player_gws):
    """The lag helpers shift by row position, so the table has to come out sorted."""
    shuffled = season_fixtures.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(build_player_gameweeks(shuffled), player_gws)


# --- lag ------------------------------------------------------------------------------

def test_lag_skips_blank_gameweeks_and_uses_the_whole_double_gameweek(player_gws):
    # GW5 sees GW3 (GW4 is blank); GW6 sees all 135 minutes of the GW5 double
    assert_values(lag(player_gws, COLUMN), [NAN, 90, 60, 0, 135, 30, 90, 180], player_gws)


def test_lag_does_not_leak_between_players(two_players):
    assert_values(lag(two_players, COLUMN), [NAN, 90, NAN, 10], two_players)


def test_lag_carries_over_into_the_next_season(two_seasons):
    # GW1 of a new season sees the player's last GW of the previous one
    assert_values(lag(two_seasons, COLUMN), [NAN, 70, 80, 90], two_seasons)


# --- lag_within_season ----------------------------------------------------------------

def test_lag_within_season_matches_lag_inside_one_season(player_gws):
    assert_values(lag_within_season(player_gws, COLUMN), [NAN, 90, 60, 0, 135, 30, 90, 180], player_gws)


def test_lag_within_season_restarts_in_a_new_season(two_seasons):
    assert_values(lag_within_season(two_seasons, COLUMN), [NAN, 70, NAN, 90], two_seasons)


def test_lag_within_season_does_not_leak_between_players(two_players):
    assert_values(lag_within_season(two_players, COLUMN), [NAN, 90, NAN, 10], two_players)


# --- lagged_rolling_sum ---------------------------------------------------------------

@pytest.mark.parametrize(
    ("window", "expected"),
    [
        # Previous GWs: GW6 (row 4) sums the 3 player-GWs before it: GW2, GW3, GW5 = 60 + 0 + 135
        pytest.param(3, [NAN, 90, 150, 150, 195, 165, 255, 300], id="window-3"),
        pytest.param(2, [NAN, 90, 150, 60, 135, 165, 120, 270], id="window-2"),
    ],
)
def test_rolling_sum_excludes_the_current_gameweek_and_counts_player_gameweeks(player_gws, window, expected):
    # Partial windows sum what exists (rows 1-2); blank gameweeks don't take up a window slot
    assert_values(lagged_rolling_sum(player_gws, COLUMN, window), expected, player_gws)


def test_rolling_rate_counts_a_double_gameweek_as_two_fixtures(player_gws):
    minutes = lagged_rolling_sum(player_gws, "gameweek_minutes", 3)
    fixtures = lagged_rolling_sum(player_gws, "gameweek_fixture_count", 3)

    assert_values(fixtures, [NAN, 1, 2, 3, 4, 4, 4, 4], player_gws)
    assert_values(per_fixture(minutes, fixtures), [NAN, 90, 75, 50, 48.75, 41.25, 63.75, 75], player_gws)


def test_rolling_sum_does_not_leak_between_players(two_players):
    assert_values(lagged_rolling_sum(two_players, COLUMN, 3), [NAN, 90, NAN, 10], two_players)


def test_rolling_sum_carries_over_into_the_next_season(two_seasons):
    assert_values(lagged_rolling_sum(two_seasons, COLUMN, 3), [NAN, 70, 150, 240], two_seasons)


def test_rolling_sum_skips_missing_values_but_keeps_all_missing_windows_missing():
    # xG in a GW where it wasn't recorded is NaN, not 0
    player_gws = pd.DataFrame({
        "stable_player_id": 1,
        "season_start": 2024,
        "gameweek_understat_xg": [NAN, NAN, 1.0, NAN, 2.0],
    })
    assert_values(lagged_rolling_sum(player_gws, "gameweek_understat_xg", 3), [NAN, NAN, NAN, 1, 1], player_gws)


def test_rolling_sum_keeps_the_index_of_its_input(player_gws):
    odd_index = player_gws.set_axis([42, 7, 19, 3, 88, 51, 60, 11])
    result = lagged_rolling_sum(odd_index, COLUMN, 3)

    assert result.index.tolist() == odd_index.index.tolist()
    assert_values(result, [NAN, 90, 150, 150, 195, 165, 255, 300], odd_index)


# --- lagged_season_sum ----------------------------------------------------------------

def test_season_sum_is_the_total_before_the_current_gameweek(player_gws):
    # Running total of minutes: 90, 150, 150, 285, 315, 405, 585, 600, shifted by one
    assert_values(lagged_season_sum(player_gws, COLUMN), [NAN, 90, 150, 150, 285, 315, 405, 585], player_gws)


def test_season_sum_restarts_in_a_new_season(two_seasons):
    assert_values(lagged_season_sum(two_seasons, COLUMN), [NAN, 70, NAN, 90], two_seasons)


def test_season_sum_does_not_leak_between_players(two_players):
    assert_values(lagged_season_sum(two_players, COLUMN), [NAN, 90, NAN, 10], two_players)


# --- per_fixture ----------------------------------------------------------------------

@pytest.mark.parametrize(
    ("total", "fixtures", "expected"),
    [
        pytest.param(135, 2, 67.5, id="double-gameweek-average"),
        pytest.param(0, 1, 0.0, id="zero-total-is-a-real-zero"),
        pytest.param(90, 0, NAN, id="no-fixtures-is-nan-not-inf"),
        pytest.param(NAN, NAN, NAN, id="nan-over-nan"),
        pytest.param(NAN, 1, NAN, id="missing-total"),
    ],
)
def test_per_fixture(total, fixtures, expected):
    result = per_fixture(pd.Series([total], dtype="float64"), pd.Series([fixtures], dtype="float64"))
    pd.testing.assert_series_equal(result, pd.Series([expected], dtype="float64"))


# --- properties every lag helper must have --------------------------------------------

HELPERS = {
    "lag": lambda player_gws: lag(player_gws, COLUMN),
    "lag_within_season": lambda player_gws: lag_within_season(player_gws, COLUMN),
    "lagged_rolling_sum": lambda player_gws: lagged_rolling_sum(player_gws, COLUMN, 3),
    "lagged_season_sum": lambda player_gws: lagged_season_sum(player_gws, COLUMN),
}


@pytest.mark.parametrize("helper", HELPERS.values(), ids=HELPERS.keys())
def test_output_ignores_the_current_gameweek(player_gws, helper):
    """Change what happened in a GW: its own feature must stay the same, the next GW's must not."""
    changed = player_gws.copy()
    changed.at[FIRST_DOUBLE_GW_ROW, COLUMN] = 999

    before, after = helper(player_gws), helper(changed)

    assert before[FIRST_DOUBLE_GW_ROW] == after[FIRST_DOUBLE_GW_ROW]
    # Without this the test would also pass for a helper that ignores its input
    assert before[FIRST_DOUBLE_GW_ROW + 1] != after[FIRST_DOUBLE_GW_ROW + 1]


@pytest.mark.parametrize("helper", HELPERS.values(), ids=HELPERS.keys())
def test_output_follows_the_input_rows_when_players_alternate(two_players, helper):
    """Rows of different players may alternate, as long as each player's own rows are in order."""
    # player 1 GW1, player 2 GW1, player 1 GW2, player 2 GW2
    alternating = two_players.iloc[[0, 2, 1, 3]]
    assert_values(helper(alternating), [NAN, NAN, 90, 10], alternating)


@pytest.mark.parametrize("helper", HELPERS.values(), ids=HELPERS.keys())
def test_does_not_modify_input(player_gws, helper):
    before = player_gws.copy()
    helper(player_gws)
    pd.testing.assert_frame_equal(player_gws, before)

def test_player_gw_columns_lists_exactly_what_is_built(player_gws):
    assert player_gws.columns.tolist() == GROUP_COLUMNS + PLAYER_GW_COLUMNS


def test_gw_names_an_aggregated_column_and_rejects_others():
    assert gw("total_points") == "gameweek_total_points"
    with pytest.raises(KeyError, match="isn't aggregated"):
        gw("total_point")
