import numpy as np
import pandas as pd
import pytest

from fpl_ml.data.features.attacking import (
    LONG_WINDOW,
    SHORT_WINDOW,
    UNDERSTAT_RATES,
    WHOSCORED_RATES,
    attacking_features,
    rolling_rate,
)
from fpl_ml.data.features.history import build_player_gameweeks

NAN = np.nan


def assert_values(actual: pd.Series, expected: list) -> None:
    np.testing.assert_allclose(actual.to_numpy(dtype=float), expected, equal_nan=True)


def test_rate_divides_by_covered_minutes_only(make_fixtures):
    # GW1 isn't covered by Understat (no match id, no stats), GW2 and GW3 are
    fixtures = make_fixtures({1: [90], 2: [90], 3: [45]})
    fixtures["understat_match_id"] = [NAN, 1, 1]
    fixtures["understat_npxg"] = [NAN, 0.5, 0.25]
    player_gw = build_player_gameweeks(fixtures)

    # GW2 sees only the uncovered GW1: NaN. GW3 sees 0.5 npxG in 90 covered minutes,
    # not 0.5 in 180 minutes. GW4 would see 0.75 in 135.
    assert_values(rolling_rate(player_gw, "npxg", "understat", LONG_WINDOW), [NAN, NAN, 0.5])


def test_rate_is_zero_when_covered_but_no_minutes(make_fixtures):
    player_gw = build_player_gameweeks(make_fixtures({1: [0], 2: [90]}))
    assert_values(rolling_rate(player_gw, "shots", "whoscored", LONG_WINDOW), [NAN, 0])


def test_rate_counts_a_double_gameweek_as_one_step(make_fixtures):
    # GW1 double: 2 shots in each 90-minute fixture -> 4 shots in 180 minutes = 2 per 90
    fixtures = make_fixtures({1: [90, 90], 2: [90]})
    fixtures["whoscored_shots"] = [2, 2, 0]
    player_gw = build_player_gameweeks(fixtures)
    assert_values(rolling_rate(player_gw, "shots", "whoscored", 1), [NAN, 2])


def test_short_window_drops_older_gameweeks(make_fixtures):
    gameweeks = range(1, SHORT_WINDOW + 3)
    fixtures = make_fixtures({gameweek: [90] for gameweek in gameweeks})
    # one box touch per GW in GW1 only, so it falls out of the short window after SHORT_WINDOW GWs
    fixtures["whoscored_box_touches"] = [1] + [0] * (len(gameweeks) - 1)
    features = attacking_features(build_player_gameweeks(fixtures))

    short = features[f"rolling_box_touches_per90_{SHORT_WINDOW}"]
    long = features[f"rolling_box_touches_per90_{LONG_WINDOW}"]
    # row i sees the i GWs before it: row SHORT_WINDOW still sees GW1-10, row SHORT_WINDOW + 1 sees GW2-11
    assert short.iloc[SHORT_WINDOW] == pytest.approx(1 / SHORT_WINDOW)
    assert short.iloc[SHORT_WINDOW + 1] == 0
    assert long.iloc[SHORT_WINDOW + 1] == pytest.approx(1 / (SHORT_WINDOW + 1))


def test_penalties_are_a_count_over_the_long_window(make_fixtures):
    fixtures = make_fixtures({1: [90], 2: [30], 3: [90]})
    fixtures["whoscored_penalties_taken"] = [1, 1, 0]
    features = attacking_features(build_player_gameweeks(fixtures))
    assert_values(features[f"rolling_penalties_taken_{LONG_WINDOW}"], [NAN, 1, 2])


def test_feature_columns(make_fixtures):
    features = attacking_features(build_player_gameweeks(make_fixtures({1: [90]})))
    expected_long = [f"rolling_{stat}_per90_{LONG_WINDOW}" for stat in UNDERSTAT_RATES + WHOSCORED_RATES]
    assert set(expected_long) <= set(features.columns)
    assert {
        f"rolling_npxg_per90_{SHORT_WINDOW}",
        f"rolling_box_touches_per90_{SHORT_WINDOW}",
        f"rolling_understat_minutes_{LONG_WINDOW}",
        f"rolling_understat_minutes_{SHORT_WINDOW}",
        f"rolling_penalties_taken_{LONG_WINDOW}",
        "rolling_xG_per90_5",
    } <= set(features.columns)
