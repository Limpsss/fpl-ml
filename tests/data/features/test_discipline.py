from collections import Counter

import pandas as pd
import pytest

from fpl_ml.data.features.discipline import yellow_ban


@pytest.fixture
def season() -> pd.DataFrame:
    """One player, one 38-GW season, no cards"""
    return pd.DataFrame({
        "stable_player_id": 1,
        "season_start": 2024,
        "gameweek": range(1, 39),
        "gameweek_yellow_cards": 0,
    })


def add_yellows(player_gws: pd.DataFrame, yellow_gws) -> pd.DataFrame:
    """Copy with yellows in the given GWs. List a GW twice for two yellows."""
    return player_gws.assign(gameweek_yellow_cards=player_gws["gameweek"].map(Counter(yellow_gws)))


def banned_gameweeks(player_gws: pd.DataFrame) -> list[int]:
    return player_gws.loc[yellow_ban(player_gws) == 1, "gameweek"].tolist()


# Each row compares the exact list of banned GWs, so a ban flagged in the GW the card
# was shown (which would mean using information from after the deadline) also fails.
CASES = [
    # yellow_gws,            expected_bans
    pytest.param(range(8, 13), [13], id="5th-in-gw12"),
    pytest.param(range(15, 20), [20], id="5th-in-gw19-deadline"),
    pytest.param(range(16, 21), [], id="5th-in-gw20-too-late"),
    # 5th in GW20 (too late), 10th in GW25
    pytest.param(range(16, 26), [26, 27], id="10th-in-gw25"),
    pytest.param(range(23, 33), [33, 34], id="10th-in-gw32-deadline"),
    pytest.param(range(24, 34), [], id="10th-in-gw33-too-late"),
    # 5th in GW25 (too late), 10th in GW30 (bans 31-32), 15th in GW35 (bans 36-38)
    pytest.param(range(21, 36), [31, 32, 36, 37, 38], id="15th-in-gw35"),
    # 10th in GW32 (bans 33-34), 15th in GW37: only GW38 is left of the 3-match ban
    pytest.param(range(23, 38), [33, 34, 38], id="15th-ban-cut-short-by-season-end"),
    # A yellow every other GW: 5th in GW10, 10th in GW20, 15th in GW30
    pytest.param(range(2, 31, 2), [11, 21, 22, 31, 32, 33], id="every-threshold"),
    pytest.param([3, 5, 7, 9], [], id="only-4-yellows"),
    # Two yellows in GW8 (e.g. a double GW) take him from 4 to 6
    pytest.param([2, 4, 6, 7, 8, 8], [9], id="two-in-one-gw"),
]


@pytest.mark.parametrize(("yellow_gws", "expected_bans"), CASES)
def test_bans(season, yellow_gws, expected_bans):
    assert banned_gameweeks(add_yellows(season, yellow_gws)) == expected_bans


def test_ban_does_not_leak_to_the_next_player(season):
    # Player 1 gets his 5th yellow in his last row; player 2's first row comes right after
    player_1 = add_yellows(season[season["gameweek"] <= 5], yellow_gws=range(1, 6))
    player_2 = season[season["gameweek"].between(6, 9)].assign(stable_player_id=2)
    both = pd.concat([player_1, player_2], ignore_index=True)

    assert banned_gameweeks(both) == []


def test_yellows_reset_each_season(season):
    # 4 yellows at the end of 2023 + 1 in GW1 of 2024 must not add up to 5
    season_2023 = add_yellows(season.assign(season_start=2023), yellow_gws=range(35, 39))
    season_2024 = add_yellows(season, yellow_gws=[1])
    both = pd.concat([season_2023, season_2024], ignore_index=True)

    assert yellow_ban(both).sum() == 0


def test_does_not_modify_input(season):
    player_gws = add_yellows(season, yellow_gws=range(8, 13))
    before = player_gws.copy()
    yellow_ban(player_gws)
    pd.testing.assert_frame_equal(player_gws, before)
