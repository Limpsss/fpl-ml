import pandas as pd
from fpl_ml.data.features.history import gw, lag, lagged_rolling_sum, lagged_season_sum

# Premier League yellow-card bans:
# Five by match 19 produce a one-match ban, 
# ten by match 32 produce a two-match ban,
# fifteen in the season produce a three-match ban.
# (yellows, GW, banned)
YELLOW_BAN_RULES = [
    (5, 19, 1),
    (10, 32, 2),
    (15, 38, 3),
]


def discipline_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Yellow and red card features. All from previous player-GWs."""
    columns = {}    
    columns["red_last_gw"] = lag(player_gw, gw("red_cards")).fillna(0).astype(int)
    columns["reds_last_3"] = lagged_rolling_sum(player_gw, gw("red_cards"), 3).fillna(0)
    columns["season_yellows"] = lagged_season_sum(player_gw, gw("yellow_cards")).fillna(0)
    columns["yellow_ban"] = yellow_ban(player_gw)

    return pd.DataFrame(columns, index=player_gw.index)


def yellow_ban(player_gameweek: pd.DataFrame) -> pd.Series:
    """1 if the player is probably serving a yellow-card ban in this GW.

    Approximation: counts FPL gameweeks, not the club's league matches. It misses
    some bans when postponements push the club's 19th/32nd match into a later GW,
    and in double GWs it flags the whole GW. Live, FPL's `status` is the authority.
    """
    season = [player_gameweek["stable_player_id"], player_gameweek["season_start"]]
    yellows_including_this_gw = player_gameweek.groupby(season)[gw("yellow_cards")].cumsum()

    def yellows_as_of(n):
        """Season yellow total as of n player-GWs ago (0 before the season started)."""
        return yellows_including_this_gw.groupby(season).shift(n).fillna(0)

    def gameweek_of(n):
        """Gameweek number n player-GWs ago."""
        return player_gameweek.groupby(season)["gameweek"].shift(n)

    banned = pd.Series(False, index=player_gameweek.index)
    for threshold, deadline_gw, ban_length in YELLOW_BAN_RULES:
        # A ban covers the 'ban_length' GWs after the one where the threshold was reached
        for n in range(1, ban_length + 1):
            reached_n_gws_ago = (yellows_as_of(n) >= threshold) & (yellows_as_of(n + 1) < threshold)
            in_time = gameweek_of(n) <= deadline_gw
            banned |= reached_n_gws_ago & in_time

    return banned.astype(int)