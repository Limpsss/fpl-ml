import numpy as np
import pandas as pd
from fpl_ml.data.features.history import gw, lag_within_season

# Added to the owner count before dividing, so players with almost no owners
# don't get huge transfer ratios (50 transfers in / 10 owners = 5.0)
OWNERS_SMOOTHING = 1000


def market_features(player_gw: pd.DataFrame) -> pd.DataFrame:
    """Price, ownership and transfers: how FPL managers rate the player going into this GW.

    Unlike the other feature groups these are NOT shifted: each row holds the values
    going into this GW, all known at its deadline (transfers in row N are the ones made
    before the GW N deadline). Only price_change looks back, to the previous GW.

    Named price*/log_selected/*_pct so they don't collide with the raw fixture columns
    (value, selected, transfers_*) when the features are joined back to fixtures.
    """
    columns = {}
    # FPL price: 55 = £5.5m
    columns["price"] = player_gw[gw("value")]
    # Prices reset every season, so compare with the previous GW of the same season only
    columns["price_change"] = player_gw[gw("value")] - lag_within_season(player_gw, gw("value"))
    columns["log_selected"] = np.log1p(player_gw[gw("selected")])

    # `selected` is ownership after this GW's transfers, so remove them to get the owners before
    owners_before = (player_gw[gw("selected")] - player_gw[gw("transfers_balance")]).clip(lower=0)
    columns["net_transfers_pct"] = player_gw[gw("transfers_balance")] / (owners_before + OWNERS_SMOOTHING)
    columns["transfers_in_pct"] = player_gw[gw("transfers_in")] / (owners_before + OWNERS_SMOOTHING)
    columns["transfers_out_pct"] = player_gw[gw("transfers_out")] / (owners_before + OWNERS_SMOOTHING)

    return pd.DataFrame(columns, index=player_gw.index)
