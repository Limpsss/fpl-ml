import pandas as pd
from fpl_ml.config import PROCESSED_DIR, FEATURES_DIR
from fpl_ml.data.features.cleaning import clean_fixtures
from fpl_ml.data.features.history import GROUP_COLUMNS, build_player_gameweeks
from fpl_ml.data.features.playing_time import playing_time_features
from fpl_ml.data.features.discipline import discipline_features
from fpl_ml.data.features.market import market_features
from fpl_ml.data.features.playing_time import playing_time_features
from fpl_ml.data.features.attacking import attacking_features
from fpl_ml.data.features.points import points_features


# Each group takes the player-GW table and returns only its new columns, with the same index
FEATURE_GROUPS = [
    playing_time_features, 
    discipline_features, 
    market_features, 
    playing_time_features, 
    attacking_features,
    points_features
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw fixture rows -> fixture rows with all features. No file I/O."""
    fixtures = clean_fixtures(df)
    player_gw = build_player_gameweeks(fixtures)
    features = pd.concat([group(player_gw) for group in FEATURE_GROUPS], axis=1)
    return join_to_fixtures(fixtures, player_gw[GROUP_COLUMNS], features)


def join_to_fixtures(fixtures: pd.DataFrame, keys: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Give every fixture row the features of its player-GW.

    Both fixtures of a double GW get the same values, since features only use
    information from before the GW deadline. Row order of `fixtures` is kept.
    """
    duplicated = sorted(set(features.columns[features.columns.duplicated()]))
    if duplicated:
        raise ValueError(f"Two feature groups create the same columns: {duplicated}")
    clashes = sorted(set(features.columns) & set(fixtures.columns))
    if clashes:
        raise ValueError(f"Feature names clash with fixture columns: {clashes}")

    return fixtures.merge(
        pd.concat([keys, features], axis=1),
        on=GROUP_COLUMNS,
        how="left",
        validate="many_to_one",
        sort=False,
    )


def features_main() -> None:
    """Load processed data, build features, save. Called by scripts/generate_data.py."""
    df = pd.read_csv(PROCESSED_DIR / "player_data.csv", low_memory=False)
    df = build_features(df)

    output_path = FEATURES_DIR / "features_master.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved master feature dataset to {output_path}")
