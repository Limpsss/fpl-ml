import pandas as pd
from fpl_ml.config import PROCESSED_DIR, FEATURES_DIR
from fpl_ml.data.features.cleaning import clean_fixtures
from fpl_ml.data.features.history import build_player_gameweeks
# from fpl_ml.data.features.discipline import discipline_features  (as you add them)


#FEATURE_GROUPS = [playing_time_feature, discipline_features, market_features]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_fixtures(df)
    player_gw = build_player_gameweeks(df)
    # new = pd.concat([group(pgw) for group in FEATURE_GROUPS], axis=1)
    # df = join_to_fixtures(df, pgw, new)
    return df


def features_main() -> None:
    """Load processed data, build features, save. Called by scripts/generate_data.py."""

    df = pd.read_csv(PROCESSED_DIR / "player_data.csv", low_memory=False)
    df = build_features(df)
    print(df.columns)

    # output_path = FEATURES_DIR / "features_master.csv"
    # output_path.parent.mkdir(parents=True, exist_ok=True)
    # df.to_csv(output_path, index=False)
    # print(f"Saved master feature dataset to {output_path}")

features_main()