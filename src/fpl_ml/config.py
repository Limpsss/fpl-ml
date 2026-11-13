from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REFERENCE_DIR = Path("data/reference")
FEATURES_DIR = Path("data/features")
SEASONS = ["2016-17","2017-18","2018-19","2019-20","2020-21","2021-22","2022-23", "2023-24", "2024-25", "2025-26"]
WHOSCORED_TO_FPL_TEAM = { # whoscored team names to fpl team names mapping
    "Tottenham": "Spurs",
    "Nottingham Forest": "Nott'm Forest",
    "Sheff Utd": "Sheffield Utd",
    "WBA": "West Brom",
}
UNDERSTAT_TO_WHOSCORED_TEAM = { # understat team names to whoscored team names mapping
    "Manchester City": "Man City",
    "Manchester United": "Man Utd",
    "Newcastle United": "Newcastle",
    "West Bromwich Albion": "WBA",
    "Wolverhampton Wanderers": "Wolves",
    "Sheffield United": "Sheff Utd",
}