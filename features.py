"""Load the injury data and build features that use only what was known on the injury date."""

import numpy as np
import pandas as pd

DATA_PATH = "data/european-football-injuries-2020-2025.csv"
SEVERE_DAYS = 30
NO_PRIOR_INJURY = 9999  # days_since_last_injury when we have no earlier record

HISTORY = [
    "age",
    "injuries_last_90_days",
    "injuries_last_365_days",
    "prior_injuries",
    "days_since_last_injury",
]
TARGET = "severe"


def load_data(path=DATA_PATH):
    """Read the raw file, parse it, and keep each injury once."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    df = pd.DataFrame(
        {
            "season": raw["Season"],
            "player": raw["player_name"],
            "injury_date": pd.to_datetime(raw["injury_from_parsed"], format="%m/%d/%Y"),
            "age": raw["player_age"],
            "position": raw["player_position"],
            "injury": raw["Injury"],
            "days_out": raw["Days"].str.extract(r"(\d+)", expand=False).astype(int),
        }
    )
    # A player who changes clubs has the same injury listed under both clubs.
    df = df.drop_duplicates(["player", "injury_date", "injury"])
    df[TARGET] = (df["days_out"] >= SEVERE_DAYS).astype(int)
    return df.reset_index(drop=True)


def add_history(df):
    """Add each player's injury history, counting only injuries before the current one."""
    df = df.sort_values(["player", "injury_date"], kind="stable").reset_index(drop=True)
    days = df["injury_date"].to_numpy().astype("datetime64[D]").astype(int)
    history = np.zeros((len(df), 4), dtype=int)

    for rows in df.groupby("player").indices.values():
        dates = days[rows]
        for row, today in zip(rows, dates):
            past = dates[dates < today]
            history[row] = [
                (past >= today - 90).sum(),
                (past >= today - 365).sum(),
                len(past),
                today - past.max() if len(past) else NO_PRIOR_INJURY,
            ]

    df[HISTORY[1:]] = history
    return df


def split_by_season(df, validation="23/24", test="24/25"):
    """Train on the oldest seasons, choose on the next one, and test on the newest."""
    train = df[df["season"] < validation]
    return train, df[df["season"] == validation], df[df["season"] == test]
