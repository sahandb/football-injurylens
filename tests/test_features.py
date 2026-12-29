import pandas as pd

from features import HISTORY, NO_PRIOR_INJURY, add_history, load_data, split_by_season


def injuries(*dates):
    return pd.DataFrame({"player": "A", "injury_date": pd.to_datetime(list(dates))})


def test_same_injury_at_two_clubs_is_kept_once(raw_csv):
    df = load_data(raw_csv)
    assert len(pd.read_csv(raw_csv)) > len(df)
    assert not df.duplicated(["player", "injury_date", "injury"]).any()


def test_history_counts_only_earlier_injuries():
    df = add_history(injuries("2023-01-01", "2023-02-01", "2024-06-01"))
    assert df["prior_injuries"].tolist() == [0, 1, 2]
    assert df["injuries_last_90_days"].tolist() == [0, 1, 0]
    assert df["days_since_last_injury"].tolist() == [NO_PRIOR_INJURY, 31, 486]


def test_later_injuries_do_not_change_earlier_rows():
    """The first version failed this: a player's total included future injuries."""
    before = add_history(injuries("2023-01-01", "2023-02-01"))
    after = add_history(injuries("2023-01-01", "2023-02-01", "2023-03-01"))
    columns = HISTORY[1:]
    pd.testing.assert_frame_equal(before[columns], after[columns].iloc[:2])


def test_seasons_do_not_overlap(raw_csv):
    train, validation, test = split_by_season(load_data(raw_csv))
    assert train["injury_date"].max() < validation["injury_date"].min()
    assert validation["injury_date"].max() < test["injury_date"].min()
