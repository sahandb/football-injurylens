"""Small made-up data, so the tests run without the Kaggle file."""

import numpy as np
import pandas as pd
import pytest

SEASONS = {"20/21": 2020, "21/22": 2021, "22/23": 2022, "23/24": 2023, "24/25": 2024}


@pytest.fixture(scope="session")
def raw_csv(tmp_path_factory):
    rng = np.random.default_rng(0)
    rows = []
    for season, year in SEASONS.items():
        for _ in range(120):
            injury = rng.choice(["Knock", "Cruciate ligament tear", "Hamstring injury"])
            typical = {"Knock": 7, "Cruciate ligament tear": 200, "Hamstring injury": 30}[injury]
            start = pd.Timestamp(year, 8, 1) + pd.Timedelta(days=int(rng.integers(0, 300)))
            days = max(1, int(rng.normal(typical, typical / 3)))
            rows.append(
                {
                    "Season": season,
                    "Injury": injury,
                    "Days": f"{days} days",
                    "injury_from_parsed": f"{start.month}/{start.day}/{start.year}",
                    "player_name": f"Player {rng.integers(0, 60)}",
                    "player_age": int(rng.integers(18, 36)),
                    "player_position": rng.choice(["Forward", "Goalkeeper"]),
                    "club": "Club A",
                }
            )
    rows.append(rows[0] | {"club": "Club B"})  # same injury listed under a second club
    path = tmp_path_factory.mktemp("data") / "injuries.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(raw_csv, tmp_path_factory):
    import mlflow

    import train

    folder = tmp_path_factory.mktemp("run")
    mlflow.set_tracking_uri(f"sqlite:///{folder}/mlflow.db")
    mlflow.create_experiment("test", artifact_location=(folder / "artifacts").as_uri())
    mlflow.set_experiment("test")
    report = train.main(raw_csv, folder / "model.joblib", folder / "metrics.json")
    return report, folder / "model.joblib"
