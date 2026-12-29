# InjuryLens

When a footballer gets injured, will they be out for 30 days or more?

InjuryLens answers that from the diagnosis, the player's age and position, and their injury history.
It includes a training pipeline, experiment tracking with MLflow, automated tests, and a FastAPI service that explains each prediction.

It does **not** predict whether a healthy player will get injured. The data only contains injuries that already happened.

## Results

Tested on the 2024/25 season (3,049 injuries), which was not used to train the model or choose the cutoff.

| | Model | Flag every injury |
|---|---|---|
| ROC-AUC | **0.762** | 0.500 |
| Precision | **0.490** | 0.354 |
| Recall | 0.835 | 1.000 |
| F1 | **0.617** | 0.522 |
| Share flagged | 60% | 100% |

- The 95% range for ROC-AUC is about 0.745 to 0.779 (bootstrap by player).
- About half of the flagged injuries turn out not to be severe, so this could support a medical opinion but not replace one.
- **Almost all of the signal is in the diagnosis.** With injury history, age and position alone, the best validation ROC-AUC was 0.56, close to guessing.

All numbers are in [reports/metrics.json](reports/metrics.json), which `train.py` writes.

## What was wrong with the first version

The first version of this project reported "96% recall". That number was misleading, and I rebuilt the evaluation.

| Problem | Fix |
|---|---|
| The cutoff was chosen on the test set. It flagged 92% of injuries, and its F1 (0.51) was barely above flagging every injury (0.50). | Choose the cutoff on a separate validation season, and always compare with flagging everything. |
| `recurrence_rate` used each player's total injuries, including future ones. Removing it lowered ROC-AUC from about 0.59 to 0.54 (logistic regression). | Count only injuries before the current one. A test checks this. |
| About 1,000 injuries were listed twice, mostly under two clubs, so copies could be in both training and test data. | Keep each injury once. |
| A random split let the model train on later injuries and test on earlier ones. | Train on older seasons and test on the newest. |
| It was described as predicting injury risk. | Describe what it predicts: how severe an injury is. |

An even earlier version scored a perfect 1.0 because `days_out`, which defines the target, was also an input.

The old code and reports are in [archive](archive/).

## How it works

1. `features.py` loads the data, removes repeated injuries, and builds history features from earlier injuries only.
2. `train.py` trains on 2020/21 to 2022/23 and compares logistic regression, random forest and XGBoost, with and without the diagnosis.
3. The 2023/24 season picks the features, model (by PR-AUC) and cutoff (by F1).
4. The selected model is scored on 2024/25. Every run is logged to MLflow with a hash of the data file.
5. `predict.py` serves the model and returns SHAP values for each prediction.

The three models scored almost the same (validation ROC-AUC 0.751 to 0.758), so XGBoost's lead is small.

## Run it

You need Python 3.13.

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
```

Download the [Kaggle dataset](https://www.kaggle.com/datasets/sananmuzaffarov/european-football-injuries-2020-2025) and save the CSV as `data/european-football-injuries-2020-2025.csv`. It is not included here.

```bash
python train.py                                       # train and save model.joblib
mlflow ui --backend-store-uri sqlite:///mlflow.db     # compare runs
uvicorn predict:app --port 9696                       # start the API
```

```bash
curl localhost:9696/predict -H 'Content-Type: application/json' -d '{
  "injury": "Hamstring injury", "position": "Forward", "age": 25,
  "injuries_last_90_days": 1, "injuries_last_365_days": 2,
  "prior_injuries": 4, "days_since_last_injury": 45
}'
```

```json
{
  "probability_severe": 0.433,
  "flagged": true,
  "cutoff": 0.303,
  "top_factors": [
    {"feature": "injury", "impact": 0.579},
    {"feature": "days_since_last_injury", "impact": -0.097}
  ]
}
```

(The real response lists five factors.)

With Docker, after training:

```bash
docker build -t injurylens .
docker run -p 9696:9696 injurylens
```

## Tests

`pytest` uses small made-up data, so it runs without the Kaggle file. GitHub Actions runs the tests and code checks on every push.

## Limits

- **Diagnosis wording:** the label may have been updated after the injury date, which would make results look better than they would be in real use.
- **Vague labels:** many entries say only "Knee injury" or "Knock".
- **Illness is included:** about 13% of the records are illness, COVID-19 or fitness entries.
- **History starts in 2020,** so earlier injuries are missing. Players are matched by name, so two players with the same name would be combined.
- **Test season:** I looked at it once while comparing feature sets, before writing the final pipeline. The final choices use validation data only.
- **No live monitoring or automatic retraining.** The model has not been used by a club.

## Author

Sahand Bandamiri. Data: [European Football Injuries 2020-2025](https://www.kaggle.com/datasets/sananmuzaffarov/european-football-injuries-2020-2025) on Kaggle.
