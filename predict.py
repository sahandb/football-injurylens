"""FastAPI service: will this injury keep the player out for 30 days or more?"""

import os
from functools import lru_cache

import joblib
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from features import NO_PRIOR_INJURY

app = FastAPI(title="InjuryLens API", version="2.0.0")


@lru_cache
def load_model():
    return joblib.load(os.getenv("MODEL_PATH", "model.joblib"))


class InjuryRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "injury": "Hamstring injury",
                "position": "Forward",
                "age": 25,
                "injuries_last_90_days": 1,
                "injuries_last_365_days": 2,
                "prior_injuries": 4,
                "days_since_last_injury": 45,
            }
        }
    )

    injury: str = Field(description="Diagnosis, as worded in the dataset")
    position: str = Field(description="For example Forward, Centre-Back or Goalkeeper")
    age: int = Field(ge=14, le=50)
    injuries_last_90_days: int = Field(0, ge=0)
    injuries_last_365_days: int = Field(0, ge=0)
    prior_injuries: int = Field(0, ge=0)
    days_since_last_injury: int = Field(
        NO_PRIOR_INJURY, ge=1, description="Leave out if there is no earlier injury"
    )


class Factor(BaseModel):
    feature: str
    impact: float = Field(description="SHAP value in log-odds; above 0 raises the risk")


class InjuryResponse(BaseModel):
    probability_severe: float
    flagged: bool
    cutoff: float
    top_factors: list[Factor]


def explain(pipeline, row):
    """SHAP values from XGBoost, added up so each input has one number."""
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(classifier, xgb.XGBClassifier):
        return []
    preprocess = pipeline.named_steps["preprocess"]
    values = classifier.get_booster().predict(
        xgb.DMatrix(preprocess.transform(row)), pred_contribs=True
    )[0][:-1]  # the last value is the base score
    totals = {column: 0.0 for column in row.columns}
    for name, value in zip(preprocess.get_feature_names_out(), values):
        name = name.split("__", 1)[1]
        column = name if name in totals else name.split("_", 1)[0]
        totals[column] += float(value)
    ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
    return [Factor(feature=f, impact=round(v, 3)) for f, v in ranked[:5]]


@app.get("/ping")
def ping():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: InjuryRequest) -> InjuryResponse:
    model = load_model()
    row = pd.DataFrame([request.model_dump()])[model["columns"]]
    probability = float(model["pipeline"].predict_proba(row)[0, 1])
    return InjuryResponse(
        probability_severe=round(probability, 3),
        flagged=probability >= model["threshold"],
        cutoff=round(model["threshold"], 3),
        top_factors=explain(model["pipeline"], row),
    )
