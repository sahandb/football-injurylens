"""
FastAPI prediction service for InjuryLens.
Provides injury risk predictions with SHAP explanations.
"""

import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import shap

app = FastAPI(title="InjuryLens API", version="1.0.0")


# Load model and preprocessing pipeline
def load_model(model_path='model.bin'):
    """Load the trained model and preprocessing pipeline."""
    try:
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file {model_path} not found. Please run train.py first.")


# Load model at startup (lazy loading)
model_data = None
model = None
preprocessor = None
numerical_features = None
categorical_features = None
feature_names = None
shap_explainer = None
optimal_threshold = 0.5  # Default threshold


def initialize_model():
    """Initialize model and explainer (called on first request)."""
    global model_data, model, preprocessor, numerical_features, categorical_features, feature_names, shap_explainer, optimal_threshold
    
    if model is None:
        model_data = load_model()
        model = model_data['model']
        preprocessor = model_data['preprocessor']
        numerical_features = model_data['numerical_features']
        categorical_features = model_data['categorical_features']
        feature_names = model_data['feature_names']
        optimal_threshold = model_data.get('optimal_threshold', 0.5)
        
        # Create SHAP explainer
        classifier = model.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            # Create dummy data with proper types
            dummy_data = pd.DataFrame()
            for col in numerical_features:
                dummy_data[col] = [0.0] * 10
            for col in categorical_features:
                dummy_data[col] = ['Unknown'] * 10
            dummy_transformed = preprocessor.transform(dummy_data)
            shap_explainer = shap.TreeExplainer(classifier)
        else:
            # Create dummy data with proper types
            dummy_data = pd.DataFrame()
            for col in numerical_features:
                dummy_data[col] = [0.0] * 10
            for col in categorical_features:
                dummy_data[col] = ['Unknown'] * 10
            dummy_transformed = preprocessor.transform(dummy_data)
            shap_explainer = shap.KernelExplainer(
                lambda x: model.named_steps['classifier'].predict_proba(x)[:, 1],
                dummy_transformed[:10]
            )


# Request/Response models
class PredictionRequest(BaseModel):
    """Request model for prediction."""
    # Core predictive features (only these are used - metadata excluded to prevent data leakage)
    age: Optional[float] = Field(None, description="Player age")
    position: Optional[str] = Field(None, description="Player position (e.g., Forward, Centre-Back, Goalkeeper)")
    days_since_last_injury: Optional[float] = Field(None, description="Days since last injury")
    injuries_last_90_days: Optional[float] = Field(None, description="Injuries in last 90 days")
    injuries_last_season: Optional[float] = Field(None, description="Injuries in last season")
    recurrence_rate: Optional[float] = Field(None, description="Recurrence rate")
    
    class Config:
        json_schema_extra = {
            "example": {
                "age": 25.0,
                "position": "Forward",
                "days_since_last_injury": 45.0,
                "injuries_last_90_days": 1.0,
                "injuries_last_season": 2.0,
                "recurrence_rate": 0.5
            }
        }


class FactorImpact(BaseModel):
    """Model for factor impact in prediction."""
    feature: str
    impact: float


class PredictionResponse(BaseModel):
    """Response model for prediction."""
    prediction: float = Field(..., description="Predicted probability of severe injury")
    risk_level: str = Field(..., description="Risk level: Low, Medium, or High")
    injury_risk_score: float = Field(..., description="Custom Injury Risk Score (0-100)")
    top_factors: List[FactorImpact] = Field(..., description="Top 5 contributing factors")


def calculate_irs(prediction_prob: float, features: Dict) -> float:
    """
    Calculate Injury Risk Score (IRS).
    Combines predicted probability with injury history features.
    """
    base_score = prediction_prob * 100
    
    # Weight injury history features
    history_weight = 0.3
    history_score = 0
    
    if 'previous_injuries' in features and features['previous_injuries'] is not None:
        history_score += min(features['previous_injuries'] * 5, 20)
    
    if 'injuries_last_90_days' in features and features['injuries_last_90_days'] is not None:
        history_score += min(features['injuries_last_90_days'] * 10, 15)
    
    if 'injuries_last_season' in features and features['injuries_last_season'] is not None:
        history_score += min(features['injuries_last_season'] * 3, 10)
    
    if 'recurrence_rate' in features and features['recurrence_rate'] is not None:
        history_score += min(features['recurrence_rate'] * 5, 10)
    
    irs = base_score + (history_weight * history_score)
    return min(irs, 100.0)  # Cap at 100


def prepare_input_data(request: PredictionRequest) -> pd.DataFrame:
    """Convert request to DataFrame with all required features."""
    # Initialize model if needed
    if model is None:
        initialize_model()
    
    # Get all feature columns from the model (in correct order)
    all_features = numerical_features + categorical_features
    
    # Create a DataFrame with only the features the model expects
    data = {}
    request_dict = request.dict(by_alias=True)
    
    for feat in all_features:
        # Try to get value from request (handle both field name and alias)
        value = request_dict.get(feat) or getattr(request, feat.replace(' ', '_'), None)
        if value is None:
            # Use default based on feature type
            if feat in numerical_features:
                data[feat] = 0.0
            else:
                data[feat] = 'Unknown'
        else:
            data[feat] = value
    
    # Create DataFrame with features in the exact order expected
    df = pd.DataFrame([data])[all_features]
    
    # Ensure correct data types
    if len(numerical_features) > 0:
        df[numerical_features] = df[numerical_features].astype(float)
    
    return df


def get_top_factors(shap_values: np.ndarray, feature_names: List[str], top_n: int = 5) -> List[FactorImpact]:
    """Extract top contributing factors from SHAP values."""
    # Get absolute SHAP values and sort
    abs_shap = np.abs(shap_values[0])
    top_indices = np.argsort(abs_shap)[-top_n:][::-1]
    
    top_factors = []
    for idx in top_indices:
        feature_name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        impact = float(shap_values[0][idx])
        top_factors.append(FactorImpact(feature=feature_name, impact=impact))
    
    return top_factors


@app.get("/ping")
def ping():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict injury risk for a player.
    Returns prediction probability, risk level, IRS, and top contributing factors.
    """
    # Initialize model if not already done
    if model is None:
        initialize_model()
    
    try:
        # Prepare input data
        input_df = prepare_input_data(request)
        
        # Make prediction (model pipeline includes preprocessor)
        prediction_proba = model.predict_proba(input_df)[0, 1]
        
        # Use optimal threshold for classification
        prediction_class = int(prediction_proba >= optimal_threshold)
        
        # Transform for SHAP (need transformed data for explainer)
        input_transformed = preprocessor.transform(input_df)
        
        # Calculate SHAP values
        try:
            if shap_explainer is not None:
                if hasattr(shap_explainer, 'shap_values'):
                    shap_values = shap_explainer.shap_values(input_transformed)
                    if isinstance(shap_values, list):
                        shap_values = shap_values[1]  # Positive class for binary classification
                else:
                    shap_values = shap_explainer.shap_values(input_transformed)
                    if isinstance(shap_values, list):
                        shap_values = shap_values[1]
            else:
                raise ValueError("SHAP explainer not initialized")
        except Exception as e:
            # Fallback: use feature importance if SHAP fails
            print(f"SHAP calculation failed: {e}. Using feature importance instead.")
            if hasattr(model.named_steps['classifier'], 'feature_importances_'):
                importances = model.named_steps['classifier'].feature_importances_
                shap_values = importances.reshape(1, -1)
            else:
                shap_values = np.zeros((1, input_transformed.shape[1]))
        
        # Get top factors
        top_factors = get_top_factors(shap_values, feature_names, top_n=5)
        
        # Determine risk level
        if prediction_proba < 0.3:
            risk_level = "Low"
        elif prediction_proba < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Calculate IRS
        request_dict = request.dict()
        irs = calculate_irs(prediction_proba, request_dict)
        
        return PredictionResponse(
            prediction=float(prediction_proba),
            risk_level=risk_level,
            injury_risk_score=round(irs, 1),
            top_factors=top_factors
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/")
def root():
    """Root endpoint with API information."""
    return {
        "name": "InjuryLens API",
        "version": "1.0.0",
        "description": "Injury risk prediction for football players",
        "endpoints": {
            "/ping": "Health check",
            "/predict": "Make injury risk prediction (POST)",
            "/docs": "API documentation"
        }
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=9696)
