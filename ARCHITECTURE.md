# InjuryLens Architecture

## System Overview

InjuryLens is a machine learning system for predicting football player injury risk with explainable AI capabilities.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                        DATA LAYER                             │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐      ┌──────────────┐                     │
│  │   Kaggle     │      │  Local CSV  │                     │
│  │   Dataset    │      │    Files    │                     │
│  └──────┬───────┘      └──────┬──────┘                     │
│         │                      │                             │
│         └──────────┬──────────┘                             │
│                    │                                         │
│                    ▼                                         │
│         ┌──────────────────┐                            │
│         │  data/ directory    │                            │
│         └──────────┬──────────┘                            │
└────────────────────┼──────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    EXPLORATION LAYER                          │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────────────────────────┐                  │
│  │      notebook.ipynb                   │                  │
│  │  - Data loading & inspection         │                  │
│  │  - EDA (distributions, correlations) │                  │
│  │  - Feature engineering               │                  │
│  │  - Model experimentation              │                  │
│  │  - SHAP explainability analysis      │                  │
│  └──────────────┬───────────────────────┘                  │
└─────────────────┼──────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING LAYER                            │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────────────────────────┐                  │
│  │         train.py                      │                  │
│  │  - Data preprocessing                 │                  │
│  │  - Temporal feature engineering       │                  │
│  │  - Model training (LR, RF, XGBoost)  │                  │
│  │  - Hyperparameter tuning (GridSearch) │                  │
│  │  - Model evaluation & selection      │                  │
│  │  - Save model.bin                     │                  │
│  └──────────────┬───────────────────────┘                  │
│                 │                                           │
│                 ▼                                           │
│  ┌──────────────────────────────────────┐                  │
│  │         model.bin                     │                  │
│  │  - Trained model (XGBoost)           │                  │
│  │  - Preprocessing pipeline            │                  │
│  │  - Feature names & metadata          │                  │
│  └──────────────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│                    SERVING LAYER                             │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────────────────────────────┐                  │
│  │      predict.py / serve.py           │                  │
│  │  - FastAPI application               │                  │
│  │  - Model loading                     │                  │
│  │  - Request validation (Pydantic)     │                  │
│  │  - Prediction logic                  │                  │
│  │  - SHAP explainability               │                  │
│  │  - IRS calculation                   │                  │
│  └──────────────┬───────────────────────┘                  │
│                 │                                           │
│                 ▼                                           │
│  ┌──────────────────────────────────────┐                  │
│  │      API Endpoints                    │                  │
│  │  - GET  /ping (health check)         │                  │
│  │  - GET  / (API info)                 │                  │
│  │  - POST /predict (inference)         │                  │
│  │  - GET  /docs (Swagger UI)           │                  │
│  └──────────────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────┐
│                  DEPLOYMENT LAYER                            │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │   Docker     │  │  AWS EC2    │  │  Cloud Run  │        │
│  │  Container   │  │  Instance  │  │  (GCP)      │        │
│  └──────────────┘  └──────────────┘  └──────────────┘        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Data Flow

### Training Pipeline
1. **Data Ingestion**: Load CSV from `data/` directory
2. **Preprocessing**: Handle missing values, encode categoricals
3. **Feature Engineering**: Create temporal features (injuries_last_90_days, etc.)
4. **Model Training**: Train multiple models with cross-validation
5. **Hyperparameter Tuning**: GridSearchCV for best parameters
6. **Model Selection**: Choose best model based on AUC-ROC
7. **Model Persistence**: Save to `model.bin` with metadata

### Inference Pipeline
1. **Request Reception**: FastAPI receives JSON request
2. **Validation**: Pydantic validates input schema
3. **Feature Preparation**: Convert request to DataFrame
4. **Preprocessing**: Apply same transformations as training
5. **Prediction**: Model predicts probability
6. **Explainability**: Calculate SHAP values for top factors
7. **IRS Calculation**: Compute custom Injury Risk Score
8. **Response**: Return JSON with prediction, risk level, IRS, and top factors

## Key Components

### 1. Feature Engineering
- **Temporal Features**: 
  - `injuries_last_90_days`: Recent injury frequency
  - `injuries_last_season`: Seasonal injury pattern
  - `days_since_last_injury`: Recovery time indicator
  - `recurrence_rate`: Chronic injury indicator

### 2. Model Pipeline
- **Preprocessing**: StandardScaler (numerical) + OneHotEncoder (categorical)
- **Model**: XGBoost Classifier (tuned)
- **Evaluation**: AUC-ROC, F1-score, Precision, Recall

### 3. Explainability
- **SHAP Values**: TreeExplainer for tree-based models
- **Top Factors**: Ranked feature contributions
- **Impact Scores**: Positive/negative contributions to prediction

### 4. Custom Scoring
- **Injury Risk Score (IRS)**: 
  - Base: Predicted probability × 100
  - Adjustment: Injury history features (weighted)
  - Range: 0-100

## Technology Stack

- **Language**: Python 3.10+
- **ML Framework**: scikit-learn, XGBoost
- **Web Framework**: FastAPI
- **Explainability**: SHAP
- **Containerization**: Docker
- **Data Processing**: pandas, numpy

## Deployment Options

1. **Local**: `python serve.py`
2. **Docker**: `docker run -p 9696:9696 injurylens`
3. **Cloud**: AWS EC2, GCP Cloud Run, Heroku
