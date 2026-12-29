"""
Training script for InjuryLens model.
Trains multiple models, performs hyperparameter tuning, and saves the best model.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
import xgboost as xgb


def load_data(data_path='data/european-football-injuries-2020-2025.csv'):
    """Load the dataset."""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} records with {len(df.columns)} columns")
    
    # Map real dataset columns to expected names
    column_mapping = {
        'player_age': 'age',
        'player_position': 'position',
        'Days': 'days_out',
        'injury_from_parsed': 'injury_date',
        'player_name': 'player_name'  # Keep for temporal features
    }
    
    # Rename columns if they exist
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    # Parse Days column if it's in string format (e.g., "43 days")
    if 'days_out' in df.columns and df['days_out'].dtype == 'object':
        print("Parsing days_out column...")
        df['days_out'] = df['days_out'].str.extract(r'(\d+)').astype(float).fillna(0).astype(int)
    
    print(f"Columns after mapping: {df.columns.tolist()}")
    return df


def create_temporal_features(df):
    """Create temporal features for injury prediction."""
    print("Creating temporal features...")
    
    # Check for date columns (injury_date or injury_from_parsed)
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower() or 'injury_from' in col.lower()]
    player_col = None
    if 'player_id' in df.columns:
        player_col = 'player_id'
    elif 'player_name' in df.columns:
        player_col = 'player_name'
    
    if player_col and date_cols:
        date_col = date_cols[0]
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        df = df.sort_values([player_col, date_col])
        
        def create_temporal_features_group(group):
            group = group.copy()
            group['injuries_last_90_days'] = 0
            group['days_since_last_injury'] = np.nan
            group['injuries_last_season'] = 0
            
            for idx, row in group.iterrows():
                current_date = row[date_col]
                if pd.notna(current_date):
                    # Injuries in last 90 days
                    mask_90 = (group[date_col] >= current_date - pd.Timedelta(days=90)) & \
                              (group[date_col] < current_date)
                    group.loc[idx, 'injuries_last_90_days'] = mask_90.sum()
                    
                    # Days since last injury
                    previous_injuries = group[group[date_col] < current_date]
                    if len(previous_injuries) > 0:
                        last_injury_date = previous_injuries[date_col].max()
                        group.loc[idx, 'days_since_last_injury'] = (current_date - last_injury_date).days
                    
                    # Injuries in last season
                    mask_season = (group[date_col] >= current_date - pd.Timedelta(days=365)) & \
                                  (group[date_col] < current_date)
                    group.loc[idx, 'injuries_last_season'] = mask_season.sum()
            
            # Recurrence rate
            group['recurrence_rate'] = len(group) / max(1, len(group) / 10)
            return group
        
        df = df.groupby(player_col, group_keys=False).apply(create_temporal_features_group)
    else:
        # Simple temporal features if no dates/player info
        df['injuries_last_90_days'] = 0
        df['days_since_last_injury'] = 999
        df['injuries_last_season'] = 0
        df['recurrence_rate'] = 0
    
    # Fill missing values
    df['injuries_last_90_days'] = df['injuries_last_90_days'].fillna(0)
    df['injuries_last_season'] = df['injuries_last_season'].fillna(0)
    df['days_since_last_injury'] = df['days_since_last_injury'].fillna(999)
    df['recurrence_rate'] = df['recurrence_rate'].fillna(0)
    
    return df


def define_target(df):
    """Define the target variable based on available columns."""
    print("Defining target variable...")
    
    # Check for duration columns
    if 'days_out' in df.columns:
        df['target'] = (df['days_out'] >= 30).astype(int)
        print(f"Target: Severe injury (days_out >= 30)")
    elif 'recovery_days' in df.columns:
        df['target'] = (df['recovery_days'] >= 30).astype(int)
        print(f"Target: Severe injury (recovery_days >= 30)")
    elif 'injury_duration' in df.columns:
        df['target'] = (df['injury_duration'] >= 30).astype(int)
        print(f"Target: Severe injury (injury_duration >= 30)")
    else:
        raise ValueError("No suitable target column found. Please check dataset columns.")
    
    print(f"Target distribution: {df['target'].value_counts().to_dict()}")
    return df


def prepare_features(df):
    """Prepare features for training."""
    print("Preparing features...")
    
    # Exclude columns
    exclude_cols = ['target']
    
    # Exclude ID columns
    if 'player_id' in df.columns:
        exclude_cols.append('player_id')
    if 'player_name' in df.columns:
        exclude_cols.append('player_name')
    
    # Exclude date columns (used for temporal features, not as direct features)
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower() or 'injury_until' in col.lower()]
    exclude_cols.extend(date_cols)
    
    # Exclude days_out (data leakage - this is used to create the target!)
    if 'days_out' in df.columns:
        exclude_cols.append('days_out')
        print("  Excluding 'days_out' to prevent data leakage (used for target)")
    
    # Exclude metadata columns that aren't predictive
    metadata_cols = ['Season', 'Injury', 'Games missed', 'club', 'league']
    for col in metadata_cols:
        if col in df.columns:
            exclude_cols.append(col)
            print(f"  Excluding '{col}' (metadata, not predictive)")
    
    # Select feature columns
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Separate numerical and categorical
    numerical_features = [col for col in feature_cols if df[col].dtype in [np.int64, np.float64]]
    categorical_features = [col for col in feature_cols if df[col].dtype == 'object']
    
    print(f"Numerical features: {len(numerical_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    
    # Prepare X and y
    X = df[feature_cols].copy()
    y = df['target'].copy()
    
    # Handle missing values
    X[numerical_features] = X[numerical_features].fillna(X[numerical_features].median())
    X[categorical_features] = X[categorical_features].fillna('Unknown')
    
    return X, y, numerical_features, categorical_features


def create_preprocessor(numerical_features, categorical_features):
    """Create preprocessing pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )
    return preprocessor


def train_models(X_train, y_train, preprocessor):
    """Train multiple models and return the best one."""
    print("\nTraining models...")
    
    models = {}
    
    # 1. Logistic Regression (baseline)
    print("Training Logistic Regression...")
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(random_state=42, max_iter=1000))
    ])
    lr_pipeline.fit(X_train, y_train)
    models['logistic_regression'] = lr_pipeline
    
    # 2. Random Forest
    print("Training Random Forest...")
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    rf_pipeline.fit(X_train, y_train)
    models['random_forest'] = rf_pipeline
    
    # 3. XGBoost
    print("Training XGBoost...")
    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(random_state=42, eval_metric='logloss'))
    ])
    xgb_pipeline.fit(X_train, y_train)
    models['xgboost'] = xgb_pipeline
    
    return models


def tune_best_model(X_train, y_train, preprocessor):
    """Tune hyperparameters for XGBoost."""
    print("\nTuning XGBoost hyperparameters...")
    
    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(random_state=42, eval_metric='logloss'))
    ])
    
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 5, 7],
        'classifier__learning_rate': [0.01, 0.1, 0.2],
        'classifier__subsample': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        xgb_pipeline,
        param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    return metrics


def save_model(model, preprocessor, numerical_features, categorical_features, 
               feature_names, model_path='model.bin'):
    """Save the trained model and metadata."""
    print(f"\nSaving model to {model_path}...")
    
    model_data = {
        'model': model,
        'preprocessor': preprocessor,
        'numerical_features': numerical_features,
        'categorical_features': categorical_features,
        'feature_names': feature_names
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved successfully!")


def main():
    """Main training pipeline."""
    print("="*60)
    print("InjuryLens Model Training")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Create temporal features
    df = create_temporal_features(df)
    
    # Define target
    df = define_target(df)
    
    # Prepare features
    X, y, numerical_features, categorical_features = prepare_features(df)
    
    # Split data
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Create preprocessor
    preprocessor = create_preprocessor(numerical_features, categorical_features)
    preprocessor.fit(X_train)
    
    # Get feature names after preprocessing
    feature_names = (numerical_features + 
                    list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)))
    
    # Train models
    models = train_models(X_train, y_train, preprocessor)
    
    # Evaluate all models
    print("\n" + "="*60)
    print("Model Evaluation Results")
    print("="*60)
    
    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test)
        print(f"\n{name.upper()}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    # Tune best model (XGBoost)
    best_model = tune_best_model(X_train, y_train, preprocessor)
    
    # Evaluate tuned model
    print("\n" + "="*60)
    print("Best Model (Tuned XGBoost) Results")
    print("="*60)
    best_metrics = evaluate_model(best_model, X_test, y_test)
    for metric, value in best_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model
    save_model(best_model, preprocessor, numerical_features, categorical_features, 
               feature_names, model_path='model.bin')
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)


if __name__ == '__main__':
    main()
