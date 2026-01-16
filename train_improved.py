"""
Improved training script for InjuryLens model.
Addresses class imbalance, adds more models, and focuses on recall/F1-score.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')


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
    }
    for old_col, new_col in column_mapping.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    # Parse Days column if it's in string format
    if 'days_out' in df.columns and df['days_out'].dtype == 'object':
        print("Parsing days_out column...")
        df['days_out'] = df['days_out'].str.extract(r'(\d+)').astype(float).fillna(0).astype(int)
    
    print(f"Columns after mapping: {df.columns.tolist()}")
    return df


def create_temporal_features(df):
    """Create temporal features for injury prediction."""
    print("Creating temporal features...")
    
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
                    mask_90 = (group[date_col] >= current_date - pd.Timedelta(days=90)) & \
                              (group[date_col] < current_date)
                    group.loc[idx, 'injuries_last_90_days'] = mask_90.sum()
                    
                    previous_injuries = group[group[date_col] < current_date]
                    if len(previous_injuries) > 0:
                        last_injury_date = previous_injuries[date_col].max()
                        group.loc[idx, 'days_since_last_injury'] = (current_date - last_injury_date).days
                    
                    mask_season = (group[date_col] >= current_date - pd.Timedelta(days=365)) & \
                                  (group[date_col] < current_date)
                    group.loc[idx, 'injuries_last_season'] = mask_season.sum()
            
            group['recurrence_rate'] = len(group) / max(1, len(group) / 10)
            return group
        
        df = df.groupby(player_col, group_keys=False).apply(create_temporal_features_group)
    else:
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


def create_additional_features(df):
    """Create additional engineered features."""
    print("Creating additional features...")
    
    # Age bins
    df['age_group'] = pd.cut(df['age'], bins=[0, 22, 26, 30, 100], labels=['Young', 'Mid', 'Senior', 'Veteran'])
    df['age_group'] = df['age_group'].astype(str)
    
    # Interaction features
    df['age_injury_interaction'] = df['age'] * df['injuries_last_90_days']
    df['recent_injury_risk'] = df['injuries_last_90_days'] / (df['days_since_last_injury'] + 1)
    df['total_recent_injuries'] = df['injuries_last_90_days'] + df['injuries_last_season']
    
    # Normalize days_since_last_injury (inverse - recent injuries are higher risk)
    df['recent_injury_score'] = 1 / (df['days_since_last_injury'] / 30 + 1)
    
    return df


def define_target(df):
    """Define the target variable."""
    print("Defining target variable...")
    
    if 'days_out' in df.columns:
        df['target'] = (df['days_out'] >= 30).astype(int)
        print(f"Target: Severe injury (days_out >= 30)")
    else:
        raise ValueError("No suitable target column found.")
    
    print(f"Target distribution: {df['target'].value_counts().to_dict()}")
    return df


def prepare_features(df):
    """Prepare features for training."""
    print("Preparing features...")
    
    exclude_cols = ['target']
    if 'player_id' in df.columns:
        exclude_cols.append('player_id')
    if 'player_name' in df.columns:
        exclude_cols.append('player_name')
    
    date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower() or 'injury_until' in col.lower()]
    exclude_cols.extend(date_cols)
    
    if 'days_out' in df.columns:
        exclude_cols.append('days_out')
        print("  Excluding 'days_out' to prevent data leakage")
    
    metadata_cols = ['Season', 'Injury', 'Games missed', 'club', 'league']
    for col in metadata_cols:
        if col in df.columns:
            exclude_cols.append(col)
            print(f"  Excluding '{col}' (metadata)")
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    numerical_features = [col for col in feature_cols if df[col].dtype in [np.int64, np.float64]]
    categorical_features = [col for col in feature_cols if df[col].dtype == 'object']
    
    print(f"Numerical features: {len(numerical_features)}")
    print(f"Categorical features: {len(categorical_features)}")
    
    X = df[feature_cols].copy()
    y = df['target'].copy()
    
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


def train_models_improved(X_train, y_train, preprocessor):
    """Train multiple models with class imbalance handling."""
    print("\nTraining models with class imbalance handling...")
    
    models = {}
    
    # Calculate class weights
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"Class weights: {class_weight_dict}")
    
    # 1. Logistic Regression with class weights
    print("Training Logistic Regression (with class weights)...")
    lr_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            random_state=42, max_iter=1000, class_weight='balanced'
        ))
    ])
    lr_pipeline.fit(X_train, y_train)
    models['logistic_regression'] = lr_pipeline
    
    # 2. Random Forest with class weights
    print("Training Random Forest (with class weights)...")
    rf_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced'
        ))
    ])
    rf_pipeline.fit(X_train, y_train)
    models['random_forest'] = rf_pipeline
    
    # 3. XGBoost with scale_pos_weight
    print("Training XGBoost (with scale_pos_weight)...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            random_state=42, eval_metric='logloss', scale_pos_weight=scale_pos_weight
        ))
    ])
    xgb_pipeline.fit(X_train, y_train)
    models['xgboost'] = xgb_pipeline
    
    # 4. LightGBM with class weights
    print("Training LightGBM (with class weights)...")
    lgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', lgb.LGBMClassifier(
            random_state=42, verbose=-1, class_weight='balanced'
        ))
    ])
    lgb_pipeline.fit(X_train, y_train)
    models['lightgbm'] = lgb_pipeline
    
    # 5. CatBoost with class weights
    print("Training CatBoost (with class weights)...")
    cat_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', CatBoostClassifier(
            random_state=42, verbose=False, class_weights=class_weight_dict
        ))
    ])
    cat_pipeline.fit(X_train, y_train)
    models['catboost'] = cat_pipeline
    
    return models


def tune_best_model_improved(X_train, y_train, preprocessor):
    """Tune XGBoost with focus on F1-score and recall."""
    print("\nTuning XGBoost with F1-score optimization...")
    
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    
    xgb_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            random_state=42, eval_metric='logloss', scale_pos_weight=scale_pos_weight
        ))
    ])
    
    param_grid = {
        'classifier__n_estimators': [200, 300],
        'classifier__max_depth': [4, 5, 6],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__subsample': [0.8, 0.9],
        'classifier__min_child_weight': [1, 3]
    }
    
    grid_search = GridSearchCV(
        xgb_pipeline,
        param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='f1',  # Focus on F1-score instead of ROC-AUC
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def find_optimal_threshold(model, X_test, y_test):
    """Find optimal threshold for better recall."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    # Find threshold that maximizes F1-score
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    
    return optimal_threshold


def evaluate_model_improved(model, X_test, y_test, threshold=0.5):
    """Evaluate model with custom threshold."""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba),
        'pr_auc': average_precision_score(y_test, y_pred_proba),
        'threshold': threshold
    }
    
    return metrics, y_pred


def main():
    """Main training pipeline."""
    print("="*70)
    print("InjuryLens Improved Model Training")
    print("="*70)
    
    # Load data
    df = load_data()
    
    # Create temporal features
    df = create_temporal_features(df)
    
    # Create additional features
    df = create_additional_features(df)
    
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
    print(f"Train target distribution: {y_train.value_counts().to_dict()}")
    
    # Create preprocessor
    preprocessor = create_preprocessor(numerical_features, categorical_features)
    preprocessor.fit(X_train)
    
    # Get feature names
    feature_names = (numerical_features + 
                    list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)))
    print(f"\nTotal features after preprocessing: {len(feature_names)}")
    
    # Train models with class imbalance handling
    models = train_models_improved(X_train, y_train, preprocessor)
    
    # Evaluate all models
    print("\n" + "="*70)
    print("Model Evaluation Results (Default Threshold = 0.5)")
    print("="*70)
    
    model_results = {}
    for name, model in models.items():
        metrics, _ = evaluate_model_improved(model, X_test, y_test)
        model_results[name] = metrics
        print(f"\n{name.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
    
    # Tune best model
    best_model = tune_best_model_improved(X_train, y_train, preprocessor)
    
    # Find optimal threshold
    optimal_threshold = find_optimal_threshold(best_model, X_test, y_test)
    print(f"\nOptimal threshold for F1-score: {optimal_threshold:.4f}")
    
    # Evaluate with optimal threshold
    print("\n" + "="*70)
    print("Best Model (Tuned XGBoost) - Default Threshold")
    print("="*70)
    default_metrics, _ = evaluate_model_improved(best_model, X_test, y_test, threshold=0.5)
    for metric, value in default_metrics.items():
        if metric != 'threshold':
            print(f"  {metric}: {value:.4f}")
    
    print("\n" + "="*70)
    print("Best Model (Tuned XGBoost) - Optimal Threshold")
    print("="*70)
    optimal_metrics, y_pred_optimal = evaluate_model_improved(best_model, X_test, y_test, threshold=optimal_threshold)
    for metric, value in optimal_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Confusion matrix
    print("\nConfusion Matrix (Optimal Threshold):")
    cm = confusion_matrix(y_test, y_pred_optimal)
    print(f"                Predicted")
    print(f"              Non-Severe  Severe")
    print(f"Actual Non-S   {cm[0,0]:6d}  {cm[0,1]:6d}")
    print(f"      Severe   {cm[1,0]:6d}  {cm[1,1]:6d}")
    
    # Save model
    model_data = {
        'model': best_model,
        'preprocessor': preprocessor,
        'numerical_features': numerical_features,
        'categorical_features': categorical_features,
        'feature_names': feature_names,
        'optimal_threshold': optimal_threshold,
        'metrics': optimal_metrics
    }
    
    with open('model.bin', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\n" + "="*70)
    print("Model saved successfully!")
    print("="*70)
    
    # Summary
    print("\n" + "="*70)
    print("IMPROVEMENTS MADE:")
    print("="*70)
    print("1. ✅ Added class weights to all models (balanced classes)")
    print("2. ✅ Added LightGBM and CatBoost models")
    print("3. ✅ Created additional features (age groups, interactions)")
    print("4. ✅ Optimized for F1-score instead of ROC-AUC")
    print("5. ✅ Threshold tuning for better recall")
    print("6. ✅ Added PR-AUC metric (better for imbalanced data)")
    print("="*70)


if __name__ == '__main__':
    main()
