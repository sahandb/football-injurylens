"""
Helper script to generate PredictionRequest model based on actual dataset features.
Run this after training to update predict.py with the correct feature fields.
"""

import pandas as pd
import pickle


def generate_request_model(model_path='model.bin', data_path='data/european-football-injuries-2020-2025.csv'):
    """Generate PredictionRequest model code based on actual features."""
    
    # Load model to get feature names
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    numerical_features = model_data['numerical_features']
    categorical_features = model_data['categorical_features']
    
    # Load data to get example values
    try:
        df = pd.read_csv(data_path)
        
        print("="*60)
        print("PredictionRequest Model Code")
        print("="*60)
        print("\nclass PredictionRequest(BaseModel):")
        print('    """Request model for prediction."""')
        
        # Generate fields for numerical features
        for feat in numerical_features:
            if feat in df.columns:
                example_val = df[feat].dropna().iloc[0] if len(df[feat].dropna()) > 0 else 0.0
                dtype = 'float' if df[feat].dtype in ['float64', 'float32'] else 'int'
                print(f"    {feat}: Optional[{dtype}] = Field(None, description=\"{feat}\")")
        
        # Generate fields for categorical features
        for feat in categorical_features:
            if feat in df.columns:
                example_val = df[feat].dropna().iloc[0] if len(df[feat].dropna()) > 0 else "Unknown"
                print(f"    {feat}: Optional[str] = Field(None, description=\"{feat}\")")
        
        print("\n    class Config:")
        print("        schema_extra = {")
        print("            \"example\": {")
        
        # Generate example
        example_dict = {}
        for feat in numerical_features[:5]:  # First 5 numerical
            if feat in df.columns:
                val = df[feat].dropna().iloc[0] if len(df[feat].dropna()) > 0 else 0.0
                example_dict[feat] = float(val) if isinstance(val, (int, float)) else 0.0
        
        for feat in categorical_features[:3]:  # First 3 categorical
            if feat in df.columns:
                val = df[feat].dropna().iloc[0] if len(df[feat].dropna()) > 0 else "Unknown"
                example_dict[feat] = str(val)
        
        for i, (key, val) in enumerate(example_dict.items()):
            comma = "," if i < len(example_dict) - 1 else ""
            if isinstance(val, str):
                print(f"                \"{key}\": \"{val}\"{comma}")
            else:
                print(f"                \"{key}\": {val}{comma}")
        
        print("            }")
        print("        }")
        print("\n" + "="*60)
        print("Copy the above code to replace the PredictionRequest class in predict.py")
        print("="*60)
        
    except FileNotFoundError:
        print(f"Data file not found: {data_path}")
        print("Please ensure the dataset is in the data/ directory")


if __name__ == '__main__':
    generate_request_model()
