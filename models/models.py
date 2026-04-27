# models/models.py

# Import required libraries
from pathlib import Path
import joblib


def save_best_model(best_model, best_name, feature_names):
    """
    Save best model and feature names to disk using joblib.
    """
    # Create directory for saving models (if not exists)
    MODELS_DIR = Path('models')
    MODELS_DIR.mkdir(exist_ok=True)

    # Define file paths for model and feature names
    model_file   = MODELS_DIR / f'best_model_{best_name.replace(" ", "_").replace("(","").replace(")","").lower()}.joblib'
    feature_file = MODELS_DIR / 'feature_names.joblib'

    # Save best model and feature names using joblib
    joblib.dump(best_model, model_file)
    joblib.dump(feature_names, feature_file)

    # Print confirmation messages
    print(f'[SAVED] Model → {model_file}')
    print(f'[SAVED] Features → {feature_file}')

    return model_file, feature_file


def load_model(model_path, feature_path):
    """
    Load saved model and feature names from disk.
    """
    # Load model and feature names from disk
    model         = joblib.load(model_path)
    feature_names = joblib.load(feature_path)

    # Print confirmation messages
    print(f'[LOADED] Model → {model_path}')
    print(f'[LOADED] Features → {feature_path}')

    return model, feature_names