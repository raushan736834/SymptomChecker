# model_loader.py

import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "symptom_model.pkl"
TFIDF_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.pkl"
SCALER_PATH = ARTIFACTS_DIR / "lab_scaler.pkl"
ENCODER_PATH = ARTIFACTS_DIR / "label_encoder.pkl"

def load_model_artifacts():
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)

    return model, tfidf, scaler, label_encoder
