import joblib
import numpy as np
from src.feature_extraction import extract_ecg_features

def predict_apnea(segment, fs):
    """
    Predict apnea from a new ECG segment.
    """
    model = joblib.load("models/trained_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    df = extract_ecg_features([segment], fs)
    X_scaled = scaler.transform(df)
    pred = model.predict(X_scaled)[0]
    return "Apnea" if pred == 1 else "Normal"
