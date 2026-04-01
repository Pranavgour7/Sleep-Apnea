import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

def evaluate_model(features, labels):
    model = joblib.load("models/trained_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    X_scaled = scaler.transform(features)
    preds = model.predict(X_scaled)

    print("✅ Model Evaluation Results:")
    print(confusion_matrix(labels, preds))
