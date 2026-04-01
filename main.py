import os
import matplotlib
matplotlib.use('TkAgg')  # Ensure GUI backend for Windows; place before importing pyplot
from src import data_preprocessing
from src import feature_extraction
from src import model_training
from src import model_evaluation
from utils.visualize import plot_ecg
import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

# === CONFIGURATION ===
data_root = 'data/raw'
processed_path = 'data/processed/processed_ecg.npy'
features_path = 'data/features/ecg_features.csv'
record_name = 'b01'  # change based on what you want to process
SHOW_PLOTS = True     # set to False to skip plots

try:
    print('\nStep 1: Load & Preprocess Data')
    signal, fs, labels = data_preprocessing.load_physionet_record(os.path.join(data_root, record_name))
    if SHOW_PLOTS:
        plot_ecg(signal, fs, seconds=10, title=f"Raw ECG - {record_name}")
    cleaned = data_preprocessing.bandpass_filter(signal, fs)
    if SHOW_PLOTS:
        plot_ecg(cleaned, fs, seconds=10, title=f"Filtered ECG - {record_name}")
    segments = data_preprocessing.segment_signal(cleaned, fs)
    data_preprocessing.save_processed_data(segments, processed_path)
    print(f'Segments: {segments.shape}')

    print('\nStep 2: Feature Extraction')
    df_feats = feature_extraction.extract_ecg_features(segments, fs)
    feature_extraction.save_features(df_feats, features_path)
    print(f'Features: {df_feats.shape}')

    # Labels: Convert PhysioNet symbols to binary (A=1, N=0)
    bin_labels = [1 if lab == 'A' else 0 for lab in labels]
    print(f'Labels: {len(bin_labels)}')

    # --- Align features and labels by count ---
    n_samples = min(len(df_feats), len(bin_labels))
    df_feats = df_feats.iloc[:n_samples]
    bin_labels = bin_labels[:n_samples]
    print(f'Matched features and labels: {len(df_feats)}')

    print('\nStep 3: Train Model')
    # Custom: Keep split for later prediction/visualization
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    X = df_feats.values
    y = bin_labels
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test, seg_train_idx, seg_test_idx = train_test_split(
        X_scaled, y, range(len(X_scaled)), test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, "models/trained_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("✅ Model trained & saved successfully")
    print("Train Accuracy:", model.score(X_train, y_train))
    print("Test Accuracy:", model.score(X_test, y_test))

    print('\nStep 4: Evaluate Model')
    model_evaluation.evaluate_model(pd.DataFrame(X_test, columns=df_feats.columns), y_test)

    print('\nStep 5: Predict symptoms in the test set segments')
    test_preds = model.predict(X_test)
    apnea_segments = [i for i, p in zip(seg_test_idx, test_preds) if p == 1]
    print(f"Predicted Apnea in {len(apnea_segments)}/{len(test_preds)} test segments:", apnea_segments)
    normal_segments = [i for i, p in zip(seg_test_idx, test_preds) if p == 0]
    if SHOW_PLOTS and apnea_segments:
        plot_ecg(segments[apnea_segments[0]], fs, seconds=10, title="Example Apnea Test Segment (Predicted)")
    if SHOW_PLOTS and normal_segments:
        plot_ecg(segments[normal_segments[0]], fs, seconds=10, title="Example Normal Test Segment (Predicted)")

    # Print and summarize prediction correctness for each segment
    print("\nPrediction Results for Test Segments:")
    correct = 0
    incorrect = 0
    for idx_t, segment_idx in enumerate(seg_test_idx):
        pred = test_preds[idx_t]
        true = y_test[idx_t]
        status = "CORRECT" if pred == true else "WRONG"
        if pred == true:
            correct += 1
        else:
            incorrect += 1
        pred_label = "Apnea" if pred == 1 else "Normal"
        true_label = "Apnea" if true == 1 else "Normal"
        print(f"Segment {segment_idx}: Predicted={pred_label}, True={true_label} --> {status}")
    print(f"\nTOTAL: {correct} correct, {incorrect} incorrect predictions out of {len(seg_test_idx)} test segments.")

    # Optionally print more summary
    if apnea_segments:
        print(f"First apnea segment index: {apnea_segments[0]}")
    if normal_segments:
        print(f"First normal segment index: {normal_segments[0]}")

except Exception as e:
    print(f"❌ Error: {e}")
