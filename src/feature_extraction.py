import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
import os


def extract_ecg_features(segments, fs):
    """
    Extract ECG-based statistical and RR-interval features.
    """
    features = []
    for seg in segments:
        peaks, _ = find_peaks(seg, distance=fs*0.6)
        rr_intervals = np.diff(peaks) / fs if len(peaks) > 1 else [0]

        feat = {
            'mean_rr': np.mean(rr_intervals),
            'std_rr': np.std(rr_intervals),
            'mean_signal': np.mean(seg),
            'std_signal': np.std(seg),
            'skewness': skew(seg),
            'kurtosis': kurtosis(seg),
            'r_peak_count': len(peaks)
        }
        features.append(feat)

    df = pd.DataFrame(features)
    return df

def save_features(df, path):
    # Try removing blocked output file
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception as e:
            print(f"⚠️ Could not remove existing file {path}: {e}")
            print("Please ensure the file is not open in another program (Excel, Notepad, etc).")
            return
    try:
        df.to_csv(path, index=False)
        print(f"✅ Features saved to {path}")
    except Exception as e:
        print(f"❌ Failed to save features to {path}: {e}")
