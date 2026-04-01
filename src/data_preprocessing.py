import wfdb
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

def load_physionet_record(record_path):
    """
    Load ECG signal and apnea annotations from PhysioNet Apnea-ECG dataset.
    """
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, 'apn')
    signal = record.p_signal[:, 0]  # ECG channel
    fs = record.fs
    labels = annotation.symbol  # 'A' = apnea, 'N' = normal
    return signal, fs, labels

def bandpass_filter(signal, fs, lowcut=0.5, highcut=45):
    """
    Clean ECG signal with a bandpass filter.
    """
    nyq = 0.5 * fs
    b, a = butter(4, [lowcut / nyq, highcut / nyq], btype='band')
    return filtfilt(b, a, signal)

def segment_signal(signal, fs, window_sec=60):
    """
    Segment ECG signal into 60s windows (same as PhysioNet annotations).
    """
    window_size = fs * window_sec
    segments = [signal[i:i+window_size] for i in range(0, len(signal)-window_size, window_size)]
    return np.array(segments)

def save_processed_data(signal, path):
    np.save(path, signal)
    print(f"✅ Processed data saved to {path}")
