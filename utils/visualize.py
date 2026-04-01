import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_ecg(signal, fs, seconds=10, title="ECG Signal"):
    """
    Plot the first `seconds` seconds of the ECG signal.
    """
    plt.figure(figsize=(12, 3))
    t = np.arange(len(signal)) / fs
    plt.plot(t[:int(seconds*fs)], signal[:int(seconds*fs)])
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.tight_layout()
    plt.show()

def plot_feature_importance(model, feature_names):
    """
    Plot feature importances from a fitted sklearn model.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(8, 4))
    plt.title("Feature Importances")
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.show()

def plot_confusion(true_labels, pred_labels, class_names=['Normal', 'Apnea']):
    """
    Plot a confusion matrix.
    """
    cm = confusion_matrix(true_labels, pred_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()
