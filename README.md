# Sleep Apnea Detection from PhysioNet ECG Data

This project automates the detection of sleep apnea syndrome using ECG signal data from the PhysioNet Apnea-ECG Database. It provides a clear, modular pipeline for data loading, preprocessing, feature extraction, model training, evaluation, and visualization—all with extensible utility scripts.

---

## **Project Highlights & Unique Features**

- **End-to-End Pipeline:** Automates all steps from raw `.dat`/`.hea` PhysioNet ECG files to a trained and evaluated machine learning classifier. Simply run one command!
- **Modular Code:** Each phase—preprocessing, feature extraction, training, prediction—lives in its own Python module (easy for upgrades and experimentation).
- **Modern Feature Engineering:** Extracts a rich set of window-based and rhythm-derived ECG features (mean RR, standard deviation, skewness, kurtosis, R-peak counts, etc. per segment).
- **Robust Filtering:** Includes signal cleaning (bandpass filtering) for improved feature stability.
- **Flexible Model Training:** Out-of-the-box, uses Random Forests and robust scaling; easily extensible to use other models.
- **Integrated Visualization:** Utilities to plot raw/filtered ECG signals, confusion matrices, and feature importances—great for research and reporting.
- **Automatic Data Matching:** Robust handling of annotation/segment alignment, preventing sample mismatch errors.
- **Explainable Output:** Print and plot predictions per segment so users can correlate ECG signal windows to apnea symptoms directly.

---

## **Folder Structure**

```
sleep_apnea_detection/
├── data/
│   ├── raw/         # Raw PhysioNet ECG and annotation files
│   ├── processed/   # Saved numpy arrays, etc.
│   └── features/    # CSVs of extracted features
├── src/
│   ├── data_preprocessing.py
│   ├── feature_extraction.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── predict.py
├── utils/
│   ├── helpers.py
│   └── visualize.py
├── main.py
└── requirements.txt
```

---

## **Dependencies**

See `requirements.txt` for exact versions:
- Python 3.7+
- wfdb, numpy, pandas, scikit-learn, scipy, matplotlib, joblib

Install all requirements automatically with:
```bash
pip install -r requirements.txt
```

---

## **How to Run**

1. **Place Raw PhysioNet Data:**
   - Download records from [PhysioNet Apnea-ECG Database](https://physionet.org/content/apnea-ecg/1.0.0/) and place them in `data/raw/`.

2. **Run the Pipeline:**
   ```bash
   python main.py
   ```
   - This runs end-to-end: preprocesses signal, extracts features, trains and evaluates a Random Forest classifier, prints results, and opens visualization windows.

3. **Analyze the Results:**
   - The output will show:
     - Segment and label matching info
     - Model accuracy and confusion matrix
     - Which test segments were predicted as apnea (with time indices)
     - Example plot windows for both apnea and normal predictions

---

## **Usage Example**

- To **process a different record**, change the `record_name` in `main.py` (e.g., `'a02'`, `'b01'`, etc.).
- To **plot or analyze a specific window**, use the plot functions in `utils/visualize.py`.

---

## **Extensibility**

- Use `src/predict.py` to make predictions on entirely new/unlabeled data.
- Tweak the feature extractor or try advanced ML models for improved detection.
- Add clinical or demographic data for deeper studies.

---

## **Citation**

This project is built atop the [PhysioNet Apnea-ECG Database](https://physionet.org/content/apnea-ecg/1.0.0/). Please cite PhysioNet if you use the data or this pipeline for published work.

---

## **Contact**

For issues, requests, or scientific collaboration, please reach out at [your-email@example.com] or submit an issue via GitHub.
