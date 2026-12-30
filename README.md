# AI-Based ECG Arrhythmia Detection

A biomedical Digital Signal Processing (DSP) and Machine Learning pipeline built in Python to denoise ECG signals and classify cardiac heartbeats into 5 rhythm categories using the **MIT-BIH Arrhythmia Dataset**.

## Project Overview
* **Signal Processing (DSP):** Synthetic ECG generation and denoising using a **Butterworth Bandpass Filter (0.5 Hz – 40 Hz)** with zero-phase filtering (`scipy.signal.filtfilt`) to remove baseline wander and high-frequency powerline noise.
* **Dataset:** [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)
  * **Training set:** 87,554 heartbeats
  * **Test set:** 21,892 heartbeats
* **Classes (5):**
  * `0` — Normal (`N`)
  * `1` — Supraventricular (`S`)
  * `2` — Ventricular (`V`)
  * `3` — Fusion (`F`)
  * `4` — Unknown (`Q`)
* **Model:** Random Forest Classifier (`scikit-learn`, `n_estimators=100`) trained on a stratified subset of 20,000 samples.

## Results (Real MIT-BIH Test Set)
* **Overall Accuracy:** **96.64%** (on 21,892 unseen test heartbeats)
* **Per-Class Performance:**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Normal (`N`) | 0.96 | 1.00 | 0.98 | 18,118 |
| Supraventricular (`S`) | 0.98 | 0.54 | 0.70 | 556 |
| Ventricular (`V`) | 0.97 | 0.83 | 0.90 | 1,448 |
| Fusion (`F`) | 0.83 | 0.52 | 0.64 | 162 |
| Unknown (`Q`) | 0.99 | 0.92 | 0.95 | 1,608 |

## Tech Stack
* **Language:** Python 3
* **Libraries:** `NumPy`, `Pandas`, `SciPy`, `Matplotlib`, `Scikit-learn`, `kagglehub`
* **Environment:** Google Colab

## How to Run
1. Open `AI_ECG_DETECTION.ipynb` in **Google Colab**.
2. Run all cells — the notebook automatically fetches the MIT-BIH dataset via `kagglehub`, plots sample ECG waveforms, trains the Random Forest model, and prints the accuracy, confusion matrix, and classification report.

## Future Improvements
* Address class imbalance (`S` and `F` classes) using SMOTE / oversampling.
* Upgrade to a **1D-CNN Deep Learning** model for higher recall on minority classes.
* Interface with real-time hardware using an **AD8232 ECG sensor + ESP32**.
