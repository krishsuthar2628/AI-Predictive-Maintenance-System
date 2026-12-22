# AI Predictive Maintenance System

An end-to-end Machine Learning web application that predicts whether an industrial machine is likely to experience failure based on real-time operating sensor parameters. Built with **Python**, **Scikit-learn**, **Streamlit**, and **Plotly**, trained on the official **UCI AI4I 2020 Predictive Maintenance Dataset**.

---

## Project Overview

Unplanned industrial machine downtime leads to high maintenance costs, production delays, and safety hazards. Rather than waiting for a breakdown or replacing healthy parts too early, **predictive maintenance** analyzes live operating sensor values to flag potential failures early.

### Problem Statement
Given a machine's quality variant and five operating sensor readings, classify whether the machine is likely to experience a failure (`1`) or continue normal operation (`0`), while properly handling severe class imbalance (only **3.39%** failures in the dataset) and strictly avoiding target leakage.

### Objectives
- Load, explore, and validate the official **UCI AI4I 2020** dataset.
- Prevent data and target leakage by excluding identifiers and failure-mode indicators.
- Build leak-free Scikit-learn `ColumnTransformer` + `Pipeline` workflows.
- Train and compare **Logistic Regression**, **Decision Tree**, and **Random Forest** classifiers using `class_weight="balanced"`.
- Evaluate models using Accuracy, Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC (selecting the final model by **failure-class F1-score**, not accuracy alone).
- Serve genuine predictions and probability estimates through a modern dark-theme **Streamlit** dashboard.

---

## Dataset Information

- **Source:** [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Records:** `10,000` rows × `14` columns
- **Data Quality:** `0` missing values, `0` duplicate rows
- **Target Column:** `Machine failure`
  - `0` (No Failure): **9,661** records (**96.61%**)
  - `1` (Failure): **339** records (**3.39%**)

### Input Features Used (6)
| Feature | Type | Dataset Range | Mean |
| :--- | :--- | :--- | ---: |
| `Type` | Categorical (`L`, `M`, `H`) | L: 6,000 · M: 2,997 · H: 1,003 | — |
| `Air temperature [K]` | Numeric | 295.3 – 304.5 | 300.00 |
| `Process temperature [K]` | Numeric | 305.7 – 313.8 | 310.01 |
| `Rotational speed [rpm]` | Numeric | 1,168 – 2,886 | 1,538.78 |
| `Torque [Nm]` | Numeric | 3.8 – 76.6 | 39.99 |
| `Tool wear [min]` | Numeric | 0 – 253 | 107.95 |

### Excluded Columns (7 — Leakage & Noise Prevention)
- **Identifiers:** `UDI`, `Product ID`
- **Failure-mode flags:** `TWF`, `HDF`, `PWF`, `OSF`, `RNF`  
  *(In the dataset, `TWF`, `HDF`, `PWF`, and `OSF` overlap 100% with `Machine failure = 1`. Including them would cause severe target leakage.)*

---

## System Architecture

```mermaid
flowchart LR
    A["UCI AI4I 2020 CSV<br/>(data/ai4i2020.csv)"] --> B["train_model.py<br/>Validation & 80:20 Stratified Split"]
    B --> C["ColumnTransformer + Pipeline<br/>OneHotEncoder + StandardScaler"]
    C --> D["3 Classifiers<br/>LogReg · Decision Tree · Random Forest"]
    D --> E["Evaluate & Select Best<br/>(F1 / Recall / ROC-AUC)"]
    E --> F["models/maintenance_model.joblib<br/>reports/model_metrics.json"]
    F --> G["app.py (Streamlit Dashboard)<br/>Dark Theme + Plotly Charts"]
    U["User Sensor Inputs"] --> G
    G --> H["Prediction + Probability Estimates"]
```

---

## Project Structure

```text
internai/
├── app.py                        # Streamlit web application
├── train_model.py                # EDA, training, evaluation, and model export
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Excludes .venv, cache, temp archives
├── .streamlit/
│   └── config.toml               # Dark industrial blue Streamlit theme
├── data/
│   └── ai4i2020.csv              # Official UCI AI4I 2020 dataset
├── models/
│   └── maintenance_model.joblib  # Saved preprocessing + Random Forest pipeline
├── reports/
│   └── model_metrics.json        # Actual evaluation metrics & ROC data
└── screenshots/                  # Actual application screenshots
```

---

## Technologies Used

- **Language:** Python 3.13
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Web Interface:** Streamlit
- **Visualizations:** Plotly, Matplotlib, Seaborn
- **Report Generation:** fpdf2

---

## Machine Learning Methodology

- **Train / Test Split:** Stratified **80:20** (`8,000` train with `271` failures / `2,000` test with `68` failures), `random_state=42`.
- **Preprocessing Pipeline (`ColumnTransformer`):**
  - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `Type`.
  - `StandardScaler()` on the 5 numeric sensor features (essential for Logistic Regression; harmless for tree models).
- **Class Imbalance Handling:** `class_weight="balanced"` on all three algorithms.
- **Models Compared:**
  1. Logistic Regression (`max_iter=1000`, `class_weight="balanced"`)
  2. Decision Tree Classifier (`class_weight="balanced"`)
  3. Random Forest Classifier (`n_estimators=200`, `class_weight="balanced"`)
- **Selection Rule:** Highest **failure-class F1-score** on the held-out test set (tie-breakers: failure-class Recall, then ROC-AUC).

---

## Actual Model Evaluation Results

Evaluated strictly on the held-out **20% stratified test set** (`2,000` records, `68` failures) at the standard `0.50` probability threshold:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Logistic Regression | 0.8245 | 0.1418 | **0.8235** | 0.2419 | 0.9070 | `[[1593, 339], [12, 56]]` |
| Decision Tree | 0.9790 | **0.7241** | 0.6176 | 0.6667 | 0.8047 | `[[1916, 16], [26, 42]]` |
| **Random Forest (Selected)** | **0.9790** | 0.7031 | 0.6618 | **0.6818** | **0.9721** | `[[1913, 19], [23, 45]]` |

### Key Takeaways
- **Why accuracy alone is misleading:** Decision Tree and Random Forest share identical accuracy (**97.90%**), yet Random Forest catches more failures (**45 vs 42**), achieves a higher **F1-score (0.6818 vs 0.6667)**, and dramatically outperforms on **ROC-AUC (0.9721 vs 0.8047)**.
- **Precision–Recall Tradeoff:** Logistic Regression achieves the highest raw Recall (**82.35%**, catching 56/68 failures) but triggers **339 false alarms**, reducing Precision to **14.18%**.

### Random Forest Feature Importance (Gini)
1. `Torque [Nm]` — **30.59%**
2. `Rotational speed [rpm]` — **29.74%**
3. `Tool wear [min]` — **20.94%**
4. `Air temperature [K]` — **10.07%**
5. `Process temperature [K]` — **6.88%**
6. `Type_L` / `Type_M` / `Type_H` — **0.90% / 0.58% / 0.31%**

---

## Installation & Execution (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone <your-repo-url>
cd internai

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Retrain models and regenerate metrics
python train_model.py

# 5. Launch the Streamlit web app
streamlit run app.py
```

The application opens locally at `http://localhost:8501`.

---

## Dashboard Features

1. **Dashboard Overview:** Dataset totals, failure vs non-failure distribution donut chart, failure rate by Machine Type, selected model KPI cards, and leakage-prevention notes.
2. **Machine Failure Prediction:** Validated sensor input form (blocks invalid/negative/NaN inputs, warns on out-of-range values), live `.joblib` model inference, Failure / No Failure status card, visual risk meter, probability breakdown chart, and statistical estimate disclaimer.
3. **Model Performance:** Full comparison table, grouped metric bar chart, selectable Confusion Matrix heatmap (`TP/TN/FP/FN`), ROC curve overlay, and feature importance visualization.

## Application Screenshots

### Dashboard Overview
![Dashboard Overview](screenshots/01_dashboard_overview.png)

### Machine Failure Prediction (Real Held-Out Test Failure Record)
![Machine Failure Prediction](screenshots/02_prediction_failure.png)

### Model Performance Comparison
![Model Comparison](screenshots/03_model_comparison.png)

### Confusion Matrix & ROC Curve
![Confusion Matrix and ROC Curve](screenshots/04_confusion_and_roc.png)

### Feature Importance (Random Forest)
![Feature Importance](screenshots/05_feature_importance.png)

---

## Limitations

- **Synthetic benchmark dataset:** AI4I 2020 simulates industrial milling data; real factory equipment has additional sensors (vibration, acoustics, oil temperature) and operating drifts.
- **No failure-mode classification:** Because `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are excluded to prevent leakage, the system predicts binary failure risk rather than root cause.
- **Static baseline threshold:** Uses the default `0.50` decision threshold without cost-weighted tuning or hyperparameter search.
- **Probability disclaimer:** Model probabilities are statistical estimates from historical training data and must **not** be treated as guaranteed real-world failure probabilities.

---

## Future Scope

- Perform stratified cross-validated hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and evaluate gradient boosting models (XGBoost, LightGBM).
- Add an interactive decision-threshold slider with a Precision–Recall curve so maintenance engineers can trade false alarms against missed failures.
- Integrate real-time streaming sensor ingestion (MQTT / CSV batch upload).
- Add explainability per prediction using SHAP values so engineers see *which* sensor pushed a specific reading toward failure.
- Deploy to Streamlit Community Cloud or Docker for remote demonstration.
