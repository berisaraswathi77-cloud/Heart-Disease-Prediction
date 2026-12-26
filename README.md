# Heart Disease Risk Prediction Web Application

An end-to-end **Machine Learning & Full-Stack Web Application** built with **Python, Flask, HTML5, CSS3, Pandas, NumPy, Scikit-learn, and Joblib**. It trains and compares classification models on the real **Kaggle Heart Failure Prediction Dataset (`heart.csv`)**, saves the best preprocessing + model pipeline using Joblib, and serves a clean, responsive medical prediction dashboard.

> **Disclaimer:** This project produces **educational machine learning estimates** only. It is **not** a medical diagnosis tool or a substitute for advice from a qualified healthcare professional.

---

## Project Structure

```text
heart/
├── app.py                              # Flask backend (routes, validation, Joblib loading, inference)
├── train_model.py                      # Dataset inspection, preprocessing, training, evaluation & saving
├── requirements.txt                    # Python dependencies
├── README.md                           # Documentation & Windows setup commands
├── dataset/
│   └── heart.csv                       # Kaggle Heart Failure Prediction Dataset (918 rows, 12 cols)
├── model/                              # Created automatically by train_model.py
│   ├── heart_disease_pipeline.joblib   # Saved best preprocessing + classification pipeline
│   └── model_metrics.json              # Actual test metrics, CV scores, confusion matrix & feature drivers
├── static/
│   └── style.css                       # Clean white medical dashboard UI (blue & teal accents)
└── templates/
    ├── index.html                      # Homepage, hero section, patient form, model performance & disclaimer
    └── result.html                     # Results dashboard with risk gauge, patient summary & metrics
```

---

## Dataset Overview (`dataset/heart.csv`)

- **Rows:** 918 patient records  
- **Columns:** 12 (11 input features + 1 binary target `HeartDisease`)  
- **Target balance:**
  - `0` (No Heart Disease): 410 records (44.7%)
  - `1` (Heart Disease): 508 records (55.3%)
- **Duplicates:** 0 | **Explicit NaN values:** 0  
- **Data quality handling (discovered during inspection):**
  - `RestingBP == 0` (1 record) — physiologically impossible; treated as missing and **median-imputed using training data only** inside the Scikit-learn pipeline.
  - `Cholesterol == 0` (172 records) — missing values encoded as `0` in the source cohorts; treated as missing and **median-imputed using training data only** inside the pipeline to prevent data leakage.
  - `Oldpeak < 0` (13 records) — retained as valid ST elevation readings.

---

## Input Features

| Feature | Type | Description / Allowed Values |
|---|---|---|
| `Age` | Numeric (int) | Age in years (18–120) |
| `Sex` | Categorical | `M` (Male), `F` (Female) |
| `ChestPainType` | Categorical | `ATA` (Atypical Angina), `NAP` (Non-Anginal Pain), `ASY` (Asymptomatic), `TA` (Typical Angina) |
| `RestingBP` | Numeric (int) | Resting blood pressure in mm Hg (50–250) |
| `Cholesterol` | Numeric (int) | Serum cholesterol in mg/dL (50–650) |
| `FastingBS` | Binary | `0` (≤ 120 mg/dL), `1` (> 120 mg/dL) |
| `RestingECG` | Categorical | `Normal`, `ST` (ST-T Wave Abnormality), `LVH` (Left Ventricular Hypertrophy) |
| `MaxHR` | Numeric (int) | Maximum heart rate achieved in bpm (50–230) |
| `ExerciseAngina` | Categorical | `N` (No), `Y` (Yes) |
| `Oldpeak` | Numeric (float) | ST depression induced by exercise (-3.0 to 7.0) |
| `ST_Slope` | Categorical | `Up` (Upsloping), `Flat`, `Down` (Downsloping) |

---

## Model Training & Evaluation Results

`train_model.py` uses an **80/20 stratified train/test split** (`734` train, `184` test, `random_state=42`) and compares:

1. **Logistic Regression** (`C=1.0`, `max_iter=1000`, `solver="lbfgs"`)
2. **Random Forest Classifier** (`n_estimators=300`, `max_depth=10`, `min_samples_split=5`, `min_samples_leaf=2`)

Both models share a leak-free `ColumnTransformer` (`SimpleImputer` → `StandardScaler` for numeric columns, `SimpleImputer` → `OneHotEncoder(handle_unknown="ignore")` for categorical columns).

Actual evaluation on the held-out test set (184 samples):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | 5-Fold CV F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression** *(Selected)* | **88.59%** | **88.57%** | 91.18% | **89.86%** | 93.29% | 86.33% ± 2.26% |
| Random Forest | 88.04% | 87.04% | **92.16%** | 89.52% | **93.32%** | **86.94% ± 2.58%** |

**Selected Model:** `Logistic Regression` (highest test F1-Score: **89.86%**, balancing precision and recall for disease screening).  
**Test Confusion Matrix:** `TN = 70`, `FP = 12`, `FN = 9`, `TP = 93`

All displayed metrics in the web app are read dynamically from `model/model_metrics.json`—nothing is hardcoded.

---

## Exact Windows Setup & Execution Commands

Open **PowerShell** (or Command Prompt) inside the project folder:

```powershell
cd "c:\Users\beris\OneDrive\Desktop\heart"
```

### 1. (Recommended) Create & activate a virtual environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, use `.\venv\Scripts\activate.bat` in Command Prompt, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)*

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Train, evaluate, and save the ML pipeline

```powershell
python train_model.py
```

This creates:
- `model/heart_disease_pipeline.joblib`
- `model/model_metrics.json`

### 4. Run the Flask web application

```powershell
python app.py
```

Then open your browser and visit:

```text
http://127.0.0.1:5055
```

Press `Ctrl + C` in the terminal to stop the server.

---

## Key Engineering Highlights

- **Zero training at startup:** `app.py` loads the saved Joblib pipeline once when starting.
- **No data leakage:** Imputation, scaling, and encoding live inside a single Scikit-learn `Pipeline` fitted strictly on the training split.
- **Full validation & error handling:** All 11 fields are validated on both client and server sides, preserving entered values with clear per-field messages if anything is out of range or missing.
- **Responsive, offline-ready UI:** Clean white medical dashboard with blue/teal accents, inline SVG icons, animated ECG hero card, radial probability gauge, confusion matrix heatmap, print-friendly summary view, and zero external CDN or API dependencies.
