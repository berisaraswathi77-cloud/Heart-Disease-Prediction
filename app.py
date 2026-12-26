"""
Heart Disease Risk Prediction - Flask Web Application
------------------------------------------------------
Loads the pre-trained Scikit-learn pipeline saved by train_model.py (using Joblib)
and serves a clean, responsive medical prediction dashboard.

Note: Training does NOT run when this application starts. Always run
`python train_model.py` first if the model files are missing or updated.

Usage:
    python app.py
"""

import json
import math
from pathlib import Path

from flask import Flask, redirect, render_template, request, url_for
import joblib
import pandas as pd

# ---------------------------------------------------------------------------
# App Configuration & File Paths
# ---------------------------------------------------------------------------
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "heart_disease_pipeline.joblib"
METRICS_PATH = BASE_DIR / "model" / "model_metrics.json"

MODEL_FEATURES = [
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
]

# Allowed options & human-readable labels for categorical/binary inputs
FIELD_OPTIONS = {
    "Sex": [
        ("M", "Male"),
        ("F", "Female"),
    ],
    "ChestPainType": [
        ("ATA", "Atypical Angina (ATA)"),
        ("NAP", "Non-Anginal Pain (NAP)"),
        ("ASY", "Asymptomatic (ASY)"),
        ("TA", "Typical Angina (TA)"),
    ],
    "FastingBS": [
        ("0", "No — ≤ 120 mg/dL"),
        ("1", "Yes — > 120 mg/dL"),
    ],
    "RestingECG": [
        ("Normal", "Normal"),
        ("ST", "ST-T Wave Abnormality (ST)"),
        ("LVH", "Left Ventricular Hypertrophy (LVH)"),
    ],
    "ExerciseAngina": [
        ("N", "No"),
        ("Y", "Yes"),
    ],
    "ST_Slope": [
        ("Up", "Upsloping (Up)"),
        ("Flat", "Flat (Flat)"),
        ("Down", "Downsloping (Down)"),
    ],
}

# Lookups for turning raw codes back into readable labels on the result page
LABEL_MAPS = {
    field: {value: label for value, label in options}
    for field, options in FIELD_OPTIONS.items()
}

# Validation rules for numerical fields
NUMERIC_RULES = {
    "Age": {
        "label": "Age",
        "type": int,
        "min": 18,
        "max": 120,
        "unit": "years",
    },
    "RestingBP": {
        "label": "Resting Blood Pressure",
        "type": int,
        "min": 50,
        "max": 250,
        "unit": "mm Hg",
    },
    "Cholesterol": {
        "label": "Cholesterol",
        "type": int,
        "min": 50,
        "max": 650,
        "unit": "mg/dL",
    },
    "MaxHR": {
        "label": "Maximum Heart Rate",
        "type": int,
        "min": 50,
        "max": 230,
        "unit": "bpm",
    },
    "Oldpeak": {
        "label": "Oldpeak (ST Depression)",
        "type": float,
        "min": -3.0,
        "max": 7.0,
        "unit": "mm",
    },
}

# Human-readable labels for feature drivers chart
FEATURE_DISPLAY_NAMES = {
    "ST_Slope_Up": "ST Slope: Upsloping",
    "ST_Slope_Flat": "ST Slope: Flat",
    "ST_Slope_Down": "ST Slope: Downsloping",
    "ChestPainType_ASY": "Chest Pain: Asymptomatic",
    "ChestPainType_ATA": "Chest Pain: Atypical Angina",
    "ChestPainType_NAP": "Chest Pain: Non-Anginal",
    "ChestPainType_TA": "Chest Pain: Typical Angina",
    "ExerciseAngina_Y": "Exercise Angina: Yes",
    "ExerciseAngina_N": "Exercise Angina: No",
    "Sex_M": "Sex: Male",
    "Sex_F": "Sex: Female",
    "RestingECG_Normal": "Resting ECG: Normal",
    "RestingECG_ST": "Resting ECG: ST-T Abnormality",
    "RestingECG_LVH": "Resting ECG: LVH",
    "Oldpeak": "Oldpeak (ST Depression)",
    "MaxHR": "Max Heart Rate",
    "Cholesterol": "Serum Cholesterol",
    "RestingBP": "Resting Blood Pressure",
    "FastingBS": "Fasting Blood Sugar",
    "Age": "Age",
}


# ---------------------------------------------------------------------------
# Load Trained Pipeline & Real Metrics Once at Startup
# ---------------------------------------------------------------------------
def load_artifacts():
    """Load the saved Joblib pipeline and evaluation metrics JSON."""
    if not MODEL_PATH.exists():
        return (
            None,
            None,
            "Trained model file not found. Please run 'python train_model.py' "
            "first to train and save the machine learning pipeline.",
        )

    if not METRICS_PATH.exists():
        return (
            None,
            None,
            "Model metrics file not found. Please run 'python train_model.py' "
            "to regenerate both the model and its evaluation metrics.",
        )

    try:
        loaded_model = joblib.load(MODEL_PATH)
        with METRICS_PATH.open("r", encoding="utf-8") as fp:
            loaded_metrics = json.load(fp)
        return loaded_model, loaded_metrics, None
    except Exception as exc:
        return (
            None,
            None,
            f"Unable to load the trained model artifacts: {exc}. "
            "Try rerunning 'python train_model.py'.",
        )


MODEL_PIPELINE, MODEL_METRICS, STARTUP_ERROR = load_artifacts()


def get_template_context(**overrides):
    """Shared context passed into templates so performance metrics stay real."""
    ctx = {
        "metrics": MODEL_METRICS,
        "field_options": FIELD_OPTIONS,
        "feature_display_names": FEATURE_DISPLAY_NAMES,
        "form_data": {},
        "field_errors": {},
        "global_error": STARTUP_ERROR,
    }
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Input Validation & Clinical Summary Helpers
# ---------------------------------------------------------------------------
def validate_patient_input(raw_form) -> tuple[dict, dict, dict]:
    """
    Validate all 11 patient fields on the server side.

    Returns:
        parsed_values: Cleaned dict ready for pandas DataFrame creation.
        field_errors: Mapping of field_name -> user-friendly error string.
        raw_values: Trimmed strings to preserve user entries when re-rendering the form.
    """
    parsed_values = {}
    field_errors = {}
    raw_values = {}

    # 1. Validate numerical fields
    for field, rule in NUMERIC_RULES.items():
        raw_val = (raw_form.get(field) or "").strip()
        raw_values[field] = raw_val

        if raw_val == "":
            field_errors[field] = f"{rule['label']} is required."
            continue

        try:
            num_val = float(raw_val)
            if not math.isfinite(num_val):
                raise ValueError("Non-finite number")

            if rule["type"] is int:
                if not num_val.is_integer():
                    field_errors[field] = f"{rule['label']} must be a whole number."
                    continue
                converted = int(num_val)
            else:
                converted = round(num_val, 2)
        except ValueError:
            field_errors[field] = f"Please enter a valid number for {rule['label']}."
            continue

        if converted < rule["min"] or converted > rule["max"]:
            field_errors[field] = (
                f"{rule['label']} must be between {rule['min']} and "
                f"{rule['max']} {rule['unit']}."
            )
            continue

        parsed_values[field] = converted

    # 2. Validate categorical & binary select fields
    for field, options in FIELD_OPTIONS.items():
        raw_val = (raw_form.get(field) or "").strip()
        raw_values[field] = raw_val
        allowed_values = {opt_value for opt_value, _ in options}

        if raw_val == "":
            field_errors[field] = "Please select an option."
            continue

        if raw_val not in allowed_values:
            field_errors[field] = "Selected value is invalid. Please choose from the list."
            continue

        # FastingBS is stored as integer 0 or 1 in heart.csv
        parsed_values[field] = int(raw_val) if field == "FastingBS" else raw_val

    return parsed_values, field_errors, raw_values


def build_patient_summary(parsed: dict) -> list[dict]:
    """Format validated patient inputs with readable labels, units, and quick context."""
    bp = parsed["RestingBP"]
    if bp < 120:
        bp_note = "Normal range (< 120)"
    elif bp < 130:
        bp_note = "Elevated (120–129)"
    elif bp < 140:
        bp_note = "Stage 1 range (130–139)"
    else:
        bp_note = "High range (≥ 140)"

    chol = parsed["Cholesterol"]
    if chol < 200:
        chol_note = "Desirable (< 200)"
    elif chol < 240:
        chol_note = "Borderline high (200–239)"
    else:
        chol_note = "High (≥ 240)"

    oldpeak = parsed["Oldpeak"]
    if oldpeak < 0:
        oldpeak_note = "ST elevation (< 0)"
    elif oldpeak <= 1.0:
        oldpeak_note = "Mild or normal (≤ 1.0)"
    elif oldpeak <= 2.0:
        oldpeak_note = "Moderate depression"
    else:
        oldpeak_note = "Marked depression (> 2.0)"

    return [
        {"label": "Age", "value": f"{parsed['Age']}", "unit": "years", "note": "Patient age"},
        {
            "label": "Sex",
            "value": LABEL_MAPS["Sex"][parsed["Sex"]],
            "unit": "",
            "note": "Biological sex",
        },
        {
            "label": "Chest Pain Type",
            "value": LABEL_MAPS["ChestPainType"][parsed["ChestPainType"]],
            "unit": "",
            "note": "Reported symptom category",
        },
        {
            "label": "Resting Blood Pressure",
            "value": f"{bp}",
            "unit": "mm Hg",
            "note": bp_note,
        },
        {
            "label": "Cholesterol",
            "value": f"{chol}",
            "unit": "mg/dL",
            "note": chol_note,
        },
        {
            "label": "Fasting Blood Sugar",
            "value": LABEL_MAPS["FastingBS"][str(parsed["FastingBS"])],
            "unit": "",
            "note": "Fasting glucose threshold",
        },
        {
            "label": "Resting ECG",
            "value": LABEL_MAPS["RestingECG"][parsed["RestingECG"]],
            "unit": "",
            "note": "Resting electrocardiogram",
        },
        {
            "label": "Max Heart Rate",
            "value": f"{parsed['MaxHR']}",
            "unit": "bpm",
            "note": "Peak rate achieved",
        },
        {
            "label": "Exercise-Induced Angina",
            "value": LABEL_MAPS["ExerciseAngina"][parsed["ExerciseAngina"]],
            "unit": "",
            "note": "Pain during exercise",
        },
        {
            "label": "Oldpeak",
            "value": f"{oldpeak:.1f}",
            "unit": "mm",
            "note": oldpeak_note,
        },
        {
            "label": "ST Slope",
            "value": LABEL_MAPS["ST_Slope"][parsed["ST_Slope"]],
            "unit": "",
            "note": "Peak exercise ST segment",
        },
    ]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Render the homepage with hero section, assessment form, and model metrics."""
    return render_template("index.html", **get_template_context())


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Validate form inputs, run the saved ML pipeline, and display results."""
    if request.method == "GET":
        return redirect(url_for("index") + "#prediction-form")

    # Reload check in case model was trained after server startup
    global MODEL_PIPELINE, MODEL_METRICS, STARTUP_ERROR
    if MODEL_PIPELINE is None or MODEL_METRICS is None:
        MODEL_PIPELINE, MODEL_METRICS, STARTUP_ERROR = load_artifacts()
        if MODEL_PIPELINE is None or MODEL_METRICS is None:
            return (
                render_template(
                    "index.html",
                    **get_template_context(
                        form_data=request.form.to_dict(),
                        global_error=STARTUP_ERROR,
                        scroll_to_form=True,
                    ),
                ),
                503,
            )

    parsed_values, field_errors, raw_values = validate_patient_input(request.form)
    if field_errors:
        return (
            render_template(
                "index.html",
                **get_template_context(
                    form_data=raw_values,
                    field_errors=field_errors,
                    global_error="Please correct the highlighted fields below and try again.",
                    scroll_to_form=True,
                ),
            ),
            400,
        )

    try:
        # Build single-row DataFrame matching exact training feature names & order
        input_df = pd.DataFrame([parsed_values], columns=MODEL_FEATURES)

        predicted_class = int(MODEL_PIPELINE.predict(input_df)[0])
        probabilities = MODEL_PIPELINE.predict_proba(input_df)[0]
        class_list = [int(c) for c in MODEL_PIPELINE.classes_]

        prob_no_disease = float(probabilities[class_list.index(0)]) * 100.0
        prob_heart_disease = float(probabilities[class_list.index(1)]) * 100.0
        confidence = (
            prob_heart_disease if predicted_class == 1 else prob_no_disease
        )

        # Risk tier banding for clear visual communication
        if prob_heart_disease >= 65.0:
            risk_tier = "Elevated Estimated Risk"
            risk_css = "high"
            interpretation = (
                "The patient profile shares strong patterns with positive heart disease "
                "cases in the training dataset. Consider discussing these factors with a "
                "qualified healthcare professional."
            )
        elif prob_heart_disease >= 40.0:
            risk_tier = "Moderate Estimated Risk"
            risk_css = "moderate"
            interpretation = (
                "The model sees mixed signals across the provided measurements. "
                "Because the estimated probability falls near the decision boundary, "
                "clinical evaluation is especially important for context."
            )
        else:
            risk_tier = "Low Estimated Risk"
            risk_css = "low"
            interpretation = (
                "The patient profile aligns more closely with non-disease cases in the "
                "training dataset. Maintaining regular checkups and heart-healthy habits "
                "remains important."
            )

        prediction = {
            "predicted_class": predicted_class,
            "class_title": (
                "Heart Disease Risk Detected"
                if predicted_class == 1
                else "Lower Heart Disease Risk"
            ),
            "class_badge": (
                "Class 1 — Positive Screening Estimate"
                if predicted_class == 1
                else "Class 0 — Negative Screening Estimate"
            ),
            "risk_tier": risk_tier,
            "risk_css": risk_css,
            "interpretation": interpretation,
            "prob_heart_disease": round(prob_heart_disease, 1),
            "prob_no_disease": round(prob_no_disease, 1),
            "confidence": round(confidence, 1),
            # Circle circumference for SVG radial gauge with radius r=76: 2*pi*76 ≈ 477.52
            "gauge_circumference": 477.52,
            "gauge_offset": round(477.52 * (1.0 - prob_heart_disease / 100.0), 2),
        }

        summary_items = build_patient_summary(parsed_values)

        return render_template(
            "result.html",
            **get_template_context(
                prediction=prediction,
                summary_items=summary_items,
                global_error=None,
            ),
        )
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return (
            render_template(
                "index.html",
                **get_template_context(
                    form_data=raw_values,
                    global_error=(
                        f"An unexpected error occurred while generating the prediction: {exc}"
                    ),
                    scroll_to_form=True,
                ),
            ),
            500,
        )


# ---------------------------------------------------------------------------
# Friendly HTTP Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found_error(_error):
    return (
        render_template(
            "index.html",
            **get_template_context(
                global_error="The requested page was not found. Showing the home dashboard."
            ),
        ),
        404,
    )


@app.errorhandler(405)
def method_not_allowed_error(_error):
    return (
        render_template(
            "index.html",
            **get_template_context(
                global_error="That request method is not allowed. Please submit the form below."
            ),
        ),
        405,
    )


@app.errorhandler(500)
def internal_server_error(_error):
    return (
        render_template(
            "index.html",
            **get_template_context(
                global_error="An internal server error occurred. Please try again."
            ),
        ),
        500,
    )


if __name__ == "__main__":
    # Local development server on port 5055 to avoid conflicts with default port 5000
    app.run(host="127.0.0.1", port=5055, debug=True, use_reloader=False)
