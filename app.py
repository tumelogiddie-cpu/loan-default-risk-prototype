from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator, TransformerMixin


# Must exist on the entry module before joblib.load() runs
class EnsureDataFrame(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X, columns=self.columns)


import pipeline_defs  # noqa: F401, E402
from pipeline_defs import LoanFeatureEngineer, TrainOnlyCityFreqEncoder  # noqa: F401, E402

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "model" / "loan_pipeline.joblib"
if not ARTIFACT_PATH.exists():
    ARTIFACT_PATH = BASE_DIR / "loan_pipeline.joblib"

st.set_page_config(page_title="Loan Default Risk Decision-Support Prototype", layout="wide")
st.title("Loan Default Risk Decision-Support Prototype")
st.caption(
    "Decision-support triage prototype backed by a saved scikit-learn Pipeline. "
    "Not a production credit-decisioning system; no applicant PII is stored or logged."
)


@st.cache_resource
def load_pipeline(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at '{path}'.")
    return joblib.load(path)


try:
    pipeline = load_pipeline(ARTIFACT_PATH)
except Exception as exc:
    st.error(f"Unable to load pipeline artifact ({type(exc).__name__}): {exc}")
    st.stop()
def validate_inputs(payload: dict) -> list[str]:
    errors = []
    if not np.isfinite(payload["Income"]) or payload["Income"] <= 0 or payload["Income"] > 1e8:
        errors.append("Income must be greater than 0 and at most 100,000,000.")
    if not (18 <= payload["Age"] <= 100):
        errors.append("Age must be between 18 and 100.")
    if not (0 <= payload["Experience"] <= 60):
        errors.append("Experience must be between 0 and 60 years.")
    if not (0 <= payload["CURRENT_JOB_YRS"] <= 50):
        errors.append("CURRENT_JOB_YRS must be between 0 and 50.")
    if not (0 <= payload["CURRENT_HOUSE_YRS"] <= 80):
        errors.append("CURRENT_HOUSE_YRS must be between 0 and 80.")
    if payload["Experience"] > payload["Age"] - 14:
        errors.append("Experience cannot exceed Age minus 14 years.")
    if payload["CURRENT_JOB_YRS"] > payload["Experience"] + 1:
        errors.append("CURRENT_JOB_YRS cannot exceed Experience by more than 1 year.")
    if payload["CURRENT_HOUSE_YRS"] > payload["Age"]:
        errors.append("CURRENT_HOUSE_YRS cannot exceed Age.")
    for field in ("Married/Single", "House_Ownership", "Car_Ownership", "Profession", "CITY", "STATE"):
        if not str(payload[field]).strip():
            errors.append(f"{field} cannot be blank.")
    return errors


def classify_risk(prob: float) -> tuple[str, str]:
    if prob < 0.35:
        return (
            "Low Risk (Routine Triage)",
            "Below the balanced 0.50 reference cutoff; proceed with standard verification.",
        )
    if prob < 0.60:
        return (
            "Moderate Risk (Manual Review)",
            "Near the balanced decision threshold; verify income, tenure, and housing stability.",
        )
    return (
        "Elevated Risk (Enhanced Due Diligence)",
        "Above the balanced baseline; escalate for human underwriter review without auto-decline.",
    )


PRESETS = {
    "Custom": None,
    "Example 1 - Lower Risk": {
        "Income": 8_500_000.0, "Age": 42, "Experience": 16, "CURRENT_JOB_YRS": 9, "CURRENT_HOUSE_YRS": 14,
        "Married/Single": "married", "House_Ownership": "owned", "Car_Ownership": "yes",
        "Profession": "Engineer", "CITY": "Bengaluru", "STATE": "Karnataka",
    },
    "Example 2 - Higher Friction": {
        "Income": 900_000.0, "Age": 24, "Experience": 2, "CURRENT_JOB_YRS": 1, "CURRENT_HOUSE_YRS": 1,
        "Married/Single": "single", "House_Ownership": "rented", "Car_Ownership": "no",
        "Profession": "Clerk", "CITY": "Mumbai", "STATE": "Maharashtra",
    },
}

preset = st.selectbox("Sample test profile", list(PRESETS.keys()))
defaults = PRESETS[preset] or PRESETS["Example 1 - Lower Risk"]

with st.form("loan_risk_form"):
    c1, c2 = st.columns(2)
    with c1:
        income = st.number_input("Income", min_value=0.0, max_value=1e8, value=float(defaults["Income"]), step=50_000.0)
        age = st.slider("Age", 18, 100, int(defaults["Age"]))
        experience = st.slider("Experience (Years)", 0, 60, int(defaults["Experience"]))
        job_yrs = st.slider("CURRENT_JOB_YRS", 0, 50, int(defaults["CURRENT_JOB_YRS"]))
        house_yrs = st.slider("CURRENT_HOUSE_YRS", 0, 80, int(defaults["CURRENT_HOUSE_YRS"]))
    with c2:
        m_opts = ["single", "married"]
        h_opts = ["rented", "owned", "norent_noown"]
        c_opts = ["no", "yes"]
        married = st.selectbox("Married/Single", m_opts, index=m_opts.index(defaults["Married/Single"]))
        house_own = st.selectbox("House_Ownership", h_opts, index=h_opts.index(defaults["House_Ownership"]))
        car_own = st.selectbox("Car_Ownership", c_opts, index=c_opts.index(defaults["Car_Ownership"]))
        profession = st.text_input("Profession", value=defaults["Profession"])
        city = st.text_input("CITY", value=defaults["CITY"])
        state = st.text_input("STATE", value=defaults["STATE"])
    submitted = st.form_submit_button("Predict Risk", type="primary")

if submitted:
    payload = {
        "Income": float(income),
        "Age": int(age),
        "Experience": int(experience),
        "CURRENT_JOB_YRS": int(job_yrs),
        "CURRENT_HOUSE_YRS": int(house_yrs),
        "Married/Single": married,
        "House_Ownership": house_own,
        "Car_Ownership": car_own,
        "Profession": profession.strip(),
        "CITY": city.strip(),
        "STATE": state.strip(),
    }
    errors = validate_inputs(payload)
    if errors:
        st.warning("Fix these inputs:\n- " + "\n- ".join(errors))
    else:
        try:
            raw_df = pd.DataFrame([payload])
            # Match notebook preprocessing if the saved artifact expects engineered columns
            step_names = [n.lower() for n in getattr(pipeline, "named_steps", {})]
            needs_bridge = not any("feat" in n or "eng" in n for n in step_names)
            model_input = LoanFeatureEngineer().transform(raw_df) if needs_bridge else raw_df
            proba = pipeline.predict_proba(model_input)
            if proba.ndim != 2 or proba.shape[1] < 2 or not np.isfinite(proba[0, 1]):
                raise RuntimeError("Unexpected probability output.")
            prob = float(proba[0, 1])
            label, note = classify_risk(prob)
            m1, m2 = st.columns(2)
            m1.metric("Estimated Default Probability", f"{prob * 100:.2f}%")
            m2.metric("Explanatory Risk Category", label)
            st.info(note)
        except Exception as exc:
            st.error(f"Prediction failed ({type(exc).__name__}): {exc}")
