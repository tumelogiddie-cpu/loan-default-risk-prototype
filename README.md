# Loan Default Risk Decision-Support Prototype

Non-production decision-support prototype for loan default risk triage using a `joblib`-serialized scikit-learn `Pipeline` (`class_weight="balanced"` Logistic Regression). Automated declines are not performed.

## Runtime & Environment
- **Python:** `3.13.18`
- **scikit-learn:** `1.6.1`
- **Dependencies:** `requirements.txt`
- **Live Streamlit App:** `https://<your-subdomain>.streamlit.app` *(update after deploying)*
- **BI Report:** `report/loan_default_bi_report.pdf`
- **Training Notebook:** `loan_default_analysis.ipynb`

## Preprocessing & Privacy
- `pipeline_defs.py` defines `LoanFeatureEngineer` and `TrainOnlyCityFreqEncoder` so preprocessing stays aligned between training and inference.
- Inference is stateless; no raw banking records or PII are stored or logged.
- Raw CSV datasets are excluded via `.gitignore`.

## Plausible Test Examples
1. **Lower-friction profile:** Income `8,500,000`, Age `42`, Experience `16`, `CURRENT_JOB_YRS` `9`, `CURRENT_HOUSE_YRS` `14`, `married`, `owned`, `yes` car, `Engineer`, `Bengaluru`, `Karnataka`.
2. **Higher-friction profile:** Income `900,000`, Age `24`, Experience `2`, `CURRENT_JOB_YRS` `1`, `CURRENT_HOUSE_YRS` `1`, `single`, `rented`, `no` car, `Clerk`, `Mumbai`, `Maharashtra`.
