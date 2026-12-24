import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def clean_city_name(city) -> str:
    if city is None or (isinstance(city, float) and np.isnan(city)):
        return "UNKNOWN"
    text = str(city).strip().upper()
    text = re.sub(r"\[[^\]]*\]", "", text).strip()
    text = re.sub(r"\s+", "_", text)
    return text or "UNKNOWN"


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    RAW_REQUIRED_COLS = [
        "Income", "Age", "Experience", "CURRENT_JOB_YRS", "CURRENT_HOUSE_YRS",
        "Married/Single", "House_Ownership", "Car_Ownership",
        "Profession", "CITY", "STATE",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("LoanFeatureEngineer expects a pandas DataFrame.")
        missing = [c for c in self.RAW_REQUIRED_COLS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        out = X.copy()
        if "Id" in out.columns:
            out = out.drop(columns=["Id"])

        income = pd.to_numeric(out["Income"], errors="coerce")
        age = pd.to_numeric(out["Age"], errors="coerce")
        exp = pd.to_numeric(out["Experience"], errors="coerce").clip(lower=0)
        job_yrs = pd.to_numeric(out["CURRENT_JOB_YRS"], errors="coerce").clip(lower=0)
        house_yrs = pd.to_numeric(out["CURRENT_HOUSE_YRS"], errors="coerce").clip(lower=0)

        out["Income"] = income
        out["Age"] = age
        out["Experience"] = exp
        out["CURRENT_JOB_YRS"] = job_yrs
        out["CURRENT_HOUSE_YRS"] = house_yrs
        out["CITY_CLEAN"] = out["CITY"].map(clean_city_name)
        out["job_to_exp_ratio"] = job_yrs / (exp + 1.0)
        out["income_per_exp_year"] = income / (exp + 1.0)
        return out

    def get_feature_names_out(self, input_features=None):
        cols = self.RAW_REQUIRED_COLS + ["CITY_CLEAN", "job_to_exp_ratio", "income_per_exp_year"]
        return np.array(cols, dtype=object)


class TrainOnlyCityFreqEncoder(BaseEstimator, TransformerMixin):
    @staticmethod
    def _to_1d_series(X) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, 0].astype(str)
        arr = np.asarray(X)
        if arr.ndim == 2:
            arr = arr[:, 0]
        return pd.Series(arr).astype(str)

    def fit(self, X, y=None):
        s = self._to_1d_series(X)
        self.freq_map_ = s.value_counts(normalize=True)
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        check_is_fitted(self, "freq_map_")
        s = self._to_1d_series(X)
        mapped = s.map(self.freq_map_).fillna(0.0).to_numpy(dtype=float)
        return mapped.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "freq_map_")
        if input_features is None or len(input_features) == 0:
            return np.array(["city_clean_freq"], dtype=object)
        return np.array([f"{input_features[0]}_freq"], dtype=object)
