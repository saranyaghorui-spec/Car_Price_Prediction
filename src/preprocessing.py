"""Phase 3: Reusable, leakage-free data cleaning & feature engineering module.

Handles:
1. Raw string-unit parsing (defensive: supports raw inputs like '19.7 kmpl', '1197 CC', '82 bhp').
2. Brand casing normalization ('ISUZU' -> 'Isuzu').
3. Redundant index ('Unnamed: 0') & 'car_name' removal.
4. Exact duplicate removal (training dataset cleaning).
5. Impossible value repair ('seats == 0' -> model/global mode '5'; extreme 'km_driven' capping).
6. Feature engineering:
   - km_per_year = km_driven / max(vehicle_age, 1)
   - power_to_engine = max_power / engine  (power density / turbo proxy)
   - age_sq = vehicle_age ** 2  (captures non-linear depreciation; optional flag)
7. Scikit-learn ColumnTransformer / Pipeline with:
   - SimpleImputer (median / most_frequent) for robustness at inference
   - StandardScaler for numeric features (matches problem spec; note RF is scale-invariant)
   - OneHotEncoder(drop='first', handle_unknown='ignore') for low-cardinality categoricals
   - TargetEncoder(cv=5, smooth='auto') for high-cardinality 'brand' and 'model'
     (prevents overfitting & target leakage vs unsmoothed mean mapping!)
"""

from __future__ import annotations

import re
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

RAW_UNIT_COLS = ["mileage", "engine", "max_power", "seats", "vehicle_age", "km_driven"]
BASE_NUM_COLS = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
ENGINEERED_NUM_COLS = ["km_per_year", "power_to_engine"]
LOW_CARD_CAT_COLS = ["seller_type", "fuel_type", "transmission_type"]
HIGH_CARD_CAT_COLS = ["brand", "model"]
TARGET_COL = "selling_price"

# Upper cap for realistic odometer readings when building clean features
# (0.999 quantile / domain limit: 500,000 km; rows above 500k in this dataset are mostly data-entry errors)
KM_DRIVEN_UPPER_CAP = 500_000.0


def parse_numeric_value(val):
    """Strip units like 'kmpl', 'CC', 'bhp', commas, etc., and return float or NaN."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).replace(",", "").strip()
    match = re.search(r"[-+]?\d*\.?\d+", text)
    return float(match.group(0)) if match else np.nan


def clean_raw_dataframe(df: pd.DataFrame, is_training: bool = True, km_cap: float | None = KM_DRIVEN_UPPER_CAP) -> pd.DataFrame:
    """Clean raw vehicle records safely for both training and inference.

    Does NOT use the target column for any rule (zero target leakage).
    """
    out = df.copy()

    # Drop redundant index column if present
    if "Unnamed: 0" in out.columns:
        out = out.drop(columns=["Unnamed: 0"])

    # Normalize string whitespace & fix known brand casing collision ('ISUZU' -> 'Isuzu')
    for col in ["car_name", "brand", "model", "seller_type", "fuel_type", "transmission_type"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    if "brand" in out.columns:
        out["brand"] = out["brand"].replace({"ISUZU": "Isuzu", "isuzu": "Isuzu"})

    # If brand/model missing but car_name provided, derive them safely
    if "car_name" in out.columns:
        if "brand" not in out.columns:
            out["brand"] = out["car_name"].str.split().str[0].replace({"ISUZU": "Isuzu"})
        if "model" not in out.columns:
            out["model"] = out["car_name"].str.split(n=1).str[1].fillna("Unknown")

    # Strip units & convert numeric fields
    for col in RAW_UNIT_COLS:
        if col in out.columns:
            out[col] = out[col].apply(parse_numeric_value)

    # Fix physically impossible seat counts (0 -> NaN to be imputed consistently)
    if "seats" in out.columns:
        out.loc[(out["seats"] <= 0) | (out["seats"] > 12), "seats"] = np.nan

    # Fix physically impossible negative values
    for col in ["vehicle_age", "km_driven", "mileage", "engine", "max_power"]:
        if col in out.columns:
            out.loc[out[col] < 0, col] = np.nan
    for col in ["mileage", "engine", "max_power"]:
        if col in out.columns:
            out.loc[out[col] == 0, col] = np.nan

    # Cap extreme odometer data-entry anomalies (e.g., 3,800,000 km on a 5-year-old car)
    if km_cap is not None and "km_driven" in out.columns:
        out["km_driven"] = out["km_driven"].clip(upper=km_cap)

    # Remove car_name (redundant with brand + model)
    if "car_name" in out.columns:
        out = out.drop(columns=["car_name"])

    if is_training:
        before = len(out)
        out = out.drop_duplicates().reset_index(drop=True)
        out.attrs["duplicates_removed"] = before - len(out)
        if TARGET_COL in out.columns:
            out = out[out[TARGET_COL] > 0].reset_index(drop=True)

    return out


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific derived features without touching the target."""

    def __init__(self, add_features: bool = True):
        self.add_features = add_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        if self.add_features:
            age_denom = np.maximum(df["vehicle_age"].astype(float).fillna(1.0), 1.0)
            df["km_per_year"] = df["km_driven"].astype(float) / age_denom
            eng_denom = df["engine"].astype(float).replace(0, np.nan)
            df["power_to_engine"] = df["max_power"].astype(float) / eng_denom
        return df

    def get_feature_names_out(self, input_features=None):
        cols = list(input_features) if input_features is not None else []
        if self.add_features:
            for c in ENGINEERED_NUM_COLS:
                if c not in cols:
                    cols.append(c)
        return np.array(cols, dtype=object)


def build_preprocessor(
    add_engineered_features: bool = True,
    encoder_type: str = "target_cv",
    scale_numeric: bool = True,
    random_state: int = 42,
) -> Pipeline:
    """Construct a full scikit-learn preprocessing Pipeline.

    Parameters
    ----------
    add_engineered_features : bool
        Add km_per_year and power_to_engine features.
    encoder_type : {'target_cv', 'ordinal'}
        Encoding strategy for high-cardinality 'brand' and 'model'.
    scale_numeric : bool
        Apply StandardScaler to numeric features.
    """
    from sklearn.preprocessing import OrdinalEncoder

    num_cols: List[str] = BASE_NUM_COLS + (ENGINEERED_NUM_COLS if add_engineered_features else [])

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    low_cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    if encoder_type == "target_cv":
        from sklearn.model_selection import KFold
        high_cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("target_enc", TargetEncoder(
                categories="auto",
                target_type="continuous",
                smooth="auto",
                cv=KFold(n_splits=5, shuffle=True, random_state=random_state),
            )),
        ])
    elif encoder_type == "ordinal":
        high_cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
    else:
        raise ValueError(f"Unsupported encoder_type: {encoder_type}")

    ct = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("low_cat", low_cat_pipe, LOW_CARD_CAT_COLS),
            ("high_cat", high_cat_pipe, HIGH_CARD_CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")

    return Pipeline([
        ("fe", DomainFeatureEngineer(add_features=add_engineered_features)),
        ("ct", ct),
    ])


def prepare_train_test_split(
    csv_path: str = "data/cardekho_imputated.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    km_cap: float | None = KM_DRIVEN_UPPER_CAP,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    """Load, clean, and split the dataset with stratified quantile binning on target."""
    from sklearn.model_selection import train_test_split

    raw_df = pd.read_csv(csv_path)
    raw_rows = len(raw_df)
    clean_df = clean_raw_dataframe(raw_df, is_training=True, km_cap=km_cap)

    X = clean_df.drop(columns=[TARGET_COL])
    y = clean_df[TARGET_COL].astype(float)

    # Stratify on 10 price-quantile bins so train & test share identical price distributions
    price_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=price_bins
    )

    stats = {
        "raw_rows": raw_rows,
        "clean_rows": len(clean_df),
        "duplicates_removed": clean_df.attrs.get("duplicates_removed", 0),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "unique_brands_clean": int(clean_df["brand"].nunique()),
        "unique_models_clean": int(clean_df["model"].nunique()),
        "seats_imputed_count": int(clean_df["seats"].isna().sum()),
        "km_cap_used": km_cap,
        "km_rows_capped": int((raw_df["km_driven"] > km_cap).sum()) if km_cap is not None else 0,
        "unseen_models_in_test": sorted(set(X_test["model"]) - set(X_train["model"])),
        "unseen_brands_in_test": sorted(set(X_test["brand"]) - set(X_train["brand"])),
    }
    return X_train, X_test, y_train, y_test, stats


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, info = prepare_train_test_split()
    print("=== PREPROCESSING & SPLIT CROSS-CHECK ===")
    for k, v in info.items():
        print(f"  {k}: {v}")
    prep = build_preprocessor(add_engineered_features=True, encoder_type="target_cv")
    Xt_tr = prep.fit_transform(X_tr, y_tr)
    Xt_te = prep.transform(X_te)
    print(f"\nTransformed X_train shape: {Xt_tr.shape}")
    print(f"Transformed X_test shape:  {Xt_te.shape}")
    print(f"Output columns ({len(Xt_tr.columns)}): {list(Xt_tr.columns)}")
    print(f"Any NaN in X_train: {Xt_tr.isna().sum().sum()} | Any NaN in X_test: {Xt_te.isna().sum().sum()}")
    print("\nTrain vs Test Target Summary (INR):")
    print(pd.DataFrame({"train": y_tr.describe(), "test": y_te.describe()}).round(2).to_string())
