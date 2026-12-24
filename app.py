"""Interactive Streamlit Web App for Used Car Price Prediction.

Uses the trained scikit-learn Random Forest Regressor pipeline
(models/car_price_pipeline.joblib) with full support for:
- Single car valuation with cascading Brand -> Model auto-filled specs
- 10th-90th percentile price range computed across all 300 trees
- Depreciation curve (0-15 yrs) & comparable dataset listings
- Batch CSV prediction with downloadable scored results
- Full model performance, ablation, explainability, and EDA dashboard

Works from ANY terminal directory because all paths resolve relative to app.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import clean_raw_dataframe  # noqa: E402

DATA_PATH = BASE_DIR / "data" / "cardekho_imputated.csv"
PRIMARY_MODEL_PATH = BASE_DIR / "models" / "car_price_pipeline.joblib"
ALT_MODEL_PATH = BASE_DIR / "models" / "car_price_pipeline_alt.joblib"
FIG_DIR = BASE_DIR / "outputs" / "figures"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)


def format_inr(amount: float) -> str:
    """Format a number in Indian numbering style (e.g., ₹5,27,037)."""
    n = int(round(max(amount, 0)))
    s = str(n)
    if len(s) <= 3:
        return f"₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return f"₹{','.join(groups)},{last3}"


def format_lakhs(amount: float) -> str:
    """Format INR as Lakhs or Crores."""
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    return f"₹{amount / 1e5:.2f} L"


@st.cache_resource(show_spinner="Loading Random Forest model pipeline...")
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df["brand"] = df["brand"].astype(str).str.strip().replace({"ISUZU": "Isuzu", "isuzu": "Isuzu"})
    df["model"] = df["model"].astype(str).str.strip()
    df["seller_type"] = df["seller_type"].astype(str).str.strip()
    df["fuel_type"] = df["fuel_type"].astype(str).str.strip()
    df["transmission_type"] = df["transmission_type"].astype(str).str.strip()
    return df


@st.cache_data(show_spinner=False)
def load_reports() -> dict:
    reports = {}
    for key, filename in [
        ("eda", "eda_summary.json"),
        ("training", "training_report.json"),
        ("explain", "explainability_report.json"),
        ("samples", "sample_predictions.json"),
    ]:
        p = REPORT_DIR / filename
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                reports[key] = json.load(f)
    return reports


def predict_with_range(model, raw_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean_pred, p10_pred, p90_pred) across all trees in the Random Forest."""
    cleaned = clean_raw_dataframe(raw_df, is_training=False)

    is_log = hasattr(model, "regressor_")
    pipe = model.regressor_ if is_log else model
    prep = pipe.named_steps["prep"]
    rf = pipe.named_steps["rf"]

    X_trans = prep.transform(cleaned)
    # scikit-learn DecisionTreeRegressor expects numpy array when fitted inside RF
    X_arr = X_trans.to_numpy() if hasattr(X_trans, "to_numpy") else np.asarray(X_trans)

    tree_preds = np.stack([tree.predict(X_arr) for tree in rf.estimators_], axis=0)
    if is_log:
        tree_preds = np.expm1(tree_preds)
        point_pred = np.expm1(rf.predict(X_trans))
    else:
        point_pred = rf.predict(X_trans)

    point_pred = np.clip(point_pred, 20_000.0, None)
    p10 = np.clip(np.percentile(tree_preds, 10, axis=0), 20_000.0, None)
    p90 = np.clip(np.percentile(tree_preds, 90, axis=0), 20_000.0, None)
    return point_pred, p10, p90


def main():
    df = load_dataset()
    reports = load_reports()
    train_rep = reports.get("training", {})

    # Sidebar settings
    st.sidebar.title("⚙️ Valuation Settings")
    model_choice = st.sidebar.radio(
        "Select Model",
        options=["Primary: Tuned RF (Raw Target)", "Alternative: Tuned RF (Log1p Target)"],
        index=0,
        help="Primary model has the lowest 5-fold CV RMSE (₹2.44L). Log1p alternative has slightly lower MAPE (12.67%).",
    )
    use_alt = model_choice.startswith("Alternative")
    model_path = ALT_MODEL_PATH if (use_alt and ALT_MODEL_PATH.exists()) else PRIMARY_MODEL_PATH

    if not model_path.exists():
        st.error(f"Model file not found at `{model_path}`. Please run `python src/train.py` first.")
        st.stop()

    model = load_model(str(model_path))

    # Sidebar summary KPIs
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Model Benchmark")
    if train_rep:
        eval_idx = 2 if use_alt else 1
        ev = train_rep["evaluations"][eval_idx]["test_le_1cr"]
        st.sidebar.metric("Test R² (≤ ₹1 Cr)", f"{ev['r2']:.4f}")
        st.sidebar.metric("Test MAE (≤ ₹1 Cr)", format_inr(ev["mae"]))
        st.sidebar.metric("Test Median |Error|", format_inr(ev["median_ae"]))
        st.sidebar.metric("Test MAPE (≤ ₹1 Cr)", f"{ev['mape_pct']:.2f}%")
    st.sidebar.caption(
        "Dataset: `cardekho_imputated.csv` (15,244 cleaned listings, 31 brands, 120 models)."
    )

    # Header
    st.title("🚗 Used Car Price Prediction")
    st.markdown(
        "Estimate the fair market listing price (`selling_price`) of pre-owned cars in India "
        "using a **tuned Random Forest Regressor** (`n_estimators=300`, `max_depth=18`, `max_features=0.6`)."
    )

    tab_val, tab_batch, tab_insights = st.tabs(
        ["🏷️ Single Car Valuation", "📄 Batch CSV Valuation", "📈 Model Insights & EDA"]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE CAR VALUATION
    # ------------------------------------------------------------------
    with tab_val:
        col_form, col_result = st.columns([1.15, 1.0], gap="large")

        with col_form:
            st.subheader("Vehicle Specifications")
            use_custom = st.checkbox("Enter custom / unseen brand & model", value=False)

            all_brands = sorted(df["brand"].unique().tolist())
            default_brand_idx = all_brands.index("Hyundai") if "Hyundai" in all_brands else 0

            c1, c2 = st.columns(2)
            if use_custom:
                brand = c1.text_input("Brand", value="Rivian")
                car_model = c2.text_input("Model", value="R1S")
                ref_subset = df
            else:
                brand = c1.selectbox("Brand", options=all_brands, index=default_brand_idx)
                brand_models = sorted(df.loc[df["brand"] == brand, "model"].unique().tolist())
                default_model_idx = brand_models.index("Creta") if "Creta" in brand_models else 0
                car_model = c2.selectbox("Model", options=brand_models, index=default_model_idx)
                ref_subset = df[(df["brand"] == brand) & (df["model"] == car_model)]
                if ref_subset.empty:
                    ref_subset = df[df["brand"] == brand]

            # Auto-fill sensible defaults from real median specs of the selected car
            med_age = int(np.clip(round(float(ref_subset["vehicle_age"].median())), 0, 29))
            med_km = int(np.clip(round(float(ref_subset["km_driven"].median()), -3), 100, 500_000))
            med_mileage = float(round(float(ref_subset["mileage"].median()), 2))
            med_engine = int(round(float(ref_subset["engine"].median())))
            med_power = float(round(float(ref_subset["max_power"].median()), 1))
            valid_seats = sorted([int(s) for s in df["seats"].unique() if s > 0])
            med_seats_raw = int(round(float(ref_subset.loc[ref_subset["seats"] > 0, "seats"].median()))) if (ref_subset["seats"] > 0).any() else 5
            med_seats_idx = valid_seats.index(med_seats_raw) if med_seats_raw in valid_seats else valid_seats.index(5)

            fuel_options = sorted(df["fuel_type"].unique().tolist())
            mode_fuel = ref_subset["fuel_type"].mode().iloc[0] if not ref_subset.empty else "Petrol"
            trans_options = sorted(df["transmission_type"].unique().tolist())
            mode_trans = ref_subset["transmission_type"].mode().iloc[0] if not ref_subset.empty else "Manual"
            seller_options = sorted(df["seller_type"].unique().tolist())
            mode_seller = ref_subset["seller_type"].mode().iloc[0] if not ref_subset.empty else "Dealer"

            # Dynamic widget keys per brand+model so switching cars updates specs automatically
            spec_key = f"{brand}_{car_model}_{int(use_custom)}"

            c3, c4 = st.columns(2)
            vehicle_age = c3.slider("Vehicle Age (years)", min_value=0, max_value=25, value=min(med_age, 25), key=f"age_{spec_key}")
            km_driven = c4.number_input("Kilometers Driven", min_value=0, max_value=1_000_000, value=med_km, step=1000, key=f"km_{spec_key}")

            c5, c6, c7 = st.columns(3)
            seller_type = c5.selectbox("Seller Type", options=seller_options, index=seller_options.index(mode_seller), key=f"seller_{spec_key}")
            fuel_type = c6.selectbox("Fuel Type", options=fuel_options, index=fuel_options.index(mode_fuel), key=f"fuel_{spec_key}")
            transmission_type = c7.selectbox("Transmission", options=trans_options, index=trans_options.index(mode_trans), key=f"trans_{spec_key}")

            c8, c9, c10, c11 = st.columns(4)
            mileage = c8.number_input("Mileage (km/l)", min_value=1.0, max_value=45.0, value=float(np.clip(med_mileage, 1.0, 45.0)), step=0.5, key=f"mil_{spec_key}")
            engine = c9.number_input("Engine (cc)", min_value=500, max_value=7000, value=int(np.clip(med_engine, 500, 7000)), step=50, key=f"eng_{spec_key}")
            max_power = c10.number_input("Max Power (BHP)", min_value=20.0, max_value=700.0, value=float(np.clip(med_power, 20.0, 700.0)), step=2.0, key=f"pwr_{spec_key}")
            seats = c11.selectbox("Seats", options=valid_seats, index=med_seats_idx, key=f"seats_{spec_key}")

        with col_result:
            record = {
                "car_name": f"{brand} {car_model}",
                "brand": brand,
                "model": car_model,
                "vehicle_age": vehicle_age,
                "km_driven": km_driven,
                "seller_type": seller_type,
                "fuel_type": fuel_type,
                "transmission_type": transmission_type,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
            }
            pred, p10, p90 = predict_with_range(model, pd.DataFrame([record]))
            est, low, high = float(pred[0]), float(p10[0]), float(p90[0])

            st.subheader("Estimated Fair Market Price")
            with st.container(border=True):
                st.markdown(f"### {brand} {car_model} ({vehicle_age} yr • {km_driven:,} km)")
                m1, m2 = st.columns(2)
                m1.metric("Predicted Price (INR)", format_inr(est))
                m2.metric("Formatted Value", format_lakhs(est))
                st.caption(
                    f"**80% Tree-Ensemble Price Range (P10–P90 across 300 trees):** "
                    f"**{format_inr(low)} ({format_lakhs(low)})** — **{format_inr(high)} ({format_lakhs(high)})**"
                )
                if use_custom or ((df["brand"] == brand) & (df["model"] == car_model)).sum() < 5:
                    st.info(
                        "Note: This brand/model has very few or zero listings in training data. "
                        "Smoothed target encoding falls back safely toward the global average, so treat the range as approximate."
                    )

            # Depreciation curve for this exact car configuration (ages 0 to 15)
            st.markdown("#### 📉 Projected Value by Vehicle Age")
            ages = list(range(0, 16))
            curve_rows = []
            for a in ages:
                r = dict(record)
                r["vehicle_age"] = a
                # Assume ~10,000 km/year typical usage when projecting age curve
                r["km_driven"] = max(1000, a * 10_000) if a > 0 else 1000
                curve_rows.append(r)
            curve_pred, curve_p10, curve_p90 = predict_with_range(model, pd.DataFrame(curve_rows))
            curve_df = pd.DataFrame({
                "Vehicle Age (yrs)": ages,
                "Predicted Price (Lakhs)": np.round(curve_pred / 1e5, 2),
                "Lower (P10)": np.round(curve_p10 / 1e5, 2),
                "Upper (P90)": np.round(curve_p90 / 1e5, 2),
            }).set_index("Vehicle Age (yrs)")
            st.line_chart(curve_df, height=230)

        # Comparable real listings from dataset
        if not use_custom:
            comps = df[(df["brand"] == brand) & (df["model"] == car_model)].copy()
            if not comps.empty:
                comps["diff_score"] = (
                    (comps["vehicle_age"] - vehicle_age).abs() * 2.0
                    + (comps["km_driven"] - km_driven).abs() / 25_000.0
                    + (comps["fuel_type"] != fuel_type).astype(float) * 3.0
                    + (comps["transmission_type"] != transmission_type).astype(float) * 3.0
                )
                top_comps = comps.sort_values("diff_score").head(6)[
                    ["car_name", "vehicle_age", "km_driven", "fuel_type", "transmission_type", "seller_type", "max_power", "selling_price"]
                ].copy()
                top_comps["selling_price"] = top_comps["selling_price"].apply(format_inr)
                st.markdown("#### 🔍 Closest Real Listings in Dataset (CarDekho)")
                st.dataframe(top_comps, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: BATCH CSV VALUATION
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Bulk Price Estimation from CSV")
        st.markdown(
            "Upload a CSV containing used car listings. String units like `'19.7 kmpl'`, `'1197 CC'`, `'82 bhp'`, "
            "commas in `km_driven`, and `'ISUZU'` casing are cleaned automatically."
        )
        sample_cols = [
            "car_name", "brand", "model", "vehicle_age", "km_driven",
            "seller_type", "fuel_type", "transmission_type", "mileage",
            "engine", "max_power", "seats",
        ]
        template_df = df[sample_cols].head(10).copy()
        st.download_button(
            label="⬇️ Download Sample CSV Template (10 rows)",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_cars_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
                if len(batch_df) == 0:
                    st.warning("Uploaded CSV is empty.")
                else:
                    preds, p10, p90 = predict_with_range(model, batch_df)
                    scored = batch_df.copy()
                    scored["predicted_price_inr"] = np.round(preds, 0).astype(int)
                    scored["predicted_price_lakhs"] = np.round(preds / 1e5, 2)
                    scored["range_p10_inr"] = np.round(p10, 0).astype(int)
                    scored["range_p90_inr"] = np.round(p90, 0).astype(int)

                    k1, k2, k3 = st.columns(3)
                    k1.metric("Cars Valued", f"{len(scored):,}")
                    k2.metric("Average Predicted Price", format_inr(scored["predicted_price_inr"].mean()))
                    k3.metric("Median Predicted Price", format_inr(scored["predicted_price_inr"].median()))

                    st.dataframe(scored, width="stretch", hide_index=True)
                    st.download_button(
                        label="⬇️ Download Scored Predictions CSV",
                        data=scored.to_csv(index=False).encode("utf-8"),
                        file_name="predicted_car_prices.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Could not process CSV: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: MODEL INSIGHTS & EDA
    # ------------------------------------------------------------------
    with tab_insights:
        st.subheader("Training, Evaluation & Explainability Summary")
        if train_rep:
            ev_win = train_rep["evaluations"][1]
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("CV RMSE (5-Fold)", format_inr(train_rep["selected_model"]["best_cv_rmse"]))
            c2.metric("Test R² (≤ ₹1 Cr)", f"{ev_win['test_le_1cr']['r2']:.4f}")
            c3.metric("Test RMSE (≤ ₹1 Cr)", format_inr(ev_win["test_le_1cr"]["rmse"]))
            c4.metric("Test MAE (≤ ₹1 Cr)", format_inr(ev_win["test_le_1cr"]["mae"]))
            c5.metric("Model Size", f"{train_rep['selected_model']['artifact_size_mb']} MB")

            st.markdown("#### 5-Fold Cross-Validation Ablation Study")
            st.dataframe(pd.DataFrame(train_rep["ablation_5fold_cv"]), width="stretch", hide_index=True)

            st.markdown("#### Train vs. Holdout Test Comparison")
            eval_rows = []
            for ev in train_rep["evaluations"]:
                for split_key, split_label in [
                    ("train", "Train (n=12,195)"),
                    ("test_le_1cr", "Test ≤ ₹1 Cr (n=3,048)"),
                    ("test_all", "Test ALL (n=3,049)"),
                ]:
                    m = ev[split_key]
                    eval_rows.append({
                        "Model": ev["model"],
                        "Split": split_label,
                        "RMSE (₹)": f"{m['rmse']:,.0f}",
                        "MAE (₹)": f"{m['mae']:,.0f}",
                        "Median AE (₹)": f"{m['median_ae']:,.0f}",
                        "R²": f"{m['r2']:.4f}",
                        "MAPE (%)": f"{m['mape_pct']:.2f}%",
                    })
            st.dataframe(pd.DataFrame(eval_rows), width="stretch", hide_index=True)

        exp_rep = reports.get("explain", {})
        if exp_rep:
            st.markdown("#### Error Breakdown by Price Segment")
            st.dataframe(pd.DataFrame(exp_rep["error_by_price_segment"]), width="stretch", hide_index=True)

        st.markdown("#### Explainability & Diagnostic Charts")
        diag_imgs = [
            ("06_feature_importance.png", "Feature Importance (MDI & Permutation)"),
            ("07_actual_vs_predicted_residuals.png", "Actual vs Predicted & Residual Distribution"),
            ("08_error_by_segment.png", "MAE & MAPE by Price Segment"),
        ]
        for fname, caption in diag_imgs:
            p = FIG_DIR / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")

        st.markdown("#### Exploratory Data Analysis (EDA) Charts")
        eda_imgs = [
            ("01_target_distribution.png", "Target Distribution (Raw vs Log1p)"),
            ("02_correlation_heatmap.png", "Numerical Correlation Heatmap"),
            ("03_numerical_relationships.png", "Age, Power & Engine vs Price"),
            ("04_categorical_distributions.png", "Fuel, Transmission & Seller Distributions"),
            ("05_brand_analysis.png", "Top 15 Brands by Volume & Median Price"),
        ]
        for fname, caption in eda_imgs:
            p = FIG_DIR / fname
            if p.exists():
                st.image(str(p), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
