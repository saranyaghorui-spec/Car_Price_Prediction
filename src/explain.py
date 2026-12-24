"""Phase 5: Model Explainability, Feature Importance & Residual / Error Analysis."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import prepare_train_test_split

FIG_DIR = Path("outputs/figures")
REPORT_DIR = Path("outputs/reports")
MODELS_DIR = Path("models")
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def extract_components(model):
    """Return (preprocessor, rf_estimator, is_log_target) from fitted model."""
    if hasattr(model, "regressor_"):
        pipe = model.regressor_
        is_log = True
    else:
        pipe = model
        is_log = False
    return pipe.named_steps["prep"], pipe.named_steps["rf"], is_log


def main():
    print("=== PHASE 5: EXPLAINABILITY & ERROR ANALYSIS ===")
    model = joblib.load(MODELS_DIR / "car_price_pipeline.joblib")
    prep, rf, is_log = extract_components(model)
    X_train, X_test, y_train, y_test, _ = prepare_train_test_split(km_cap=None)
    pred_df = pd.read_csv(REPORT_DIR / "test_predictions.csv")

    # 1. Impurity-based (Gini/Variance reduction) feature importance
    Xt_train = prep.transform(X_train)
    feature_names = list(Xt_train.columns)
    mdi_imp = pd.DataFrame({
        "feature": feature_names,
        "mdi_importance": rf.feature_importances_,
    }).sort_values("mdi_importance", ascending=False).reset_index(drop=True)
    mdi_imp["mdi_importance_pct"] = (mdi_imp["mdi_importance"] * 100).round(2)

    # 2. Permutation importance on raw holdout test features (handles correlated & target-encoded features honestly!)
    # Use typical cars (<= 1 Cr) as well as all test to avoid 1 Ferrari dominating RMSE permutation variance
    mask_typ = y_test <= 10_000_000
    perm_all = permutation_importance(
        model, X_test, y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    perm_typ = permutation_importance(
        model, X_test[mask_typ], y_test[mask_typ],
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame({
        "feature": list(X_test.columns),
        "perm_rmse_increase_all_inr": np.round(perm_all.importances_mean, 2),
        "perm_rmse_std_all_inr": np.round(perm_all.importances_std, 2),
        "perm_rmse_increase_le1cr_inr": np.round(perm_typ.importances_mean, 2),
        "perm_rmse_std_le1cr_inr": np.round(perm_typ.importances_std, 2),
    }).sort_values("perm_rmse_increase_le1cr_inr", ascending=False).reset_index(drop=True)

    print("\nTop 10 MDI (Tree Variance Reduction) Features:")
    print(mdi_imp.head(10).to_string(index=False))
    print("\nPermutation Importance (Raw Input Features — RMSE increase in INR, <= 1 Cr test):")
    print(perm_df.to_string(index=False))

    # 3. Error Analysis by Price Segment
    bins = [0, 300_000, 600_000, 1_000_000, 2_500_000, 10_000_000, 100_000_000]
    labels = ["< ₹3L", "₹3L–6L", "₹6L–10L", "₹10L–25L", "₹25L–1Cr", "> ₹1Cr"]
    pred_df["price_segment"] = pd.cut(pred_df["actual_price"], bins=bins, labels=labels)
    seg_rows = []
    for seg, grp in pred_df.groupby("price_segment", observed=True):
        seg_rows.append({
            "segment": str(seg),
            "count": int(len(grp)),
            "mae_inr": round(float(mean_absolute_error(grp["actual_price"], grp["predicted_price"])), 0),
            "median_ae_inr": round(float(grp["abs_error"].median()), 0),
            "rmse_inr": round(float(np.sqrt(mean_squared_error(grp["actual_price"], grp["predicted_price"]))), 0),
            "mape_pct": round(float(grp["pct_error"].mean()), 2),
        })
    seg_df = pd.DataFrame(seg_rows)
    print("\nError Breakdown by Price Segment:")
    print(seg_df.to_string(index=False))

    # 4. Error Analysis by Fuel Type & Transmission
    fuel_rows = []
    for ft, grp in pred_df.groupby("fuel_type"):
        fuel_rows.append({
            "fuel_type": ft,
            "count": int(len(grp)),
            "mae_inr": round(float(grp["abs_error"].mean()), 0),
            "mape_pct": round(float(grp["pct_error"].mean()), 2),
            "r2": round(float(r2_score(grp["actual_price"], grp["predicted_price"])), 4) if len(grp) >= 5 else None,
        })
    fuel_df = pd.DataFrame(fuel_rows).sort_values("count", ascending=False)

    # 5. Top 10 Largest Absolute Errors (for transparency!)
    worst10 = pred_df.nlargest(10, "abs_error")[
        ["brand", "model", "vehicle_age", "km_driven", "max_power", "fuel_type", "actual_price", "predicted_price", "abs_error", "pct_error"]
    ].copy()
    for c in ["actual_price", "predicted_price", "abs_error"]:
        worst10[c] = worst10[c].round(0)
    worst10["pct_error"] = worst10["pct_error"].round(1)
    print("\nTop 10 Largest Test Errors (INR):")
    print(worst10.to_string(index=False))

    # === PLOT 6: Feature Importances (MDI + Permutation) ===
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    top_mdi = mdi_imp.head(12).iloc[::-1]
    axes[0].barh(top_mdi["feature"], top_mdi["mdi_importance_pct"], color="#2563eb")
    axes[0].set_title("Tree Feature Importance (MDI — % Variance Reduction)")
    axes[0].set_xlabel("Importance (%)")

    top_perm = perm_df.iloc[::-1]
    axes[1].barh(top_perm["feature"], top_perm["perm_rmse_increase_le1cr_inr"] / 1e3,
                 xerr=top_perm["perm_rmse_std_le1cr_inr"] / 1e3, color="#059669", ecolor="#064e3b", capsize=3)
    axes[1].set_title("Permutation Importance (Test ≤ ₹1 Cr)")
    axes[1].set_xlabel("RMSE Increase When Shuffled (INR Thousands)")

    fig.suptitle(f"Feature Explainability ({'Log1p-Target ' if is_log else ''}Random Forest Regressor)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "06_feature_importance.png")
    plt.close()

    # === PLOT 7: Actual vs Predicted & Residual Plot ===
    typ_df = pred_df[pred_df["actual_price"] <= 10_000_000]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    max_lim = max(typ_df["actual_price"].max(), typ_df["predicted_price"].max()) / 1e5
    axes[0].scatter(typ_df["actual_price"] / 1e5, typ_df["predicted_price"] / 1e5, alpha=0.28, s=14, color="#2563eb")
    axes[0].plot([0, max_lim], [0, max_lim], "r--", linewidth=1.8, label="Perfect Prediction (y = x)")
    axes[0].set_title(f"Actual vs Predicted Price (≤ ₹1 Cr)\nR² = {r2_score(typ_df['actual_price'], typ_df['predicted_price']):.4f}")
    axes[0].set_xlabel("Actual Selling Price (INR Lakhs)")
    axes[0].set_ylabel("Predicted Selling Price (INR Lakhs)")
    axes[0].legend()

    axes[1].scatter(typ_df["predicted_price"] / 1e5, typ_df["residual"] / 1e5, alpha=0.25, s=14, color="#7c3aed")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.6)
    axes[1].set_title("Residuals vs Predicted Price (≤ ₹1 Cr)")
    axes[1].set_xlabel("Predicted Price (INR Lakhs)")
    axes[1].set_ylabel("Residual: Actual − Predicted (INR Lakhs)")

    sns.histplot(typ_df["residual"] / 1e5, bins=60, kde=True, color="#0891b2", ax=axes[2])
    axes[2].axvline(0, color="red", linestyle="--", linewidth=1.6)
    axes[2].set_xlim(-12, 12)
    axes[2].set_title(f"Residual Distribution (≤ ₹1 Cr)\nMedian |Error| = ₹{typ_df['abs_error'].median()/1e3:.1f}k")
    axes[2].set_xlabel("Residual (INR Lakhs)")
    axes[2].set_ylabel("Count")

    fig.suptitle("Holdout Test Diagnostics — Prediction Accuracy & Residuals", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "07_actual_vs_predicted_residuals.png")
    plt.close()

    # === PLOT 8: Error by Price Segment ===
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    seg_typ = seg_df[seg_df["segment"] != "> ₹1Cr"]
    axes[0].bar(seg_typ["segment"], seg_typ["mae_inr"] / 1e3, color="#ea580c")
    axes[0].set_title("MAE by Price Segment (≤ ₹1 Cr)")
    axes[0].set_xlabel("Actual Price Segment")
    axes[0].set_ylabel("Mean Absolute Error (INR Thousands)")
    for i, v in enumerate(seg_typ["mae_inr"] / 1e3):
        axes[0].text(i, v + 5, f"₹{v:.0f}k", ha="center", fontsize=9)

    axes[1].bar(seg_typ["segment"], seg_typ["mape_pct"], color="#0d9488")
    axes[1].set_title("MAPE (%) by Price Segment (≤ ₹1 Cr)")
    axes[1].set_xlabel("Actual Price Segment")
    axes[1].set_ylabel("Mean Absolute Percentage Error (%)")
    for i, v in enumerate(seg_typ["mape_pct"]):
        axes[1].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)

    fig.suptitle("Pricing Error Profile Across Vehicle Price Tiers", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "08_error_by_segment.png")
    plt.close()

    # Save explainability JSON report
    explain_report = {
        "is_log_target": is_log,
        "mdi_feature_importance": mdi_imp.to_dict(orient="records"),
        "permutation_importance": perm_df.to_dict(orient="records"),
        "error_by_price_segment": seg_rows,
        "error_by_fuel_type": fuel_rows,
        "top_10_largest_errors": worst10.to_dict(orient="records"),
    }
    with open(REPORT_DIR / "explainability_report.json", "w", encoding="utf-8") as f:
        json.dump(explain_report, f, indent=2)

    print(f"\nSaved plots 06-08 to {FIG_DIR} and report to {REPORT_DIR / 'explainability_report.json'}")


if __name__ == "__main__":
    main()
