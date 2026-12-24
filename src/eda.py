"""Phase 2: Comprehensive Exploratory Data Analysis (EDA) for Used Car Price Prediction."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/cardekho_imputated.csv")
FIG_DIR = Path("outputs/figures")
REPORT_DIR = Path("outputs/reports")
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def main():
    df = pd.read_csv(DATA_PATH)
    df_clean_cols = df.drop(columns=["Unnamed: 0"], errors="ignore")

    num_cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats", "selling_price"]
    cat_cols = ["car_name", "brand", "model", "seller_type", "fuel_type", "transmission_type"]

    summary = {
        "raw_shape": list(df.shape),
        "columns": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates_excl_index": int(df_clean_cols.duplicated().sum()),
        "duplicates_features_only_excl_target": int(
            df_clean_cols.drop(columns=["selling_price"]).duplicated().sum()
        ),
        "numeric_summary": df_clean_cols[num_cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(2).to_dict(),
        "skewness": df_clean_cols[num_cols].skew().round(3).to_dict(),
        "categorical_unique_counts": {c: int(df_clean_cols[c].nunique()) for c in cat_cols},
        "seller_type_counts": df_clean_cols["seller_type"].value_counts().to_dict(),
        "fuel_type_counts": df_clean_cols["fuel_type"].value_counts().to_dict(),
        "transmission_type_counts": df_clean_cols["transmission_type"].value_counts().to_dict(),
        "seats_counts": {int(k): int(v) for k, v in df_clean_cols["seats"].value_counts().sort_index().items()},
        "brand_counts": df_clean_cols["brand"].value_counts().to_dict(),
        "anomalies": {
            "seats_zero_rows": df_clean_cols[df_clean_cols["seats"] == 0][["car_name", "vehicle_age", "engine", "selling_price"]].to_dict(orient="records"),
            "vehicle_age_zero_count": int((df_clean_cols["vehicle_age"] == 0).sum()),
            "mileage_le_0_count": int((df_clean_cols["mileage"] <= 0).sum()),
            "engine_le_0_count": int((df_clean_cols["engine"] <= 0).sum()),
            "max_power_le_0_count": int((df_clean_cols["max_power"] <= 0).sum()),
            "km_driven_gt_500k": df_clean_cols[df_clean_cols["km_driven"] > 500000][["car_name", "vehicle_age", "km_driven", "selling_price"]].to_dict(orient="records"),
            "selling_price_gt_1cr": df_clean_cols[df_clean_cols["selling_price"] > 10_000_000][["car_name", "vehicle_age", "km_driven", "max_power", "selling_price"]].to_dict(orient="records"),
            "top_5_expensive": df_clean_cols.nlargest(5, "selling_price")[["car_name", "brand", "vehicle_age", "km_driven", "max_power", "selling_price"]].to_dict(orient="records"),
            "bottom_5_cheapest": df_clean_cols.nsmallest(5, "selling_price")[["car_name", "brand", "vehicle_age", "km_driven", "max_power", "selling_price"]].to_dict(orient="records"),
        },
        "correlations_with_target": df_clean_cols[num_cols].corr()["selling_price"].sort_values(ascending=False).round(4).to_dict(),
    }

    # Check brand casing collisions & model shared across brands
    brand_lower = df_clean_cols["brand"].str.lower()
    collisions = {}
    for b_low, grp in df_clean_cols.groupby(brand_lower):
        uniq = sorted(grp["brand"].unique().tolist())
        if len(uniq) > 1:
            collisions[b_low] = uniq
    summary["anomalies"]["brand_casing_collisions"] = collisions

    model_brands = df_clean_cols.groupby("model")["brand"].nunique()
    shared_models = model_brands[model_brands > 1].index.tolist()
    summary["anomalies"]["models_shared_across_brands"] = {
        m: sorted(df_clean_cols[df_clean_cols["model"] == m]["brand"].unique().tolist())
        for m in shared_models
    }

    # Save JSON summary
    with open(REPORT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EDA SUMMARY ===")
    print(f"Shape: {df.shape}")
    print(f"Duplicates (excl Unnamed: 0): {summary['duplicates_excl_index']}")
    print(f"Duplicates (features only, excl selling_price): {summary['duplicates_features_only_excl_target']}")
    print("\nBrand casing collisions:", collisions)
    print("Models shared across brands:", summary["anomalies"]["models_shared_across_brands"])
    print("\nSeats value counts:", summary["seats_counts"])
    print("Seats == 0 rows:", summary["anomalies"]["seats_zero_rows"])
    print("vehicle_age == 0 count:", summary["anomalies"]["vehicle_age_zero_count"])
    print("km_driven > 500k:", summary["anomalies"]["km_driven_gt_500k"])
    print("selling_price > 1 Cr (10M INR):", len(summary["anomalies"]["selling_price_gt_1cr"]))
    print("\nNumeric summary (selling_price in INR):")
    print(df_clean_cols[num_cols].describe().round(2).to_string())
    print("\nSkewness:", summary["skewness"])
    print("\nCorrelations with selling_price:", summary["correlations_with_target"])
    print("\nSeller types:", summary["seller_type_counts"])
    print("Fuel types:", summary["fuel_type_counts"])
    print("Transmission types:", summary["transmission_type_counts"])
    print("\nBrands with <= 5 samples:", {k: v for k, v in summary["brand_counts"].items() if v <= 5})

    # === PLOT 1: Target distribution (Raw vs Log1p) ===
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(df_clean_cols["selling_price"] / 1e5, bins=60, kde=True, color="#2563eb", ax=axes[0])
    axes[0].set_title(f"Selling Price Distribution (INR Lakhs)\nSkewness = {df_clean_cols['selling_price'].skew():.2f}")
    axes[0].set_xlabel("Selling Price (INR Lakhs)")
    axes[0].set_ylabel("Count")
    axes[0].set_xlim(0, 60)

    sns.histplot(np.log1p(df_clean_cols["selling_price"]), bins=50, kde=True, color="#059669", ax=axes[1])
    axes[1].set_title(f"Log1p(Selling Price) Distribution\nSkewness = {np.log1p(df_clean_cols['selling_price']).skew():.2f}")
    axes[1].set_xlabel("log1p(selling_price in INR)")
    axes[1].set_ylabel("Count")
    fig.suptitle("Target Variable Distribution: Raw vs Log-Transformed", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "01_target_distribution.png")
    plt.close()

    # === PLOT 2: Correlation Heatmap ===
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    corr = df_clean_cols[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Matrix — Numerical Features & Target", fontsize=13, fontweight="bold")
    plt.savefig(FIG_DIR / "02_correlation_heatmap.png")
    plt.close()

    # === PLOT 3: Vehicle Age vs Median Selling Price & Key Predictors ===
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    age_stats = df_clean_cols.groupby("vehicle_age")["selling_price"].agg(["median", "count"]).reset_index()
    age_stats = age_stats[age_stats["count"] >= 10]
    axes[0].plot(age_stats["vehicle_age"], age_stats["median"] / 1e5, marker="o", color="#dc2626", linewidth=2)
    axes[0].fill_between(age_stats["vehicle_age"], age_stats["median"] / 1e5, alpha=0.12, color="#dc2626")
    axes[0].set_title("Price Decay by Vehicle Age (n ≥ 10)")
    axes[0].set_xlabel("Vehicle Age (years)")
    axes[0].set_ylabel("Median Selling Price (INR Lakhs)")

    sample_df = df_clean_cols[df_clean_cols["selling_price"] <= 10_000_000]
    axes[1].scatter(sample_df["max_power"], sample_df["selling_price"] / 1e5, alpha=0.22, s=12, color="#7c3aed")
    axes[1].set_title("Max Power vs Selling Price (≤ ₹1 Cr)")
    axes[1].set_xlabel("Max Power (BHP)")
    axes[1].set_ylabel("Selling Price (INR Lakhs)")

    axes[2].scatter(sample_df["engine"], sample_df["selling_price"] / 1e5, alpha=0.22, s=12, color="#0891b2")
    axes[2].set_title("Engine Capacity vs Selling Price (≤ ₹1 Cr)")
    axes[2].set_xlabel("Engine (cc)")
    axes[2].set_ylabel("Selling Price (INR Lakhs)")

    fig.suptitle("Key Continuous Predictors vs Selling Price", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "03_numerical_relationships.png")
    plt.close()

    # === PLOT 4: Categorical Analysis (Fuel, Transmission, Seller) ===
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    order_fuel = df_clean_cols.groupby("fuel_type")["selling_price"].median().sort_values(ascending=False).index
    sns.boxplot(data=sample_df, x="fuel_type", y=sample_df["selling_price"] / 1e5, order=order_fuel,
                palette="Set2", hue="fuel_type", legend=False, ax=axes[0])
    axes[0].set_title("Price by Fuel Type (≤ ₹1 Cr)")
    axes[0].set_xlabel("Fuel Type")
    axes[0].set_ylabel("Selling Price (INR Lakhs)")
    axes[0].tick_params(axis="x", rotation=20)

    order_trans = df_clean_cols.groupby("transmission_type")["selling_price"].median().sort_values(ascending=False).index
    sns.boxplot(data=sample_df, x="transmission_type", y=sample_df["selling_price"] / 1e5, order=order_trans,
                palette="Pastel1", hue="transmission_type", legend=False, ax=axes[1])
    axes[1].set_title("Price by Transmission Type (≤ ₹1 Cr)")
    axes[1].set_xlabel("Transmission")
    axes[1].set_ylabel("Selling Price (INR Lakhs)")

    order_seller = df_clean_cols.groupby("seller_type")["selling_price"].median().sort_values(ascending=False).index
    sns.boxplot(data=sample_df, x="seller_type", y=sample_df["selling_price"] / 1e5, order=order_seller,
                palette="Set3", hue="seller_type", legend=False, ax=axes[2])
    axes[2].set_title("Price by Seller Type (≤ ₹1 Cr)")
    axes[2].set_xlabel("Seller Type")
    axes[2].set_ylabel("Selling Price (INR Lakhs)")
    axes[2].tick_params(axis="x", rotation=15)

    fig.suptitle("Selling Price Distribution Across Categorical Attributes", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "04_categorical_distributions.png")
    plt.close()

    # === PLOT 5: Top 15 Brands by Count & Median Price ===
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top15_brands = df_clean_cols["brand"].value_counts().head(15)
    sns.barplot(x=top15_brands.values, y=top15_brands.index, color="#2563eb", ax=axes[0])
    axes[0].set_title("Top 15 Brands by Listing Volume")
    axes[0].set_xlabel("Number of Listings")
    axes[0].set_ylabel("Brand")

    brand_med = (
        df_clean_cols.groupby("brand")["selling_price"]
        .agg(["median", "count"])
        .query("count >= 20")
        .sort_values("median", ascending=False)
        .head(15)
    )
    sns.barplot(x=brand_med["median"].values / 1e5, y=brand_med.index, color="#059669", ax=axes[1])
    axes[1].set_title("Top 15 Brands by Median Price (n ≥ 20)")
    axes[1].set_xlabel("Median Selling Price (INR Lakhs)")
    axes[1].set_ylabel("Brand")

    fig.suptitle("Brand Market Volume & Brand Equity", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(FIG_DIR / "05_brand_analysis.png")
    plt.close()

    print(f"\nSaved 5 EDA plots to {FIG_DIR} and summary to {REPORT_DIR / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
