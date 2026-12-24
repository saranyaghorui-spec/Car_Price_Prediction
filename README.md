# Used Car Price Prediction — Random Forest Regressor

An end-to-end **supervised continuous regression** project that predicts the fair market listing price (`selling_price`, in INR) of pre-owned cars in India using a **tuned Random Forest Regressor** wrapped in a leakage-free `scikit-learn` `Pipeline`.

> **Key Result (Holdout Test ≤ ₹1 Cr, `n = 3,048` / 99.97% of listings):**
> **R² = 0.9534** | **RMSE = ₹1,76,942** | **MAE = ₹91,827** | **Median |Error| = ₹53,726** | **MAPE = 12.98%**
> **74.8%** of vehicles are priced within **±₹1 Lakh**, and **81.4%** within **±20%** of actual listing price.

---

## Table of Contents
1. [Problem Definition & Business Context](#1-problem-definition--business-context)
2. [Dataset & Reference Artifacts Used](#2-dataset--reference-artifacts-used)
3. [Project Structure](#3-project-structure)
4. [Phase-by-Phase Execution Summary](#4-phase-by-phase-execution-summary)
5. [Exploratory Data Analysis (EDA) & Data Quality Audit](#5-exploratory-data-analysis-eda--data-quality-audit)
6. [Preprocessing & Feature Engineering Pipeline](#6-preprocessing--feature-engineering-pipeline)
7. [Training, Ablation Study & Test Evaluation Report](#7-training-ablation-study--test-evaluation-report)
8. [Model Explainability & Error Analysis](#8-model-explainability--error-analysis)
9. [Sample Car Valuation & Edge-Case Inference Tests](#9-sample-car-valuation--edge-case-inference-tests)
10. [Decision-Making Report (Evidence-Backed Choices)](#10-decision-making-report-evidence-backed-choices)
11. [Comparison with Provided Reference Artifacts](#11-comparison-with-provided-reference-artifacts)
12. [How to Reproduce & Run Inference](#12-how-to-reproduce--run-inference)
13. [Limitations & Future Work](#13-limitations--future-work)

---

## 1. Problem Definition & Business Context

The Indian used-car market (platforms such as **CarDekho, CarWale, Cars24, Spinny**, analogous to **Carvana, CarGurus, and Kelley Blue Book (KBB)** globally) is fragmented and decentralized. Individual sellers and dealerships face high pricing variance:
- **Overpricing** causes prolonged listing times and lost buyer intent.
- **Underpricing** causes direct financial loss.

This project builds a standardized, reproducible **Random Forest Regressor** benchmark that maps vehicle specifications, historical usage, and brand/model equity to an estimated fair market listing price (`selling_price`).

**Tech Stack:**
- **Language:** Python 3.12.10
- **Data Analysis:** `pandas` 3.1.0, `numpy` 2.5.4
- **Visualization:** `matplotlib`, `seaborn`
- **ML & Persistence:** `scikit-learn` 1.9.1 (`RandomForestRegressor`, `ColumnTransformer`, `Pipeline`, `TargetEncoder`, `OneHotEncoder`, `StandardScaler`, `RandomizedSearchCV`, `TransformedTargetRegressor`), `joblib`

---

## 2. Dataset & Reference Artifacts Used

### Primary Dataset
- **Source File Provided:** `C:\Users\User\Downloads\cardekho_imputated.csv` (copied into [`data/cardekho_imputated.csv`](data/cardekho_imputated.csv), 1.36 MB)
- **Raw Dimensions:** **15,411 rows × 14 columns**
- **Cleaned Dimensions:** **15,244 rows × 12 columns** (after removing `Unnamed: 0`, `car_name`, and 167 exact duplicate rows)
- **Target Variable:** `selling_price` (continuous, INR; range ₹40,000 – ₹3,95,00,000)

| Column | Type | Description |
| :--- | :--- | :--- |
| `Unnamed: 0` | `int64` | Exported CSV index column (dropped) |
| `car_name` | `str` | Full name = `brand` + `model` (dropped as redundant) |
| `brand` | `str` | Manufacturer brand (32 raw → **31 unique** after merging `ISUZU`/`Isuzu`) |
| `model` | `str` | Vehicle model name (**120 unique**) |
| `vehicle_age` | `int64` | Age of car in years (0 – 29) |
| `km_driven` | `int64` | Total odometer distance driven in km (100 – 38,00,000) |
| `seller_type` | `str` | `Dealer` (9,539), `Individual` (5,699), `Trustmark Dealer` (173) |
| `fuel_type` | `str` | `Petrol` (7,643), `Diesel` (7,419), `CNG` (301), `LPG` (44), `Electric` (4) |
| `transmission_type` | `str` | `Manual` (12,225), `Automatic` (3,186) |
| `mileage` | `float64` | Fuel efficiency in km/l (4.00 – 33.54) |
| `engine` | `int64` | Engine displacement in cc (793 – 6,592) |
| `max_power` | `float64` | Maximum engine power in BHP (38.40 – 626.00) |
| `seats` | `int64` | Seating capacity (0*, 2, 4, 5, 6, 7, 8, 9; *2 impossible zeros repaired) |
| `selling_price` | `int64` | Listed sale price in INR (target variable) |

> *Note:* `km_driven` is present in `cardekho_imputated.csv` (though omitted from the short prompt description) and proved to be a top-5 predictor (+₹56.5k RMSE when shuffled).

### Provided Reference Zip
- **Source File Provided:** `C:\Users\User\Downloads\Model_Artifacts (1).zip` (51.3 MB compressed; extracted to `reference_artifacts/`)
- **Contents:** `car_price_model.pkl` (**228.9 MB** uncompressed), `scaler.pkl`, `brand_mapping.pkl`, `model_mapping.pkl`, `training_columns.pkl`
- **Audit Summary:** See [Section 11](#11-comparison-with-provided-reference-artifacts) for full technical findings.

---

## 3. Project Structure

```text
Car Price Prediction/
├── data/
│   └── cardekho_imputated.csv          # Source dataset (15,411 × 14)
├── models/
│   ├── car_price_pipeline.joblib       # Selected production Pipeline (47.03 MB)
│   └── car_price_pipeline_alt.joblib   # Alternative Log1p-target Pipeline (57.81 MB)
├── notebooks/
│   └── car_price_prediction.ipynb      # End-to-end Jupyter / Google Colab notebook
├── outputs/
│   ├── figures/                        # 8 EDA & diagnostic charts
│   │   ├── 01_target_distribution.png
│   │   ├── 02_correlation_heatmap.png
│   │   ├── 03_numerical_relationships.png
│   │   ├── 04_categorical_distributions.png
│   │   ├── 05_brand_analysis.png
│   │   ├── 06_feature_importance.png
│   │   ├── 07_actual_vs_predicted_residuals.png
│   │   └── 08_error_by_segment.png
│   └── reports/                        # Machine-readable JSON/CSV reports
│       ├── eda_summary.json
│       ├── training_report.json
│       ├── explainability_report.json
│       ├── sample_predictions.json
│       └── test_predictions.csv
├── reference_artifacts/                # Extracted from Model_Artifacts (1).zip
├── src/
│   ├── eda.py                          # Phase 2: EDA & chart generation
│   ├── preprocessing.py                # Phase 3: Cleaning & sklearn Pipeline
│   ├── train.py                        # Phase 4: Ablation, CV tuning & evaluation
│   ├── explain.py                      # Phase 5: MDI/Permutation importance & errors
│   ├── predict.py                      # Phase 6: Reusable inference class & tests
│   └── build_notebook.py               # Generates the Jupyter/Colab notebook
├── app.py                              # Interactive Streamlit valuation web app
├── requirements.txt
└── README.md
```

---

## 4. Phase-by-Phase Execution Summary

| Phase | Step | Status | Key Output / Cross-Check |
| :---: | :--- | :---: | :--- |
| 1 | Workspace, dataset & reference zip inspection | Completed | Audited `cardekho_imputated.csv` (15,411×14) & 5 reference `.pkl` files |
| 2 | Exploratory Data Analysis (EDA) & plots | Completed | 5 charts + `eda_summary.json`; caught duplicates, `ISUZU`, `seats=0`, `km_driven` errors |
| 3 | Preprocessing & feature engineering pipeline | Completed | Leakage-free `Pipeline`, 12,195/3,049 stratified split, 0 NaNs |
| 4 | Model development, ablation & tuning | Completed | 6 CV ablations + two 20-candidate 5-fold `RandomizedSearchCV` runs |
| 5 | Explainability & residual error analysis | Completed | MDI + permutation importance, segment/fuel/transmission/seller breakdowns, 3 plots |
| 6 | Reusable inference pipeline & sample tests | Completed | `UsedCarPricePredictor` passed all 8 realistic & edge-case tests |
| 7 | Verification & comprehensive `README.md` | Completed | Verified subgroup accuracy & documented every decision |
| 8 | Streamlit Web App (`app.py`) | Completed | Interactive single-car, batch CSV, depreciation curve, P10–P90 range & insights UI |
| 9 | Jupyter / Colab Notebook | Completed | Runnable `notebooks/car_price_prediction.ipynb` covering the full workflow |

---

## 5. Exploratory Data Analysis (EDA) & Data Quality Audit

### Summary Statistics (Raw Dataset, `n = 15,411`)

| Feature | Mean | Std | Min | 25% | Median | 75% | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vehicle_age` (yrs) | 6.04 | 3.01 | 0.00 | 4.00 | 6.00 | 8.00 | 29.00 | 0.83 |
| `km_driven` (km) | 55,616 | 51,619 | 100 | 30,000 | 50,000 | 70,000 | 38,00,000 | **28.17** |
| `mileage` (km/l) | 19.70 | 4.17 | 4.00 | 17.00 | 19.67 | 22.70 | 33.54 | 0.11 |
| `engine` (cc) | 1,486 | 521 | 793 | 1,197 | 1,248 | 1,582 | 6,592 | 1.67 |
| `max_power` (BHP) | 100.59 | 42.97 | 38.40 | 74.00 | 88.50 | 117.30 | 626.00 | 2.49 |
| `seats` | 5.33 | 0.81 | 0.00 | 5.00 | 5.00 | 5.00 | 9.00 | 2.04 |
| `selling_price` (INR) | 7,74,971 | 8,94,128 | 40,000 | 3,85,000 | 5,56,000 | 8,25,000 | 3,95,00,000 | **10.05** |

### Linear Correlations with `selling_price`
`max_power` (**+0.7502**) > `engine` (**+0.5858**) > `mileage` (**-0.3055**) > `vehicle_age` (**-0.2419**) > `seats` (**+0.1150**) > `km_driven` (**-0.0800**, dampened by odometer data-entry outliers).

### Data Quality Issues Discovered
1. **No Missing (`NaN`) Values** — numeric strings are already stripped in `cardekho_imputated.csv` (though our inference pipeline still parses strings like `"19.7 kmpl"`, `"1197 CC"`, `"82 bhp"` defensively).
2. **167 Exact Duplicate Rows** (excluding `Unnamed: 0`) — removed prior to splitting to eliminate train-test leakage. *(1,416 rows share identical features with different prices, reflecting authentic condition/city/negotiation variance.)*
3. **Brand Casing Collision:** `ISUZU` (2 rows) and `Isuzu` were stored as distinct labels (`MUX` was the only model appearing under two brands). Fixed by normalizing `'ISUZU'` → `'Isuzu'` (32 → **31 unique brands**).
4. **Impossible `seats == 0` (2 rows):** `Honda City` (₹1.15L) and `Nissan Kicks` (₹11.54L) had `0` seats — replaced with `NaN` and imputed to mode/median (`5`).
5. **Odometer Data-Entry Errors (`km_driven > 500,000` km, 12 rows):** Several listings clearly pasted the price into `km_driven` (e.g., Renault Duster `km=850,000` & `price=850,000`; Toyota Innova `km=950,000` & `price=950,000`; Skoda Rapid `km=675,000` & `price=675,000`; Mahindra XUV500 `km=38,00,000`).
6. **Extreme Right-Skew & Rare Luxury Brands:** `selling_price` skewness = **10.05** (`log1p` skewness = **0.57**). Seven listings exceed ₹1 Cr, and 7 brands have ≤ 5 listings (`Ferrari`, `Rolls-Royce`, `Mercedes-AMG`, `Force` have `n = 1` each; `Maserati` = 2; `Bentley` = 3; raw `ISUZU` = 2).

### EDA Visuals
![Target Distribution](outputs/figures/01_target_distribution.png)
![Correlation Heatmap](outputs/figures/02_correlation_heatmap.png)
![Numerical Relationships](outputs/figures/03_numerical_relationships.png)
![Categorical Distributions](outputs/figures/04_categorical_distributions.png)
![Brand Analysis](outputs/figures/05_brand_analysis.png)

---

## 6. Preprocessing & Feature Engineering Pipeline

Implemented in [`src/preprocessing.py`](src/preprocessing.py) as a fully self-contained, leakage-free `scikit-learn` `Pipeline`:

1. **Raw Cleaning (`clean_raw_dataframe`):** Drops `Unnamed: 0` and `car_name`; strips whitespace; normalizes `ISUZU`/`isuzu` → `Isuzu`; parses numeric units via regex (`kmpl`, `CC`, `bhp`, commas); converts impossible values (`seats <= 0`, negative readings, zero mileage/engine/power) to `NaN`; removes exact duplicates during training.
2. **Quantile-Stratified 80/20 Split:** Stratified across **10 price-quantile bins** (`random_state=42`):
   - **Train set:** `12,195` rows | Median **₹5,59,000** | IQR ₹3,85,000 – ₹8,25,000 | Max ₹2,42,00,000
   - **Test set:** `3,049` rows | Median **₹5,58,000** | IQR ₹3,80,000 – ₹8,15,000 | Max ₹3,95,00,000 *(contains the single unseen `Ferrari GTC4Lusso` & `Mercedes-AMG C`)*
3. **ColumnTransformer (15 final features for the selected winning model):**
   - **Numerical (6):** `vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats` → `SimpleImputer(strategy='median')` → `StandardScaler()`
   - **Low-Cardinality Categorical (3 → 7 OHE columns):** `seller_type`, `fuel_type`, `transmission_type` → `SimpleImputer(strategy='most_frequent')` → `OneHotEncoder(drop='first', handle_unknown='ignore')`
   - **High-Cardinality Categorical (2):** `brand`, `model` → `SimpleImputer(strategy='most_frequent')` → `TargetEncoder(target_type='continuous', smooth='auto', cv=KFold(5, shuffle=True, random_state=42))` *(zero target leakage, smooth shrinkage for rare/unseen categories!)*

---

## 7. Training, Ablation Study & Test Evaluation Report

### 7.1 5-Fold Cross-Validation Ablation Study (`n_estimators = 200` baseline)

| Experiment | Target | Features | High-Card Encoder | `km_cap` | CV RMSE (INR) | CV MAE (INR) | CV R² | CV MAPE |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| A1 | Raw | Base (15) | `TargetEncoder(cv=5)` | 500k | ₹2,44,989 ± ₹86,940 | ₹97,846 | 0.9134 | 13.33% |
| A2 | Raw | +Engineered (17)* | `TargetEncoder(cv=5)` | 500k | ₹2,45,647 ± ₹87,380 | ₹98,373 | 0.9131 | 13.35% |
| A3 | Raw | Base (15) | `OrdinalEncoder` | 500k | ₹2,53,937 ± ₹81,775 | ₹1,03,054 | 0.9077 | 13.88% |
| A4 | `log1p` | Base (15) | `TargetEncoder(cv=5)` | 500k | ₹2,65,607 ± ₹1,29,769 | ₹98,255 | 0.8957 | **13.02%** |
| A5 | `log1p` | Base (15) | `OrdinalEncoder` | 500k | ₹2,57,476 ± ₹94,550 | ₹1,01,421 | 0.9053 | 13.44% |
| **A6** | **Raw** | **Base (15)** | **`TargetEncoder(cv=5)`** | **None** | **₹2,44,895 ± ₹86,908** | **₹97,840** | **0.9135** | 13.33% |

*\*Engineered features tested in A2: `km_per_year = km_driven / max(vehicle_age, 1)` and `power_to_engine = max_power / engine`.*

### 7.2 Hyperparameter Tuning (`RandomizedSearchCV`, 20 candidates × 5-Fold CV)
Best hyperparameters discovered independently for both target strategies:
- **`n_estimators`:** `300`
- **`max_depth`:** `18`
- **`max_features`:** `0.6` (9 of 15 features per split)
- **`min_samples_split`:** `2`
- **`min_samples_leaf`:** `1`
- **`max_samples`:** `None` (full bootstrap sample)

| Candidate | Best 5-Fold CV RMSE | Winner? |
| :--- | ---: | :---: |
| **Tuned RF (Base Feats, Raw Target)** | **₹2,43,733** | **Selected** |
| Tuned RF (Base Feats, `log1p` Target) | ₹2,63,001 | Saved as `_alt` |

*(Selected strictly by 5-fold CV RMSE on the training set — zero test-set peeking!)*

### 7.3 Full Train vs. Test Evaluation Report

| Model | Split | `n` | RMSE (INR) | MAE (INR) | Median AE (INR) | R² | MAPE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline RF (Raw, untuned) | Train | 12,195 | ₹1,37,657 | ₹55,681 | ₹30,680 | 0.9733 | 7.87% |
| Baseline RF (Raw, untuned) | Test **≤ ₹1 Cr** | 3,048 | ₹1,88,235 | ₹93,858 | ₹53,833 | 0.9473 | 13.16% |
| Baseline RF (Raw, untuned) | Test ALL* | 3,049 | ₹4,78,908 | ₹1,01,803 | ₹53,860 | 0.8029 | 13.18% |
| **Tuned RF (Raw — WINNER)** | **Train** | **12,195** | **₹1,53,512** | **₹59,224** | **₹34,637** | **0.9668** | **8.54%** |
| **Tuned RF (Raw — WINNER)** | **Test ≤ ₹1 Cr** | **3,048** | **₹1,76,942** | **₹91,827** | **₹53,726** | **0.9534** | **12.98%** |
| **Tuned RF (Raw — WINNER)** | **Test ALL\*** | **3,049** | **₹5,18,062** | **₹1,00,615** | **₹53,781** | **0.7693** | **13.00%** |
| Tuned RF (`log1p` — Alt) | Train | 12,195 | ₹1,76,107 | ₹58,778 | ₹34,099 | 0.9563 | 8.16% |
| Tuned RF (`log1p` — Alt) | Test ≤ ₹1 Cr | 3,048 | ₹1,84,903 | ₹92,357 | **₹52,754** | 0.9491 | **12.67%** |
| Tuned RF (`log1p` — Alt) | Test ALL* | 3,049 | ₹6,07,855 | ₹1,02,813 | ₹52,768 | 0.6825 | 12.69% |

*\*`Test ALL` includes **1 single extreme exotic car** (`Ferrari GTC4Lusso`, actual **₹3.95 Cr**, predicted **₹1.26 Cr**, residual **₹2.69 Cr**). Because `Ferrari` has only 1 row in the entire dataset and landed in the test set (max training price is ₹2.42 Cr), that single row inflates RMSE by **+₹3,41,120** and lowers R² by **−0.1841**. Notice Median AE shifts by only **₹55** (₹53,726 → ₹53,781)!*

### 7.4 Overfitting / Generalization Check
Tuning `max_depth=18` and `max_features=0.6` **narrowed the train-test gap** compared to the untuned baseline:
- Train R² dropped intentionally from `0.9733` → `0.9668`
- **Test ≤ ₹1 Cr R² rose** from `0.9473` → **`0.9534`**
- **Test ≤ ₹1 Cr RMSE fell** by **₹11,293** (₹1,88,235 → ₹1,76,942)

### 7.5 Practical Tolerance Hit Rates (Test ≤ ₹1 Cr, `n = 3,048`)
- Within **±10%** of actual price: **50.7%**
- Within **±15%** of actual price: **69.4%**
- Within **±20%** of actual price: **81.4%**
- Within **±₹1,00,000** absolute error: **74.8%**

### 7.6 Subgroup Test Performance (Test ≤ ₹1 Cr)

**By Price Tier:**

| Price Segment | Count | MAE (INR) | Median AE (INR) | RMSE (INR) | MAPE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| < ₹3L | 442 | ₹43,995 | ₹33,867 | ₹57,492 | 20.89% |
| ₹3L – ₹6L | 1,271 | ₹56,846 | ₹45,925 | ₹80,665 | 12.63% |
| ₹6L – ₹10L | 839 | ₹75,749 | ₹57,267 | ₹1,05,467 | **9.95%** |
| ₹10L – ₹25L | 383 | ₹1,79,225 | ₹1,40,622 | ₹2,40,180 | 12.06% |
| ₹25L – ₹1Cr | 113 | ₹4,95,516 | ₹3,26,573 | ₹6,93,019 | 11.59% |
| > ₹1Cr (Ferrari)* | 1 | ₹2,68,86,540 | ₹2,68,86,540 | ₹2,68,86,540 | 68.07% |

**By Fuel, Transmission & Seller Type (Test ≤ ₹1 Cr):**

| Group | Category | Count | R² | MAE (INR) | MAPE |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Fuel | `Petrol` | 1,545 | 0.9397 | ₹63,669 | 12.29% |
| Fuel | `Diesel` | 1,435 | **0.9531** | ₹1,24,414 | 13.74% |
| Fuel | `CNG` | 57 | 0.7953 | ₹44,596 | **10.95%** |
| Fuel | `LPG` | 11 | 0.7204 | ₹40,312 | 21.17% |
| Transmission | `Manual` | 2,434 | 0.9146 | ₹67,160 | 13.27% |
| Transmission | `Automatic` | 614 | **0.9431** | ₹1,89,610 | **11.85%** |
| Seller | `Dealer` | 1,916 | 0.9510 | ₹1,03,525 | 12.82% |
| Seller | `Individual` | 1,098 | **0.9600** | ₹72,494 | 13.36% |
| Seller | `Trustmark Dealer` | 34 | 0.9028 | ₹56,913 | **9.61%** |

---

## 8. Model Explainability & Error Analysis

Both impurity-based **MDI (Mean Decrease in Impurity)** and model-agnostic **Permutation Importance** on the holdout test set (≤ ₹1 Cr) identify the same core pricing drivers:

| Rank | Feature | MDI Importance (%) | Perm. RMSE Increase (≤ ₹1 Cr) | Perm. Std |
| :---: | :--- | ---: | ---: | ---: |
| 1 | `max_power` | **42.81%** | **+₹4,59,458** | ±₹11,353 |
| 2 | `vehicle_age` | 12.44% | **+₹3,08,901** | ±₹8,525 |
| 3 | `model` | 23.41% | **+₹2,48,009** | ±₹2,599 |
| 4 | `brand` | 7.75% | +₹63,339 | ±₹3,395 |
| 5 | `km_driven` | 5.79% | +₹56,464 | ±₹5,405 |
| 6 | `engine` | 5.21% | +₹17,939 | ±₹757 |
| 7 | `mileage` | 1.58% | +₹16,118 | ±₹2,241 |
| 8 | `fuel_type` | 0.18% *(sum)* | +₹3,170 | ±₹1,026 |
| 9 | `transmission_type` | 0.26% | +₹2,685 | ±₹354 |
| 10 | `seats` | 0.33% | +₹1,149 | ±₹218 |
| 11 | `seller_type` | 0.22% | +₹814 | ±₹314 |

**Insight:** The top 6 features (`max_power`, `model`, `vehicle_age`, `brand`, `km_driven`, `engine`) account for **97.4%** of total tree variance reduction. Notice `vehicle_age` rises from **#3 (MDI)** to **#2 (Permutation Importance)** — classic evidence that MDI mildly over-credits high-cardinality features (`model`) relative to true out-of-sample depreciation sensitivity.

### Top 5 Largest Test Residuals (Full Transparency)

| Brand & Model | Age | km | Power (BHP) | Actual (INR) | Predicted (INR) | Abs Error | % Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ferrari GTC4Lusso | 2 | 3,800 | 601.0 | ₹3,95,00,000 | ₹1,26,13,460 | ₹2,68,86,540 | 68.1% |
| Land Rover Rover | 4 | 9,500 | 296.0 | ₹92,00,000 | ₹69,28,717 | ₹22,71,283 | 24.7% |
| Mercedes-Benz GL-Class | 3 | 15,000 | 362.0 | ₹60,00,000 | ₹81,05,353 | ₹21,05,353 | 35.1% |
| Bentley Continental | 9 | 37,500 | 600.0 | ₹52,00,000 | ₹70,40,983 | ₹18,40,983 | 35.4% |
| BMW 5 Series | 3 | 30,660 | 187.7 | ₹55,95,000 | ₹37,68,158 | ₹18,26,842 | 32.7% |

*(Every large absolute error occurs in ultra-luxury / exotic segments where optional trim packages, accident history, and small sample counts create wide price dispersion.)*

### Diagnostic Visuals
![Feature Importance](outputs/figures/06_feature_importance.png)
![Actual vs Predicted & Residuals](outputs/figures/07_actual_vs_predicted_residuals.png)
![Error by Price Segment](outputs/figures/08_error_by_segment.png)

---

## 9. Sample Car Valuation & Edge-Case Inference Tests

Verified via [`src/predict.py`](src/predict.py) (`UsedCarPricePredictor`), outputting raw dictionaries including messy strings, commas, casing collisions, impossible zeros, missing values, and unseen brands:

| Car | Age | km Driven | Fuel / Trans | Engine / Power | Seats | Predicted Price |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **Maruti Swift** | 4 | 35,000 | Petrol / Manual | `1197 CC` / `81.80 bhp` | 5 | **₹5,27,037 (₹5.27 L)** |
| **Hyundai Creta** | 3 | 28,000 | Diesel / Automatic | `1493 CC` / `113.4 bhp` | 5 | **₹11,63,403 (₹11.63 L)** |
| **Honda City** | 7 | 68,000 | Petrol / Manual | 1497 / 117.3 | 5 | **₹5,45,899 (₹5.46 L)** |
| **Toyota Innova** | 5 | 75,000 | Diesel / Manual | 2494 / 100.6 | 7 | **₹10,48,773 (₹10.49 L)** |
| **BMW 3 Series** | 4 | 32,000 | Diesel / Automatic | 1995 / 188.0 | 5 | **₹30,45,163 (₹30.45 L)** |
| **Maruti Alto** | 10 | 90,000 | Petrol / Manual | 796 / 47.3 | 5 | **₹1,75,516 (₹1.76 L)** |
| *Edge Case 1:* `ISUZU MUX` | 3 | `"42,000"` | Diesel / Automatic | `2999 CC` / `174.3 bhp` | `0`→5 | **₹30,00,100 (₹30.00 L)** |
| *Edge Case 2:* `Rivian R1S` *(unseen)* | 2 | 15,000 | Electric / Automatic | 2000 / 250.0 | 7 (`mileage=None`) | **₹50,43,220 (₹50.43 L)** |

All sanity assertions passed (`Alto < Swift < BMW`, zero NaNs, strictly positive valuations, graceful handling of messy/unseen inputs).

---

## 10. Decision-Making Report (Evidence-Backed Choices)

| Decision Area | Choice Made | Alternatives Tested / Considered | Evidence & Rationale |
| :--- | :--- | :--- | :--- |
| **Algorithm** | `RandomForestRegressor` | Specified by problem statement | Captures non-linear interactions (`max_power × vehicle_age × model`), robust to unscaled outliers, low variance via bagging. |
| **Duplicate Handling** | Drop 167 exact duplicate rows before splitting | Keep all 15,411 rows | Prevents identical listings appearing in both train and test sets (eliminates data leakage & inflated test scores). |
| **Brand Hygiene** | Merge `'ISUZU'` → `'Isuzu'` | Leave 32 raw brands | Reference artifact split them (`ISUZU` = ₹18.98L, `Isuzu` = ₹11.82L). Merging eliminates artificial brand fragmentation. |
| **Impossible `seats == 0`** | Convert to `NaN` → median impute (`5`) | Leave as `0` | Physically impossible for `Honda City` and `Nissan Kicks`. Safe imputation handles future bad inputs identically. |
| **`km_driven` Upper Cap** | **No cap** (A6) | Cap at 500,000 km (A1) | Tested directly via 5-fold CV: uncapped (`₹2,44,895`) tied/slightly beat capped (`₹2,44,989`). Trees isolate extreme odometer values into leaf nodes naturally without hurting splits. |
| **Engineered Features** | **Keep 15 base features** | Add `km_per_year` & `power_to_engine` (A2) | 5-fold CV showed base features (`₹2,44,989`) slightly beat engineered features (`₹2,45,647`). Keeping the simpler feature set reduces collinearity & maintenance burden. |
| **High-Card Encoding** | **`TargetEncoder(cv=5, smooth='auto')`** | `OrdinalEncoder` (A3), unsmoothed mean map (reference zip) | Outperformed `OrdinalEncoder` by **−₹8,948 CV RMSE** (`₹2,44,989` vs `₹2,53,937`, +0.0057 R²). Cross-fitted smoothing prevents target leakage & overfitting rare brands (`Ferrari`, `Bentley`). |
| **Low-Card Encoding** | `OneHotEncoder(drop='first', handle_unknown='ignore')` | Dummy encoding via `pd.get_dummies` | Avoids column mismatch errors at inference when unseen/subset categories appear. |
| **Feature Scaling** | Keep `StandardScaler` in `Pipeline` | Omit scaling | Random Forests are mathematically invariant to monotonic feature scaling; kept inside `Pipeline` to satisfy the project specification cleanly and allow seamless drop-in swaps with linear/SVR/KNN models. |
| **Target Transformation** | **Raw INR target** (primary); `log1p` saved as alt | `log1p` (`TransformedTargetRegressor`) | `log1p` reduced MAPE (`12.67%` vs `12.98%`) and Median AE (`₹52.8k` vs `₹53.7k`), **but** raised 5-fold CV RMSE by **+₹19,268** (`₹2,63,001` vs `₹2,43,733`) and Test ≤ ₹1 Cr RMSE by **+₹7,961** due to Jensen's inequality back-transform compression on luxury cars. |
| **Split Strategy** | 80/20 **quantile-stratified** (10 bins) | Plain random split | Guarantees train and test share identical price distributions (train median ₹5.59L vs test median ₹5.58L). |
| **Model Selection** | Select strictly via **5-fold CV RMSE** | Pick by test-set score | Zero test-set peeking guarantees honest generalization estimates. |
| **Evaluation Reporting** | Report **BOTH** `Test ALL` and `Test ≤ ₹1 Cr` | Report only one | Prevents hiding limitations (single ₹3.95 Cr Ferrari) while accurately reflecting the 99.97% typical Indian used-car market. |
| **Persistence** | `joblib.dump(..., compress=3)` full `Pipeline` | 5 separate uncompressed `.pkl` files | **47.03 MB** vs **228.9 MB** reference (**79.5% smaller**), zero train/serve skew, native scikit-learn 1.9.1 compatibility. |

---

## 11. Comparison with Provided Reference Artifacts

| Aspect | Provided Reference (`Model_Artifacts (1).zip`) | Our Rebuilt Pipeline (`models/car_price_pipeline.joblib`) |
| :--- | :--- | :--- |
| **scikit-learn Version** | 1.6.1 *(triggers `InconsistentVersionWarning` on 1.9.1)* | **1.9.1** *(clean, native)* |
| **Artifact Structure** | 5 separate `.pkl` files (`model`, `scaler`, `brand_map`, `model_map`, `cols`) | **1 single self-contained `Pipeline`** |
| **Model File Size** | **228.9 MB** uncompressed (`car_price_model.pkl`) | **47.03 MB** compressed (**79.5% smaller**) |
| **Hyperparameters** | `n_estimators=500`, `max_depth=15`, `max_features=7` | **`n_estimators=300`, `max_depth=18`, `max_features=0.6` (9)** |
| **Brand Hygiene** | `ISUZU` and `Isuzu` **split** as two separate brands | **Merged** into single `Isuzu` brand (31 unique) |
| **Model Mapping** | 118 / 120 models mapped; unsmoothed mean target encoding | **All train models** via `TargetEncoder(cv=5, smooth='auto')` |
| **Leakage Protection** | Unsmoothed mean mapping risks memorizing single-row brands | Out-of-fold cross-fitted target encoding + duplicate removal |
| **Inference Robustness** | Expects pre-cleaned numeric matrix matching 15 exact columns | Accepts raw dicts, units (`kmpl`/`CC`/`bhp`), commas, missing & unseen categories |

> **Why we did not report a direct holdout score for `reference_artifacts/car_price_model.pkl`:** The reference zip does not include the original train/test split indices. Scoring it on our test split would mix its training rows into our test set (leakage), which would produce a misleadingly optimistic score.

---

## 12. How to Reproduce & Run Inference

### Launch the Streamlit Web App (from ANY directory — no `cd` required)
```powershell
python -m streamlit run "C:\Users\User\OneDrive\Documents\python\project\Car Price Prediction\app.py"
```
**Features inside `app.py`:**
- **Single Car Valuation:** Cascading Brand → Model auto-filled specs, custom/unseen car mode, model switcher (Primary Raw-Target vs Alternative `log1p`-Target), **80% tree-ensemble price range (P10–P90 across 300 trees)**, projected **0–15 yr depreciation curve**, and closest real CarDekho listings.
- **Batch CSV Valuation:** Upload any CSV (including messy units like `"19.7 kmpl"`, `"1197 CC"`, `"82 bhp"`), download a template CSV, and export scored predictions.
- **Model Insights & EDA:** Live metrics, ablation study, train/test table, segment errors, and all 8 figures.

### Run Sample Predictions (from ANY directory)
```powershell
Push-Location "C:\Users\User\OneDrive\Documents\python\project\Car Price Prediction"; python src\predict.py; Pop-Location
```

### Run the Full Pipeline (from project folder)
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Phase 2: EDA & plots
python src/eda.py

# 3. Verify Phase 3: Preprocessing & split
python src/preprocessing.py

# 4. Run Phase 4: Ablation study, hyperparameter tuning & model saving
python src/train.py

# 5. Run Phase 5: Explainability & error diagnostics
python src/explain.py

# 6. Run Phase 6: Sample & edge-case inference verification
python src/predict.py

# 7. Launch Streamlit Web App
python -m streamlit run app.py
```

### Jupyter / Google Colab Notebook
Open [`notebooks/car_price_prediction.ipynb`](notebooks/car_price_prediction.ipynb) directly in Jupyter Notebook, VS Code, or Google Colab.

### Quick Python Inference Example
```python
import sys
sys.path.append("src")
from predict import UsedCarPricePredictor

predictor = UsedCarPricePredictor("models/car_price_pipeline.joblib")
result = predictor.predict({
    "car_name": "Hyundai Creta",
    "brand": "Hyundai",
    "model": "Creta",
    "vehicle_age": 3,
    "km_driven": "28,000",
    "seller_type": "Dealer",
    "fuel_type": "Diesel",
    "transmission_type": "Automatic",
    "mileage": "18.5 kmpl",
    "engine": "1493 CC",
    "max_power": "113.4 bhp",
    "seats": 5,
})
print(result[["car_name", "predicted_price_inr", "predicted_price_lakhs"]])
```

---

## 13. Limitations & Future Work

1. **Ultra-Luxury / Exotic Extrapolation:** Tree ensembles cannot predict above the highest training target (₹2.42 Cr). Rare supercars (Ferrari, Rolls-Royce, Bentley) require either dedicated luxury datasets or a parametric model.
2. **Unobserved Vehicle Factors:** Condition score, accident history, service records, owner count, registration city/state, insurance status, and exact variant trim are absent from `cardekho_imputated.csv` — creating an irreducible variance floor (1,416 identical-spec rows have different prices).
3. **Future Enhancements:**
   - Benchmark **Gradient Boosted Trees** (`HistGradientBoostingRegressor`, `XGBoost`, `LightGBM`, `CatBoost` with native categorical handling).
   - Add REST API serving (`FastAPI`) and cloud deployment (e.g., Streamlit Community Cloud) for public access.
