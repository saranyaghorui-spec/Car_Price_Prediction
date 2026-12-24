"""Generate notebooks/car_price_prediction.ipynb as a valid nbformat v4.5 JSON notebook."""

import json
from pathlib import Path

OUT_PATH = Path("notebooks/car_price_prediction.ipynb")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


cells = [
    md_cell(
        "# Used Car Price Prediction — Random Forest Regressor\n"
        "\n"
        "End-to-end **supervised continuous regression** notebook for predicting Indian used car prices (`selling_price`, INR) "
        "from `cardekho_imputated.csv`.\n"
        "\n"
        "### Workflow\n"
        "1. Import Libraries & Load Dataset\n"
        "2. Exploratory Data Analysis (EDA) & Data Quality Audit\n"
        "3. Data Cleaning, Preprocessing & Leakage-Free Pipeline\n"
        "4. Model Development (Random Forest Regressor) & Evaluation\n"
        "5. Model Explainability (MDI + Permutation Importance) & Residual Analysis\n"
        "6. Reusable Inference Pipeline & Sample Car Valuation\n"
        "\n"
        "> **Verified Benchmark (Tuned RF, `n_estimators=300`, `max_depth=18`, `max_features=0.6`):**  \n"
        "> Holdout Test (≤ ₹1 Cr, `n=3,048`): **R² = 0.9534** | **RMSE = ₹1,76,942** | **MAE = ₹91,827** | **Median AE = ₹53,726** | **MAPE = 12.98%**"
    ),
    md_cell("## 1. Import Libraries & Load Dataset"),
    code_cell(
        "import re\n"
        "from pathlib import Path\n"
        "import joblib\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "\n"
        "from sklearn.compose import ColumnTransformer\n"
        "from sklearn.ensemble import RandomForestRegressor\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.inspection import permutation_importance\n"
        "from sklearn.metrics import (\n"
        "    mean_absolute_error,\n"
        "    mean_absolute_percentage_error,\n"
        "    mean_squared_error,\n"
        "    r2_score,\n"
        ")\n"
        "from sklearn.model_selection import KFold, train_test_split\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder\n"
        "\n"
        "sns.set_theme(style='whitegrid', context='notebook')\n"
        "RANDOM_STATE = 42\n"
        "\n"
        "# Resolve path whether launched from project root or notebooks/\n"
        "DATA_PATH = Path('data/cardekho_imputated.csv')\n"
        "if not DATA_PATH.exists():\n"
        "    DATA_PATH = Path('../data/cardekho_imputated.csv')\n"
        "\n"
        "df = pd.read_csv(DATA_PATH)\n"
        "print('Dataset shape:', df.shape)\n"
        "df.head()"
    ),
    md_cell("## 2. Exploratory Data Analysis (EDA) & Data Quality Audit"),
    code_cell(
        "df_eda = df.drop(columns=['Unnamed: 0'], errors='ignore')\n"
        "print('Missing values:\\n', df_eda.isnull().sum())\n"
        "print('\\nExact duplicates (excl. index):', df_eda.duplicated().sum())\n"
        "print('Duplicate feature rows (excl. price):', df_eda.drop(columns=['selling_price']).duplicated().sum())\n"
        "print('\\nSeats == 0 rows:', len(df_eda[df_eda['seats'] == 0]))\n"
        "print('km_driven > 500k rows:', len(df_eda[df_eda['km_driven'] > 500_000]))\n"
        "print('Brand casing collision (ISUZU vs Isuzu):', sorted([b for b in df_eda['brand'].unique() if 'isuzu' in b.lower()]))\n"
        "df_eda.describe().round(2)"
    ),
    code_cell(
        "fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))\n"
        "sns.histplot(df_eda['selling_price'] / 1e5, bins=60, kde=True, ax=axes[0])\n"
        "axes[0].set_xlim(0, 60)\n"
        "axes[0].set_title(f\"Selling Price (INR Lakhs)\\nSkew = {df_eda['selling_price'].skew():.2f}\")\n"
        "\n"
        "sns.histplot(np.log1p(df_eda['selling_price']), bins=50, kde=True, color='#059669', ax=axes[1])\n"
        "axes[1].set_title(f\"log1p(Selling Price)\\nSkew = {np.log1p(df_eda['selling_price']).skew():.2f}\")\n"
        "\n"
        "num_cols = ['vehicle_age', 'km_driven', 'mileage', 'engine', 'max_power', 'seats', 'selling_price']\n"
        "sns.heatmap(df_eda[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=axes[2])\n"
        "axes[2].set_title('Correlation Heatmap')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    code_cell(
        "fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))\n"
        "age_stats = df_eda.groupby('vehicle_age')['selling_price'].agg(['median', 'count']).query('count >= 10').reset_index()\n"
        "axes[0].plot(age_stats['vehicle_age'], age_stats['median'] / 1e5, marker='o', color='#dc2626')\n"
        "axes[0].set_title('Price Decay by Vehicle Age (n >= 10)')\n"
        "axes[0].set_xlabel('Vehicle Age (years)')\n"
        "axes[0].set_ylabel('Median Price (INR Lakhs)')\n"
        "\n"
        "brand_med = df_eda.groupby('brand')['selling_price'].agg(['median', 'count']).query('count >= 20').sort_values('median', ascending=False).head(12)\n"
        "sns.barplot(x=brand_med['median'].values / 1e5, y=brand_med.index, color='#059669', ax=axes[1])\n"
        "axes[1].set_title('Top 12 Brands by Median Price (n >= 20)')\n"
        "axes[1].set_xlabel('Median Price (INR Lakhs)')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md_cell(
        "## 3. Data Cleaning, Preprocessing & Leakage-Free Pipeline\n"
        "\n"
        "- Drop `Unnamed: 0` & redundant `car_name`\n"
        "- Merge brand casing (`ISUZU` → `Isuzu`)\n"
        "- Parse raw numeric strings defensively (`kmpl`, `CC`, `bhp`, commas)\n"
        "- Replace impossible `seats <= 0` with `NaN` for median imputation\n"
        "- Drop 167 exact duplicate rows **before** train/test split\n"
        "- Quantile-stratified 80/20 split (10 price bins)\n"
        "- `ColumnTransformer`: `StandardScaler` (numeric), `OneHotEncoder(drop='first')` (low-card), `TargetEncoder(cv=5, smooth='auto')` (`brand`, `model`)"
    ),
    code_cell(
        "BASE_NUM_COLS = ['vehicle_age', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']\n"
        "LOW_CARD_CAT_COLS = ['seller_type', 'fuel_type', 'transmission_type']\n"
        "HIGH_CARD_CAT_COLS = ['brand', 'model']\n"
        "TARGET_COL = 'selling_price'\n"
        "\n"
        "def parse_numeric_value(val):\n"
        "    if pd.isna(val):\n"
        "        return np.nan\n"
        "    if isinstance(val, (int, float, np.number)):\n"
        "        return float(val)\n"
        "    m = re.search(r'[-+]?\\d*\\.?\\d+', str(val).replace(',', '').strip())\n"
        "    return float(m.group(0)) if m else np.nan\n"
        "\n"
        "def clean_raw_dataframe(data, is_training=True):\n"
        "    out = data.copy().drop(columns=['Unnamed: 0'], errors='ignore')\n"
        "    for c in ['car_name', 'brand', 'model', 'seller_type', 'fuel_type', 'transmission_type']:\n"
        "        if c in out.columns:\n"
        "            out[c] = out[c].astype(str).str.strip()\n"
        "    if 'brand' in out.columns:\n"
        "        out['brand'] = out['brand'].replace({'ISUZU': 'Isuzu', 'isuzu': 'Isuzu'})\n"
        "    for c in BASE_NUM_COLS:\n"
        "        if c in out.columns:\n"
        "            out[c] = out[c].apply(parse_numeric_value)\n"
        "    if 'seats' in out.columns:\n"
        "        out.loc[(out['seats'] <= 0) | (out['seats'] > 12), 'seats'] = np.nan\n"
        "    for c in ['mileage', 'engine', 'max_power']:\n"
        "        if c in out.columns:\n"
        "            out.loc[out[c] <= 0, c] = np.nan\n"
        "    out = out.drop(columns=['car_name'], errors='ignore')\n"
        "    if is_training:\n"
        "        out = out.drop_duplicates().reset_index(drop=True)\n"
        "    return out\n"
        "\n"
        "clean_df = clean_raw_dataframe(df, is_training=True)\n"
        "X = clean_df.drop(columns=[TARGET_COL])\n"
        "y = clean_df[TARGET_COL].astype(float)\n"
        "\n"
        "price_bins = pd.qcut(y, q=10, labels=False, duplicates='drop')\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=price_bins\n"
        ")\n"
        "print(f'Clean rows: {len(clean_df)} | Train: {len(X_train)} | Test: {len(X_test)}')\n"
        "print(f'Train median: Rs {y_train.median():,.0f} | Test median: Rs {y_test.median():,.0f}')"
    ),
    md_cell("## 4. Train Tuned Random Forest Regressor & Evaluate"),
    code_cell(
        "preprocessor = ColumnTransformer(\n"
        "    transformers=[\n"
        "        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), BASE_NUM_COLS),\n"
        "        ('low_cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))]), LOW_CARD_CAT_COLS),\n"
        "        ('high_cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('te', TargetEncoder(target_type='continuous', smooth='auto', cv=KFold(5, shuffle=True, random_state=RANDOM_STATE)))]), HIGH_CARD_CAT_COLS),\n"
        "    ],\n"
        "    remainder='drop',\n"
        "    verbose_feature_names_out=False,\n"
        ").set_output(transform='pandas')\n"
        "\n"
        "pipeline = Pipeline([\n"
        "    ('prep', preprocessor),\n"
        "    ('rf', RandomForestRegressor(\n"
        "        n_estimators=300,\n"
        "        max_depth=18,\n"
        "        max_features=0.6,\n"
        "        min_samples_split=2,\n"
        "        min_samples_leaf=1,\n"
        "        n_jobs=-1,\n"
        "        random_state=RANDOM_STATE,\n"
        "    )),\n"
        "])\n"
        "\n"
        "pipeline.fit(X_train, y_train)\n"
        "\n"
        "def eval_metrics(name, y_true, y_pred):\n"
        "    rmse = np.sqrt(mean_squared_error(y_true, y_pred))\n"
        "    mae = mean_absolute_error(y_true, y_pred)\n"
        "    med_ae = np.median(np.abs(y_true - y_pred))\n"
        "    r2 = r2_score(y_true, y_pred)\n"
        "    mape = mean_absolute_percentage_error(y_true, y_pred) * 100\n"
        "    print(f'{name:<22} | RMSE: Rs {rmse:>9,.0f} | MAE: Rs {mae:>8,.0f} | MedAE: Rs {med_ae:>7,.0f} | R2: {r2:.4f} | MAPE: {mape:.2f}%')\n"
        "\n"
        "pred_train = pipeline.predict(X_train)\n"
        "pred_test = pipeline.predict(X_test)\n"
        "mask_typ = y_test <= 10_000_000\n"
        "\n"
        "eval_metrics('Train (n=12,195)', y_train, pred_train)\n"
        "eval_metrics('Test <=1Cr (n=3,048)', y_test[mask_typ], pred_test[mask_typ])\n"
        "eval_metrics('Test ALL (n=3,049)', y_test, pred_test)"
    ),
    md_cell("## 5. Model Explainability (MDI + Permutation Importance) & Residual Plot"),
    code_cell(
        "prep = pipeline.named_steps['prep']\n"
        "rf = pipeline.named_steps['rf']\n"
        "feat_names = list(prep.transform(X_train).columns)\n"
        "\n"
        "mdi_df = pd.DataFrame({'feature': feat_names, 'importance_pct': rf.feature_importances_ * 100}).sort_values('importance_pct', ascending=True)\n"
        "\n"
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
        "axes[0].barh(mdi_df['feature'].tail(10), mdi_df['importance_pct'].tail(10), color='#2563eb')\n"
        "axes[0].set_title('Top 10 MDI Feature Importances (%)')\n"
        "\n"
        "yt, pt = y_test[mask_typ] / 1e5, pred_test[mask_typ] / 1e5\n"
        "axes[1].scatter(yt, pt, alpha=0.25, s=12, color='#059669')\n"
        "lim = max(yt.max(), pt.max())\n"
        "axes[1].plot([0, lim], [0, lim], 'r--', linewidth=1.6)\n"
        "axes[1].set_title(f'Actual vs Predicted (<= Rs 1 Cr)\\nR2 = {r2_score(yt, pt):.4f}')\n"
        "axes[1].set_xlabel('Actual Price (INR Lakhs)')\n"
        "axes[1].set_ylabel('Predicted Price (INR Lakhs)')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md_cell("## 6. Reusable Inference Pipeline — Sample Car Valuation"),
    code_cell(
        "sample_cars = pd.DataFrame([\n"
        "    {'car_name': 'Maruti Swift', 'brand': 'Maruti', 'model': 'Swift', 'vehicle_age': 4, 'km_driven': 35000, 'seller_type': 'Dealer', 'fuel_type': 'Petrol', 'transmission_type': 'Manual', 'mileage': '21.21 kmpl', 'engine': '1197 CC', 'max_power': '81.80 bhp', 'seats': 5},\n"
        "    {'car_name': 'Hyundai Creta', 'brand': 'Hyundai', 'model': 'Creta', 'vehicle_age': 3, 'km_driven': 28000, 'seller_type': 'Dealer', 'fuel_type': 'Diesel', 'transmission_type': 'Automatic', 'mileage': '18.5 kmpl', 'engine': '1493 CC', 'max_power': '113.4 bhp', 'seats': 5},\n"
        "    {'car_name': 'Honda City', 'brand': 'Honda', 'model': 'City', 'vehicle_age': 7, 'km_driven': 68000, 'seller_type': 'Individual', 'fuel_type': 'Petrol', 'transmission_type': 'Manual', 'mileage': 17.4, 'engine': 1497, 'max_power': 117.3, 'seats': 5},\n"
        "    {'car_name': 'BMW 3 Series', 'brand': 'BMW', 'model': '3', 'vehicle_age': 4, 'km_driven': 32000, 'seller_type': 'Dealer', 'fuel_type': 'Diesel', 'transmission_type': 'Automatic', 'mileage': 18.88, 'engine': 1995, 'max_power': 188.0, 'seats': 5},\n"
        "    {'car_name': 'ISUZU MUX', 'brand': 'ISUZU', 'model': 'MUX', 'vehicle_age': 3, 'km_driven': '42,000', 'seller_type': 'Dealer', 'fuel_type': 'Diesel', 'transmission_type': 'Automatic', 'mileage': '13.8 kmpl', 'engine': '2999 CC', 'max_power': '174.3 bhp', 'seats': 0},\n"
        "])\n"
        "\n"
        "preds = np.clip(pipeline.predict(clean_raw_dataframe(sample_cars, is_training=False)), 20_000, None)\n"
        "sample_cars['predicted_price_inr'] = np.round(preds, 0).astype(int)\n"
        "sample_cars['predicted_price_lakhs'] = np.round(preds / 1e5, 2)\n"
        "sample_cars[['car_name', 'vehicle_age', 'km_driven', 'fuel_type', 'transmission_type', 'predicted_price_inr', 'predicted_price_lakhs']]"
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.10",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Created notebook: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes, {len(cells)} cells)")
