"""Phase 6: Reusable Inference Pipeline for Used Car Price Prediction.

Accepts raw vehicle dictionaries or DataFrames (including messy string units like
'22.5 kmpl', '1197 CC', '88.5 bhp', commas in km_driven, or 'ISUZU' casing)
and outputs predicted selling prices in INR and INR Lakhs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Union

import joblib
import numpy as np
import pandas as pd

from preprocessing import clean_raw_dataframe

DEFAULT_MODEL_PATH = Path("models/car_price_pipeline.joblib")
REPORT_DIR = Path("outputs/reports")


class UsedCarPricePredictor:
    """End-to-end reusable wrapper around the saved scikit-learn Pipeline."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found at: {self.model_path}")
        self.model = joblib.load(self.model_path)

    def predict(self, records: Union[Dict, List[Dict], pd.DataFrame]) -> pd.DataFrame:
        """Predict selling prices for one or more raw car records."""
        if isinstance(records, dict):
            raw_df = pd.DataFrame([records])
        elif isinstance(records, list):
            raw_df = pd.DataFrame(records)
        elif isinstance(records, pd.DataFrame):
            raw_df = records.copy()
        else:
            raise TypeError("records must be a dict, list of dicts, or pandas DataFrame")

        cleaned = clean_raw_dataframe(raw_df, is_training=False)
        preds = np.clip(self.model.predict(cleaned), a_min=20_000.0, a_max=None)

        out = raw_df.copy().reset_index(drop=True)
        out["predicted_price_inr"] = np.round(preds, 0).astype(int)
        out["predicted_price_lakhs"] = np.round(preds / 1e5, 2)
        return out


def run_sample_tests():
    """Verify end-to-end inference on diverse realistic cars & messy/edge-case inputs."""
    predictor = UsedCarPricePredictor()

    sample_cars = [
        {
            "car_name": "Maruti Swift",
            "brand": "Maruti",
            "model": "Swift",
            "vehicle_age": 4,
            "km_driven": 35000,
            "seller_type": "Dealer",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": "21.21 kmpl",
            "engine": "1197 CC",
            "max_power": "81.80 bhp",
            "seats": 5,
        },
        {
            "car_name": "Hyundai Creta",
            "brand": "Hyundai",
            "model": "Creta",
            "vehicle_age": 3,
            "km_driven": 28000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": "18.5 kmpl",
            "engine": "1493 CC",
            "max_power": "113.4 bhp",
            "seats": 5,
        },
        {
            "car_name": "Honda City",
            "brand": "Honda",
            "model": "City",
            "vehicle_age": 7,
            "km_driven": 68000,
            "seller_type": "Individual",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": 17.4,
            "engine": 1497,
            "max_power": 117.3,
            "seats": 5,
        },
        {
            "car_name": "Toyota Innova",
            "brand": "Toyota",
            "model": "Innova",
            "vehicle_age": 5,
            "km_driven": 75000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Manual",
            "mileage": 13.68,
            "engine": 2494,
            "max_power": 100.6,
            "seats": 7,
        },
        {
            "car_name": "BMW 3 Series",
            "brand": "BMW",
            "model": "3",
            "vehicle_age": 4,
            "km_driven": 32000,
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": 18.88,
            "engine": 1995,
            "max_power": 188.0,
            "seats": 5,
        },
        {
            "car_name": "Maruti Alto",
            "brand": "Maruti",
            "model": "Alto",
            "vehicle_age": 10,
            "km_driven": 90000,
            "seller_type": "Individual",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": 22.74,
            "engine": 796,
            "max_power": 47.3,
            "seats": 5,
        },
        # Edge case 1: Brand casing inconsistency ('ISUZU') + string commas + missing seats (0)
        {
            "car_name": "ISUZU MUX",
            "brand": "ISUZU",
            "model": "MUX",
            "vehicle_age": 3,
            "km_driven": "42,000",
            "seller_type": "Dealer",
            "fuel_type": "Diesel",
            "transmission_type": "Automatic",
            "mileage": "13.8 kmpl",
            "engine": "2999 CC",
            "max_power": "174.3 bhp",
            "seats": 0,
        },
        # Edge case 2: Completely unseen brand/model + missing mileage (None)
        {
            "car_name": "Rivian R1S",
            "brand": "Rivian",
            "model": "R1S",
            "vehicle_age": 2,
            "km_driven": 15000,
            "seller_type": "Individual",
            "fuel_type": "Electric",
            "transmission_type": "Automatic",
            "mileage": None,
            "engine": 2000,
            "max_power": 250.0,
            "seats": 7,
        },
    ]

    results = predictor.predict(sample_cars)
    display_cols = [
        "car_name", "vehicle_age", "km_driven", "fuel_type",
        "transmission_type", "engine", "max_power", "seats",
        "predicted_price_inr", "predicted_price_lakhs",
    ]
    print("=== PHASE 6: SAMPLE CAR INFERENCE TEST RESULTS ===")
    print(results[display_cols].to_string(index=False))

    # Sanity assertions
    assert results["predicted_price_inr"].notna().all(), "Predictions contain NaN!"
    assert (results["predicted_price_inr"] > 0).all(), "Predictions must be positive!"
    swift_price = results.loc[results["car_name"] == "Maruti Swift", "predicted_price_lakhs"].iloc[0]
    alto_price = results.loc[results["car_name"] == "Maruti Alto", "predicted_price_lakhs"].iloc[0]
    bmw_price = results.loc[results["car_name"] == "BMW 3 Series", "predicted_price_lakhs"].iloc[0]
    assert alto_price < swift_price < bmw_price, "Sanity ordering failed: Alto < Swift < BMW!"
    print("\nAll inference & edge-case sanity assertions PASSED!")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_DIR / "sample_predictions.json", "w", encoding="utf-8") as f:
        json.dump(results[display_cols].to_dict(orient="records"), f, indent=2)


if __name__ == "__main__":
    run_sample_tests()
