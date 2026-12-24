"""Phase 4: Fast, Parallel Model Development, Ablation Study, Hyperparameter Tuning & Comparison."""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessor, prepare_train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

MODELS_DIR = Path("models")
REPORT_DIR = Path("outputs/reports")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def regression_metrics(y_true, y_pred) -> dict:
    """Compute comprehensive regression metrics in INR and relative terms."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    median_ae = float(np.median(np.abs(y_true - y_pred)))
    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "median_ae": round(median_ae, 2),
        "r2": round(r2, 5),
        "mape_pct": round(mape, 2),
    }


def make_model(
    add_engineered_features: bool = False,
    encoder_type: str = "target_cv",
    scale_numeric: bool = True,
    log_target: bool = False,
    rf_params: dict | None = None,
    rf_n_jobs: int = 1,
) -> Pipeline | TransformedTargetRegressor:
    params = dict(n_estimators=200, random_state=RANDOM_STATE, n_jobs=rf_n_jobs)
    if rf_params:
        params.update(rf_params)
    pipe = Pipeline([
        ("prep", build_preprocessor(
            add_engineered_features=add_engineered_features,
            encoder_type=encoder_type,
            scale_numeric=scale_numeric,
            random_state=RANDOM_STATE,
        )),
        ("rf", RandomForestRegressor(**params)),
    ])
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipe


def run_cv_experiment(name: str, model, X_train, y_train, cv) -> dict:
    t0 = time.time()
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
            "mape": "neg_mean_absolute_percentage_error",
        },
        n_jobs=5,  # Parallelize 5 folds; inner RF uses n_jobs=1 (no oversubscription)
        return_train_score=False,
    )
    elapsed = time.time() - t0
    res = {
        "experiment": name,
        "cv_rmse_mean": round(float(-scores["test_rmse"].mean()), 2),
        "cv_rmse_std": round(float(scores["test_rmse"].std()), 2),
        "cv_mae_mean": round(float(-scores["test_mae"].mean()), 2),
        "cv_r2_mean": round(float(scores["test_r2"].mean()), 5),
        "cv_r2_std": round(float(scores["test_r2"].std()), 5),
        "cv_mape_pct": round(float(-scores["test_mape"].mean() * 100.0), 2),
        "elapsed_sec": round(elapsed, 2),
    }
    print(
        f"  {name:<42} | RMSE: Rs {res['cv_rmse_mean']:>10,.0f} (+/-{res['cv_rmse_std']:>7,.0f}) "
        f"| MAE: Rs {res['cv_mae_mean']:>8,.0f} | R2: {res['cv_r2_mean']:.4f} | MAPE: {res['cv_mape_pct']:>5.2f}% ({elapsed:.1f}s)"
    )
    return res


def main():
    print("=== PHASE 4: MODEL DEVELOPMENT, ABLATION & TUNING ===")
    X_train, X_test, y_train, y_test, split_stats = prepare_train_test_split()
    X_train_uncap, _, y_train_uncap, _, _ = prepare_train_test_split(km_cap=None)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Ablation Study (5-fold CV, parallelized across folds)
    print("\n--- Step 1: 5-Fold CV Ablation Study (n_estimators=200 baseline) ---")
    ablation_results = [
        run_cv_experiment(
            "A1: Raw Target | Base Feats | TargetCV",
            make_model(add_engineered_features=False, encoder_type="target_cv", log_target=False),
            X_train, y_train, cv,
        ),
        run_cv_experiment(
            "A2: Raw Target | +Eng Feats | TargetCV",
            make_model(add_engineered_features=True, encoder_type="target_cv", log_target=False),
            X_train, y_train, cv,
        ),
        run_cv_experiment(
            "A3: Raw Target | Base Feats | Ordinal",
            make_model(add_engineered_features=False, encoder_type="ordinal", log_target=False),
            X_train, y_train, cv,
        ),
        run_cv_experiment(
            "A4: Log1p Target | Base Feats | TargetCV",
            make_model(add_engineered_features=False, encoder_type="target_cv", log_target=True),
            X_train, y_train, cv,
        ),
        run_cv_experiment(
            "A5: Log1p Target | Base Feats | Ordinal",
            make_model(add_engineered_features=False, encoder_type="ordinal", log_target=True),
            X_train, y_train, cv,
        ),
        run_cv_experiment(
            "A6: Raw Target | Base | No km_cap",
            make_model(add_engineered_features=False, encoder_type="target_cv", log_target=False),
            X_train_uncap, y_train_uncap, cv,
        ),
    ]

    # Decide best preprocessing choices from CV ablation (no test-set peeking!)
    a1 = ablation_results[0]
    a2 = ablation_results[1]
    a6 = ablation_results[5]
    use_eng = a2["cv_rmse_mean"] < a1["cv_rmse_mean"]
    use_km_cap = a1["cv_rmse_mean"] <= a6["cv_rmse_mean"]
    print(f"\nAblation Decision -> use_engineered_features={use_eng}, use_km_cap={use_km_cap}")

    # Use chosen X_train/X_test (capped vs uncapped)
    if not use_km_cap:
        X_train, X_test, y_train, y_test, split_stats = prepare_train_test_split(km_cap=None)

    # 2. Hyperparameter Tuning — Tune both Raw-Target RF and Log1p-Target RF with parallel CV
    print("\n--- Step 2: RandomizedSearchCV Hyperparameter Tuning (5-Fold CV, 20 candidates each, n_jobs=6) ---")

    def tune_candidate(label: str, base_log_target: bool):
        base = make_model(
            add_engineered_features=use_eng,
            encoder_type="target_cv",
            log_target=base_log_target,
            rf_params={"n_estimators": 200},
            rf_n_jobs=1,
        )
        prefix = "regressor__rf__" if base_log_target else "rf__"
        param_dist = {
            f"{prefix}n_estimators": [200, 300, 400, 500],
            f"{prefix}max_depth": [12, 15, 18, 22, None],
            f"{prefix}min_samples_split": [2, 3, 5, 8],
            f"{prefix}min_samples_leaf": [1, 2, 3, 4],
            f"{prefix}max_features": [0.4, 0.5, 0.6, 0.7, "sqrt"],
            f"{prefix}max_samples": [0.8, 0.9, None],
        }
        search = RandomizedSearchCV(
            base,
            param_distributions=param_dist,
            n_iter=20,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=6,  # Parallel across CPU cores (12 cores available)
            refit=False,
            verbose=0,
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - t0
        clean_params = {k.replace(prefix, ""): v for k, v in search.best_params_.items()}

        # Refit final winning candidate using all cores for fast training & OOB score check
        best_model = make_model(
            add_engineered_features=use_eng,
            encoder_type="target_cv",
            log_target=base_log_target,
            rf_params=clean_params,
            rf_n_jobs=-1,
        )
        best_model.fit(X_train, y_train)
        print(f"  {label} best CV RMSE: Rs {-search.best_score_:,.0f} ({elapsed:.1f}s)")
        print(f"  Best params: {clean_params}")
        return best_model, clean_params, float(-search.best_score_), elapsed

    model_raw, params_raw, cv_rmse_raw, t_raw = tune_candidate("Tuned Raw-Target RF", base_log_target=False)
    model_log, params_log, cv_rmse_log, t_log = tune_candidate("Tuned Log1p-Target RF", base_log_target=True)

    # Also refit baseline untuned model for before/after comparison
    baseline_model = make_model(
        add_engineered_features=False,
        encoder_type="target_cv",
        log_target=False,
        rf_params={"n_estimators": 200},
        rf_n_jobs=-1,
    )
    baseline_model.fit(X_train, y_train)

    def eval_full(name: str, model):
        pred_tr = model.predict(X_train)
        pred_te = model.predict(X_test)
        mask_typ = y_test <= 10_000_000
        return {
            "model": name,
            "train": regression_metrics(y_train, pred_tr),
            "test_all": regression_metrics(y_test, pred_te),
            "test_le_1cr": regression_metrics(y_test[mask_typ], pred_te[mask_typ]),
            "n_test_gt_1cr": int((~mask_typ).sum()),
        }

    feat_lbl = "Eng Feats" if use_eng else "Base Feats"
    eval_baseline = eval_full("Baseline RF (Base Feats, Raw Target)", baseline_model)
    eval_tuned_raw = eval_full(f"Tuned RF ({feat_lbl}, Raw Target)", model_raw)
    eval_tuned_log = eval_full(f"Tuned RF ({feat_lbl}, Log1p Target)", model_log)

    print("\n--- Step 3: Holdout Train & Test Evaluation ---")
    for ev in [eval_baseline, eval_tuned_raw, eval_tuned_log]:
        print(f"\n[{ev['model']}]")
        print(f"  Train (n={len(y_train)}):        RMSE=Rs {ev['train']['rmse']:>10,.0f} | MAE=Rs {ev['train']['mae']:>8,.0f} | MedianAE=Rs {ev['train']['median_ae']:>7,.0f} | R2={ev['train']['r2']:.4f} | MAPE={ev['train']['mape_pct']:.2f}%")
        print(f"  Test ALL (n={len(y_test)}):      RMSE=Rs {ev['test_all']['rmse']:>10,.0f} | MAE=Rs {ev['test_all']['mae']:>8,.0f} | MedianAE=Rs {ev['test_all']['median_ae']:>7,.0f} | R2={ev['test_all']['r2']:.4f} | MAPE={ev['test_all']['mape_pct']:.2f}%")
        print(f"  Test <=1Cr (n={len(y_test)-ev['n_test_gt_1cr']}):    RMSE=Rs {ev['test_le_1cr']['rmse']:>10,.0f} | MAE=Rs {ev['test_le_1cr']['mae']:>8,.0f} | MedianAE=Rs {ev['test_le_1cr']['median_ae']:>7,.0f} | R2={ev['test_le_1cr']['r2']:.4f} | MAPE={ev['test_le_1cr']['mape_pct']:.2f}%")

    # Select winner strictly by 5-fold CV RMSE (zero test-set peeking!)
    if cv_rmse_log < cv_rmse_raw:
        winner_name = f"Tuned RF ({feat_lbl}, Log1p Target)"
        winner_model, alt_model = model_log, model_raw
        winner_params = params_log
        winner_log = True
        winner_cv_rmse = cv_rmse_log
    else:
        winner_name = f"Tuned RF ({feat_lbl}, Raw Target)"
        winner_model, alt_model = model_raw, model_log
        winner_params = params_raw
        winner_log = False
        winner_cv_rmse = cv_rmse_raw

    winner_path = MODELS_DIR / "car_price_pipeline.joblib"
    joblib.dump(winner_model, winner_path, compress=3)
    winner_size_mb = round(os.path.getsize(winner_path) / (1024 * 1024), 2)

    alt_path = MODELS_DIR / "car_price_pipeline_alt.joblib"
    joblib.dump(alt_model, alt_path, compress=3)
    alt_size_mb = round(os.path.getsize(alt_path) / (1024 * 1024), 2)

    ref_model_path = Path("reference_artifacts/car_price_model.pkl")
    ref_info = {
        "exists": ref_model_path.exists(),
        "size_mb": round(os.path.getsize(ref_model_path) / (1024 * 1024), 2) if ref_model_path.exists() else None,
        "notes": (
            "Built in scikit-learn 1.6.1 with n_estimators=500, max_depth=15, max_features=7, "
            "unsmoothed mean target encoding, ISUZU/Isuzu unmerged, 118/120 models mapped. "
            "Exact original train/test split is unknown, so direct holdout scoring would risk train-test overlap leakage."
        ),
    }

    report = {
        "split_stats": split_stats,
        "ablation_5fold_cv": ablation_results,
        "ablation_decisions": {
            "use_engineered_features": use_eng,
            "use_km_cap": use_km_cap,
            "encoder_type": "target_cv",
        },
        "tuning": {
            "raw_target": {"best_cv_rmse": round(cv_rmse_raw, 2), "best_params": params_raw, "elapsed_sec": round(t_raw, 2)},
            "log1p_target": {"best_cv_rmse": round(cv_rmse_log, 2), "best_params": params_log, "elapsed_sec": round(t_log, 2)},
        },
        "evaluations": [eval_baseline, eval_tuned_raw, eval_tuned_log],
        "selected_model": {
            "name": winner_name,
            "selection_criterion": "Lowest 5-fold CV RMSE on raw INR target (zero test-set peeking)",
            "log_target": winner_log,
            "use_engineered_features": use_eng,
            "use_km_cap": use_km_cap,
            "best_cv_rmse": round(winner_cv_rmse, 2),
            "best_params": winner_params,
            "artifact_path": str(winner_path),
            "artifact_size_mb": winner_size_mb,
            "alt_artifact_path": str(alt_path),
            "alt_artifact_size_mb": alt_size_mb,
        },
        "reference_artifact_comparison": ref_info,
    }

    with open(REPORT_DIR / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    pred_df = X_test.copy()
    pred_df["actual_price"] = y_test.values
    pred_df["predicted_price"] = winner_model.predict(X_test)
    pred_df["alt_predicted_price"] = alt_model.predict(X_test)
    pred_df["residual"] = pred_df["actual_price"] - pred_df["predicted_price"]
    pred_df["abs_error"] = pred_df["residual"].abs()
    pred_df["pct_error"] = (pred_df["abs_error"] / pred_df["actual_price"]) * 100.0
    pred_df.to_csv(REPORT_DIR / "test_predictions.csv", index=False)

    print(f"\n=== SELECTED WINNER: {winner_name} ===")
    print(f"  CV RMSE: Rs {winner_cv_rmse:,.0f} | Saved to {winner_path} ({winner_size_mb} MB vs ref {ref_info['size_mb']} MB)")
    print(f"  Alt model saved to {alt_path} ({alt_size_mb} MB)")
    print(f"  Saved report to {REPORT_DIR / 'training_report.json'}")
    print(f"  Saved test predictions to {REPORT_DIR / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
