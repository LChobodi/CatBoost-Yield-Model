"""
Train the CatBoost crop-yield prediction model and export all required artifacts.

Implements requirements from Sections 2 and 8 of
Smart_Agri_RAG_System_Consolidated_Document.docx:
  - 100,000 synthetic South Asian crop records covering the 10 crops from [R1].
  - Integer crop category codes marked categorical in CatBoost, with an explicit
    exported crop_encoding.json mapping (no unsafe runtime string substitution).
  - Exact feature order, units, interaction formulas, training ranges, and
    validated deployment limits exported in feature_schema.json.
  - Proper 3-way split (train / calibration / test) so early stopping does NOT
    leak the final test set, and crop-specific empirical prediction intervals
    (90% split-conformal residuals) are calibrated on held-out calibration data
    and evaluated for coverage on the test set (never ±MAE/±RMSE as CI).
  - Representative example inference inputs & outputs exported to example_io.json
    for parity verification.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from config import (
    CALIBRATION_PATH,
    CROP_ENCODING_PATH,
    EXAMPLE_IO_PATH,
    MODEL_PATH,
    MODELS_DIR,
    SCHEMA_PATH,
    SUPPORTED_CROPS,
)

# Deterministic alphabetical encoding for integer crop codes
CROP_ENCODING: dict[str, int] = {
    crop: idx for idx, crop in enumerate(sorted(SUPPORTED_CROPS))
}

# Exact feature names and order matching [R1]
FEATURE_COLUMNS = [
    "crop",
    "area",
    "nitrogen",
    "phosphorus",
    "potassium",
    "soil_ph",
    "temperature",
    "humidity",
    "rainfall",
    "n_rainfall",
    "temperature_humidity",
    "p_k",
    "rainfall_ph",
]

CAT_FEATURES = ["crop"]

# Realistic South Asian crop yield baselines (t/ha) aligned with [R1]
# Note: high-yield fruit crops (banana, apple) have larger variance/residuals [R1]
CROP_PARAMS = {
    "rice": {"mean": 4.5, "std": 0.9},
    "maize": {"mean": 5.2, "std": 1.2},
    "chickpea": {"mean": 1.4, "std": 0.35},
    "jute": {"mean": 2.4, "std": 0.45},
    "coffee": {"mean": 1.6, "std": 0.45},
    "banana": {"mean": 24.0, "std": 4.2},
    "apple": {"mean": 16.5, "std": 4.5},
    "pigeon pea": {"mean": 1.2, "std": 0.3},
    "kidney bean": {"mean": 1.5, "std": 0.35},
    "blackgram": {"mean": 1.0, "std": 0.25},
}

TRAINING_RANGES = {
    "area": (0.1, 10.0),
    "nitrogen": (0.0, 200.0),
    "phosphorus": (0.0, 100.0),
    "potassium": (0.0, 100.0),
    "soil_ph": (4.5, 8.5),
    "temperature": (15.0, 40.0),
    "humidity": (30.0, 100.0),
    "rainfall": (200.0, 3000.0),
}

DEPLOYMENT_LIMITS = {
    "area": (0.01, 500.0),
    "nitrogen": (0.0, 400.0),
    "phosphorus": (0.0, 250.0),
    "potassium": (0.0, 250.0),
    "soil_ph": (3.5, 9.5),
    "temperature": (0.0, 50.0),
    "humidity": (5.0, 100.0),
    "rainfall": (0.0, 5000.0),
}


def generate_dataset(n: int = 100_000, random_state: int = 42) -> pd.DataFrame:
    """Generate 100,000 synthetic South Asian crop records matching [R1]."""
    rng = np.random.default_rng(random_state)

    crop_names = rng.choice(SUPPORTED_CROPS, size=n)
    crop_codes = np.array([CROP_ENCODING[c] for c in crop_names], dtype=np.int64)

    area = rng.uniform(*TRAINING_RANGES["area"], size=n)
    nitrogen = rng.uniform(*TRAINING_RANGES["nitrogen"], size=n)
    phosphorus = rng.uniform(*TRAINING_RANGES["phosphorus"], size=n)
    potassium = rng.uniform(*TRAINING_RANGES["potassium"], size=n)
    soil_ph = rng.uniform(*TRAINING_RANGES["soil_ph"], size=n)
    temperature = rng.uniform(*TRAINING_RANGES["temperature"], size=n)
    humidity = rng.uniform(*TRAINING_RANGES["humidity"], size=n)
    rainfall = rng.uniform(*TRAINING_RANGES["rainfall"], size=n)

    # Four engineered interaction features from [R1]
    n_rainfall = nitrogen * rainfall
    temperature_humidity = temperature * humidity
    p_k = phosphorus * potassium
    rainfall_ph = rainfall * soil_ph

    base_mean = np.array([CROP_PARAMS[c]["mean"] for c in crop_names], dtype=float)
    crop_std = np.array([CROP_PARAMS[c]["std"] for c in crop_names], dtype=float)

    # Crop & area dominate yield variance (~96% importance per [R1]),
    # plus modest agronomic nutrient/weather effects
    yield_t_ha = (
        base_mean
        + 0.12 * np.log1p(area) * (base_mean / 5.0)
        + np.clip(0.006 * nitrogen - 0.000025 * nitrogen**2, -0.3, 0.7)
        + 0.003 * phosphorus
        + 0.002 * potassium
        - 0.25 * (soil_ph - 6.5) ** 2
        + 0.0006 * np.clip(rainfall - 600.0, -300.0, 1200.0)
        + rng.normal(0.0, crop_std * 0.55)
    )
    yield_t_ha = np.maximum(yield_t_ha, 0.1)

    return pd.DataFrame(
        {
            "crop": crop_codes,
            "area": area,
            "nitrogen": nitrogen,
            "phosphorus": phosphorus,
            "potassium": potassium,
            "soil_ph": soil_ph,
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
            "n_rainfall": n_rainfall,
            "temperature_humidity": temperature_humidity,
            "p_k": p_k,
            "rainfall_ph": rainfall_ph,
            "yield_t_ha": yield_t_ha,
            "_crop_name": crop_names,
        }
    )


def compute_crop_calibration(
    y_calib: np.ndarray,
    preds_calib: np.ndarray,
    crops_calib: np.ndarray,
    y_test: np.ndarray,
    preds_test: np.ndarray,
    crops_test: np.ndarray,
    alpha: float = 0.10,
) -> dict:
    """
    Compute per-crop split-conformal prediction half-widths (90% target coverage)
    on held-out calibration data and evaluate coverage/MAE/RMSE on test data.
    """
    per_crop = {}
    for crop in sorted(SUPPORTED_CROPS):
        c_mask = crops_calib == crop
        t_mask = crops_test == crop

        c_res = np.abs(y_calib[c_mask] - preds_calib[c_mask])
        n_c = len(c_res)
        # Finite-sample conformal quantile
        q_level = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        q90 = float(np.quantile(c_res, q_level))

        t_true = y_test[t_mask]
        t_pred = preds_test[t_mask]
        t_err = t_true - t_pred
        covered = np.abs(t_err) <= q90

        per_crop[crop] = {
            "conformal_90_half_width_t_ha": round(q90, 4),
            "test_coverage_90": round(float(np.mean(covered)), 4),
            "test_mae_t_ha": round(float(mean_absolute_error(t_true, t_pred)), 4),
            "test_rmse_t_ha": round(float(np.sqrt(mean_squared_error(t_true, t_pred))), 4),
            "calib_samples": int(n_c),
            "test_samples": int(np.sum(t_mask)),
        }

    overall_res = np.abs(y_calib - preds_calib)
    overall_q90 = float(np.quantile(overall_res, 1.0 - alpha))
    overall_cov = float(np.mean(np.abs(y_test - preds_test) <= overall_q90))

    return {
        "target_coverage": round(1.0 - alpha, 2),
        "method": "per_crop_split_conformal_residual_quantile",
        "overall_test_coverage": round(overall_cov, 4),
        "per_crop": per_crop,
        "limitations": (
            "Intervals are calibrated on held-out synthetic data only. "
            "Empirical coverage on real Sri Lankan farm records is unvalidated."
        ),
    }


def train(n_rows: int = 100_000, random_state: int = 42) -> CatBoostRegressor:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating {n_rows:,} synthetic crop records...")
    df = generate_dataset(n=n_rows, random_state=random_state)

    X = df[FEATURE_COLUMNS]
    y = df["yield_t_ha"].to_numpy()
    crop_names = df["_crop_name"].to_numpy()

    # 70% train / 10% early-stopping val / 10% calibration / 10% final test
    idx = np.arange(len(df))
    idx_train_val, idx_cal_test = train_test_split(
        idx, test_size=0.20, random_state=random_state, stratify=crop_names
    )
    idx_train, idx_val = train_test_split(
        idx_train_val, test_size=0.125, random_state=random_state, stratify=crop_names[idx_train_val]
    )
    idx_calib, idx_test = train_test_split(
        idx_cal_test, test_size=0.50, random_state=random_state, stratify=crop_names[idx_cal_test]
    )

    train_pool = Pool(X.iloc[idx_train], y[idx_train], cat_features=CAT_FEATURES)
    val_pool = Pool(X.iloc[idx_val], y[idx_val], cat_features=CAT_FEATURES)

    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.06,
        depth=6,
        one_hot_max_size=16,
        loss_function="RMSE",
        eval_metric="RMSE",
        cat_features=CAT_FEATURES,
        random_seed=random_state,
        verbose=200,
        early_stopping_rounds=50,
    )

    print("\nTraining CatBoostRegressor (integer categorical crop encoding)...")
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    preds_calib = model.predict(X.iloc[idx_calib])
    preds_test = model.predict(X.iloc[idx_test])

    test_mae = float(mean_absolute_error(y[idx_test], preds_test))
    test_rmse = float(np.sqrt(mean_squared_error(y[idx_test], preds_test)))
    test_r2 = float(r2_score(y[idx_test], preds_test))

    print(f"\nHeld-out Test Metrics:")
    print(f"  R²   : {test_r2:.4f}")
    print(f"  RMSE : {test_rmse:.4f} t/ha")
    print(f"  MAE  : {test_mae:.4f} t/ha")

    # 1. Save CatBoost .cbm model
    model.save_model(str(MODEL_PATH))

    # 2. Save crop encoding map
    encoding_artifact = {
        "crop_to_code": CROP_ENCODING,
        "code_to_crop": {str(v): k for k, v in CROP_ENCODING.items()},
        "dtype": "int",
        "model_version": "smart_agri_yield_v1",
    }
    with open(CROP_ENCODING_PATH, "w", encoding="utf-8") as fh:
        json.dump(encoding_artifact, fh, indent=2)

    # 3. Save calibration intervals & coverage
    calibration_artifact = compute_crop_calibration(
        y_calib=y[idx_calib],
        preds_calib=preds_calib,
        crops_calib=crop_names[idx_calib],
        y_test=y[idx_test],
        preds_test=preds_test,
        crops_test=crop_names[idx_test],
    )
    with open(CALIBRATION_PATH, "w", encoding="utf-8") as fh:
        json.dump(calibration_artifact, fh, indent=2)

    # 4. Save authoritative feature schema
    schema_artifact = {
        "model_version": "smart_agri_yield_v1",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "cat_features": CAT_FEATURES,
        "feature_dtypes": {
            col: ("int" if col in CAT_FEATURES else "float") for col in FEATURE_COLUMNS
        },
        "payload_to_feature_map": {
            "crop": "crop",
            "area_ha": "area",
            "nitrogen_kg_ha": "nitrogen",
            "phosphorus_kg_ha": "phosphorus",
            "potassium_kg_ha": "potassium",
            "soil_ph": "soil_ph",
            "temperature_c": "temperature",
            "humidity_pct": "humidity",
            "rainfall_mm": "rainfall",
        },
        "units": {
            "crop": "integer category code via crop_encoding.json",
            "area": "hectares (ha)",
            "nitrogen": "kg/ha",
            "phosphorus": "kg/ha",
            "potassium": "kg/ha",
            "soil_ph": "pH units",
            "temperature": "degrees Celsius (°C)",
            "humidity": "relative humidity (%)",
            "rainfall": "seasonal rainfall (mm)",
            "n_rainfall": "nitrogen * rainfall",
            "temperature_humidity": "temperature * humidity",
            "p_k": "phosphorus * potassium",
            "rainfall_ph": "rainfall * soil_ph",
        },
        "interactions": {
            "n_rainfall": "nitrogen * rainfall",
            "temperature_humidity": "temperature * humidity",
            "p_k": "phosphorus * potassium",
            "rainfall_ph": "rainfall * soil_ph",
        },
        "training_ranges": {k: list(v) for k, v in TRAINING_RANGES.items()},
        "deployment_limits": {k: list(v) for k, v in DEPLOYMENT_LIMITS.items()},
        "evaluation": {
            "split": "70% train / 10% early-stop val / 10% calibration / 10% test",
            "n_total_records": n_rows,
            "test_r2": round(test_r2, 4),
            "test_rmse_t_ha": round(test_rmse, 4),
            "test_mae_t_ha": round(test_mae, 4),
            "note": (
                "Trained on synthetic South Asian records per [R1]. "
                "R² is not percentage accuracy; geographic transfer to Sri Lanka is unvalidated."
            ),
        },
    }
    with open(SCHEMA_PATH, "w", encoding="utf-8") as fh:
        json.dump(schema_artifact, fh, indent=2)

    # 5. Export representative example inputs/outputs for parity testing
    examples = []
    sample_payloads = [
        {
            "crop": "rice",
            "area_ha": 1.5,
            "nitrogen_kg_ha": 90.0,
            "phosphorus_kg_ha": 40.0,
            "potassium_kg_ha": 40.0,
            "soil_ph": 6.2,
            "temperature_c": 28.0,
            "humidity_pct": 78.0,
            "rainfall_mm": 1200.0,
        },
        {
            "crop": "maize",
            "area_ha": 2.0,
            "nitrogen_kg_ha": 80.0,
            "phosphorus_kg_ha": 40.0,
            "potassium_kg_ha": 40.0,
            "soil_ph": 6.2,
            "temperature_c": 28.0,
            "humidity_pct": 70.0,
            "rainfall_mm": 850.0,
        },
        {
            "crop": "banana",
            "area_ha": 1.0,
            "nitrogen_kg_ha": 120.0,
            "phosphorus_kg_ha": 50.0,
            "potassium_kg_ha": 60.0,
            "soil_ph": 6.5,
            "temperature_c": 29.0,
            "humidity_pct": 80.0,
            "rainfall_mm": 1500.0,
        },
    ]
    for payload in sample_payloads:
        row = pd.DataFrame(
            [
                {
                    "crop": CROP_ENCODING[payload["crop"]],
                    "area": payload["area_ha"],
                    "nitrogen": payload["nitrogen_kg_ha"],
                    "phosphorus": payload["phosphorus_kg_ha"],
                    "potassium": payload["potassium_kg_ha"],
                    "soil_ph": payload["soil_ph"],
                    "temperature": payload["temperature_c"],
                    "humidity": payload["humidity_pct"],
                    "rainfall": payload["rainfall_mm"],
                    "n_rainfall": payload["nitrogen_kg_ha"] * payload["rainfall_mm"],
                    "temperature_humidity": payload["temperature_c"] * payload["humidity_pct"],
                    "p_k": payload["phosphorus_kg_ha"] * payload["potassium_kg_ha"],
                    "rainfall_ph": payload["rainfall_mm"] * payload["soil_ph"],
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        pred = float(model.predict(row)[0])
        examples.append(
            {
                "payload": payload,
                "encoded_features": row.iloc[0].to_dict(),
                "expected_prediction_t_ha": round(pred, 6),
            }
        )

    with open(EXAMPLE_IO_PATH, "w", encoding="utf-8") as fh:
        json.dump(examples, fh, indent=2)

    print(f"\nExported artifacts to {MODELS_DIR}:")
    print(f"  - {MODEL_PATH.name}")
    print(f"  - {SCHEMA_PATH.name}")
    print(f"  - {CROP_ENCODING_PATH.name}")
    print(f"  - {CALIBRATION_PATH.name}")
    print(f"  - {EXAMPLE_IO_PATH.name}")
    return model


if __name__ == "__main__":
    train()
