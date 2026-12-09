"""
Schema-validated CatBoost yield-prediction service.

Implements Section 8 requirements of Smart_Agri_RAG_System_Consolidated_Document.docx:
- Loads trained .cbm model, feature_schema.json, crop_encoding.json, and calibration.json.
- Encodes crops via explicit integer category map (never raw string substitution).
- Validates finite numeric inputs against deployment limits and flags out-of-training-range inputs.
- Computes all 4 engineered interaction features using exact training formulas.
- Returns crop-specific split-conformal empirical intervals (NOT ±MAE or ±RMSE).
- Disables prediction cleanly when model or encoding artifacts are missing.
"""

import json
import math
from typing import Any

import pandas as pd
from catboost import CatBoostRegressor

from config import (
    CALIBRATION_PATH,
    CROP_ALIASES,
    CROP_ENCODING_PATH,
    MODEL_PATH,
    SCHEMA_PATH,
)

_model: CatBoostRegressor | None = None
_schema: dict | None = None
_encoding: dict | None = None
_calibration: dict | None = None


def model_available() -> bool:
    """Return True only when all required model, schema, and encoding files exist."""
    return (
        MODEL_PATH.exists()
        and SCHEMA_PATH.exists()
        and CROP_ENCODING_PATH.exists()
    )


def _load_schema() -> dict:
    global _schema
    if _schema is None:
        if not SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Feature schema missing at {SCHEMA_PATH}.")
        with open(SCHEMA_PATH, encoding="utf-8") as fh:
            _schema = json.load(fh)
    return _schema


def _load_encoding() -> dict:
    global _encoding
    if _encoding is None:
        if not CROP_ENCODING_PATH.exists():
            raise FileNotFoundError(f"Crop encoding map missing at {CROP_ENCODING_PATH}.")
        with open(CROP_ENCODING_PATH, encoding="utf-8") as fh:
            _encoding = json.load(fh)
    return _encoding


def _load_calibration() -> dict | None:
    global _calibration
    if _calibration is None and CALIBRATION_PATH.exists():
        with open(CALIBRATION_PATH, encoding="utf-8") as fh:
            _calibration = json.load(fh)
    return _calibration


def _load_model() -> CatBoostRegressor:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"CatBoost model missing at {MODEL_PATH}.")
        m = CatBoostRegressor()
        m.load_model(str(MODEL_PATH))
        _model = m
    return _model


def normalise_crop_name(raw_crop: Any) -> str:
    crop = str(raw_crop or "").strip().lower()
    return CROP_ALIASES.get(crop, crop)


def prepare_features_dataframe(payload: dict) -> tuple[pd.DataFrame, str, list[str]]:
    """
    Validate payload and build a 1-row DataFrame matching exact training schema,
    column order, and integer categorical encoding.

    Returns (df, canonical_crop, range_warnings).
    """
    schema = _load_schema()
    encoding = _load_encoding()
    crop_to_code: dict[str, int] = encoding["crop_to_code"]

    canonical_crop = normalise_crop_name(payload.get("crop"))
    if canonical_crop not in crop_to_code:
        raise ValueError(
            f"Unsupported crop '{payload.get('crop')}'. "
            f"Supported crops: {', '.join(sorted(crop_to_code.keys()))}."
        )
    crop_code = int(crop_to_code[canonical_crop])

    payload_map: dict[str, str] = schema["payload_to_feature_map"]
    deployment_limits: dict[str, list[float]] = schema["deployment_limits"]
    training_ranges: dict[str, list[float]] = schema["training_ranges"]

    base_values: dict[str, float] = {}
    warnings: list[str] = []

    for payload_key, feature_name in payload_map.items():
        if feature_name == "crop":
            continue
        if payload_key not in payload or payload[payload_key] is None:
            raise ValueError(f"Missing required numeric input '{payload_key}'.")
        try:
            val = float(payload[payload_key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{payload_key}': {payload[payload_key]}") from exc

        if not math.isfinite(val):
            raise ValueError(f"'{payload_key}' must be finite, got {val}.")

        dep_lo, dep_hi = deployment_limits[feature_name]
        if not (dep_lo <= val <= dep_hi):
            raise ValueError(
                f"'{payload_key}'={val} is outside deployment limits [{dep_lo}, {dep_hi}]."
            )

        tr_lo, tr_hi = training_ranges[feature_name]
        if not (tr_lo <= val <= tr_hi):
            warnings.append(
                f"{payload_key}={val} is outside the training range [{tr_lo}, {tr_hi}]; extrapolation uncertainty applies."
            )

        base_values[feature_name] = val

    # Engineered interaction features (exact formulas from [R1])
    interactions = {
        "n_rainfall": base_values["nitrogen"] * base_values["rainfall"],
        "temperature_humidity": base_values["temperature"] * base_values["humidity"],
        "p_k": base_values["phosphorus"] * base_values["potassium"],
        "rainfall_ph": base_values["rainfall"] * base_values["soil_ph"],
    }

    row_dict: dict[str, Any] = {
        "crop": crop_code,
        **base_values,
        **interactions,
    }
    feature_columns: list[str] = schema["feature_columns"]
    df = pd.DataFrame([[row_dict[col] for col in feature_columns]], columns=feature_columns)
    df["crop"] = df["crop"].astype(int)
    return df, canonical_crop, warnings


def predict_yield(payload: dict) -> dict:
    """
    Validate inputs, run CatBoost inference, and attach calibrated per-crop
    prediction intervals and explicit limitations.
    """
    if not model_available():
        return {
            "available": False,
            "error": (
                "CatBoost model or schema/encoding artifacts are missing. "
                "Yield prediction is disabled."
            ),
            "note": "Yield prediction was not performed.",
        }

    try:
        model = _load_model()
        schema = _load_schema()
        calibration = _load_calibration()
        df, canonical_crop, warnings = prepare_features_dataframe(payload)

        raw_pred = float(model.predict(df)[0])
        pred = round(max(0.0, raw_pred), 3)

        interval_info = None
        if calibration and canonical_crop in calibration.get("per_crop", {}):
            crop_cal = calibration["per_crop"][canonical_crop]
            half_w = float(crop_cal["conformal_90_half_width_t_ha"])
            lo = round(max(0.0, pred - half_w), 3)
            hi = round(pred + half_w, 3)
            interval_info = {
                "lower_t_ha": lo,
                "upper_t_ha": hi,
                "half_width_t_ha": round(half_w, 3),
                "target_coverage": calibration.get("target_coverage", 0.90),
                "empirical_test_coverage": crop_cal.get("test_coverage_90"),
                "method": calibration.get("method"),
            }

        note_parts = [
            "Planning estimate only (point prediction from CatBoost).",
            "Crop and area account for ~96% of feature importance in [R1]; "
            "predictions mainly capture between-crop differences rather than validated within-crop nutrient/weather responses.",
            "Trained on partly synthetic South Indian records; transfer to Sri Lanka is unvalidated.",
        ]
        if interval_info:
            note_parts.append(
                f"Calibrated 90% synthetic interval: [{interval_info['lower_t_ha']}, {interval_info['upper_t_ha']}] t/ha "
                f"(held-out synthetic coverage: {interval_info['empirical_test_coverage']})."
            )
        if warnings:
            note_parts.append("Range warnings: " + " ".join(warnings))

        return {
            "available": True,
            "crop": canonical_crop,
            "predicted_yield_t_ha": pred,
            "prediction_interval": interval_info,
            "range_warnings": warnings,
            "model": "CatBoost",
            "model_version": schema.get("model_version", "unknown"),
            "note": " ".join(note_parts),
        }

    except (ValueError, FileNotFoundError) as exc:
        return {
            "available": False,
            "error": str(exc),
            "note": "Yield prediction was not performed.",
        }
    except Exception as exc:
        return {
            "available": False,
            "error": f"Unexpected prediction error: {exc}",
            "note": "Yield prediction was not performed.",
        }
