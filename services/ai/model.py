# services/ai/model.py
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
from typing import Dict
import joblib, numpy as np, pandas as pd

FEATURES = ["precip", "wind", "feels_like", "visibility"]
DEFAULTS: Dict[str, float] = {"precip":0.0, "wind":0.0, "feels_like":15.0, "visibility":10_000.0}
MODEL_PATH = Path(__file__).parent / "delay_model.pkl"

@lru_cache()
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

def _align_to_model(X: pd.DataFrame) -> pd.DataFrame:
    m = load_model()
    cols = getattr(m, "feature_names_in_", None)
    if cols is not None:
        # 누락 피처 0.0으로 보강 + 학습 순서대로 정렬
        for c in cols:
            if c not in X.columns:
                X[c] = 0.0
        X = X[list(cols)]
    return X

def predict_delay(features: Dict[str, float]) -> float:
    row = {k: float(features.get(k, DEFAULTS[k])) for k in FEATURES}
    X = pd.DataFrame([row], dtype="float64")
    X = _align_to_model(X)
    proba = float(load_model().predict_proba(X)[:, 1][0])
    # 상수/NaN 방어 (상수예측이면 아주 작은 기본치로)
    if np.isnan(proba):
        proba = 0.01
    return max(0.0, min(1.0, proba))

def predict_delay_proba(df_features: pd.DataFrame) -> np.ndarray:
    for c in FEATURES:
        if c not in df_features.columns:
            df_features[c] = DEFAULTS[c]
    X = df_features[FEATURES].astype("float64")
    X = _align_to_model(X)
    proba = load_model().predict_proba(X)[:, 1]
    return np.clip(proba, 0.0, 1.0)

def invalidate_model_cache():
    load_model.cache_clear()

def model_timestamp() -> float:
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0

def debug_model_info():
    m = load_model()
    print("model type:", type(m))
    try:
        # 파이프라인이면 내부 스텝 확인
        steps = getattr(m, "named_steps", None)
        if steps:
            print("pipeline steps:", list(steps.keys()))
            lr = steps.get("lr") or steps.get("logreg") or steps.get("classifier")
            if lr is not None:
                print("coef_ shape:", getattr(lr, "coef_", None).shape)
                print("coef_:", getattr(lr, "coef_", None))
                print("intercept_:", getattr(lr, "intercept_", None))
        # 학습 시 피처 이름
        print("feature_names_in_:", getattr(m, "feature_names_in_", None))
    except Exception as e:
        print("debug error:", e)
