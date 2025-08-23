# services/ai/model.py
from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from typing import Dict
import joblib
import pandas as pd
import numpy as np

# 임시 디버그 (원인 확인용)
if __name__ == "__main__":
    m = load_model()
    import numpy as np, pandas as pd
    X = pd.DataFrame([{"precip":0,"wind":0,"feels_like":15,"visibility":10000},
                      {"precip":5,"wind":10,"feels_like":5,"visibility":500}])
    p = m.predict_proba(X)[:,1]
    print("model type:", type(m))
    print("unique probs:", np.unique(p))

# ---- Single source of truth ----
FEATURES = ["precip", "wind", "feels_like", "visibility"]

# 안전 기본값(단일 예측에서 누락 키 보정에 사용)
DEFAULTS: Dict[str, float] = {
    "precip": 0.0,
    "wind": 0.0,
    "feels_like": 15.0,
    "visibility": 10_000.0,
}

# 모델 파일 경로(이 파일과 같은 폴더)
MODEL_PATH = Path(__file__).parent / "delay_model.pkl"


@lru_cache()
def load_model():
    """
    Load the trained model from disk with caching.
    Use `invalidate_model_cache()` to hot-reload after retraining.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_delay(features: Dict[str, float]) -> float:
    """
    Single-row inference.
    Returns probability in [0.0, 1.0].

    Expected keys: 'precip', 'wind', 'feels_like', 'visibility'.
    Missing keys are filled with DEFAULTS.
    """
    # 키 보정 + 순서 고정 + dtype 강제
    row = {k: float(features.get(k, DEFAULTS[k])) for k in FEATURES}
    X = pd.DataFrame([row], columns=FEATURES).astype("float64")

    proba = float(load_model().predict_proba(X)[0][1])
    # 부동소수 연산 엣지 케이스 대비 안전 클리핑
    return max(0.0, min(1.0, proba))


def predict_delay_proba(df_features: pd.DataFrame) -> np.ndarray:
    """
    Batch inference.
    `df_features` must contain all FEATURES columns.
    Returns a NumPy array of probabilities in [0.0, 1.0].
    """
    missing = [c for c in FEATURES if c not in df_features.columns]
    if missing:
        raise KeyError(f"Missing columns for prediction: {missing}")

    X = df_features[FEATURES].astype("float64")
    proba = load_model().predict_proba(X)[:, 1]
    return proba.clip(0.0, 1.0)


# ---------- Utilities for operations ----------

def invalidate_model_cache():
    """
    Clear the cached model so the next `load_model()` reads from disk again.
    Useful for hot-reloading inside a running Streamlit app.
    """
    load_model.cache_clear()


def model_timestamp() -> float:
    """
    Returns the model file's last modified time (epoch seconds).
    If the file does not exist, returns 0.0.
    """
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0

