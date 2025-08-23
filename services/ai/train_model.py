# services/ai/train_model.py
# (KR) 지연 분류 모델 학습 스크립트: 클래스 분포 로그, 확률 보정 자동 안전장치(cv 조정/해제), 메트릭 저장
# (EN) Training script with class balance log, auto-safe probability calibration (cv adjust/disable), and metrics dump

import argparse, json, shutil
from datetime import datetime
from pathlib import Path

import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, brier_score_loss
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

# Single source of truth for features
FEATURES = ["precip", "wind", "feels_like", "visibility"]

def build_base_estimator(model_type: str):
    if model_type == "lr":
        return LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
        )
    # default: RandomForest
    return RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )

def wrap_with_calibration(base_estimator, min_class_count: int, want_calibrate: bool):
    """
    Decide calibration safely:
    - Need >= 2 folds and each class must have at least 'cv' samples.
    - If not enough, disable calibration and print a warning.
    """
    if not want_calibrate:
        return base_estimator, base_estimator.__class__.__name__, False

    # choose cv safely
    safe_cv = min(3, max(2, min_class_count))  # 2 or 3; bounded by min_class_count
    if min_class_count < 2:
        print("[Warn] Not enough samples per class for calibration (min_class<2). Disable calibration.")
        return base_estimator, base_estimator.__class__.__name__, False

    # heuristic: isotonic needs more data; fall back to sigmoid if data is small
    method = "isotonic" if min_class_count >= 10 else "sigmoid"
    model = CalibratedClassifierCV(base_estimator, method=method, cv=safe_cv)
    desc = f"Calibrated({base_estimator.__class__.__name__}, method={method}, cv={safe_cv})"
    return model, desc, True


def main(input_csv: str, out_canonical: str, threshold: int,
         model_type: str, calibrate: bool, test_size: float):
    root = Path(__file__).resolve().parents[2]
    in_path = root / input_csv
    out_path = root / out_canonical
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (0.0 < float(test_size) < 1.0):
        raise ValueError(f"--test_size must be in (0,1). Got {test_size}")

    # ---- Load ----
    if not in_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {in_path.as_posix()}")
    df = pd.read_csv(in_path)

    # ---- Validate columns ----
    needed = FEATURES + ["delay_minutes"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in training CSV: {missing}")

    # ---- Features/Target ----
X = df[FEATURES].apply(pd.to_numeric, errors="coerce")  # PATCH: 숫자 강제 변환
# NaN/inf 보호: Imputer가 NaN은 처리하지만, inf는 미리 정리
X = X.replace([np.inf, -np.inf], np.nan)

y = (df["delay_minutes"].astype(float) >= float(threshold)).astype(int)

# ---- Class balance log ----
counts = np.bincount(y, minlength=2)
neg, pos = int(counts[0]), int(counts[1])
total = neg + pos
rate = pos / total if total else 0.0
print(f"[Class balance] positive={pos}, negative={neg}, positive_rate={rate:.3f}")

if total < 4:
    print("[Warn] Very small dataset (<4 rows). Metrics may be unstable.")  # PATCH

# ---- Split ----
min_class = int(min(pos, neg))
strat = y if min_class >= 2 else None
if strat is None:
    print("[Warn] Too few samples per class for stratified split; using unstratified split.")

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=float(test_size), random_state=42, stratify=strat
)

# ---- Safe calibration decision (use counts on TRAIN split) ----
tr_counts = np.bincount(ytr, minlength=2)
min_class = int(tr_counts.min())

base = build_base_estimator(model_type)
estimator, desc, used_calibration = wrap_with_calibration(base, min_class, calibrate)

# ---- Build pipeline ----
pipe = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("scal",  StandardScaler()),
    ("model", estimator),
])

# ---- Fit ----
pipe.fit(Xtr, ytr)

# ---- Evaluate ----
yhat  = pipe.predict(Xte)
try:
    proba = pipe.predict_proba(Xte)[:, 1]
except Exception:
    proba = None

acc = accuracy_score(yte, yhat)
try:
    auc = roc_auc_score(yte, proba) if proba is not None else float("nan")
except Exception:
    auc = float("nan")

try:
    brier = brier_score_loss(yte, proba) if proba is not None else float("nan")
except Exception:
    brier = float("nan")

print(f"[Model] {desc}  |  used_calibration={used_calibration}")
print(f"[Samples] train={len(Xtr)}, test={len(Xte)}")
print(f"[Metrics] Accuracy={acc:.3f} | ROC-AUC={auc:.3f} | Brier={brier:.4f}")
print("\n[Classification report]\n", classification_report(yte, yhat, zero_division=0))
print("[Confusion matrix]\n", confusion_matrix(yte, yhat))

# ---- Save model (timestamped + canonical) ----
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
ts_file = out_dir / f"delay_model_{ts}.pkl"
joblib.dump(pipe, ts_file)
shutil.copy2(ts_file, out_path)

# ---- (PATCH) collect feature signal for metrics.json ----
feat_signal = {}
final_model = pipe.named_steps["model"]
# CalibratedClassifierCV일 수 있으니 base_estimator 추출
base_est = getattr(final_model, "base_estimator", final_model)
if hasattr(base_est, "feature_importances_"):
    feat_signal = {"type": "importances", "values": np.asarray(base_est.feature_importances_).tolist()}
elif hasattr(base_est, "coef_"):
    feat_signal = {"type": "coef", "values": np.ravel(base_est.coef_).tolist()}

# ---- Save metrics.json ----
metrics = {
    "timestamp": ts,
    "rows_total": int(len(df)),
    "rows_train": int(len(Xtr)),
    "rows_test": int(len(Xte)),
    "threshold_minutes": int(threshold),
    "features": FEATURES,
    "model": desc,
    "used_calibration": bool(used_calibration),
    "accuracy": float(acc),
    "roc_auc": float(auc),
    "brier": float(brier),
    "class_balance": {"positive": pos, "negative": neg, "positive_rate": float(rate)},
    "feature_signal": feat_signal,        # PATCH
    "canonical_model": str(out_path.as_posix()),
    "versioned_model": str(ts_file.as_posix()),
}
with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved: {ts_file.name}")
    print(f"✅ Updated canonical: {out_path.name}")
    print(f"📊 Metrics: { (out_dir / 'metrics.json').as_posix() }")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train delay classifier with safe calibration.")
    ap.add_argument("--input",  default="data/training/delivery_history.csv",
                    help="Path to training CSV relative to project root.")
    ap.add_argument("--output", default="services/ai/delay_model.pkl",
                    help="Canonical model path (a timestamped copy is also saved).")
    ap.add_argument("--threshold", type=int, default=30,
                    help="Minutes to define positive (delay >= threshold).")
    ap.add_argument("--model", choices=["rf", "lr"], default="rf",
                    help="Base estimator: rf(RandomForest) or lr(LogisticRegression).")
    ap.add_argument("--calibrate", action="store_true",
                    help="Try probability calibration (isotonic/sigmoid). Auto-disable if data too small.")
    ap.add_argument("--test_size", type=float, default=0.2,
                    help="Test split ratio in (0,1).")
    args = ap.parse_args()

    main(args.input, args.output, args.threshold, args.model, args.calibrate, args.test_size)



