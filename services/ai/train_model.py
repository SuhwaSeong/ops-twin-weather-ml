# services/ai/train_model.py
# (KR) 지연 분류 모델 학습 스크립트: 클래스 분포 로그, 확률 보정(Calibration) 옵션, 메트릭 저장
# (EN) Training script with class balance log, optional probability calibration, and metrics dump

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
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

# Single source of truth for features
FEATURES = ["precip", "wind", "feels_like", "visibility"]

def build_estimator(model_type: str, calibrate: bool):
    """
    Return (final_model, description)
    model_type: 'rf' or 'lr'
    calibrate: bool -> wrap with CalibratedClassifierCV
    """
    if model_type == "lr":
        base = LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
        )
    else:  # 'rf'
        base = RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        )

    model = base
    desc = model.__class__.__name__
    if calibrate:
        # isotonic is more flexible; sigmoid is faster. Choose via arg if needed later.
        model = CalibratedClassifierCV(base, method="isotonic", cv=3)
        desc = f"Calibrated({desc})"
    return model, desc


def main(input_csv: str, out_canonical: str, threshold: int, model_type: str, calibrate: bool, test_size: float):
    root = Path(__file__).resolve().parents[2]
    in_path = root / input_csv
    out_path = root / out_canonical
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load ----
    df = pd.read_csv(in_path)

    # ---- Validate columns ----
    needed = FEATURES + ["delay_minutes"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # ---- Features/Target ----
    X = df[FEATURES].copy()
    y = (df["delay_minutes"] >= int(threshold)).astype(int)

    # ---- Class balance log ----
    pos = int(y.sum()); neg = int((1 - y).sum())
    total = pos + neg
    rate = pos / total if total else 0
    print(f"[Class balance] positive={pos}, negative={neg}, rate={rate:.3f}")

    # ---- Split ----
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=float(test_size), random_state=42, stratify=y if pos and neg else None
    )

    # ---- Build pipeline ----
    estimator, desc = build_estimator(model_type, calibrate)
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

    print(f"[Model] {desc}")
    print(f"[Samples] train={len(Xtr)}, test={len(Xte)}")
    print(f"[Metrics] Accuracy={acc:.3f} | ROC-AUC={auc:.3f} | Brier={brier:.4f}")
    print("\n[Classification report]\n", classification_report(yte, yhat))
    print("[Confusion matrix]\n", confusion_matrix(yte, yhat))

    # ---- Save model (timestamped + canonical) ----
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_file = out_dir / f"delay_model_{ts}.pkl"
    joblib.dump(pipe, ts_file)
    shutil.copy2(ts_file, out_path)

    # ---- Save metrics.json ----
    metrics = {
        "timestamp": ts,
        "rows_total": int(len(df)),
        "rows_train": int(len(Xtr)),
        "rows_test": int(len(Xte)),
        "threshold_minutes": int(threshold),
        "features": FEATURES,
        "model": desc,
        "accuracy": float(acc),
        "roc_auc": float(auc),
        "brier": float(brier),
        "class_balance": {"positive": pos, "negative": neg, "rate": float(rate)},
        "canonical_model": str(out_path.as_posix()),
        "versioned_model": str(ts_file.as_posix()),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved: {ts_file.name}")
    print(f"✅ Updated canonical: {out_path.name}")
    print(f"📊 Metrics: { (out_dir / 'metrics.json').as_posix() }")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train delay classifier with optional calibration.")
    ap.add_argument("--input",  default="data/training/delivery_history.csv",
                    help="Path to training CSV relative to project root.")
    ap.add_argument("--output", default="services/ai/delay_model.pkl",
                    help="Canonical model path (a timestamped copy is also saved).")
    ap.add_argument("--threshold", type=int, default=30,
                    help="Minutes to define positive (delay >= threshold).")
    ap.add_argument("--model", choices=["rf", "lr"], default="rf",
                    help="Base estimator: rf(RandomForest) or lr(LogisticRegression).")
    ap.add_argument("--calibrate", action="store_true",
                    help="Enable probability calibration (isotonic, cv=3).")
    ap.add_argument("--test_size", type=float, default=0.2,
                    help="Test split ratio.")
    args = ap.parse_args()

    main(args.input, args.output, args.threshold, args.model, args.calibrate, args.test_size)
