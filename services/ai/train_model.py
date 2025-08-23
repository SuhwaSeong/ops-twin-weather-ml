# services/ai/train_model.py
import argparse, json, shutil
from datetime import datetime
from pathlib import Path

import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

FEATURES = ["precip","wind","feels_like","visibility"]

def main(input_csv: str, out_canonical: str, threshold: int = 30):
    root = Path(__file__).resolve().parents[2]
    in_path = root / input_csv
    out_path = root / out_canonical
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    for c in FEATURES + ["delay_minutes"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    X = df[FEATURES].copy()
    y = (df["delay_minutes"] >= threshold).astype(int)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("scal",  StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        )),
    ])
    pipe.fit(Xtr, ytr)

    yhat  = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, yhat)
    try:
        auc = roc_auc_score(yte, proba)
    except Exception:
        auc = float("nan")

    print(f"Samples: train={len(Xtr)}, test={len(Xte)}")
    print(f"Accuracy={acc:.3f} | ROC-AUC={auc:.3f}")
    print("\nClassification report:\n", classification_report(yte, yhat))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_file = out_dir / f"delay_model_{ts}.pkl"
    joblib.dump(pipe, ts_file)
    shutil.copy2(ts_file, out_path)

    metrics = {
        "timestamp": ts,
        "rows_total": int(len(df)),
        "rows_train": int(len(Xtr)),
        "rows_test": int(len(Xte)),
        "threshold_minutes": int(threshold),
        "features": FEATURES,
        "accuracy": float(acc),
        "roc_auc": float(auc),
        "canonical_model": str(out_path.as_posix()),
        "versioned_model": str(ts_file.as_posix()),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved: {ts_file.name}")
    print(f"✅ Updated canonical: {out_path.name}")
    print(f"📊 Metrics: { (out_dir / 'metrics.json').as_posix() }")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default="data/training/delivery_history.csv")
    ap.add_argument("--output", default="services/ai/delay_model.pkl")
    ap.add_argument("--threshold", type=int, default=30)
    args = ap.parse_args()
    main(args.input, args.output, args.threshold)
