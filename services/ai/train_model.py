# services/ai/train_model.py
import argparse, json, shutil
from datetime import datetime
from pathlib import Path

import numpy as pd, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
)

# 🔧 단일 진실원 — 예측/앱과 동일하게 유지
FEATURES = ["precip", "wind", "feels_like", "visibility"]


def main(input_csv: str, out_canonical: str, threshold: int = 30):
    """
    delay_minutes >= threshold  → 1(지연) 라벨을 만들어 학습.
    개선점:
      - 불균형 보정(class_weight)
      - 트리 수/리프 크기 조정(확률 분해능 ↑, 과적합 ↓)
      - 확률 보정(CalibratedClassifierCV, isotonic 우선)
      - 다양한 메트릭 기록(AUC, AP, Brier, 고유 확률 개수 등)
    """
    root = Path(__file__).resolve().parents[2]
    in_path = root / input_csv
    out_path = root / out_canonical
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 데이터 로드 & 라벨 생성 ───────────────────────────────────────────────
    df = pd.read_csv(in_path)
    for c in FEATURES + ["delay_minutes"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    X = df[FEATURES].copy()
    y = (df["delay_minutes"] >= threshold).astype(int)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── 베이스 모델: RF (불균형 보정 + 확률 분해능 ↑) ─────────────────────────
    rf = RandomForestClassifier(
        n_estimators=500,              # 분해능↑ (트리 수가 확률 계단을 촘촘하게)
        min_samples_leaf=20,           # 너무 작은 리프 방지, 확률 안정
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )

    base_pipe = Pipeline(
        steps=[
            ("imp", SimpleImputer(strategy="median")),  # 결측 보정
            ("rf", rf),
        ]
    )

    # ── 확률 보정(캘리브레이션) : 계단형 확률을 부드럽게 ───────────────────────
    # 데이터가 충분하면 isotonic, 부족하면 sigmoid로 자동 폴백
    try:
        model = CalibratedClassifierCV(base_estimator=base_pipe, cv=3, method="isotonic")
        model.fit(Xtr, ytr)
    except Exception:
        model = CalibratedClassifierCV(base_estimator=base_pipe, cv=3, method="sigmoid")
        model.fit(Xtr, ytr)

    # ── 평가 ────────────────────────────────────────────────────────────────
    proba = model.predict_proba(Xte)[:, 1]
    yhat = (proba >= 0.5).astype(int)  # 리포트용 이진 예측

    acc = accuracy_score(yte, yhat)
    auc = roc_auc_score(yte, proba)
    ap = average_precision_score(yte, proba)  # PR-AUC
    brier = brier_score_loss(yte, proba)
    uniq = np.unique(np.round(proba, 6))  # 고유 확률(해상도 점검)

    print(f"Samples: train={len(Xtr)}, test={len(Xte)}  |  Pos rate(test)={yte.mean():.4f}")
    print(f"Accuracy={acc:.3f} | ROC-AUC={auc:.3f} | PR-AUC={ap:.3f} | Brier={brier:.4f}")
    print(f"Unique prob values (rounded 6dp): {len(uniq)}  e.g. {uniq[:10]}")
    print("\nClassification report:\n", classification_report(yte, yhat, digits=3))

    # ── 저장(버전 + 캐노니컬), 메트릭 기록 ────────────────────────────────────
    # NOTE: feature_names_in_을 모델에 강제로 심어 예측 시 정렬/검증에 사용
    try:
        setattr(model, "feature_names_in_", np.array(FEATURES))
    except Exception:
        pass

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ts_file = out_dir / f"delay_model_{ts}.pkl"
    joblib.dump(model, ts_file)
    shutil.copy2(ts_file, out_path)

    metrics = {
        "timestamp": ts,
        "rows_total": int(len(df)),
        "rows_train": int(len(Xtr)),
        "rows_test": int(len(Xte)),
        "positive_rate_test": float(yte.mean()),
        "threshold_minutes": int(threshold),
        "features": FEATURES,
        "accuracy": float(acc),
        "roc_auc": float(auc),
        "pr_auc": float(ap),
        "brier": float(brier),
        "unique_prob_values": int(len(uniq)),
        "canonical_model": str(out_path.as_posix()),
        "versioned_model": str(ts_file.as_posix()),
        "calibration": getattr(model, "method", "isotonic/sigmoid"),
        "estimator": "RandomForestClassifier+Calibrated",
        "rf_params": {
            "n_estimators": 500,
            "min_samples_leaf": 20,
            "class_weight": "balanced_subsample",
            "random_state": 42,
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved: {ts_file.name}")
    print(f"✅ Updated canonical: {out_path.name}")
    print(f"📊 Metrics: { (out_dir / 'metrics.json').as_posix() }")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/training/delivery_history.csv")
    ap.add_argument("--output", default="services/ai/delay_model.pkl")
    ap.add_argument("--threshold", type=int, default=30, help="Label as delayed if delay_minutes >= threshold")
    args = ap.parse_args()
    main(args.input, args.output, args.threshold)
