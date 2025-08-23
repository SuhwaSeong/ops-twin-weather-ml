# services/ai/train_dummy_model.py  (safe dummy)
from __future__ import annotations
from pathlib import Path
import sys, traceback, argparse, shutil
from datetime import datetime

import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as_canonical", action="store_true",
                    help="Also update services/ai/delay_model.pkl (NOT recommended).")
    args = ap.parse_args()

    try:
        root = Path(__file__).resolve().parents[2]
        out_dir = root / "services" / "ai"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Project root: {root}")
        print(f"[INFO] Output dir:   {out_dir}")

        rng = np.random.default_rng(42)
        n = 2000
        X = pd.DataFrame({
            "precip": rng.uniform(0, 20, n),
            "wind": rng.uniform(0, 25, n),
            "feels_like": rng.uniform(-15, 40, n),
            "visibility": rng.uniform(100, 10000, n),
        })
        harsh = (X["feels_like"] < -5) | (X["feels_like"] > 30)
        y = ((X["precip"] > 5) | (X["wind"] > 15) | (X["visibility"] < 500) | harsh).astype(int)

        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(n_estimators=120, random_state=42)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        print("[REPORT]\n", classification_report(yte, pred))

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_ts = out_dir / f"delay_model_dummy_{ts}.pkl"
        joblib.dump(clf, out_ts)
        print(f"✅ Saved dummy model to: {out_ts.resolve()}")

        if args.as_canonical:
            can = out_dir / "delay_model.pkl"
            shutil.copy2(out_ts, can)
            print(f"⚠️ Updated canonical model (dummy) → {can.resolve()}")

    except Exception:
        print("❌ Error while training/saving dummy model:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
