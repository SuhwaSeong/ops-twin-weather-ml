# app.py — Ops-Twin Weather-Aware Logistics Dashboard (Streamlit)
# (KR) 실시간 우선 + 데모 대체, 가중 위험도, What-if 시뮬레이터, 모델 진단/리로드, CSV 내보내기
# (EN) Real-time first with demo fallback, weighted risk, what-if simulator, model diagnostics/reload, CSV exports

# --- robust project root detection & sys.path injection (KR/EN 공통) ---
import sys
from pathlib import Path

CURR = Path(__file__).resolve()
root = CURR
for _ in range(6):
    if (root / "services").is_dir() and (root / "data" / "logistics").is_dir():
        break
    root = root.parent

if not (root / "services").is_dir():
    raise RuntimeError(f"Could not find 'services' directory above: {CURR}")

if str(root) not in sys.path:
    sys.path.insert(0, str(root))

# ---------------------------------------------------------
import os
import platform
import hashlib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ✅ Load .env from project root
load_dotenv(dotenv_path=root / ".env")

from services.weather.client import get_weather
from services.risk.scoring import weather_risk
from services.logistics.eta import eta_with_weather
from services.ai.model import (
    predict_delay,
    MODEL_PATH,
    invalidate_model_cache,   # hot-reload
)

# --- Streamlit page config ---
st.set_page_config(page_title="Ops-Twin", layout="wide")
st.title("AI Factory & Logistics Ops-Twin — Germany Weather-Aware\n독일 날씨를 반영한 물류 운영 디지털 트윈")

# --- Sidebar controls (KR/EN) ---
st.sidebar.header("Controls / 설정")

# API key input (KR/EN)
api_key = st.sidebar.text_input(
    "OpenWeatherMap API Key / OpenWeatherMap API 키",
    type="password",
    value=os.environ.get("OWM_API_KEY", ""),
) or os.environ.get("OWM_API_KEY", "")

# Real-time first; optional demo
demo_mode = st.sidebar.checkbox("Demo mode (use sample weather) / 데모 모드(샘플 날씨 사용)", value=False)
fallback_to_demo = st.sidebar.checkbox("Fallback to demo when live fetch fails / 실시간 조회 실패 시 데모로 대체", value=True)

# Demo weighting / severity (only in demo)
if demo_mode or fallback_to_demo:
    st.sidebar.markdown("**Demo settings / 데모 설정**")
    demo_severity = st.sidebar.slider(
        "Demo weather severity (0.5–2.0) / 데모 기상 강도", 0.5, 2.0, 1.0, 0.1,
        help="(EN) Scales precip/wind extremes in demo data. / (KR) 데모 데이터의 강수·풍속 상한을 조절합니다."
    )
    demo_ai_boost_pct = st.sidebar.slider(
        "Demo AI probability boost (%) / 데모에서만 AI 지연확률 가중(%)", 0, 100, 30, 5,
        help="(EN) Multiplies AI delay prob only in demo. / (KR) 데모 화면에서만 시각적 강조를 위해 곱합니다."
    )
else:
    demo_severity = 1.0
    demo_ai_boost_pct = 0

# Cost-based classification threshold
st.sidebar.markdown("---")
st.sidebar.header("Cost-based threshold / 비용 기반 임계값")
cost_fn = st.sidebar.slider("Cost of missed delay (FN) / 지연 미탐지 비용(FN)", 1, 10, 7)
cost_fp = st.sidebar.slider("Cost of false alert (FP) / 오탐지 비용(FP)", 1, 10, 3)
threshold = max(0.1, min(0.9, 0.5 + (cost_fp - cost_fn) * 0.05))
st.sidebar.write(f"Current risk threshold = **{threshold:.2f}** / 현재 위험 임계값")

# Weights for route risk (Weather vs AI)
st.sidebar.markdown("---")
st.sidebar.header("Route risk weights / 경로 위험 가중치")
w_weather = st.sidebar.slider("Weight: Weather risk / 날씨 위험 가중치", 0.0, 1.0, 0.60, step=0.05)
w_ai = round(1.0 - w_weather, 2)
st.sidebar.write(f"Weight: AI delay prob = **{w_ai:.2f}** / AI 지연확률 가중치")

# 🔄 Hot-reload model
if st.sidebar.button("Reload model / 모델 다시 불러오기"):
    try:
        invalidate_model_cache()
        st.sidebar.success("Model cache cleared. / 모델 캐시를 삭제했습니다.")
    except Exception as e:
        st.sidebar.warning(f"Reload failed: {e}")
    st.rerun()

# Guard for API key (unless demo)
if not api_key and not demo_mode:
    st.info("Provide an API key or enable Demo mode. / API 키를 입력하거나 데모 모드를 켜주세요.")
    st.stop()

# --- Data paths ---
ROOT = root
DATA_DIR = ROOT / "data" / "logistics"

# Load CSVs
cities = pd.read_csv(DATA_DIR / "cities.csv")
routes = pd.read_csv(DATA_DIR / "routes.csv")

# Validation
if cities.empty or routes.empty:
    st.error("cities.csv 또는 routes.csv가 비어 있습니다. / Check data/logistics/*.csv")
    st.stop()

required_city_cols = {"city", "lat", "lon"}
required_route_cols = {"src", "dst", "base_eta_h"}
if not required_city_cols.issubset(cities.columns):
    st.error(f"cities.csv must contain: {sorted(required_city_cols)}"); st.stop()
if not required_route_cols.issubset(routes.columns):
    st.error(f"routes.csv must contain: {sorted(required_route_cols)}"); st.stop()

# Clean numeric
cities["lat"] = pd.to_numeric(cities["lat"], errors="coerce")
cities["lon"] = pd.to_numeric(cities["lon"], errors="coerce")
cities = cities.dropna(subset=["lat", "lon"])
routes["base_eta_h"] = pd.to_numeric(routes["base_eta_h"], errors="coerce").fillna(0)

# --- Weather fetch with caching ---
@st.cache_data(ttl=300)
def fetch_weather(city: str, key: str, demo: bool, demo_sev: float, allow_demo_fallback: bool):
    """Return dict with keys we use downstream. / 후속 계산에 필요한 키를 포함한 dict 반환"""

    def _demo_payload(city_name: str) -> dict:
        # fixed seed for reproducible demo values / 재현 가능한 데모 값
        h = hashlib.md5(city_name.encode("utf-8")).hexdigest()
        seed = int(h[:8], 16)
        rng = np.random.default_rng(seed)
        precip = float(rng.uniform(0, 15 * demo_sev))
        wind   = float(rng.uniform(0, 20 * demo_sev))
        vis    = float(rng.uniform(max(50.0, 200.0 / demo_sev), 10000.0))
        temp   = float(rng.uniform(-10, 40))  # feels-like
        return {"city": city_name, "temp": temp, "wind": wind, "condition": "DEMO",
                "precip": precip, "visibility": vis}

    if demo:
        return _demo_payload(city)

    # live first
    try:
        return get_weather(city, key)
    except Exception as e:
        if allow_demo_fallback:
            payload = _demo_payload(city)
            payload["condition"] = f"DEMO-FALLBACK ({e})"
            return payload
        return {"city": city, "temp": None, "wind": None, "condition": f"ERR: {e}",
                "precip": None, "visibility": None}

# ✅ Refresh button
if st.sidebar.button("Refresh weather now / 날씨 지금 새로고침"):
    try:
        fetch_weather.clear()
    except Exception as e:
        st.sidebar.warning(f"Could not clear cache: {e}")
    st.rerun()

def fetch_all(cities_list, key, demo, demo_sev, allow_demo_fallback):
    """Threaded fetch to speed up. / 병렬 조회로 속도 향상"""
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_weather, c, key, demo, demo_sev, allow_demo_fallback): c for c in cities_list}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as e:
                results.append({"city": futs[fut], "condition": f"ERR: {e}",
                                "temp": None, "wind": None, "precip": None, "visibility": None})
    return results

# Collect weather
city_list = list(cities["city"])
records = fetch_all(city_list, api_key, demo_mode, demo_severity, fallback_to_demo)

# Compute risk + AI prob per city
for w in records:
    # weather risk
    try:
        w["risk"] = weather_risk(w)
    except Exception as e:
        w["risk"] = np.nan
        w["risk_note"] = f"risk_fallback:{e}"

    # AI delay probability
    try:
        features = {
            "precip": float(w.get("precip", 0.0) or 0.0),
            "wind": float(w.get("wind", 0.0) or 0.0),
            "feels_like": float(w.get("temp", 15.0) or 15.0),
            "visibility": float(w.get("visibility", 10000.0) or 10000.0),
        }
        ai_prob = predict_delay(features)  # 0.0 ~ 1.0
        if demo_mode or str(w.get("condition", "")).startswith("DEMO"):
            boost = (100.0 + float(demo_ai_boost_pct)) / 100.0
            ai_prob = float(min(1.0, ai_prob * boost))
        w["ai_delay_prob"] = ai_prob
    except Exception as e:
        w["ai_delay_prob"] = np.nan
        w["ai_delay_note"] = f"ai_fallback:{e}"

# Build DataFrame
weather_df = pd.DataFrame(records)

# Optional debug (SHOW_DEBUG=1)
if os.environ.get("SHOW_DEBUG") == "1":
    with st.expander("Debug: unique AI probs / 디버그: 고유 AI 확률", expanded=False):
        try:
            vals = weather_df["ai_delay_prob"].dropna().to_numpy()
            uniq = np.unique(vals)
            st.write("unique probs:", uniq.tolist(), "count:", len(uniq))
            if len(uniq) == 1:
                st.error("Constant prediction (dummy or feature issue). / 확률이 모두 동일합니다(더미 모델이거나 피처 문제일 수 있음).")
            else:
                st.success("Row-wise variability (OK). / 행마다 값이 다릅니다(정상).")
        except Exception as e:
            st.warning(f"debug check failed: {e}")

# Pretty percent column & tidy order
if "ai_delay_prob" in weather_df.columns:
    weather_df["AI Delay Probability (%) / AI 지연확률(%)"] = (weather_df["ai_delay_prob"] * 100).round(3)

cols_pref = [
    "city", "condition", "temp", "wind", "precip", "visibility",
    "AI Delay Probability (%) / AI 지연확률(%)", "risk"
]
cols_pref = [c for c in cols_pref if c in weather_df.columns]
other_cols = [c for c in weather_df.columns if c not in cols_pref]
weather_df = weather_df[cols_pref + other_cols]

# Sort priority
if "ai_delay_prob" in weather_df.columns:
    weather_df = weather_df.sort_values("ai_delay_prob", ascending=False, na_position="last")
else:
    weather_df = weather_df.sort_values("risk", ascending=False, na_position="last")

# KPI + diagnostics
fail_msgs = []
if "risk_note" in weather_df.columns:
    fail_msgs += [f"[risk] {row.city}: {row.risk_note}" for _, row in weather_df[weather_df["risk_note"].notna()].iterrows()]
if "ai_delay_note" in weather_df.columns:
    fail_msgs += [f"[ai] {row.city}: {row.ai_delay_note}" for _, row in weather_df[weather_df["ai_delay_note"].notna()].iterrows()]

st.subheader("🌦️ City Weather & Risk with AI Delay Probability / 도시별 날씨 · 위험도 · AI 지연확률")
if fail_msgs:
    st.warning(f"{len(fail_msgs)} issue(s) detected — see Diagnostics below. / {len(fail_msgs)}건의 문제가 감지되었습니다. 아래 ‘진단’ 섹션을 확인하세요.")
st.caption(f"Mode — Live first{' + demo fallback' if fallback_to_demo else ''}{' (Demo ON)' if demo_mode else ''}")

if weather_df.get("ai_delay_prob") is not None and weather_df["ai_delay_prob"].notna().sum() == 0:
    st.warning("All AI probabilities are NaN. Check the model and inputs. / AI 확률이 모두 NaN입니다. 모델과 입력값을 확인하세요.")

# Display table
display_df = weather_df.drop(columns=["ai_delay_prob"], errors="ignore").reset_index(drop=True)

def _heat(val):
    try:
        if pd.isna(val): return ""
        intensity = min(max(float(val), 0.0), 100.0) / 100.0
        return f"background-color: rgba(255, 0, 0, {intensity*0.35});"
    except Exception:
        return ""

prob_col = "AI Delay Probability (%) / AI 지연확률(%)"
if prob_col in display_df.columns:
    try:
        styled = display_df.style.applymap(_heat, subset=[prob_col])
        st.dataframe(
            styled,
            use_container_width=True,
            column_config={prob_col: st.column_config.NumberColumn(prob_col, format="%.3f %%")},
            hide_index=True,
        )
    except Exception:
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={prob_col: st.column_config.NumberColumn(prob_col, format="%.3f %%")},
            hide_index=True,
        )
else:
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# Diagnostics panel
if fail_msgs:
    with st.expander("Diagnostics (failed cities) / 진단(실패 도시)"):
        st.write("\n".join(fail_msgs))

# --- Map (AI% vs Weather Risk) ---
geo_df = weather_df.merge(cities, on="city")
geo_df["ai_delay_prob"] = pd.to_numeric(geo_df.get("ai_delay_prob", 0.0), errors="coerce")
geo_df["ai_prob_pct"] = (geo_df["ai_delay_prob"] * 100).round(2)
geo_df["risk_plot"] = pd.to_numeric(geo_df.get("risk", 0.0), errors="coerce")

color_by = st.radio(
    "Map color by / 지도 색 기준",
    options=["AI Delay (%)", "Weather Risk"],
    index=0,
    horizontal=True,
)
color_col = "ai_prob_pct" if color_by == "AI Delay (%)" else "risk_plot"

fig = px.scatter_mapbox(
    geo_df,
    lat="lat", lon="lon",
    hover_name="city",
    hover_data={"ai_prob_pct": True, "risk_plot": True},
    color=color_col,
    size="ai_delay_prob",
    zoom=4, height=420,
)
fig.update_layout(
    mapbox_style="open-street-map",
    margin=dict(l=0, r=0, t=0, b=0),
    coloraxis_colorbar=dict(title="AI Delay (%)" if color_col == "ai_prob_pct" else "Weather Risk"),
)
st.plotly_chart(fig, use_container_width=True)

# --- What-if Simulator (per city) ---
st.subheader("🧪 What-if Simulator (per city) / 가정 실험(도시별)")
col1, col2 = st.columns([1, 2])
with col1:
    pick_city = st.selectbox("City / 도시", options=list(cities["city"]))
    base = weather_df.set_index("city").to_dict(orient="index").get(pick_city, {})
    precip = st.slider("Precip (mm/h) / 강수량", 0.0, 30.0, float(base.get("precip", 0.0) or 0.0), 0.1)
    wind   = st.slider("Wind (m/s) / 풍속", 0.0, 30.0, float(base.get("wind", 0.0) or 0.0), 0.1)
    feels  = st.slider("Feels like (°C) / 체감 온도", -20.0, 45.0, float(base.get("temp", 15.0) or 15.0), 0.5)
    vis    = st.slider("Visibility (m) / 가시거리(시정)", 100.0, 10000.0, float(base.get("visibility", 10000.0) or 10000.0), 100.0)
sim_features = {"precip": precip, "wind": wind, "feels_like": feels, "visibility": vis}
try:
    sim_prob = predict_delay(sim_features)  # 0~1
    st.metric("AI Delay Probability (what-if) / 가정 시나리오 AI 지연확률", f"{sim_prob*100:.2f}%")
    msg = "Consider delaying or re-routing. / 지연 또는 우회를 검토하세요." if sim_prob >= threshold else "Proceed as planned. / 계획대로 진행해도 좋습니다."
    st.caption(f"Suggested action: **{msg}** (threshold={threshold:.2f})")
except Exception as e:
    st.warning(f"Simulation failed: {e}")

# --- Route mapping & weighted route risk (Weather vs AI) ---
merged = routes.merge(
    weather_df[["city", "risk"]].rename(columns={"city": "src", "risk": "src_risk"}), on="src", how="left"
).merge(
    weather_df[["city", "risk"]].rename(columns={"city": "dst", "risk": "dst_risk"}), on="dst", how="left"
)

# NaN-safe averages
merged["route_risk_weather"] = np.nanmean(
    np.vstack([merged["src_risk"].to_numpy(dtype="float"), merged["dst_risk"].to_numpy(dtype="float")]),
    axis=0
)
# AI probs for src/dst
ai_src = weather_df[["city", "ai_delay_prob"]].rename(columns={"city": "src", "ai_delay_prob": "src_ai"})
ai_dst = weather_df[["city", "ai_delay_prob"]].rename(columns={"city": "dst", "ai_delay_prob": "dst_ai"})
merged = merged.merge(ai_src, on="src", how="left").merge(ai_dst, on="dst", how="left")
merged["route_ai_prob"] = np.nanmean(
    np.vstack([merged["src_ai"].to_numpy(dtype="float"), merged["dst_ai"].to_numpy(dtype="float")]),
    axis=0
)

# Weighted risk & ETA
merged[["route_risk_weather", "route_ai_prob"]] = merged[["route_risk_weather", "route_ai_prob"]].fillna(0.0)
merged["route_risk"] = (w_weather * merged["route_risk_weather"] + w_ai * merged["route_ai_prob"]).round(3)
merged["eta_weather_h"] = merged.apply(lambda r: eta_with_weather(r["base_eta_h"], r["route_risk"]), axis=1)

# Derived fields
merged = merged.assign(
    route = merged["src"] + " → " + merged["dst"],
    delay_h = (merged["eta_weather_h"] - merged["base_eta_h"]).round(2)
)

st.subheader("🚚 Route ETA with Weighted Risk (Weather vs AI) / 경로 ETA(가중 위험 반영)")
st.caption(f"Weights — Weather: {w_weather:.2f}, AI: {w_ai:.2f} / 적용 가중치 — 날씨 {w_weather:.2f}, AI {w_ai:.2f}")
st.dataframe(merged.sort_values("eta_weather_h", ascending=False), use_container_width=True)

# --- ETA comparison charts ---
st.subheader("⏱ ETA Comparison (Base vs Weighted-Risk Adjusted) / ETA 비교")
topN = st.slider("Show top N routes by delay (hours) / 지연 상위 N개 경로", 5, 30, 10, key="topN_delay")
df_top = merged.nlargest(topN, "delay_h")

plot_df = df_top[["route", "base_eta_h", "eta_weather_h"]].melt(id_vars="route", var_name="type", value_name="hours")
fig_eta = px.bar(plot_df, x="route", y="hours", barmode="group", hover_data=None, height=420)
fig_eta.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_eta, use_container_width=True)

st.subheader("📉 Delay by Route (hours) / 경로별 지연 시간")
fig_delay = px.bar(
    df_top,
    x="route",
    y="delay_h",
    hover_data=["src_risk", "dst_risk", "route_risk_weather", "route_ai_prob", "route_risk", "base_eta_h", "eta_weather_h"],
    height=380,
)
fig_delay.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_delay, use_container_width=True)
st.caption("Positive = delay, negative = faster than base ETA. / 양수는 지연, 음수는 기준 ETA보다 빠름을 의미합니다.")

# --- Downloads ---
st.download_button(
    "Download city weather with AI delay (CSV) / 도시별 날씨·AI 지연 CSV 다운로드",
    data=weather_df.to_csv(index=False).encode("utf-8"),
    file_name="city_weather_ai_delay.csv",
    mime="text/csv",
)
st.download_button(
    "Download routes with weighted risk (CSV) / 가중 위험 적용 경로 CSV 다운로드",
    data=merged.to_csv(index=False).encode("utf-8"),
    file_name="routes_weighted_risk.csv",
    mime="text/csv",
)

# --- Suggested actions ---
st.subheader("🧭 Suggested Ops Actions / 권장 운영 조치")
hi = merged[merged["route_risk"] >= threshold]
if len(hi):
    st.error(f"{len(hi)} high-risk routes — delay or re-route. / 고위험 경로 {len(hi)}건 — 지연 또는 우회를 검토하세요.")
else:
    st.success("All routes normal. Proceed. / 모든 경로가 정상입니다.")

# --- Model / environment metadata ---
try:
    import sklearn, joblib
    mtime = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    st.caption(
        f"Model: {MODEL_PATH.name} (modified {mtime}) · "
        f"scikit-learn {sklearn.__version__}, joblib {joblib.__version__}, Python {platform.python_version()}"
    )
except Exception:
    st.caption("Model metadata unavailable. / 모델 메타데이터를 표시할 수 없습니다.")

# ── Model diagnostics (single block; KR/EN) ───────────────────────────────────
with st.expander("🧪 Model diagnostics / 모델 진단", expanded=False):
    from services.ai.model import load_model, FEATURES
    import numpy as np

    def _final_estimator(m):
        # If Pipeline, return the last step that can predict; else m itself
        est = m
        steps = getattr(m, "named_steps", None)
        if steps:
            for _, step in reversed(list(steps.items())):
                if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                    est = step
                    break
        return est

    m = load_model()
    est = _final_estimator(m)

    st.write("model type / 모델 타입:", type(m).__name__)
    st.write("final estimator / 최종 추정기:", type(est).__name__)

    trained_feats = getattr(est, "feature_names_in_", getattr(m, "feature_names_in_", None))
    st.write("trained features / 학습 피처:", None if trained_feats is None else list(trained_feats))
    st.write("code FEATURES / 코드 피처:", FEATURES)

    # Dummy?
    try:
        from sklearn.dummy import DummyClassifier
        st.write("is DummyClassifier? / 더미 모델 여부:", isinstance(est, DummyClassifier))
    except Exception:
        pass

    # Feature match check
    if trained_feats is not None:
        missing_in_code = [c for c in trained_feats if c not in FEATURES]
        extra_in_code   = [c for c in FEATURES if c not in trained_feats]
        if missing_in_code or extra_in_code:
            st.error({"missing_in_code": missing_in_code, "extra_in_code": extra_in_code})
        else:
            st.success("Trained features == Code FEATURES (OK) / 학습 피처와 코드 피처가 일치합니다.")

    # Influence
    if hasattr(est, "coef_"):
        norm = float(np.linalg.norm(est.coef_))
        st.write("coef_ norm:", norm)
    elif hasattr(est, "feature_importances_"):
        fi = getattr(est, "feature_importances_")
        st.write("feature_importances_ sum:", float(np.sum(fi)))
    else:
        st.info("No coef_/feature_importances_ (model type). / 해당 속성이 없는 모델 타입입니다.")
