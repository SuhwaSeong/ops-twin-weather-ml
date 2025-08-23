# apps/dashboard/app.py
# (KR) 날씨+운영 데이터 기반 물류 지연 리스크 대시보드 (Streamlit)
# (EN) Weather + Ops driven logistics delay-risk dashboard (Streamlit)

# ── Robust project root detection & sys.path injection ─────────────────────────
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

# ── Imports ───────────────────────────────────────────────────────────────────
import os
import platform
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load .env from project root
load_dotenv(dotenv_path=root / ".env")

from services.weather.client import get_weather
from services.risk.scoring import weather_risk
from services.logistics.eta import eta_with_weather
from services.ai.model import predict_delay, MODEL_PATH, invalidate_model_cache  # AI inference, model path, hot-reload

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Ops-Twin", layout="wide")
st.title("AI Factory & Logistics Ops-Twin — Germany Weather-Aware")

# ── Sidebar: Controls ────────────────────────────────────────────────────────
st.sidebar.header("Controls / 설정")

# API key input (OpenWeatherMap) — prefer st.secrets, fallback to env
default_api = (st.secrets.get("OWM_API_KEY", None) if "OWM_API_KEY" in st.secrets else os.environ.get("OWM_API_KEY", ""))
api_key = st.sidebar.text_input("OpenWeatherMap API Key", type="password", value=default_api) or default_api

# Demo / fallback
demo_mode = st.sidebar.checkbox("Demo mode (use sample weather) / 데모 모드", value=False)
fallback_to_demo = st.sidebar.checkbox("Fallback to demo when live fetch fails / 라이브 실패 시 데모 사용", value=True)

# Demo tuning (used only if demo is used or fallback occurs)
if demo_mode or fallback_to_demo:
    st.sidebar.markdown("**Demo settings / 데모 설정**")
    demo_severity = st.sidebar.slider(
        "Demo weather severity (0.5–2.0) / 데모 기상 강도", 0.5, 2.0, 1.0, 0.1,
        help="Scales precip/wind extremes in demo data."
    )
    demo_ai_boost_pct = st.sidebar.slider(
        "Demo AI probability boost (%) / 데모 AI 확률 부스트", 0, 100, 30, 5,
        help="Multiplies AI delay prob only in demo (visual emphasis)."
    )
else:
    demo_severity = 1.0
    demo_ai_boost_pct = 0

# Cost-based threshold
st.sidebar.markdown("---")
st.sidebar.header("Cost-based threshold / 비용 기반 임계치")
cost_fn = st.sidebar.slider("Cost of missed delay (FN) / 지연 미탐지 비용", 1, 10, 7)
cost_fp = st.sidebar.slider("Cost of false alert (FP) / 오탐 비용", 1, 10, 3)
threshold = max(0.1, min(0.9, 0.5 + (cost_fp - cost_fn) * 0.05))
st.sidebar.write(f"Current risk threshold = **{threshold:.2f}**")

# Route risk weighting
st.sidebar.markdown("---")
st.sidebar.header("Route Risk Weights / 경로 리스크 가중치")
w_weather = st.sidebar.slider("Weight: Weather risk / 날씨 리스크 가중치", 0.0, 1.0, 0.60, step=0.05)
w_ai = round(1.0 - w_weather, 2)
st.sidebar.write(f"Weight: AI delay prob = **{w_ai:.2f}**")

# --- Debug toggle (NEW) ---
st.sidebar.markdown("---")
_initial_debug = (str(st.secrets.get("SHOW_DEBUG", "0")) == "1") or (os.environ.get("SHOW_DEBUG", "0") == "1")
show_debug = st.sidebar.checkbox("Show debug panel / 디버그 패널 표시", value=_initial_debug)

# Buttons: refresh weather + reload model
st.sidebar.markdown("---")
if st.sidebar.button("Refresh weather now / 날씨 즉시 새로고침"):
    try:
        # Will be defined below via @st.cache_data
        fetch_weather.clear()   # type: ignore
    except Exception as e:
        st.sidebar.warning(f"Could not clear cache: {e}")
    try:
        st.rerun()
    except AttributeError:
        st.experimental_rerun()

if st.sidebar.button("Reload model / 모델 다시 불러오기"):
    try:
        invalidate_model_cache()
        st.sidebar.success("Model cache cleared. / 모델 캐시 초기화됨.")
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Failed to reload model: {e}")

# If no API key and not demo → stop
if not api_key and not demo_mode:
    st.info("Provide API key to fetch live weather or enable Demo mode. / 라이브 날씨를 쓰려면 API 키를 넣거나 데모 모드를 켜세요.")
    st.stop()

# ── Data paths & loading ──────────────────────────────────────────────────────
ROOT = root
DATA_DIR = ROOT / "data" / "logistics"

try:
    cities = pd.read_csv(DATA_DIR / "cities.csv")
    routes = pd.read_csv(DATA_DIR / "routes.csv")
except Exception as e:
    st.error(f"Failed to read CSVs: {e}")
    st.stop()

# Validate schema
if cities.empty or routes.empty:
    st.error("cities.csv or routes.csv is empty. Please check data/logistics/*.csv")
    st.stop()

required_city_cols = {"city", "lat", "lon"}
required_route_cols = {"src", "dst", "base_eta_h"}
if not required_city_cols.issubset(cities.columns):
    st.error(f"cities.csv must contain columns: {sorted(required_city_cols)}"); st.stop()
if not required_route_cols.issubset(routes.columns):
    st.error(f"routes.csv must contain columns: {sorted(required_route_cols)}"); st.stop()

# Numeric cleaning
cities["lat"] = pd.to_numeric(cities["lat"], errors="coerce")
cities["lon"] = pd.to_numeric(cities["lon"], errors="coerce")
cities = cities.dropna(subset=["lat", "lon"])
routes["base_eta_h"] = pd.to_numeric(routes["base_eta_h"], errors="coerce").fillna(0.0)

# ── Weather fetch (cached) ────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_weather(city: str, key: str, demo: bool, demo_sev: float, allow_demo_fallback: bool):
    """
    (KR) 라이브 우선, 실패 시(옵션) 데모 페이로드 / (EN) Live-first, demo fallback (optional).
    Return dict with keys: city, temp, wind, condition, precip, visibility
    """
    def _demo_payload(city_name: str) -> dict:
        seed = abs(hash(city_name)) % 10_000
        rng = np.random.default_rng(seed)
        precip = float(rng.uniform(0, 15 * demo_sev))
        wind = float(rng.uniform(0, 20 * demo_sev))
        vis = float(rng.uniform(max(50.0, 200.0 / demo_sev), 10000.0))
        temp = float(rng.uniform(-10, 40))  # feels-like
        return {"city": city_name, "temp": temp, "wind": wind, "condition": "DEMO", "precip": precip, "visibility": vis}

    if demo:
        return _demo_payload(city)

    try:
        return get_weather(city, key)
    except Exception as e:
        if allow_demo_fallback:
            payload = _demo_payload(city)
            payload["condition"] = f"DEMO-FALLBACK ({e})"
            return payload
        return {"city": city, "temp": None, "wind": None, "condition": f"ERR: {e}", "precip": None, "visibility": None}

def fetch_all(cities_list, key, demo, demo_sev, allow_demo_fallback):
    """Threaded fetch for multiple cities."""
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

# Collect weather (live first, optional demo/fallback)
city_list = list(cities["city"])
records = fetch_all(city_list, api_key, demo_mode, demo_severity, fallback_to_demo)

# ── Compute per-city risk & AI probability ────────────────────────────────────
for w in records:
    # Weather risk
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

weather_df = pd.DataFrame(records)

# Optional debug: show unique AI probabilities (only if sidebar toggle ON)
if show_debug:
    with st.expander("Debug: unique AI probs / 고유 AI 확률 확인", expanded=False):
        try:
            vals = weather_df["ai_delay_prob"].dropna().to_numpy()
            uniq = np.unique(vals)
            st.write("unique probs:", uniq.tolist())
            st.write("count:", len(uniq))
            if len(uniq) == 1:
                st.error("Constant predictions → dummy model or feature issue. / 상수 예측(더미/피처 문제 가능)")
            else:
                st.success("Varying probabilities per row (OK). / 행마다 확률 다름(정상)")
        except Exception as e:
            st.warning(f"debug check failed: {e}")

# Presentation columns
if "ai_delay_prob" in weather_df.columns:
    weather_df["AI Delay Probability (%)"] = (weather_df["ai_delay_prob"] * 100).round(2)

cols_pref = ["city", "condition", "temp", "wind", "precip", "visibility",
             "AI Delay Probability (%)", "risk"]
cols_pref = [c for c in cols_pref if c in weather_df.columns]
other_cols = [c for c in weather_df.columns if c not in cols_pref]
weather_df = weather_df[cols_pref + other_cols]

# Sort for readability
if "ai_delay_prob" in weather_df.columns:
    weather_df = weather_df.sort_values("ai_delay_prob", ascending=False, na_position="last")
else:
    weather_df = weather_df.sort_values("risk", ascending=False, na_position="last")

# Collect diagnostics (fetch failures, etc.)
fail_msgs = []
if "risk_note" in weather_df.columns:
    fail_msgs += [f"[risk] {row.city}: {row.risk_note}" for _, row in weather_df[weather_df["risk_note"].notna()].iterrows()]
if "ai_delay_note" in weather_df.columns:
    fail_msgs += [f"[ai] {row.city}: {row.ai_delay_note}" for _, row in weather_df[weather_df["ai_delay_note"].notna()].iterrows()]

# ── City table ────────────────────────────────────────────────────────────────
st.subheader("🌦️ City Weather & Risk with AI Delay Probability / 도시별 날씨·리스크·AI 지연확률")
if fail_msgs:
    st.warning(f"{len(fail_msgs)} issue(s) detected. See Diagnostics below. / 아래 진단을 확인하세요.")
st.caption(f"Mode — Live first{' + demo fallback' if fallback_to_demo else ''}{' (Demo ON)' if demo_mode else ''}")

display_df = weather_df.drop(columns=["ai_delay_prob"], errors="ignore").reset_index(drop=True)

def _heat(val):
    try:
        if pd.isna(val): return ""
        intensity = min(max(float(val), 0.0), 100.0) / 100.0  # 0~1 alpha
        return f"background-color: rgba(255, 0, 0, {intensity*0.35});"
    except Exception:
        return ""

if "AI Delay Probability (%)" in display_df.columns:
    try:
        styled = display_df.style.applymap(_heat, subset=["AI Delay Probability (%)"])
        st.dataframe(
            styled,
            use_container_width=True,
            column_config={
                "AI Delay Probability (%)": st.column_config.NumberColumn(
                    "AI Delay Probability (%)",
                    format="%.2f %%",
                    help="AI-predicted delay probability (%)"
                )
            },
            hide_index=True,
        )
    except Exception:
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "AI Delay Probability (%)": st.column_config.NumberColumn(
                    "AI Delay Probability (%)",
                    format="%.2f %%"
                )
            },
            hide_index=True,
        )
else:
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# Diagnostics panel (fetch errors, etc.)
if fail_msgs:
    with st.expander("Diagnostics (failed cities) / 진단(실패 도시)", expanded=False):
        st.write("\n".join(fail_msgs))

# ── Map ───────────────────────────────────────────────────────────────────────
geo_df = weather_df.merge(cities, on="city")
geo_df["ai_delay_prob"] = pd.to_numeric(geo_df.get("ai_delay_prob", 0.0), errors="coerce")
geo_df["ai_prob_pct"] = (geo_df["ai_delay_prob"] * 100).round(2)
geo_df["risk_plot"] = pd.to_numeric(geo_df.get("risk", 0.0), errors="coerce")

color_by = st.radio(
    "Map color by / 지도 색상 기준",
    options=["AI Delay (%)", "Weather Risk"],
    index=0,
    horizontal=True,
)
color_col = "ai_prob_pct" if color_by == "AI Delay (%)" else "risk_plot"

fig = px.scatter_mapbox(
    geo_df,
    lat="lat",
    lon="lon",
    hover_name="city",
    hover_data={"ai_prob_pct": True, "risk_plot": True},
    color=color_col,
    size="ai_delay_prob",
    zoom=4,
    height=420,
)
fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
fig.update_layout(coloraxis_colorbar=dict(title="AI Delay (%)" if color_col == "ai_prob_pct" else "Weather Risk"))
st.plotly_chart(fig, use_container_width=True)

# ── What-if Simulator ─────────────────────────────────────────────────────────
st.subheader("🧪 What-if Simulator (per city) / 가정 시뮬레이터(도시별)")
col1, col2 = st.columns([1, 2])
with col1:
    pick_city = st.selectbox("City / 도시", options=list(cities["city"]))
    base = weather_df.set_index("city").to_dict(orient="index").get(pick_city, {})
    precip = st.slider("Precip (mm/h)", 0.0, 30.0, float(base.get("precip", 0.0) or 0.0), 0.1)
    wind   = st.slider("Wind (m/s)",    0.0, 30.0, float(base.get("wind", 0.0) or 0.0), 0.1)
    feels  = st.slider("Feels like (°C)", -20.0, 45.0, float(base.get("temp", 15.0) or 15.0), 0.5)
    vis    = st.slider("Visibility (m)", 100.0, 10000.0, float(base.get("visibility", 10000.0) or 10000.0), 100.0)

sim_features = {"precip": precip, "wind": wind, "feels_like": feels, "visibility": vis}
try:
    sim_prob = predict_delay(sim_features)  # 0~1
    st.metric("AI Delay Probability (what-if)", f"{sim_prob*100:.2f}%")
    msg = "Consider delaying or re-routing." if sim_prob >= threshold else "Proceed as planned."
    st.caption(f"Suggested action: **{msg}** (threshold={threshold:.2f}) / 제안 행동(임계치 기준)")
except Exception as e:
    st.warning(f"Simulation failed: {e}")

# ── Routes & weighted risk ────────────────────────────────────────────────────
merged = routes.merge(
    weather_df[["city", "risk"]].rename(columns={"city": "src", "risk": "src_risk"}), on="src", how="left"
).merge(
    weather_df[["city", "risk"]].rename(columns={"city": "dst", "risk": "dst_risk"}), on="dst", how="left"
)

# NaN-safe averages for src/dst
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

# Replace remaining NaNs with 0.0 just before weighting/display
merged[["route_risk_weather", "route_ai_prob"]] = merged[["route_risk_weather", "route_ai_prob"]].fillna(0.0)
merged["route_risk"] = (w_weather * merged["route_risk_weather"] + w_ai * merged["route_ai_prob"]).round(3)

# Weather-adjusted ETA
merged["eta_weather_h"] = merged.apply(lambda r: eta_with_weather(r["base_eta_h"], r["route_risk"]), axis=1)

# Derivatives once, reuse
merged = merged.assign(
    route = merged["src"] + " → " + merged["dst"],
    delay_h = (merged["eta_weather_h"] - merged["base_eta_h"]).round(2)
)

st.subheader("🚚 Route ETA with Weighted Risk (Weather vs AI) / 가중치 반영 경로 ETA")
st.caption(f"Weights — Weather: {w_weather:.2f}, AI: {w_ai:.2f}")
st.dataframe(merged.sort_values("eta_weather_h", ascending=False), use_container_width=True)

# ETA comparison bars
st.subheader("⏱ ETA Comparison (Base vs Weighted-Risk Adjusted) / ETA 비교")
topN = st.slider("Show top N routes by delay (hours) / 지연 상위 N 경로", 5, 30, 10, key="topN_delay")
df_top = merged.nlargest(topN, "delay_h")

plot_df = df_top[["route", "base_eta_h", "eta_weather_h"]].melt(id_vars="route", var_name="type", value_name="hours")
fig_eta = px.bar(plot_df, x="route", y="hours", barmode="group", hover_data=None, height=420)
fig_eta.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_eta, use_container_width=True)

st.subheader("📉 Delay by Route (hours) / 경로별 지연(시간)")
fig_delay = px.bar(
    df_top,
    x="route",
    y="delay_h",
    hover_data=["src_risk", "dst_risk", "route_risk_weather", "route_ai_prob", "route_risk", "base_eta_h", "eta_weather_h"],
    height=380,
)
fig_delay.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_delay, use_container_width=True)
st.caption("Positive = delay, negative = faster than base ETA. / 양수=지연, 음수=기준 ETA보다 빠름")

# Downloads
st.download_button(
    "Download city weather with AI delay (CSV) / 도시별 CSV 다운로드",
    data=weather_df.to_csv(index=False).encode("utf-8"),
    file_name="city_weather_ai_delay.csv",
    mime="text/csv",
)
st.download_button(
    "Download routes with weighted risk (CSV) / 경로 CSV 다운로드",
    data=merged.to_csv(index=False).encode("utf-8"),
    file_name="routes_weighted_risk.csv",
    mime="text/csv",
)

# Suggested actions
st.subheader("🧭 Suggested Ops Actions / 제안 운영 액션")
hi = merged[merged["route_risk"] >= threshold]
if len(hi):
    st.error(f"{len(hi)} high-risk routes — delay shipment or choose alternate routes. / 고위험 경로: 출고 지연 또는 우회 권장")
else:
    st.success("All routes normal. Proceed. / 모든 경로 정상")

# ── Model / environment metadata ──────────────────────────────────────────────
try:
    import sklearn, joblib
    mtime = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    st.caption(
        f"Model: {MODEL_PATH.name} (modified {mtime}) · "
        f"scikit-learn {sklearn.__version__}, joblib {joblib.__version__}, Python {platform.python_version()}"
    )
except Exception:
    st.caption("Model metadata unavailable. / 모델 메타데이터 확인 불가")

# ── Model diagnostics (single panel) ──────────────────────────────────────────
with st.expander("🧪 Model diagnostics / 모델 진단", expanded=False):
    from services.ai.model import load_model, FEATURES as CODE_FEATURES
    import numpy as _np
    from sklearn.dummy import DummyClassifier
    from pathlib import Path
    import json

    def _final_estimator(m):
        est = m
        steps = getattr(m, "named_steps", None)
        if steps:
            for _, step in reversed(list(steps.items())):
                if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                    est = step
                    break
        return est

    try:
        m = load_model()
        est = _final_estimator(m)

        st.write("pipeline type:", type(m).__name__)
        st.write("final estimator:", type(est).__name__)

        trained_feats = getattr(est, "feature_names_in_", getattr(m, "feature_names_in_", None))
        st.write("trained features:", None if trained_feats is None else list(trained_feats))
        st.write("code FEATURES:", CODE_FEATURES)

        # 1) Dummy model?
        st.write("is DummyClassifier? / 더미 모델 여부:", isinstance(est, DummyClassifier))

        # 2) Feature mismatch?
        if trained_feats is not None:
            missing_in_code = [c for c in trained_feats if c not in CODE_FEATURES]
            extra_in_code   = [c for c in CODE_FEATURES if c not in trained_feats]
            if missing_in_code or extra_in_code:
                st.error({"missing_in_code": missing_in_code, "extra_in_code": extra_in_code})
                st.caption("→ Trained features differ from code FEATURES. / 학습 피처와 코드 FEATURES가 다릅니다.")
            else:
                st.success("Trained features == Code FEATURES (OK)")

        # 3) Weight signal
        if hasattr(est, "coef_"):
            norm = float(_np.linalg.norm(est.coef_))
            st.write("coef_ norm:", norm)
            if norm < 1e-6:
                st.warning("coef_ near zero → features might have little effect. / 가중치 거의 0 (전처리/스케일 점검)")
        elif hasattr(est, "feature_importances_"):
            fi = getattr(est, "feature_importances_")
            st.write("feature_importances_ sum:", float(_np.sum(fi)))
        else:
            st.info("Model has no coef_ / feature_importances_. / 해당 속성이 없는 모델 타입일 수 있음")

        # ---- NEW: show training metrics.json ----
        try:
            METRICS = ROOT / "services" / "ai" / "metrics.json"
            if METRICS.exists():
                st.markdown("**training metrics (metrics.json) / 학습 지표**")
                with open(METRICS, "r", encoding="utf-8") as f:
                    st.json(json.load(f))
            else:
                st.caption("metrics.json not found at services/ai/metrics.json")
        except Exception as _e:
            st.warning(f"Failed to load metrics.json: {_e}")

    except Exception as e:
        st.error(f"Diagnostics failed: {e}")
