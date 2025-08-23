# app.py — Ops-Twin Weather-Aware Logistics Dashboard (Streamlit)
# Real-time first with demo fallback, demo weighting, what-if simulator,
# threaded weather fetch, refresh button, NaN-safe weighted route risk,
# diagnostics, model/env metadata, styled tables, CSV exports.

# --- robust project root detection & sys.path injection ---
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
from services.ai.model import predict_delay, MODEL_PATH  # AI inference + model path for metadata

# --- Streamlit page config ---
st.set_page_config(page_title="Ops-Twin", layout="wide")
st.title("AI Factory & Logistics Ops-Twin — Germany Weather-Aware")

# --- Sidebar controls (top) ---
st.sidebar.header("Controls")

# API key input
api_key = st.sidebar.text_input(
    "OpenWeatherMap API Key",
    type="password",
    value=os.environ.get("OWM_API_KEY", ""),
) or os.environ.get("OWM_API_KEY", "")

# Real-time first; optional demo
demo_mode = st.sidebar.checkbox("Demo mode (use sample weather)", value=False)
fallback_to_demo = st.sidebar.checkbox("Fallback to demo when live fetch fails", value=True)

# Demo weighting / severity (used only when demo is used)
if demo_mode or fallback_to_demo:
    st.sidebar.markdown("**Demo settings**")
    demo_severity = st.sidebar.slider(
        "Demo weather severity (0.5~2.0)", 0.5, 2.0, 1.0, 0.1,
        help="Scales precip/wind extremes in demo data."
    )
    demo_ai_boost_pct = st.sidebar.slider(
        "Demo AI probability boost (%)", 0, 100, 30, 5,
        help="Multiplies AI delay prob only in demo (visual emphasis)."
    )
else:
    demo_severity = 1.0
    demo_ai_boost_pct = 0

# Cost-based classification threshold
st.sidebar.markdown("---")
st.sidebar.header("Cost-based threshold")
cost_fn = st.sidebar.slider("Cost of missed delay (FN)", 1, 10, 7)
cost_fp = st.sidebar.slider("Cost of false alert (FP)", 1, 10, 3)
threshold = max(0.1, min(0.9, 0.5 + (cost_fp - cost_fn) * 0.05))
st.sidebar.write(f"Current risk threshold = **{threshold:.2f}**")

# Weights for route risk (Weather vs AI)
st.sidebar.markdown("---")
st.sidebar.header("Route Risk Weights")
w_weather = st.sidebar.slider("Weight: Weather risk", 0.0, 1.0, 0.60, step=0.05)
w_ai = round(1.0 - w_weather, 2)
st.sidebar.write(f"Weight: AI delay prob = **{w_ai:.2f}**")

# Guard for API key (unless demo)
if not api_key and not demo_mode:
    st.info("Provide API key to fetch live weather or enable Demo mode.")
    st.stop()

# --- Data paths ---
ROOT = root
DATA_DIR = ROOT / "data" / "logistics"

# Load CSVs
cities = pd.read_csv(DATA_DIR / "cities.csv")
routes = pd.read_csv(DATA_DIR / "routes.csv")

# Validation
if cities.empty or routes.empty:
    st.error("cities.csv or routes.csv is empty. Please check data/logistics/*.csv")
    st.stop()

required_city_cols = {"city", "lat", "lon"}
required_route_cols = {"src", "dst", "base_eta_h"}
if not required_city_cols.issubset(cities.columns):
    st.error(f"cities.csv must contain columns: {sorted(required_city_cols)}"); st.stop()
if not required_route_cols.issubset(routes.columns):
    st.error(f"routes.csv must contain columns: {sorted(required_route_cols)}"); st.stop()

# Clean numeric
cities["lat"] = pd.to_numeric(cities["lat"], errors="coerce")
cities["lon"] = pd.to_numeric(cities["lon"], errors="coerce")
cities = cities.dropna(subset=["lat", "lon"])
routes["base_eta_h"] = pd.to_numeric(routes["base_eta_h"], errors="coerce").fillna(0)

# --- Weather fetch with caching ---
@st.cache_data(ttl=300)
def fetch_weather(city: str, key: str, demo: bool, demo_sev: float, allow_demo_fallback: bool):
    """Return dict with keys we use downstream."""
    def _demo_payload(city_name: str) -> dict:
        seed = abs(hash(city_name)) % 10_000
        rng = np.random.default_rng(seed)
        # severity scales precip/wind upper bounds, visibility lower bound
        precip = float(rng.uniform(0, 15 * demo_sev))
        wind = float(rng.uniform(0, 20 * demo_sev))
        vis = float(rng.uniform(max(50.0, 200.0 / demo_sev), 10000.0))
        temp = float(rng.uniform(-10, 40))  # feels-like
        return {"city": city_name, "temp": temp, "wind": wind, "condition": "DEMO", "precip": precip, "visibility": vis}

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
        # live failed and demo fallback disabled -> return skeleton with None
        return {"city": city, "temp": None, "wind": None, "condition": f"ERR: {e}", "precip": None, "visibility": None}

# ✅ Refresh button (place AFTER fetch_weather is defined)
if st.sidebar.button("Refresh weather now"):
    try:
        fetch_weather.clear()
    except Exception as e:
        st.sidebar.warning(f"Could not clear cache: {e}")
    try:
        st.rerun()  # new API
    except AttributeError:
        st.experimental_rerun()  # very old Streamlit fallback

def fetch_all(cities_list, key, demo, demo_sev, allow_demo_fallback):
    """Threaded fetch to speed up when there are many cities."""
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_weather, c, key, demo, demo_sev, allow_demo_fallback): c for c in cities_list}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as e:
                results.append({
                    "city": futs[fut], "condition": f"ERR: {e}",
                    "temp": None, "wind": None, "precip": None, "visibility": None
                })
    return results

# Collect weather concurrently (real-time first, demo optional/fallback)
city_list = list(cities["city"])
records = fetch_all(city_list, api_key, demo_mode, demo_severity, fallback_to_demo)

# Compute risk + AI prob per city
for w in records:
    # weather_risk (NaN on failure to avoid bias)
    try:
        w["risk"] = weather_risk(w)
    except Exception as e:
        w["risk"] = np.nan
        w["risk_note"] = f"risk_fallback:{e}"

    # AI delay probability (NaN on failure)
    try:
        features = {
            "precip": float(w.get("precip", 0.0) or 0.0),
            "wind": float(w.get("wind", 0.0) or 0.0),
            "feels_like": float(w.get("temp", 15.0) or 15.0),
            "visibility": float(w.get("visibility", 10000.0) or 10000.0),
        }
        ai_prob = predict_delay(features)  # 0.0 ~ 1.0
        # Demo boost only when the record is demo-generated or demo mode is on
        if demo_mode or str(w.get("condition", "")).startswith("DEMO"):
            boost = (100.0 + float(demo_ai_boost_pct)) / 100.0
            ai_prob = float(min(1.0, ai_prob * boost))
        w["ai_delay_prob"] = ai_prob
    except Exception as e:
        w["ai_delay_prob"] = np.nan
        w["ai_delay_note"] = f"ai_fallback:{e}"

# Build DataFrame
weather_df = pd.DataFrame(records)

# --- DEBUG: AI 확률이 상수인지 확인 (임시) ---
with st.expander("Debug: unique AI probs", expanded=False):
    try:
        vals = weather_df["ai_delay_prob"].dropna().to_numpy()
        uniq = np.unique(vals)
        st.write("unique probs:", uniq.tolist())
        st.write("count:", len(uniq))
        if len(uniq) == 1:
            st.error("상수 예측입니다 (더미 모델이거나 피처 불일치).")
        else:
            st.success("행마다 확률이 다릅니다 (정상).")
    except Exception as e:
        st.warning(f"debug check failed: {e}")

# Pretty percent column & tidy order
if "ai_delay_prob" in weather_df.columns:
    weather_df["AI Delay Probability (%)"] = (weather_df["ai_delay_prob"] * 100).round(2)

# Preferred column order (when present)
cols_pref = [
    "city", "condition", "temp", "wind", "precip", "visibility",
    "AI Delay Probability (%)", "risk"
]
cols_pref = [c for c in cols_pref if c in weather_df.columns]
other_cols = [c for c in weather_df.columns if c not in cols_pref]
weather_df = weather_df[cols_pref + other_cols]

# Sort by AI prob if available, else by risk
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
st.subheader("🌦️ City Weather & Risk with AI Delay Probability")
if fail_msgs:
    st.warning(f"{len(fail_msgs)} issue(s) detected. See Diagnostics below.")
st.caption(f"Mode — Live first{' + demo fallback' if fallback_to_demo else ''}{' (Demo ON)' if demo_mode else ''}")

# Display styled table (highlight higher AI delay %)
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

# Diagnostics panel
if fail_msgs:
    with st.expander("Diagnostics (failed cities)"):
        st.write("\n".join(fail_msgs))

# --- Map (toggle color by AI % vs Weather Risk) ---
geo_df = weather_df.merge(cities, on="city")
geo_df["ai_delay_prob"] = pd.to_numeric(geo_df.get("ai_delay_prob", 0.0), errors="coerce")
geo_df["ai_prob_pct"] = (geo_df["ai_delay_prob"] * 100).round(2)
geo_df["risk_plot"] = pd.to_numeric(geo_df.get("risk", 0.0), errors="coerce")

color_by = st.radio(
    "Map color by",
    options=["AI Delay (%)", "Weather Risk"],
    index=0,
    horizontal=True,
)

color_col = "ai_prob_pct" if color_by == "AI Delay (%)" else "risk_plot"

# Try modern scatter_map; fallback to scatter_mapbox if unavailable
try:
    fig = px.scatter_map(
        geo_df,
        lat="lat",
        lon="lon",
        hover_name="city",
        hover_data={"ai_prob_pct": True, "risk_plot": True},
        color=color_col,
        size="ai_delay_prob",
        zoom=4,
        height=420,
        map_style="open-street-map",
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title="AI Delay (%)" if color_col == "ai_prob_pct" else "Weather Risk")
    )
except Exception:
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

st.plotly_chart(fig, use_container_width=True)

# --- What-if Simulator (per city) ---
st.subheader("🧪 What-if Simulator (per city)")
col1, col2 = st.columns([1, 2])
with col1:
    pick_city = st.selectbox("City", options=list(cities["city"]))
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
    st.caption(f"Suggested action: **{msg}** (threshold={threshold:.2f})")
except Exception as e:
    st.warning(f"Simulation failed: {e}")

# --- Route mapping & weighted route risk (Weather vs AI) ---
# Merge weather risk to routes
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

# Weather-adjusted ETA using weighted risk
merged["eta_weather_h"] = merged.apply(lambda r: eta_with_weather(r["base_eta_h"], r["route_risk"]), axis=1)

# Derivatives once, reuse
merged = merged.assign(
    route = merged["src"] + " → " + merged["dst"],
    delay_h = (merged["eta_weather_h"] - merged["base_eta_h"]).round(2)
)

st.subheader("🚚 Route ETA with Weighted Risk (Weather vs AI)")
st.caption(f"Weights — Weather: {w_weather:.2f}, AI: {w_ai:.2f}")
st.dataframe(merged.sort_values("eta_weather_h", ascending=False), use_container_width=True)

# --- ETA comparison charts ---
st.subheader("⏱ ETA Comparison (Base vs Weighted-Risk Adjusted)")
topN = st.slider("Show top N routes by delay (hours)", 5, 30, 10, key="topN_delay")
df_top = merged.nlargest(topN, "delay_h")

plot_df = df_top[["route", "base_eta_h", "eta_weather_h"]].melt(
    id_vars="route", var_name="type", value_name="hours"
)
fig_eta = px.bar(
    plot_df,
    x="route",
    y="hours",
    barmode="group",
    hover_data=None,
    height=420,
)
fig_eta.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_eta, use_container_width=True)

st.subheader("📉 Delay by Route (hours)")
fig_delay = px.bar(
    df_top,
    x="route",
    y="delay_h",
    hover_data=["src_risk", "dst_risk", "route_risk_weather", "route_ai_prob", "route_risk", "base_eta_h", "eta_weather_h"],
    height=380,
)
fig_delay.update_layout(xaxis_tickangle=-30, margin=dict(l=0, r=0, t=10, b=0))
st.plotly_chart(fig_delay, use_container_width=True)
st.caption("In delay charts, positive = delay, negative = faster than base ETA.")

# --- Downloads ---
st.download_button(
    "Download city weather with AI delay (CSV)",
    data=weather_df.to_csv(index=False).encode("utf-8"),
    file_name="city_weather_ai_delay.csv",
    mime="text/csv",
)
st.download_button(
    "Download routes with weighted risk (CSV)",
    data=merged.to_csv(index=False).encode("utf-8"),
    file_name="routes_weighted_risk.csv",
    mime="text/csv",
)

# --- Suggested actions based on threshold ---
st.subheader("🧭 Suggested Ops Actions")
hi = merged[merged["route_risk"] >= threshold]
if len(hi):
    st.error(f"{len(hi)} high-risk routes — delay shipment or choose alternate routes.")
else:
    st.success("All routes normal. Proceed.")


# ── Model diagnostics (paste just above "Model / environment metadata") ──
with st.expander("🧪 Model diagnostics", expanded=False):
    from services.ai.model import load_model, FEATURES
    import numpy as np
    m = load_model()

    # 파이프라인이면 최종 추정기 추출
    est = m
    steps = getattr(m, "named_steps", None)
    if steps:
        for name, step in reversed(list(steps.items())):
            if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                est = step; break

    st.write("model type:", type(m).__name__)
    st.write("final estimator:", type(est).__name__)

    # 학습 시 피처 이름 vs 코드의 FEATURES
    trained_feats = getattr(est, "feature_names_in_", getattr(m, "feature_names_in_", None))
    st.write("trained features:", None if trained_feats is None else list(trained_feats))
    st.write("code FEATURES:", FEATURES)

    # 1) DummyClassifier?
    try:
        from sklearn.dummy import DummyClassifier
        if isinstance(est, DummyClassifier):
            st.error("DummyClassifier detected → '진짜' 모델로 재학습 필요")
        else:
            st.success("Not a DummyClassifier.")
    except Exception:
        pass

    # 2) 피처 불일치?
    if trained_feats is not None:
        missing_in_code = [c for c in trained_feats if c not in FEATURES]
        extra_in_code   = [c for c in FEATURES if c not in trained_feats]
        if missing_in_code or extra_in_code:
            st.error({"missing_in_code": missing_in_code, "extra_in_code": extra_in_code})
            st.caption("→ 학습 피처와 코드 FEATURES가 다름(피처 불일치).")
        else:
            st.success("Trained features == Code FEATURES (OK)")

    # 3) 가중치(영향력) 거의 0?
    if hasattr(est, "coef_"):
        st.write("coef_ norm:", float(np.linalg.norm(est.coef_)))
    elif hasattr(est, "feature_importances_"):
        fi = getattr(est, "feature_importances_")
        st.write("feature_importances_ sum:", float(np.sum(fi)))
    else:
        st.info("coef_/feature_importances_가 없는 모델 타입일 수 있습니다.")



# --- Model / environment metadata ---
try:
    import sklearn, joblib
    mtime = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    st.caption(
        f"Model: {MODEL_PATH.name} (modified {mtime}) · "
        f"scikit-learn {sklearn.__version__}, joblib {joblib.__version__}, Python {platform.python_version()}"
    )
except Exception:
    st.caption("Model metadata unavailable.")

# ── Model diagnostics (paste near the end of app.py) ───────────────────────────
with st.expander("🧪 Model diagnostics", expanded=False):
    from services.ai.model import load_model, FEATURES
    import numpy as np

    def _final_estimator(m):
        # If Pipeline, return the last step that can predict; else m itself
        est = m
        steps = getattr(m, "named_steps", None)
        if steps:
            for name, step in reversed(list(steps.items())):
                if hasattr(step, "predict_proba") or hasattr(step, "predict"):
                    est = step
                    break
        return est

    m = load_model()
    est = _final_estimator(m)

    st.write("model type:", type(m).__name__)
    st.write("final estimator:", type(est).__name__)

    trained_feats = getattr(est, "feature_names_in_", getattr(m, "feature_names_in_", None))
    st.write("feature_names_in_ (trained):", None if trained_feats is None else list(trained_feats))
    st.write("FEATURES (code):", FEATURES)

    # 1) DummyClassifier 인지
    try:
        from sklearn.dummy import DummyClassifier
        if isinstance(est, DummyClassifier):
            st.error(f"DummyClassifier detected (strategy={getattr(est, 'strategy', None)}) → '진짜' 모델로 재학습 필요")
        else:
            st.success("Not a DummyClassifier.")
    except Exception as _:
        pass

    # 2) 피처 불일치 확인
    if trained_feats is not None:
        missing_in_code = [c for c in trained_feats if c not in FEATURES]
        extra_in_code   = [c for c in FEATURES if c not in trained_feats]
        if missing_in_code or extra_in_code:
            st.error({"missing_in_code": missing_in_code, "extra_in_code": extra_in_code})
            st.caption("→ 학습 피처와 현재 코드 FEATURES가 다릅니다(피처 불일치).")
        else:
            st.success("Trained features == Code FEATURES (OK)")

    # 3) 로지스틱/트리 가중치가 거의 0인지
    if hasattr(est, "coef_"):
        import numpy as _np
        norm = float(_np.linalg.norm(est.coef_))
        st.write("coef_ norm:", norm)
        if norm < 1e-6:
            st.error("coef_가 거의 0 → 피처 영향이 거의 없음(전처리/스케일 문제 가능).")
        else:
            st.success("coef_가 0이 아님 (OK)")
    elif hasattr(est, "feature_importances_"):
        fi = getattr(est, "feature_importances_")
        st.write("feature_importances_ sum:", float(np.sum(fi)), "values:", fi.tolist())
        if float(np.sum(fi)) < 1e-6:
            st.error("feature_importances_ 합이 거의 0 → 피처 영향이 거의 없음.")
        else:
            st.success("의미 있는 feature_importances_ (OK)")
    else:
        st.info("coef_/feature_importances_가 없는 모델 타입일 수 있습니다.")


