# ops-twin-weather-ml
**KR:** 물류 운영 데이터 + 날씨 데이터를 결합하여 **배송 지연 위험**을 예측하고, 경로 ETA를 리스크로 조정하는 Streamlit 대시보드  
**EN:** Streamlit dashboard that fuses **ops + weather** to predict delivery delay risk and **risk-weight** route ETAs.

---

## Overview / 개요
- **KR:** 도시별 **날씨 리스크**와 **AI 지연확률(0–1)**을 계산하고, 경로별 **가중 리스크**로 **ETA를 조정**합니다.  
- **EN:** Computes per-city **weather risk** and **AI delay probability (0–1)**, then builds per-route **weighted risk** to **adjust ETA**.
- **KR:** OpenWeatherMap **라이브 조회 우선**, 실패 시(옵션) **데모 데이터**로 폴백.  
- **EN:** **Live-first** OpenWeatherMap fetch with optional **demo fallback** on failure.
- **KR:** 사이드바 **디버그 패널 토글**, 모델 진단(expander), **학습 지표(`metrics.json`) 뷰어** 지원.  
- **EN:** Sidebar **debug toggle**, model diagnostics expander, and **`metrics.json` viewer** included.

**Entry points / 시작점**
- App: `apps/dashboard/app.py`  
- AI inference: `services/ai/model.py` (`predict_delay`, `delay_model.pkl`)  
- Weather: `services/weather/client.py`  
- Risk: `services/risk/scoring.py`  
- ETA: `services/logistics/eta.py`

---

## Quickstart / 시작하기

```bash
# 1) (Optional) venv / 가상환경(선택)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) Install deps / 의존성 설치
pip install -r requirements.txt

# 3) API key (choose one) / API 키 설정 (둘 중 하나)
# 3A) After launch, enter key in sidebar "OpenWeatherMap API Key"
# 3B) Before launch, set env var:
#   Windows (PowerShell):  $env:OWM_API_KEY="YOUR_KEY"
#   macOS/Linux (bash/zsh): export OWM_API_KEY="YOUR_KEY"

# 4) Run app / 대시보드 실행
streamlit run apps/dashboard/app.py
````

> **KR:** 키가 없으면 **Demo mode**를 켜서 사용할 수 있습니다.
> **EN:** If you don’t have a key, enable **Demo mode** in the sidebar.

---

## Project Structure / 프로젝트 구조

```
apps/
  dashboard/
    app.py                 # Main Streamlit app / 메인 앱
data/
  logistics/
    cities.csv             # [city, lat, lon]
    routes.csv             # [src, dst, base_eta_h]
services/
  ai/
    model.py               # model load/predict, cache hot-reload
    delay_model.pkl        # trained model (optional)
    metrics.json           # training metrics (optional)
  logistics/
    eta.py                 # ETA adjustment utilities
  risk/
    scoring.py             # weather risk scoring
  weather/
    client.py              # OpenWeatherMap client
    schema.py              # schema validation helpers
requirements.txt
README.md
```

---

## Data schema / 데이터 형식

**`data/logistics/cities.csv`**

| city   |    lat |    lon |
| :----- | -----: | -----: |
| Berlin |  52.52 | 13.405 |
| Munich | 48.137 | 11.575 |

**`data/logistics/routes.csv`**

| src    | dst       | base\_eta\_h |
| :----- | :-------- | -----------: |
| Berlin | Hamburg   |          5.5 |
| Munich | Frankfurt |          4.0 |

> **Must-have columns / 필수 컬럼**
> `cities.csv`: `city, lat, lon` · `routes.csv`: `src, dst, base_eta_h`
> **KR:** 누락/오류 시 앱이 시작 단계에서 스키마 에러로 중단됩니다.
> **EN:** App stops at startup with a schema error if columns are missing/invalid.

---

## Environment & Secrets / 환경변수

**Local `.env` (optional) / 로컬 `.env`(선택):**

```env
OWM_API_KEY=YOUR_OPENWEATHERMAP_KEY
SHOW_DEBUG=0   # 1이면 앱 로드시 디버그 패널 기본 ON
```

**Streamlit Cloud Secrets (TOML):**

```toml
OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
SHOW_DEBUG  = "0"  # or "1"
```

**Priority / 우선순위:** App reads `st.secrets["OWM_API_KEY"]` first, then falls back to `os.environ["OWM_API_KEY"]`.

---

## UI Guide (Sidebar) / 사이드바 가이드

* **OpenWeatherMap API Key**
  **KR:** 키 입력(시크릿/환경변수 기본값 자동 반영)
  **EN:** Enter key; defaults from secrets/env are prefilled.

* **Demo mode**
  **KR:** 샘플 날씨 사용.
  **EN:** Use sample weather data.

* **Fallback to demo**
  **KR:** 라이브 조회 실패 시 데모로 자동 전환.
  **EN:** Auto-switch to demo when live fetch fails.

* **Demo settings (if applicable) / 데모 설정**

  * **Demo weather severity (0.5–2.0)** — KR: 데모 강수/풍속 극값 스케일, EN: scales extremes.
  * **Demo AI probability boost (%)** — KR: 데모에서만 AI 확률 시각 강조, EN: visual emphasis in demo only.

* **Cost-based threshold / 비용 기반 임계치**
  `threshold = clamp(0.5 + 0.05 * (cost_fp - cost_fn), 0.1, 0.9)`

* **Route Risk Weights / 경로 리스크 가중치**
  **KR:** 날씨 리스크 가중치 `w_weather` (AI는 `w_ai = 1 - w_weather`)
  **EN:** Weather weight `w_weather` (AI weight `w_ai = 1 - w_weather`)

* **Show debug panel / 디버그 패널 표시**
  **KR:** 토글로 디버그 expander 노출(기본값은 `SHOW_DEBUG`).
  **EN:** Toggle to show the debug expander (default from `SHOW_DEBUG`).

* **Refresh weather now / 날씨 즉시 새로고침**
  **KR/EN:** Clears `@st.cache_data` (TTL 300s) and refreshes.

* **Reload model / 모델 다시 불러오기**
  **KR/EN:** Clears model cache (`invalidate_model_cache()`).

---

## How it works / 동작 개요

1. **Weather (live-first)**

   * **KR:** 도시 리스트를 `ThreadPoolExecutor(max_workers=4)`로 병렬 조회. 성공 시 라이브, 실패 시 옵션에 따라 DEMO-FALLBACK.
   * **EN:** Parallel fetch via `ThreadPoolExecutor(max_workers=4)`. Uses live results; falls back to demo if enabled.
   * Cached by `@st.cache_data(ttl=300)`. Manual refresh via sidebar.

2. **Risk & AI delay**

   * **KR:** `weather_risk(w)`로 날씨 리스크 산출 + `predict_delay(features)`로 AI 지연확률 계산.
   * **EN:** Compute weather risk with `weather_risk(w)` and AI delay probability with `predict_delay(features)`.
   * **Features:** `["precip","wind","feels_like","visibility"]`
   * **Demo boost:** In demo (or `condition` starting with `"DEMO"`), applies `demo_ai_boost_pct` (capped at 1.0).

3. **City table / 도시 테이블**

   * **KR:** `AI Delay Probability (%)` 열에 열맵 스타일 적용, 실패항목은 Diagnostics에 모아 표시.
   * **EN:** Heat styling on `AI Delay Probability (%)`; failures listed in Diagnostics.

4. **Map / 지도**

   * **KR/EN:** `px.scatter_mapbox` (OpenStreetMap). Color by **AI Delay (%)** or **Weather Risk**, size by `ai_delay_prob`.

5. **What-if Simulator**

   * **KR:** 도시 선택 → 슬라이더(강수/풍속/체감/시정) → 즉시 예측 & 임계치 기반 제안.
   * **EN:** Select a city → adjust sliders (precip/wind/feels-like/visibility) → instant prediction & thresholded suggestion.

6. **Routes: Weighted risk & ETA**

   * **KR:** 출발/도착 평균으로 `route_risk_weather`, `route_ai_prob` 계산 → `route_risk = w_weather * weather + w_ai * ai` → `eta_with_weather`로 ETA 조정.
   * **EN:** Average src/dst to get `route_risk_weather` & `route_ai_prob` → `route_risk` as weighted sum → adjust ETA via `eta_with_weather`.

7. **Downloads**

   * **KR/EN:** `city_weather_ai_delay.csv`, `routes_weighted_risk.csv`.

---

## Debug & Diagnostics / 디버그 & 진단

**A. Debug: unique AI probs (expander)**

* **KR:** 고유 확률값 목록과 개수 표시. `count=1`이면 상수 예측(더미/피처 문제 가능).
* **EN:** Shows unique probs and count. `count=1` indicates constant predictions (dummy/features issue).

**B. Model diagnostics (expander)**

* **KR/EN:** pipeline type, final estimator
* **KR/EN:** trained features vs code FEATURES (mismatch → error)
* **KR/EN:** DummyClassifier 여부
* **KR/EN:** `coef_` norm or `feature_importances_` sum
* **KR/EN:** **training metrics viewer** — reads `services/ai/metrics.json` (if exists)

---

## Training (optional) / 모델 학습(선택)

**Goal / 목적:** Create **`services/ai/delay_model.pkl`** + **`services/ai/metrics.json`**.
**Features must match / 피처 일치:** `["precip","wind","feels_like","visibility"]`.

```bash
# RF basic (delay ≥ 30 min = positive)
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf

# (optional) probability calibration / (선택) 확률 보정
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf \
  --calibrate
```

> **KR:** 학습 후 사이드바 **Reload model**로 캐시를 비우세요.
> **EN:** After training, click **Reload model** to clear cache.

---

## Troubleshooting / 문제 해결

* **App stops at start / 시작하자마자 중단**
  **KR:** API 키 없음 + Demo OFF → 안전 중단. 키 입력 또는 Demo ON.
  **EN:** No API key with Demo OFF → safe stop. Enter key or turn Demo ON.

* **All probs look the same / 확률이 전부 동일**

  1. **Debug: unique AI probs** 체크(`count=1`?)
  2. **Model diagnostics**: DummyClassifier 여부, trained vs code FEATURES 불일치 확인
  3. 학습 데이터에 양/음성 클래스 존재 확인(임계치 포함)
  4. 재학습 후 **Reload model**

* **Weather not updating / 날씨 미갱신**
  **KR/EN:** Cache TTL 300s. Use **Refresh weather now**.

* **Cannot find `services` folder / `services` 폴더 인식 실패**
  **KR:** 저장소 루트에서 실행했는지, 상단 루트 탐색 로직과 구조 일치 확인.
  **EN:** Run from repo root; ensure directory structure matches root detection logic in `app.py`.

* **`metrics.json` not shown / 표시 안 됨**
  **KR/EN:** Not trained yet or wrong path. Ensure `services/ai/metrics.json` exists.

---

## Deployment (Streamlit Cloud) / 배포

1. Connect GitHub repo → **New app**
2. **Repository**: `<your-username>/ops-twin-weather-ml`
3. **Branch**: `main`
4. **Main file**: `apps/dashboard/app.py`
5. **Python**: auto from `requirements.txt`
6. **Secrets**:

   ```toml
   OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
   SHOW_DEBUG  = "1"   # optional / 선택
   ```
7. Deploy

---

## Notes / 비고

* **KR:** 데모 모드/폴백은 시연/학습 목적입니다. 운영 적용 시 라이브 API와 실데이터로 학습한 모델 사용을 권장합니다.
* **EN:** Demo/fallback is for exploration. Use live API + production-trained model in real ops.
* **KR/EN:** Large binaries (e.g., models) are better managed via Git LFS or Releases.

---

## Roadmap

* [ ] Better training examples (dummy/real) / 더 나은 학습 예시
* [ ] Auto evaluation report / 자동 평가 리포트
* [ ] CI (lint/test) & data validation / CI 및 데이터 검증

---

## License

MIT
