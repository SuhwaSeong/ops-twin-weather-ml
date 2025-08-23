<!-- Language notice / 언어 안내 -->
> **Languages / 언어:** This README is available in **English** and **Korean_한국어**.  
> Jump to → [English](#readme-english) | [한국어](#readme-korean_한국어)

---

<a id="readme-english"></a>
## README (English)

# ops-twin-weather-ml

**Streamlit dashboard that fuses ops + weather to predict delivery delay risk and risk-weight route ETAs.**
Per-city **weather risk** + **AI delay probability (0–1)** → per-route **weighted risk** → **ETA adjustment**.

---

## Overview

* **Live-first weather fetch:** uses OpenWeatherMap first; on failure (optional) falls back to **demo data**.
* **ML-driven risk:** weather signal + AI probability with four features: `precip, wind, feels_like, visibility`.
* **Operator-ready UX:** sidebar **debug toggle**, diagnostics expander, and inline **`metrics.json`** viewer.
* **Performance-minded:** caching, parallel I/O, robust project-root detection.

**Entry points**

* App: `apps/dashboard/app.py`
* AI inference: `services/ai/model.py` (`predict_delay`, `delay_model.pkl`)
* Weather: `services/weather/client.py`
* Risk: `services/risk/scoring.py`
* ETA: `services/logistics/eta.py`

---

## Quickstart

```bash
# 1) (Optional) virtual env
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) API key (choose one)
# 3A) After launch, enter key in sidebar field "OpenWeatherMap API Key"
# 3B) Or set env var before launch:
#   Windows (PowerShell):  $env:OWM_API_KEY="YOUR_KEY"
#   macOS/Linux (bash/zsh): export OWM_API_KEY="YOUR_KEY"

# 4) Run the app
streamlit run apps/dashboard/app.py
```

> No key? Enable **Demo mode** in the sidebar.

---

## Project Structure

```
apps/
  dashboard/
    app.py                 # Main Streamlit app
data/
  logistics/
    cities.csv             # [city, lat, lon]
    routes.csv             # [src, dst, base_eta_h]
services/
  ai/
    model.py               # model load/predict, cache hot-reload
    delay_model.pkl        # trained model (optional at start)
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

## Data Schema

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

> **Required columns** — `cities.csv`: `city, lat, lon` • `routes.csv`: `src, dst, base_eta_h`.
> If missing/invalid, the app stops at startup with a schema error.

---

## Environment & Secrets

**Local `.env` (optional)**

```env
OWM_API_KEY=YOUR_OPENWEATHERMAP_KEY
SHOW_DEBUG=0   # set 1 to show the debug expander by default
```

**Streamlit Cloud Secrets (TOML)**

```toml
OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
SHOW_DEBUG  = "0"  # or "1"
```

**Priority:** the app reads `st.secrets["OWM_API_KEY"]` first, then falls back to `os.environ["OWM_API_KEY"]`.

---

## UI Guide (Sidebar)

* **OpenWeatherMap API Key** — prefilled from secrets/env if present
* **Demo mode** — use sample weather instead of live
* **Fallback to demo** — auto-switch to demo if live fetch fails
* **Demo settings (when applicable)**

  * **Demo weather severity (0.5–2.0)** — scales precip/wind extremes
  * **Demo AI probability boost (%)** — visual emphasis in demo only
* **Cost-based threshold**
  `threshold = clamp(0.5 + 0.05 * (cost_fp - cost_fn), 0.1, 0.9)`
* **Route Risk Weights**
  Weather weight: `w_weather` (AI weight is `w_ai = 1 - w_weather`)
* **Show debug panel** — toggles the debug expander (default from `SHOW_DEBUG`)
* **Refresh weather now** — clears `@st.cache_data` (TTL 300s) to refetch immediately
* **Reload model** — clears model cache via `invalidate_model_cache()`

---

## How It Works

1. **Weather (live-first)**

   * Parallel fetch with `ThreadPoolExecutor(max_workers=4)`
   * Uses `services/weather/client.get_weather`; on failure and if enabled → **DEMO-FALLBACK**
   * Cached: `@st.cache_data(ttl=300)`; manual refresh via sidebar

2. **Risk & AI delay**

   * Weather risk: `services/risk/scoring.weather_risk(w)`
   * AI delay probability: `services/ai/model.predict_delay(features)`
   * Features: `precip, wind, feels_like, visibility`
   * In demo (or `condition` starts with `"DEMO"`), applies `demo_ai_boost_pct` (capped at 1.0)

3. **City table**

   * Heat styling on **AI Delay Probability (%)**
   * Failures summarized in **Diagnostics** expander

4. **Map**

   * `plotly.express.scatter_mapbox` (OpenStreetMap style)
   * Color by **AI Delay (%)** or **Weather Risk**; size by `ai_delay_prob`

5. **What-if Simulator**

   * Per-city sliders (precip/wind/feels-like/visibility) → instant inference
   * Compares to `threshold` and suggests action

6. **Routes: Weighted risk & ETA**

   * `route_risk_weather` = avg(src.risk, dst.risk)
   * `route_ai_prob`     = avg(src.ai,   dst.ai)
   * `route_risk = w_weather * route_risk_weather + w_ai * route_ai_prob`
   * Adjusted ETA: `eta_with_weather(base_eta_h, route_risk)`
   * Grouped bar (base vs adjusted), per-route delay chart

7. **Downloads**

   * `city_weather_ai_delay.csv` and `routes_weighted_risk.csv`

---

## Debug & Diagnostics

* **Debug: unique AI probs (expander)** — lists unique probabilities and the count.
  `count = 1` suggests constant predictions (dummy model / feature mismatch / data issues).
* **Model diagnostics (expander)**
  Pipeline type, final estimator, trained features vs code features (mismatch flagged),
  DummyClassifier check, `coef_` norm or `feature_importances_` sum, and inline **training metrics viewer**
  (reads `services/ai/metrics.json` if present).

---

## Training (optional)

Goal: produce **`services/ai/delay_model.pkl`** and **`services/ai/metrics.json`**.
**Features must match:** `["precip","wind","feels_like","visibility"]`.

```bash
# Random Forest baseline (positive: delay >= 30 minutes)
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf

# Optional: probability calibration
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf \
  --calibrate
```

> After training, click **Reload model** in the sidebar to clear caches.

---

## Troubleshooting

* **Stops at startup** — No API key & Demo OFF → safe stop. Enter key or turn Demo ON.
* **All probabilities look the same**

  1. Check **Debug: unique AI probs** (is `count=1`?)
  2. In **Model diagnostics**: DummyClassifier? features mismatch?
  3. Ensure both classes exist in training data (tune threshold if needed)
  4. Retrain and **Reload model**
* **Weather not updating** — TTL is 300s; use **Refresh weather now**.
* **Cannot find `services`** — run from repo root; project root detection expects the shown layout.
* **`metrics.json` missing** — train first and confirm path `services/ai/metrics.json`.

---

## Deployment (Streamlit Cloud)

1. New app → connect your GitHub repo
2. **Repository**: `SuhwaSeong/ops-twin-weather-ml`
3. **Branch**: `main`
4. **Main file**: `apps/dashboard/app.py`
5. **Python**: auto from `requirements.txt`
6. **Secrets**

   ```toml
   OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
   SHOW_DEBUG  = "1"   # optional
   ```
7. Deploy

---

## Opportunities & Collaboration

I ship end-to-end prototypes, rigorous evaluations, and production-ready dashboards fast.
Open to **part-time, project-based, retainer, contract-to-hire, and full-time** roles.

**Open to roles**

* **Applied ML / Data Science:** forecasting, risk scoring, classification, calibration, ablations
* **LLM & Evaluation:** prompt/chain design, multi-step reasoning tasks, rubric & benchmark tooling
* **MLOps & Platforms:** experiment tracking, model registry, monitoring/observability, data validation
* **Data Apps:** Streamlit/FastAPI dashboards, internal tools, decision support systems
* **Content & SME (KR/EN):** CS/AI question design, technical writing, curriculum/evaluation content

**What I ship**

* E2E prototypes combining real-time data + ML inference (this repo is a live example)
* Evaluation pipelines (metrics, calibration, threshold sweeps, ablations, dashboards)
* Production-minded UX (debug toggles, fallbacks, caching, observability baked-in)
* Clean docs (KR/EN), reproducible scripts, schemas, and maintainable code

**Tooling & stack**

* Python (pandas, scikit-learn), Streamlit, Plotly
* FastAPI, Docker, Airflow (opt), MLflow/W\&B (opt)
* Cloud: AWS/GCP/Azure as needed
* LLM: OpenAI API & transformers ecosystem (policy-compliant)

**Domains**

* Logistics & mobility, e-commerce/ops analytics, weather/geo, fintech risk — and general ML problems

**Availability**

* Flexible hours (e.g., **20–40 h/week**), remote-first; start date/scope negotiable

**Contact**

* *[Email me](mailto:suhwa.seong86@google.com)* 
* Or reach out via GitHub Issues/Discussions

---

## Notes

* Demo/fallback is for exploration; production use should rely on live APIs and a properly trained model.
* Large binaries (e.g., models) should be managed via Git LFS or Releases.

---

## Roadmap

* Better training examples (dummy/real)
* Automated evaluation report
* CI (lint/test) & data validation

---

## License

MIT

---

<a id="readme-korean_한국어"></a>
## README (Korean_한국어)

# ops-twin-weather-ml

**물류 운영 데이터 + 날씨 데이터를 결합해 배송 지연 위험을 예측하고, 경로 ETA를 리스크로 조정하는 Streamlit 대시보드입니다.**
도시별 **날씨 리스크**와 **AI 지연확률(0–1)** → 경로별 **가중 리스크** → **ETA 조정**.

---

## 개요

* **라이브 우선 날씨 조회:** OpenWeatherMap을 우선 사용, 실패 시(옵션) **데모 데이터**로 폴백.
* **ML 기반 위험도:** `precip, wind, feels_like, visibility` 4개 피처로 AI 확률 산출.
* **운영 친화 UX:** 사이드바 **디버그 토글**, 모델 진단(expander), **`metrics.json`** 즉시 뷰어.
* **성능 고려:** 캐싱, 병렬 I/O, 견고한 프로젝트 루트 감지.

**시작점**

* App: `apps/dashboard/app.py`
* AI 추론: `services/ai/model.py` (`predict_delay`, `delay_model.pkl`)
* Weather: `services/weather/client.py`
* Risk: `services/risk/scoring.py`
* ETA: `services/logistics/eta.py`

---

## 빠른 시작

```bash
# 1) (선택) 가상환경
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) 의존성 설치
pip install -r requirements.txt

# 3) API 키 설정 (택1)
# 3A) 앱 실행 후 사이드바 "OpenWeatherMap API Key" 입력란에 키 입력
# 3B) 실행 전 환경변수로 설정:
#   Windows (PowerShell):  $env:OWM_API_KEY="YOUR_KEY"
#   macOS/Linux (bash/zsh): export OWM_API_KEY="YOUR_KEY"

# 4) 앱 실행
streamlit run apps/dashboard/app.py
```

> 키가 없으면 사이드바에서 **Demo mode**를 켜고 사용하세요.

---

## 프로젝트 구조

```
apps/
  dashboard/
    app.py                 # 메인 Streamlit 앱
data/
  logistics/
    cities.csv             # [city, lat, lon]
    routes.csv             # [src, dst, base_eta_h]
services/
  ai/
    model.py               # 로드/추론, 캐시 핫리로드
    delay_model.pkl        # 학습된 모델(선택)
    metrics.json           # 학습 지표(선택)
  logistics/
    eta.py                 # ETA 조정 유틸
  risk/
    scoring.py             # 날씨 리스크 계산
  weather/
    client.py              # OpenWeatherMap 클라이언트
    schema.py              # 스키마 검증 헬퍼
requirements.txt
README.md
```

---

## 데이터 형식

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

> **필수 컬럼** — `cities.csv`: `city, lat, lon` • `routes.csv`: `src, dst, base_eta_h`
> 누락/오류 시 앱은 시작 단계에서 스키마 에러로 중단됩니다.

---

## 환경변수 & 시크릿

**로컬 `.env` (선택)**

```env
OWM_API_KEY=YOUR_OPENWEATHERMAP_KEY
SHOW_DEBUG=0   # 1이면 앱 로드시 디버그 expander 기본 ON
```

**Streamlit Cloud Secrets (TOML)**

```toml
OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
SHOW_DEBUG  = "0"  # 또는 "1"
```

**우선순위:** `st.secrets["OWM_API_KEY"]` → `os.environ["OWM_API_KEY"]` 순으로 사용.

---

## UI 가이드 (사이드바)

* **OpenWeatherMap API Key** — 시크릿/환경변수 기본값이 자동 반영
* **Demo mode** — 라이브 대신 샘플 날씨 사용
* **Fallback to demo** — 라이브 실패 시 자동으로 데모로 전환
* **Demo settings (해당 시)**

  * **Demo weather severity (0.5–2.0)** — 데모 강수/풍속 극값 스케일
  * **Demo AI probability boost (%)** — 데모일 때만 확률을 시각 강조(1.0 상한)
* **Cost-based threshold**
  `threshold = clamp(0.5 + 0.05 * (cost_fp - cost_fn), 0.1, 0.9)`
* **Route Risk Weights**
  날씨 가중치: `w_weather` (AI 가중치는 `w_ai = 1 - w_weather`)
* **Show debug panel** — 디버그 expander 표시(기본값은 `SHOW_DEBUG`)
* **Refresh weather now** — `@st.cache_data`(TTL 300초) 무효화 후 즉시 재조회
* **Reload model** — `invalidate_model_cache()`로 모델 캐시 초기화

---

## 동작 방식

1. **날씨 (라이브 우선)**

   * `ThreadPoolExecutor(max_workers=4)`로 병렬 조회
   * `services/weather/client.get_weather` 사용; 실패 + 옵션 켜짐 → **DEMO-FALLBACK**
   * 캐시: `@st.cache_data(ttl=300)`; 사이드바 버튼으로 즉시 갱신

2. **리스크 & AI 지연확률**

   * 날씨 리스크: `services/risk/scoring.weather_risk(w)`
   * AI 지연확률: `services/ai/model.predict_delay(features)`
   * 피처: `precip, wind, feels_like, visibility`
   * 데모 모드(또는 `condition`이 `"DEMO"`로 시작)일 때 `demo_ai_boost_pct` 적용(상한 1.0)

3. **도시 테이블**

   * **AI Delay Probability (%)** 열에 열맵(빨강 intensity)
   * 실패 항목은 **Diagnostics** expander에 모아 표시

4. **지도**

   * `plotly.express.scatter_mapbox`(OpenStreetMap 스타일)
   * 색상 기준: **AI Delay (%)** 또는 **Weather Risk** / 크기: `ai_delay_prob`

5. **What-if 시뮬레이터**

   * 도시 선택 → 강수/풍속/체감/시정 슬라이더 → 즉시 추론
   * `threshold`와 비교해 제안 문구 표시

6. **경로: 가중 리스크 & ETA**

   * `route_risk_weather` = avg(src.risk, dst.risk)
   * `route_ai_prob`     = avg(src.ai,   dst.ai)
   * `route_risk = w_weather * route_risk_weather + w_ai * route_ai_prob`
   * 조정 ETA: `eta_with_weather(base_eta_h, route_risk)`
   * 막대 차트(기준 vs 조정), 경로별 지연 차트

7. **다운로드**

   * `city_weather_ai_delay.csv`, `routes_weighted_risk.csv`

---

## 디버그 & 진단

* **Debug: unique AI probs (expander)** — 고유 확률 및 개수 표시.
  `count = 1`이면 상수 예측(더미 모델/피처 불일치/데이터 이슈) 가능.
* **Model diagnostics (expander)**
  파이프라인/최종 추정기, 학습 피처 vs 코드 피처(불일치 시 에러),
  DummyClassifier 여부, `coef_` norm 또는 `feature_importances_` sum,
  그리고 **학습 지표 뷰어**(`services/ai/metrics.json` 존재 시 즉시 표시).

---

## 학습(선택)

목표: **`services/ai/delay_model.pkl`** + **`services/ai/metrics.json`** 생성.
**피처 일치 필수:** `["precip","wind","feels_like","visibility"]`.

```bash
# 랜덤포레스트 기본 (양성: 지연 >= 30분)
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf

# (선택) 확률 보정
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf \
  --calibrate
```

> 학습 후 사이드바 **Reload model**로 캐시를 초기화하세요.

---

## 문제 해결

* **시작하자마자 중단** — API 키 없음 + Demo OFF → 안전 중단. 키 입력 또는 Demo ON.
* **확률이 전부 동일**

  1. **Debug: unique AI probs**에서 `count=1`인지 확인
  2. **Model diagnostics**: DummyClassifier 여부, 학습 피처 vs 코드 피처 불일치 확인
  3. 학습 데이터에 양/음성 클래스 모두 존재하는지 점검(임계치 포함)
  4. 재학습 후 **Reload model**
* **날씨 미갱신** — TTL 300초; **Refresh weather now** 사용
* **`services` 폴더 인식 실패** — 저장소 루트에서 실행하거나 구조를 루트 감지 로직과 맞춤
* **`metrics.json` 미표시** — 아직 학습 전이거나 경로 상이; `services/ai/metrics.json` 확인

---

## 배포 (Streamlit Cloud)

1. New app → GitHub 저장소 연결
2. **Repository**: `SuhwaSeong/ops-twin-weather-ml`
3. **Branch**: `main`
4. **Main file**: `apps/dashboard/app.py`
5. **Python**: `requirements.txt` 기반 자동
6. **Secrets**

   ```toml
   OWM_API_KEY = "YOUR_OPENWEATHERMAP_KEY"
   SHOW_DEBUG  = "1"   # 선택
   ```
7. Deploy

---

## 기회 & 협업 제안

**강점:** 실시간 데이터 + ML 추론 E2E 프로토타입, 정밀 평가 파이프라인, 프로덕션급 대시보드를 **빠르고 안정적으로** 납품합니다.
**형태:** 파트타임, 프로젝트 기반, 리테이너, 컨트랙트-투-하이어, 정규직** 모두 환영합니다.

**모집 분야**

* **Applied ML / 데이터사이언스:** 예측/리스크 스코어링/분류/캘리브레이션/어블레이션
* **LLM & 평가:** 프롬프트/체인 설계, 다단계 추론 과제, 루브릭·벤치마크·스코어러 툴링
* **MLOps & 플랫폼:** 실험 추적, 모델 레지스트리, 모니터링/옵저버빌리티, 데이터 검증
* **데이터 앱:** Streamlit/FastAPI 대시보드, 내부 툴, 의사결정 지원 시스템
* **콘텐츠 & SME(한/영):** CS/AI 문제 설계, 테크니컬 라이팅, 커리큘럼/평가 콘텐츠 제작

**제가 제공하는 가치**

* 실시간 데이터 + ML 추론을 접목한 **E2E 프로토타입**(본 저장소가 실 예시)
* **평가 파이프라인**(지표, 캘리브레이션, 임계치 스윕, 어블레이션, 대시보드)
* 운영 친화 UX(디버그 토글, 폴백, 캐싱, 옵저버빌리티 내장)
* 한/영 **정돈된 문서화**, 재현 가능한 스크립트, 스키마, 유지보수 쉬운 코드

**스택**

* Python(pandas, scikit-learn), Streamlit, Plotly
* FastAPI, Docker, Airflow(옵션), MLflow/W\&B(옵션)
* Cloud: AWS/GCP/Azure(필요 시)
* LLM: OpenAI API & transformers 생태계(정책 준수)

**도메인**

* 물류/모빌리티, 이커머스·운영 분석, 날씨/지리, 핀테크 리스크 — 및 일반 ML 문제 전반

**가용성**

* 유연한 시간(**주 20–40시간** 범위 협의), 원격 우선, 시작일/범위 협의 가능

**연락처**

* *[Email me](mailto:suhwa.seong86@gmail.com)*
* 혹은 GitHub Issues/Discussions

---

## 비고

* 데모/폴백은 실험·시연 목적입니다. 운영 반영 시 라이브 API와 적절히 학습된 모델 사용을 권장합니다.
* 대용량 바이너리(모델 등)는 Git LFS 또는 Releases로 관리하세요.

---

## 로드맵

* 더 나은 학습 예시(더미/실데이터)
* 자동 평가 리포트
* CI(lint/test) & 데이터 검증

---

## 라이선스

MIT


