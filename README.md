# ops-twin-weather-ml
**KR:** 물류 운영 데이터와 날씨 데이터를 결합하여 배송 지연·리스크를 예측하는 AI 기반 운영 디지털 트윈  
**EN:** AI-powered Operational Digital Twin for logistics — combines ops + weather data to predict delivery delays and risk.

---

## Overview / 개요
- **KR:** Python + Streamlit 기반 대시보드로, 강수량·풍속·체감온도·시정 등 날씨 변수와 운영 데이터를 통합해 **지연 위험 점수**를 계산하고, 경로 ETA를 리스크 가중치로 조정합니다.  
- **EN:** A Python + Streamlit dashboard that integrates weather variables with ops data to compute **delay risk scores** and adjust route ETAs via weighted risk.

**Key links / 주요 링크**
- App entry / 앱 시작점: `apps/dashboard/app.py`  
- Model code / 모델 코드: `services/ai/model.py`, `services/ai/train_model.py`  
- Sample data / 샘플 데이터: `data/logistics/*.csv`, `data/training/delivery_history.csv`

---

## Quickstart / 시작하기
```bash
# 1) (Optional) Create & activate venv / 가상환경(선택)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2) Install deps / 의존성 설치
pip install -r requirements.txt

# 3) (Option A) Enter API key in the sidebar after app starts
#    (Option B) Or set environment variable before running:
# Windows (PowerShell):    $env:OWM_API_KEY="YOUR_KEY"
# macOS/Linux (bash/zsh):  export OWM_API_KEY="YOUR_KEY"

# 4) Run app / 대시보드 실행
streamlit run apps/dashboard/app.py
````

**Notes / 참고**

* **Where to enter API key?** In the app’s **left sidebar** text field labeled **“OpenWeatherMap API Key”**.
* Without a key, you can enable **Demo mode** in the sidebar.

---

## Project Structure / 프로젝트 구조

```
apps/
  dashboard/
    app.py                     # Main Streamlit app / 메인 앱
data/
  logistics/
    cities.csv                 # Cities with lat/lon / 도시 좌표
    routes.csv                 # Route list with base ETA / 경로 및 기본 ETA
  training/
    delivery_history.csv       # Training data (features + delay_minutes)
scripts/
  build_delivery_history.py    # (Optional) create synthetic training data
  make_templates.py            # (Optional) make template files
services/
  ai/
    model.py                   # Load/predict utilities
    train_model.py             # Training script (RF/LR + optional calibration)
    delay_model.pkl            # Trained model (canonical; after training)
    metrics.json               # Training metrics dump
  logistics/
    eta.py                     # ETA adjustment utilities
  risk/
    scoring.py                 # Weather risk scoring
  weather/
    client.py                  # Live weather fetch (OpenWeatherMap)
    schema.py                  # Schema validation helpers
city_routes_template.xlsx
requirements.txt
LICENSE
README.md
```
---

## Data & Templates / 데이터 & 템플릿

* **KR:** `data/logistics/*`는 샘플입니다. 실제 데이터는 **비식별화**해서 사용하세요.
* **EN:** Files under `data/logistics` are samples. **Anonymize** real data before use.
* **Template:** `city_routes_template.xlsx` (route definition).
* **Generate / 생성 스크립트(선택):**

```bash
# KR: 학습용 배송 이력 생성 / EN: build training history
python scripts/build_delivery_history.py

# KR: 템플릿·샘플 생성 / EN: make templates/samples
python scripts/make_templates.py
```

---

## Train the model (CLI) / 모델 학습 (명령행)

`services/ai/train_model.py`는 **랜덤포레스트(RF)** 또는 **로지스틱 회귀(LR)** 기반 이진 분류 모델을 학습합니다. 확률 보정(Calibration)도 선택 가능하며, 데이터가 적을 때는 안전하게 자동 해제됩니다.

```bash
# Basic RF training (threshold=30 minutes) / 기본 학습
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf

# With probability calibration (small data → auto safe) / 확률 보정(데이터 적으면 자동 안전)
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl \
  --threshold 30 \
  --model rf \
  --calibrate
```

**Tips / 팁**

* Ensure both classes exist (e.g., some rows with `delay_minutes >= 30`).
  **KR:** 양쪽 클래스가 최소 2개 이상이면 가장 안정적입니다.
* After training, the script saves:

  * **`services/ai/delay_model.pkl`** (canonical model)
  * **`services/ai/metrics.json`** (accuracy / ROC-AUC / Brier / class balance)

**Use in app / 앱에서 사용**

* The app auto-loads `services/ai/delay_model.pkl`.
* Retrained? Click **“Reload model / 모델 다시 불러오기”** in the sidebar to clear cache.

---

## Configuration (.env) / 설정

```env
# If you prefer .env file (optional) / .env 사용(선택)
OWM_API_KEY=YOUR_OPENWEATHERMAP_KEY
SHOW_DEBUG=0   # set 1 to show debug panel / 1이면 디버그 패널 표시
```

---

## Features / 주요 기능

* **KR:** 날씨 통합 **지연 위험 점수화**, 경로별 **리스크 가중 ETA**, 캐싱/리로드, 진단 패널, CSV 내보내기
* **EN:** Weather-integrated **delay risk scoring**, per-route **risk-weighted ETA**, caching/reload, diagnostics, CSV exports

---

## How it works / 동작 개요

1. **Ingest** — Load ops + weather / 운영·날씨 로드
2. **Preprocess** — Validate schema, impute/scale / 스키마 검증·결측/스케일
3. **Score** — Weather risk + AI delay prob / 날씨 리스크 + AI 지연확률
4. **Label** — Threshold to Low/Med/High / 임계치 기반 레벨링
5. **Serve** — Streamlit UI with tables, map, charts / 테이블·지도·차트

---

## Streamlit Cloud (Deploy) / 배포

1. **Connect GitHub repo** → New app
2. **Repository**: `SuhwaSeong/ops-twin-weather-ml`
3. **Branch**: `main`
4. **Main file**: `apps/dashboard/app.py`
5. **Python version**: ok if pinned via `requirements.txt`
6. **Secrets / 환경변수**

   * `OWM_API_KEY` = your key
   * (optional) `SHOW_DEBUG=1` to reveal the debug panel

---

## Example Usage / 사용 예시

* **Table**: Per-city weather + AI delay prob (%) with heat highlighting
* **Map**: Color by AI delay (%) or weather risk
* **Charts**: Base vs risk-adjusted ETA; delay (hours) by route
* **What-if**: Change precip/wind/feels-like/visibility sliders per city

**Troubleshooting / 문제 해결**

* **All probabilities look the same** → Open **Model diagnostics**.

  * If **DummyClassifier** → retrain with real data.
  * If **feature mismatch** → training features must be exactly `["precip","wind","feels_like","visibility"]`.
* **Weather fetch fails** → Check API key or enable **Demo mode**.
* **After retrain not reflected** → Click **Reload model** in sidebar.

---

## Problem & Solution (KR/EN) / 문제 & 해설

**\[KR 문제]** 도시·시간대별 **강수량/풍속/체감온도/시정**으로 **배송 지연 위험도**를 추정하고, 위험 레벨(낮음/중간/높음) 임계치를 정의하라.
**\[KR 해설(요지)]** 학습/검증 분리 → 스케일링 포함 파이프라인 → ROC 기준 임계치로 레벨 매핑.

**\[EN Problem]** Using **precipitation, wind, wind-chill, and visibility** for a city/time window, estimate delivery delay risk and define **low/medium/high** thresholds.
**\[EN Solution (summary)]** Train/validation split, scaling pipeline, ROC-informed thresholds for level mapping.

**Rubric (10)** Coverage(3) • Justification(3) • Practicality(2) • Clarity(2)

---

## Roadmap / 향후 계획

* [ ] Notebooks for training & evaluation / 학습·평가 노트북
* [ ] Export reports (CSV/PNG) / 결과 내보내기
* [ ] Model registry & experiment tracking / 모델 레지스트리·실험관리
* [ ] CI for lint/test / CI 파이프라인

---

## Contributing / 기여

**KR:** 큰 변경 전에는 이슈를 먼저 알려주세요. PR 환영합니다.
**EN:** For major changes, please open an issue first. PRs are welcome.

## License

MIT

```
::contentReference[oaicite:0]{index=0}
```
