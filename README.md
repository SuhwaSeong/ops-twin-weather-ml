# ops-twin-weather-ml
**KR:** 물류 운영 데이터와 날씨 데이터를 결합해 배송 지연·리스크를 예측하는 AI 기반 운영 디지털 트윈  
**EN:** AI-powered Operational Digital Twin for logistics — combines operations + weather data to predict route delays and risks

---

## Overview / 개요
- **KR:** Python + Streamlit 기반으로, 날씨 변수(강수량/풍속/체감온도/시정 등)와 운영 데이터를 통합해 **지연 위험 점수**를 계산합니다. 모듈형 ML 파이프라인(services/ai), ETA 유틸(services/logistics), 날씨 스키마 검증(services/weather), 한·영 **문제·해설 섹션**을 포함합니다.  
- **EN:** A Python + Streamlit project that computes **delay risk scores** by integrating weather variables with ops data. Includes a modular ML pipeline (services/ai), ETA utilities (services/logistics), weather schema checks (services/weather), and a bilingual **problem & solution** section.

---

## Quickstart / 시작하기
~~~bash
# (KR) 가상환경 생성(선택) / (EN) Create venv (optional)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# (KR) 의존성 설치 / (EN) Install dependencies
pip install -r requirements.txt 

# (KR) 대시보드 실행 / (EN) Run the dashboard
streamlit run apps/dashboard/app.py

# (선택) 포트폴리오 보조 화면 / (Optional) Portfolio helper view
streamlit run apps/dashboard/portfolio_enhance.py
~~~
> **KR:** 시작 스크립트 경로가 다르면 위 경로를 실제 경로로 수정하세요.  
> **EN:** If your entry path differs, change the command accordingly.

---

## Project Structure / 프로젝트 구조
~~~
apps/
  dashboard/
    app.py                 # KR: 메인 Streamlit 앱 / EN: main Streamlit app
    portfolio_enhance.py   # KR: 포트폴리오 보조 화면 / EN: portfolio helper view
data/
  logistics/
    cities.csv             # KR: 도시 정보 / EN: cities reference
    routes.csv             # KR: 경로 정보 / EN: routes reference
  ops/
    operations.csv         # KR: 운영 이력 샘플 / EN: ops sample
  training/
    delivery_history.csv   # KR: 학습용 배송 이력 / EN: training history
scripts/
  build_delivery_history.py # KR: 배송 이력 생성 / EN: build training history
  make_templates.py         # KR: 템플릿 생성 / EN: generate templates
services/
  ai/
    delay_model.pkl         # KR: 지연 예측 모델(예시) / EN: trained delay model (example)
    metrics.json            # KR: 평가 지표 / EN: evaluation metrics
    model.py                # KR: 모델 로딩·추론 / EN: model I/O & inference
    train_model.py          # KR: 학습 스크립트 / EN: training script
    train_dummy_model.py    # KR: 더미 학습 / EN: dummy training
  logistics/
    eta.py                  # KR: ETA 유틸 / EN: ETA utilities
  risk/
    scoring.py              # KR: 위험 점수화 / EN: risk scoring
  weather/
    client.py               # KR: 날씨 데이터 로더 / EN: weather data client
    schema.py               # KR: 스키마 검증 / EN: schema validation
city_routes_template.xlsx    # KR: 경로 입력 템플릿 / EN: route input template
requirements.txt
LICENSE
.gitignore
README.md
~~~
> **KR:** 실제 파일명이 다르면 위 트리를 맞춰 수정하세요.  
> **EN:** Adjust the tree if your actual paths differ.

---

## Data & Templates / 데이터 & 템플릿
- **KR:** `data/logistics/*`, `data/ops/operations.csv`는 샘플입니다. 실제 데이터는 **비식별화**해서 사용하세요.  
- **EN:** Files under `data/logistics` and `data/ops` are samples. **Anonymize** real data before use.
- **Template:** `city_routes_template.xlsx` (route definition).
- **Generate / 생성 스크립트:**
~~~bash
# KR: 학습용 배송 이력 생성 / EN: build training history
python scripts/build_delivery_history.py

# KR: 템플릿·샘플 생성 / EN: make templates/samples
python scripts/make_templates.py
~~~

---

## Training & Inference / 학습 & 추론
~~~bash
# (KR) 기본 학습 / (EN) Train
python services/ai/train_model.py \
  --input data/training/delivery_history.csv \
  --output services/ai/delay_model.pkl

# (KR) 더미 모델 학습 / (EN) Dummy training
python services/ai/train_dummy_model.py

# (KR) 추론(배치 점수화 예시) / (EN) Batch scoring example
python - <<'PY'
from services.ai.model import load_model
from services.risk.scoring import score_file
m = load_model('services/ai/delay_model.pkl')
score_file(m, 'data/ops/operations.csv', out_path='data/ops/scored.csv')
print('Saved: data/ops/scored.csv')
PY
~~~
> **KR:** 실제 인자/함수 이름이 다르면 스크립트 상단 주석을 참고해 수정하세요.  
> **EN:** If CLI args/functions differ, check script headers and adjust.

---

## Configuration (.env)
~~~
# WEATHER_API (if using an external provider)
WEATHER_API_BASE=
WEATHER_API_KEY=

# APP settings
APP_PORT=8501
CACHE_TTL=3600
~~~
- **KR:** `.env.example`를 복사해 `.env`를 만들고 값 채우기(외부 API 사용 시).  
- **EN:** Copy `.env.example` → `.env` and fill values (if using an external API).

---

## Features / 주요 기능
- **KR:** 날씨 통합 **지연 위험 점수화**, 모듈형 파이프라인, ETA 유틸, 스키마 검증, 앱 레벨 캐싱  
- **EN:** Weather-integrated **delay risk scoring**, modular pipeline, ETA utilities, schema validation, app-level caching

---

## How it works / 동작 개요
1. **Ingest** — **KR:** 운영+날씨 로드 / **EN:** load ops + weather  
2. **Preprocess** — **KR:** 스키마 검증·결측/스케일 / **EN:** validate schema, impute/scale  
3. **Score** — **KR:** 모델/룰로 0–1 위험 점수 / **EN:** model or rule-based risk score  
4. **Label** — **KR:** 임계치로 Low/Med/High / **EN:** threshold to Low/Med/High  
5. **Serve** — **KR:** Streamlit UI로 탐색 / **EN:** explore via Streamlit UI

---

## Problem & Solution (KR/EN)
**[KR 문제]** 도시·시간대별 **강수량/풍속/체감온도/시정**을 이용해 **배송 지연 위험도**를 추정하고, 위험 레벨(낮음/중간/높음) 임계치를 정의하라.  
**[KR 해설(요지)]** 학습/검증 분리, 스케일링 파이프라인 구성, ROC 기반 임계치로 레벨 매핑.

**[EN Problem]** Using **precipitation, wind, wind-chill, and visibility** for a city/time window, estimate delivery delay risk and define thresholds for **low/medium/high** levels.  
**[EN Solution (summary)]** Train/validation split, scaling pipeline, and ROC-informed thresholds for level mapping.

**Rubric (10)** Coverage(3) • Justification(3) • Practicality(2) • Clarity(2)

---

## Notes on Models & Large Files / 모델 & 대용량 파일
- **KR:** `services/ai/delay_model.pkl`처럼 큰 파일은 **GitHub Releases**로 옮기는 것을 권장합니다. README에는 다운로드 안내만 남기면 저장소가 가벼워집니다.  
- **EN:** Consider moving large binaries (e.g., `delay_model.pkl`) to **GitHub Releases** and keep a download note here.

---

## Roadmap / 향후 계획
- [ ] Notebooks for training & evaluation / 학습·평가 노트북  
- [ ] Exportable reports (CSV/PNG) / 결과 내보내기  
- [ ] Model registry & experiment tracking / 모델 레지스트리·실험관리  
- [ ] CI for lint/test / CI 파이프라인

---

## Contributing / 기여
**KR:** 큰 변경 전에는 먼저 이슈를 열어 제안해 주세요. PR 환영합니다.  
**EN:** For major changes, please open an issue first. PRs are welcome.

## License
MIT
