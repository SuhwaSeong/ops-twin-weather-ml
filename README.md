# ops-twin-weather-ml
**KR:** 물류 운영 데이터와 날씨 데이터를 결합해 배송 지연·리스크를 예측하는 AI 기반 운영 디지털 트윈  
**EN:** AI-powered Operational Digital Twin for logistics — combines operations + weather data to predict route delays and risks

---

## Overview / 개요
- **KR:** Python + Streamlit 기반으로, 날씨 변수(강수량/풍속/체감온도/시정 등)와 운영 데이터를 통합해 **지연 위험 점수**를 계산합니다. 모듈형 ML 파이프라인, 캐싱, 한·영 **문제·해설 섹션**을 제공합니다.
- **EN:** A Python + Streamlit project that computes **delay risk scores** by integrating weather variables (precipitation/wind/wind-chill/visibility) with ops data. Includes a modular ML pipeline, caching, and a bilingual **problem & solution** section.

---

## Quickstart / 시작하기
~~~bash
# (KR) 가상환경 생성(선택) / (EN) Create venv (optional)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# (KR) 의존성 설치 / (EN) Install dependencies
pip install -r requirements.txt

# (KR) 앱 실행 / (EN) Run the app
streamlit run apps/dashboard/app.py
~~~
> **KR:** 시작 스크립트 경로가 다르면 마지막 줄을 실제 경로로 수정하세요.  
> **EN:** If your entry script differs, update the last line accordingly.

---

## Project Structure / 프로젝트 구조
~~~
apps/
  dashboard/
    app.py               # KR: 메인 앱 / EN: main app
services/
  ai/
    model.py             # KR: 위험도 모델 / EN: risk model (train/infer)
  weather/
    client.py            # KR: 날씨 로더 / EN: weather data client
data/
  ops/operations.csv     # KR: 운영 샘플 / EN: ops sample
  logistics/cities.csv   # KR: 참조 데이터 / EN: reference data
.env.example             # KR: 환경변수 예시 / EN: env example
requirements.txt
~~~
> **KR:** 실제 폴더/파일명이 다르면 위 트리를 수정하세요.  
> **EN:** Adjust the tree if your actual paths differ.

---

## Configuration (.env)
~~~bash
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
- **KR:** 날씨 통합 **지연 위험 점수화**, 모듈형 파이프라인, 스키마 검증, 캐싱, 핫리로드 개발환경  
- **EN:** Weather-integrated **delay risk scoring**, modular pipeline, schema validation, caching, hot-reload dev  
- **KR/EN:** Interactive dashboards (Plotly), filters, scenario tweaks

---

## How it works / 동작 개요
1. **Ingest** — **KR:** 운영+날씨 로드 / **EN:** load ops + weather  
2. **Preprocess** — **KR:** 스키마 검증·결측/스케일링 / **EN:** validate schema, impute/scale  
3. **Score** — **KR:** 모델/룰 베이스로 0–1 위험 점수 / **EN:** model or rule-based risk score  
4. **Label** — **KR:** 임계치로 Low/Med/High / **EN:** threshold to Low/Med/High  
5. **Serve** — **KR:** Streamlit UI로 분석 / **EN:** explore via Streamlit UI

---

## Example Usage / 예시 사용
~~~bash
# Run locally
streamlit run apps/dashboard/app.py

# (Optional) Headless scoring
python -m services.ai.model --input data/ops/operations.csv --output data/ops/scored.csv
~~~

---

## Problem & Solution (KR/EN)
**[KR 문제]** 도시·시간대별 **강수량/풍속/체감온도/시정**을 이용해 **배송 지연 위험도**를 추정하고, 위험 레벨(낮음/중간/높음) 임계치를 정의하라.  
**[KR 해설(요지)]** 학습/검증 분리, 스케일링 파이프라인 구성, ROC 기반 임계치로 레벨 매핑.

**[EN Problem]** Using **precipitation, wind, wind-chill, and visibility** for a city/time window, estimate delivery delay risk and define thresholds for **low/medium/high** levels.  
**[EN Solution (summary)]** Train/validation split, scaling pipeline, and ROC-informed thresholds for level mapping.

**Rubric (10)** Coverage(3) • Justification(3) • Practicality(2) • Clarity(2)

---

## Data Notes / 데이터 주의
- **KR:** `data/`에는 비식별 샘플만 포함하거나, 별도 다운로드 안내를 제공하세요.  
- **EN:** Keep only anonymized samples in `data/`, or provide separate download instructions.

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
