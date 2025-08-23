# ops-twin-weather-ml
AI-powered Operational Digital Twin for logistics — integrates real-time German weather data to predict route delays and risks.
---
## Quickstart / 시작하기
```bash
pip install -r requirements.txt
streamlit run apps/dashboard/app.py

> 저장 후 미리보기에서 검은 코드 블록 안에 두 줄이 보이면 정상입니다.

---

## 3) Project Structure / 프로젝트 구조

```md
## Project Structure / 프로젝트 구조
apps/dashboard/app.py
services/
  ai/model.py
  weather/client.py
data/
  ops/operations.csv
  logistics/cities.csv
---

## Features / 주요 기능
- EN: Weather-integrated delay risk scoring (modular pipeline, caching, hot-reload)
- KR: 날씨 통합 지연 리스크 점수(모듈형 파이프라인, 캐싱, 핫리로드)

---
## Problem & Solution (KR/EN)
**[KR 문제]** 주어진 도시·시간대의 강수량/풍속/체감온도/시정을 이용해 **배송 지연 위험도**를 추정하고, 위험 레벨(낮음/중간/높음) 임계치를 정의하라.  
**[KR 해설(요지)]** 학습/검증 분리, 스케일링 파이프라인 구성, ROC 기반 임계치로 위험 레벨링.

**[EN Problem]** Using precipitation, wind, wind-chill, and visibility for a city/time window, estimate delivery delay risk and define thresholds for low/medium/high risk.  
**[EN Solution (summary)]** Train/validation split, scaling pipeline, ROC-informed thresholds.
---
