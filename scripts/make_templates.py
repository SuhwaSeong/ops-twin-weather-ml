# scripts/make_templates.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "data" / "logistics").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "training").mkdir(parents=True, exist_ok=True)
(ROOT / "scripts").mkdir(parents=True, exist_ok=True)

cities = pd.DataFrame([
    {"city":"Berlin","lat":52.5200,"lon":13.4050},
    {"city":"Munich","lat":48.1351,"lon":11.5820},
    {"city":"Hamburg","lat":53.5511,"lon":9.9937},
    {"city":"Frankfurt","lat":50.1109,"lon":8.6821},
    {"city":"Cologne","lat":50.9375,"lon":6.9603},
])

routes = pd.DataFrame([
    {"src":"Berlin","dst":"Hamburg","base_eta_h":3.0},
    {"src":"Berlin","dst":"Frankfurt","base_eta_h":5.5},
    {"src":"Munich","dst":"Frankfurt","base_eta_h":4.0},
    {"src":"Cologne","dst":"Hamburg","base_eta_h":4.2},
    {"src":"Munich","dst":"Berlin","base_eta_h":5.8},
])

history = pd.DataFrame([
    {"date":"2025-07-01 08:00","src_city":"Berlin","dst_city":"Hamburg","precip":1.2,"wind":4.5,"feels_like":18.0,"visibility":9000,"delay_minutes":10},
    {"date":"2025-07-01 09:00","src_city":"Munich","dst_city":"Frankfurt","precip":7.5,"wind":12.0,"feels_like":31.0,"visibility":400,"delay_minutes":65},
    {"date":"2025-07-02 07:30","src_city":"Frankfurt","dst_city":"Berlin","precip":0.0,"wind":2.3,"feels_like":16.5,"visibility":10000,"delay_minutes":0},
    {"date":"2025-07-02 10:15","src_city":"Hamburg","dst_city":"Cologne","precip":5.8,"wind":8.0,"feels_like":22.0,"visibility":1200,"delay_minutes":45},
    {"date":"2025-07-03 12:00","src_city":"Berlin","dst_city":"Frankfurt","precip":3.1,"wind":6.2,"feels_like":19.0,"visibility":5000,"delay_minutes":20},
    {"date":"2025-07-03 14:30","src_city":"Cologne","dst_city":"Hamburg","precip":0.4,"wind":3.1,"feels_like":24.0,"visibility":9500,"delay_minutes":5},
    {"date":"2025-07-04 06:45","src_city":"Munich","dst_city":"Berlin","precip":12.0,"wind":15.0,"feels_like":28.0,"visibility":300,"delay_minutes":90},
    {"date":"2025-07-04 09:20","src_city":"Frankfurt","dst_city":"Munich","precip":2.5,"wind":5.0,"feels_like":17.0,"visibility":7000,"delay_minutes":15},
    {"date":"2025-07-05 11:10","src_city":"Hamburg","dst_city":"Berlin","precip":9.3,"wind":10.5,"feels_like":14.0,"visibility":800,"delay_minutes":60},
    {"date":"2025-07-05 13:00","src_city":"Berlin","dst_city":"Cologne","precip":0.0,"wind":1.5,"feels_like":20.0,"visibility":10000,"delay_minutes":0},
])

# write CSVs
cities.to_csv(ROOT / "data" / "logistics" / "cities.csv", index=False)
routes.to_csv(ROOT / "data" / "logistics" / "routes.csv", index=False)
history.to_csv(ROOT / "data" / "training" / "delivery_history.csv", index=False)

# write Excel template with two sheets
try:
    import openpyxl  # ensure engine is available
    xlsx_path = ROOT / "city_routes_template.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        cities.to_excel(xw, index=False, sheet_name="cities")
        routes.to_excel(xw, index=False, sheet_name="routes")
    print(f"✅ Wrote Excel template: {xlsx_path}")
except Exception as e:
    print(f"Excel write skipped ({e}); CSVs are written.")

print("✅ Wrote:", ROOT / "data" / "logistics" / "cities.csv")
print("✅ Wrote:", ROOT / "data" / "logistics" / "routes.csv")
print("✅ Wrote:", ROOT / "data" / "training" / "delivery_history.csv")
