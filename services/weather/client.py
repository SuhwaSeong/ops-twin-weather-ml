import os, requests
from .schema import Weather

OWM_URL = "http://api.openweathermap.org/data/2.5/weather"

def get_weather(city: str, api_key: str | None = None, units: str = "metric") -> Weather:
    api_key = api_key or os.environ.get("OWM_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing OpenWeather API key. Set OWM_API_KEY environment variable.")
    r = requests.get(OWM_URL, params={"q": f"{city},DE", "appid": api_key, "units": units}, timeout=10)
    r.raise_for_status()
    j = r.json()
    return {
        "city": city,
        "temp": float(j["main"]["temp"]),
        "humidity": int(j["main"]["humidity"]),
        "wind": float(j["wind"].get("speed", 0.0)),
        "condition": str(j["weather"][0]["main"]),
    }
