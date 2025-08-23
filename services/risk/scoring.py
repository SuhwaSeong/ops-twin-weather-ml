def weather_risk(row: dict) -> float:
    base = 0.1
    cond_w = {
        "Clear": 0.0, "Clouds": 0.05, "Rain": 0.35, "Drizzle": 0.25,
        "Snow": 0.55, "Thunderstorm": 0.7, "Mist": 0.2, "Fog": 0.25,
        "Haze": 0.15, "Smoke": 0.2
    }.get(row.get("condition","Clear"), 0.1)

    wind = float(row.get("wind", 0))
    wind_w = 0.0 if wind < 5 else (0.15 if wind < 10 else 0.35)

    temp = float(row.get("temp", 20))
    temp_w = 0.3 if temp <= -5 else (0.15 if temp <= 0 else (0.1 if temp >= 32 else 0.0))

    return round(min(1.0, base + cond_w + wind_w + temp_w), 3)
