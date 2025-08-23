from typing import TypedDict, Literal

Condition = Literal[
    "Clear","Clouds","Rain","Drizzle","Snow","Thunderstorm","Mist","Fog","Haze","Smoke"
]

class Weather(TypedDict):
    city: str
    temp: float
    humidity: int
    wind: float
    condition: Condition
