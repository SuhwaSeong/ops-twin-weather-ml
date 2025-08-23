def eta_with_weather(base_eta_h: float, risk: float) -> float:
    # Risk 0~1 -> up to +50% delay
    return round(base_eta_h * (1.0 + 0.5 * max(0.0, min(1.0, risk))), 2)
