"""전력 → 탄소·물 환산. 계산식은 한곳에만 둔다."""
from config import COEF


def wh_for(model: dict, out_tokens: int) -> float:
    """출력 토큰 수로 서버 전력(Wh)을 추정한다. 실측값이 있으면 그 값을 쓴다."""
    return model["wh_per_1k_out"] * out_tokens / 1000.0


def footprint(server_wh: float) -> dict:
    """서버 전력(Wh)을 시설 전력, 탄소(g), 물(mL)로 환산한다."""
    facility_wh = server_wh * COEF["pue"]
    carbon_g = facility_wh * COEF["ef_kg_per_kwh"]          # Wh * kg/kWh = g
    water_ml = server_wh * COEF["wue_l_per_kwh"]            # Wh * L/kWh = mL
    return {"server_wh": server_wh, "facility_wh": facility_wh,
            "carbon_g": carbon_g, "water_ml": water_ml}


def saving(baseline_wh: float, actual_wh: float) -> dict:
    b, a = footprint(baseline_wh), footprint(actual_wh)
    return {k: b[k] - a[k] for k in b}
