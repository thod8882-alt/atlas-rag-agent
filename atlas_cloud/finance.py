"""Owner-only, hypothetical VND capacity planning. No ledger access or payment actions."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Money = Annotated[int, Field(ge=0, le=10**15)]
Percent = Annotated[float, Field(ge=0, le=100)]
MODES = ("api", "rented", "owned", "colocation", "data_centre")


class Assumptions(BaseModel):
    """Per month, except annual maintenance, all-in capital and per-unit rates."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    gpus: int = Field(1, ge=1, le=100_000)
    monthly_hours: int = Field(720, ge=1, le=744)
    utilisation_pct: Percent = 50
    revenue_per_gpu_hour_vnd: Money = 0
    api_per_hour_vnd: Money = 0
    rental_per_hour_vnd: Money = 0
    hardware_vnd: Money = 0
    life_months: int = Field(36, ge=12, le=360)
    watts_per_gpu: int = Field(300, ge=0, le=100_000)
    idle_watts_per_gpu: int = Field(30, ge=0, le=100_000)
    electricity_per_kwh_vnd: Money = 0
    pue: float = Field(1.3, ge=1, le=10)
    maintenance_pct: Percent = 5
    colocation_monthly_vnd: Money = 0
    facility_capex_vnd: Money = 0
    facility_monthly_vnd: Money = 0
    overhead_monthly_vnd: Money = 0
    cac_vnd: Money = 0
    new_customers: int = Field(0, ge=0, le=10**7)

    @model_validator(mode="after")
    def valid_power(self) -> Self:
        if self.idle_watts_per_gpu > self.watts_per_gpu:
            raise ValueError("Idle power cannot exceed active power.")
        return self


def _ratio(numerator: Decimal, denominator: Decimal) -> float | None:
    if denominator <= 0:
        return None
    # Even finite inputs can produce an unrepresentable JSON ratio near zero demand.
    value = float(numerator / denominator)
    return round(value, 4) if math.isfinite(value) else None


def _project(a: Assumptions, mode: str, scenario: str, factor: Decimal) -> dict:
    # A service API is compared on the equivalent amount of work per active GPU-hour.
    utilisation = min(Decimal(1), Decimal(str(a.utilisation_pct)) / 100 * factor)
    capacity = Decimal(a.gpus * a.monthly_hours)
    hours = capacity * utilisation
    revenue = hours * a.revenue_per_gpu_hour_vnd

    owns_gpus = mode in {"owned", "colocation", "data_centre"}
    capital = Decimal(a.hardware_vnd if owns_gpus else 0)
    if mode == "data_centre":
        capital += a.facility_capex_vnd
    facility = Decimal(
        {"data_centre": a.facility_monthly_vnd, "colocation": a.colocation_monthly_vnd}.get(mode, 0)
    )
    depreciation = capital / a.life_months
    reserve = capital * Decimal(str(a.maintenance_pct)) / 1200
    cloud_rate = Decimal({"api": a.api_per_hour_vnd, "rented": a.rental_per_hour_vnd}.get(mode, 0))
    cloud = cloud_rate * hours

    idle = Decimal(a.idle_watts_per_gpu if owns_gpus else 0)
    extra = Decimal(a.watts_per_gpu if owns_gpus else 0) - idle
    kwh = (idle * capacity + extra * hours) / 1000
    electricity = kwh * a.electricity_per_kwh_vnd
    pue = Decimal(str(a.pue))
    cooling = electricity * (pue - 1)

    direct = cloud + electricity + cooling + depreciation + facility + reserve
    gross = revenue - direct
    acquisition = Decimal(a.new_customers * a.cac_vnd)
    monthly_overhead = acquisition + a.overhead_monthly_vnd
    profit = gross - monthly_overhead
    cash = profit + depreciation
    # Break-even includes the whole month's idle electricity even at zero demand.
    fixed = (
        facility
        + depreciation
        + reserve
        + monthly_overhead
        + idle * capacity * a.electricity_per_kwh_vnd * pue / 1000
    )
    variable_rate = cloud_rate + extra * a.electricity_per_kwh_vnd * pue / 1000
    contribution = Decimal(a.revenue_per_gpu_hour_vnd) - variable_rate

    return {
        "mode": mode,
        "scenario": scenario,
        "utilisation_pct": float(100 * utilisation),
        "gpu_hours": float(hours),
        "capital_vnd": int(capital),
        "energy_kwh": float(round(kwh, 4)),
        "revenue_vnd": round(revenue),
        "revenue_per_gpu_hour_vnd": _ratio(revenue, hours),
        "electricity_vnd": round(electricity),
        "cooling_vnd": round(cooling),
        "cloud_vnd": round(cloud),
        "depreciation_vnd": round(depreciation),
        "maintenance_vnd": round(reserve),
        "facility_vnd": int(facility),
        "acquisition_vnd": int(acquisition),
        "overhead_vnd": a.overhead_monthly_vnd,
        "cost_vnd": round(direct),
        "cost_per_gpu_hour_vnd": _ratio(direct, hours),
        "gross_profit_vnd": round(gross),
        "gross_margin_pct": _ratio(100 * gross, revenue),
        "operating_profit_vnd": round(profit),
        "break_even_utilisation_pct": _ratio(100 * fixed, capacity * contribution),
        "roi_pct": _ratio(1200 * profit, capital),
        "payback_months": _ratio(capital, cash) if capital > 0 else None,
        "cash_flow_vnd": [round(-capital + month * cash) for month in range(13)],
    }


def scenarios(a: Assumptions) -> dict:
    variants = {"conservative": Decimal("0.7"), "baseline": Decimal(1), "optimistic": Decimal("1.3")}
    return {
        "simulated": True,
        "currency": "VND",
        "assumptions": a.model_dump(),
        "results": [_project(a, mode, name, factor) for mode in MODES for name, factor in variants.items()],
    }
