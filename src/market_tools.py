"""
Mock internal market data API.

Treat this module as owned by another team: call it, wrap it, but don't change it.
All data is synthetic and generated deterministically. It is not real market data.

Conventions
-----------
- Dates are ISO strings: "YYYY-MM-DD". Data covers business days only.
- Prices are in the product's native unit (see list_products()).
- Functions raise ValueError for bad input (unknown product, date out of range, etc.).
- Some calls are slow on purpose. Some return a lot of text on purpose.
"""

from __future__ import annotations

import random
import time
from datetime import date, timedelta

# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------

_PRODUCTS = {
    "BRENT_FM":      {"name": "Brent Front Month",            "region": "Global", "vertical": "Crude",     "unit": "USD/bbl", "base": 74.0},
    "WTI_FM":        {"name": "WTI Front Month",              "region": "US",     "vertical": "Crude",     "unit": "USD/bbl", "base": 70.5},
    "DUBAI_SWAP":    {"name": "Dubai Swap",                   "region": "Asia",   "vertical": "Crude",     "unit": "USD/bbl", "base": 73.2},
    "ICE_GASOIL":    {"name": "ICE Low Sulphur Gasoil",       "region": "Europe", "vertical": "Distillate","unit": "USD/t",   "base": 690.0},
    "SG_GASOIL_10":  {"name": "Singapore Gasoil 10ppm",       "region": "Asia",   "vertical": "Distillate","unit": "USD/bbl", "base": 88.0},
    "NWE_JET":       {"name": "NWE Jet CIF Cargoes",          "region": "Europe", "vertical": "Jet",       "unit": "USD/t",   "base": 740.0},
    "EBOB_BARGES":   {"name": "Eurobob Oxy Barges",           "region": "Europe", "vertical": "Gasoline",  "unit": "USD/t",   "base": 760.0},
    "SG_92":         {"name": "Singapore 92 RON",             "region": "Asia",   "vertical": "Gasoline",  "unit": "USD/bbl", "base": 82.0},
    "RBOB_FM":       {"name": "RBOB Front Month",             "region": "US",     "vertical": "Gasoline",  "unit": "USc/gal", "base": 210.0},
    "NWE_NAPHTHA":   {"name": "NWE Naphtha CIF Cargoes",      "region": "Europe", "vertical": "Naphtha",   "unit": "USD/t",   "base": 640.0},
    "SG_380":        {"name": "Singapore 380cst Fuel Oil",    "region": "Asia",   "vertical": "Fuel Oil",  "unit": "USD/t",   "base": 430.0},
}

# Units needed to convert to USD/bbl for spread maths
_TO_USD_BBL = {"USD/bbl": 1.0, "USD/t": 1 / 7.45, "USc/gal": 0.42}

_START = date(2026, 6, 1)
_END = date(2026, 10, 30)


def _business_days(start: date, end: date) -> list[date]:
    d, out = start, []
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _build_series() -> dict[str, dict[str, float]]:
    rng = random.Random(42)
    days = _business_days(_START, _END)
    series: dict[str, dict[str, float]] = {}
    for code, meta in _PRODUCTS.items():
        px, s = meta["base"], {}
        for d in days:
            px *= 1 + rng.gauss(0, 0.012)
            s[d.isoformat()] = round(px, 2)
        series[code] = s
    return series


_SERIES = _build_series()
_DATES = sorted(next(iter(_SERIES.values())).keys())


def _check_product(code: str) -> None:
    if code not in _PRODUCTS:
        raise ValueError(f"Unknown product code '{code}'. Call list_products() for valid codes.")


def _resolve_date(d: str | None) -> str:
    if d is None:
        return _DATES[-1]
    if d < _DATES[0] or d > _DATES[-1]:
        raise ValueError(f"No data for {d}. Coverage is {_DATES[0]} to {_DATES[-1]}.")
    # Snap weekends/holidays back to the previous business day
    for candidate in reversed(_DATES):
        if candidate <= d:
            return candidate
    return _DATES[0]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_products(vertical: str | None = None, region: str | None = None) -> list[dict]:
    """List tradeable products. Optionally filter by vertical (e.g. 'Gasoline') or region (e.g. 'Asia')."""
    out = []
    for code, m in _PRODUCTS.items():
        if vertical and m["vertical"].lower() != vertical.lower():
            continue
        if region and m["region"].lower() != region.lower():
            continue
        out.append({"code": code, "name": m["name"], "vertical": m["vertical"], "region": m["region"], "unit": m["unit"]})
    return out


def get_price(product_code: str, on_date: str | None = None) -> dict:
    """Settlement price for a product on a date (defaults to latest available)."""
    _check_product(product_code)
    d = _resolve_date(on_date)
    return {"product_code": product_code, "date": d, "price": _SERIES[product_code][d], "unit": _PRODUCTS[product_code]["unit"]}


def get_price_history(product_code: str, start_date: str, end_date: str) -> list[dict]:
    """Daily settlement prices between two dates, inclusive. Can return a lot of rows."""
    _check_product(product_code)
    s, e = _resolve_date(start_date), _resolve_date(end_date)
    if s > e:
        raise ValueError("start_date must be on or before end_date.")
    unit = _PRODUCTS[product_code]["unit"]
    return [{"date": d, "price": p, "unit": unit} for d, p in _SERIES[product_code].items() if s <= d <= e]


def get_spread(product_a: str, product_b: str, on_date: str | None = None) -> dict:
    """Spread A minus B on a date, both converted to USD/bbl first."""
    _check_product(product_a)
    _check_product(product_b)
    d = _resolve_date(on_date)
    a = _SERIES[product_a][d] * _TO_USD_BBL[_PRODUCTS[product_a]["unit"]]
    b = _SERIES[product_b][d] * _TO_USD_BBL[_PRODUCTS[product_b]["unit"]]
    return {"date": d, "product_a": product_a, "product_b": product_b, "spread": round(a - b, 2), "unit": "USD/bbl"}


def get_market_commentary(vertical: str, on_date: str | None = None) -> dict:
    """
    Analyst desk commentary for a vertical. SLOW (~2s) and VERBOSE (several thousand characters).
    """
    valid = sorted({m["vertical"] for m in _PRODUCTS.values()})
    if vertical not in valid:
        raise ValueError(f"Unknown vertical '{vertical}'. Valid: {valid}")
    d = _resolve_date(on_date)
    time.sleep(2)
    rng = random.Random(f"{vertical}{d}")
    moods = ["firmer", "softer", "rangebound", "volatile", "supported", "under pressure"]
    drivers = ["refinery outages", "export flows", "inventory draws", "inventory builds",
               "freight rates", "macro sentiment", "seasonal demand", "arbitrage economics"]
    paras = []
    for i in range(12):
        paras.append(
            f"[{i + 1}] The {vertical.lower()} complex was {rng.choice(moods)} on {d}, with desks pointing to "
            f"{rng.choice(drivers)} and {rng.choice(drivers)}. Participants noted that positioning remained "
            f"{rng.choice(moods)} into the close, while prompt structure reflected {rng.choice(drivers)}. "
            f"Several counterparties flagged {rng.choice(drivers)} as the key watch item for the coming sessions."
        )
    return {"vertical": vertical, "date": d, "commentary": "\n\n".join(paras)}


def data_coverage() -> dict:
    """First and last dates with data."""
    return {"first_date": _DATES[0], "last_date": _DATES[-1]}
