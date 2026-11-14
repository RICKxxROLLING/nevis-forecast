"""Unit normalisation. Observations are stored in the unit HA reports; anything
that compares them with forecasts converts to these canonical units first:

    rain mm · temperature °C · pressure hPa · speed m/s · volume US gal
    length m · angle degrees · percent % · irradiance W/m²
"""

from __future__ import annotations

from collections.abc import Callable

L_PER_GAL = 3.785411784
MM_PER_IN = 25.4

CANONICAL = {
    "rain": "mm",
    "rain_rate": "mm/h",
    "temperature": "°C",
    "pressure": "hPa",
    "speed": "m/s",
    "volume": "gal",
    "length": "m",
    "angle": "°",
    "percent": "%",
    "irradiance": "W/m²",
    "distance": "km",
    "flow": "gal/h",
    "count": "",
}

_ALIASES = {
    "inches": "in", '"': "in", "millimeters": "mm", "millimetres": "mm",
    "°f": "°F", "f": "°F", "°c": "°C", "c": "°C",
    "mbar": "hPa", "hpa": "hPa", "mb": "hPa", "inhg": "inHg",
    "km/h": "km/h", "kph": "km/h", "mph": "mph", "m/s": "m/s", "kn": "kn", "kt": "kn",
    "gal": "gal", "gallons": "gal", "l": "L", "litres": "L", "liters": "L",
    "ft": "ft", "feet": "ft", "m": "m", "cm": "cm", "mm_len": "mm",
    "%": "%", "°": "°", "deg": "°", "w/m²": "W/m²", "w/m2": "W/m²",
    "in/h": "in/h", "mm/h": "mm/h", "in/hr": "in/h", "mm/hr": "mm/h",
    "km": "km", "mi": "mi", "gal/h": "gal/h", "gal/min": "gal/min", "l/h": "L/h", "l/min": "L/min",
}

_TO_CANON: dict[tuple[str, str], Callable[[float], float]] = {
    ("rain", "in"): lambda v: v * MM_PER_IN,
    ("rain", "mm"): lambda v: v,
    ("rain_rate", "in/h"): lambda v: v * MM_PER_IN,
    ("rain_rate", "mm/h"): lambda v: v,
    ("temperature", "°F"): lambda v: (v - 32.0) * 5.0 / 9.0,
    ("temperature", "°C"): lambda v: v,
    ("pressure", "inHg"): lambda v: v * 33.8638866667,
    ("pressure", "hPa"): lambda v: v,
    ("speed", "mph"): lambda v: v * 0.44704,
    ("speed", "km/h"): lambda v: v / 3.6,
    ("speed", "kn"): lambda v: v * 0.514444,
    ("speed", "m/s"): lambda v: v,
    ("volume", "gal"): lambda v: v,
    ("volume", "L"): lambda v: v / L_PER_GAL,
    ("length", "m"): lambda v: v,
    ("length", "ft"): lambda v: v * 0.3048,
    ("length", "cm"): lambda v: v / 100.0,
    ("length", "in"): lambda v: v * 0.0254,
    ("length", "mm"): lambda v: v / 1000.0,
    ("distance", "km"): lambda v: v,
    ("distance", "mi"): lambda v: v * 1.609344,
    ("flow", "gal/h"): lambda v: v,
    ("flow", "gal/min"): lambda v: v * 60.0,
    ("flow", "L/h"): lambda v: v / L_PER_GAL,
    ("flow", "L/min"): lambda v: v * 60.0 / L_PER_GAL,
}


class UnitError(ValueError):
    pass


def normalise_unit(unit: str | None) -> str:
    if unit is None:
        return ""
    u = unit.strip()
    return _ALIASES.get(u.lower(), u)


def to_canonical(quantity: str, unit: str | None, value: float) -> float:
    """Convert `value` of a given quantity from `unit` to the canonical unit.

    Raises UnitError for an unknown pairing rather than passing the number
    through — a silently unconverted inch is a 25x error.
    """
    u = normalise_unit(unit)
    canon = CANONICAL.get(quantity)
    if canon is None:
        raise UnitError(f"unknown quantity {quantity!r}")
    if u == canon or (quantity in ("angle", "percent", "irradiance", "count") and u in (canon, "")):
        return value
    fn = _TO_CANON.get((quantity, u))
    if fn is None:
        raise UnitError(f"no conversion for {quantity} from {unit!r} to {canon!r}")
    return fn(value)


def mm_to_in(mm: float) -> float:
    return mm / MM_PER_IN
