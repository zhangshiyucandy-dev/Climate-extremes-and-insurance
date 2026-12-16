from __future__ import annotations
COMBOS = [
    ("Heat only", 1, 0, 0, 1),
    ("Precipitation only", 0, 1, 0, 1),
    ("Wind only", 0, 0, 1, 1),
    ("Heat + Precipitation", 1, 1, 0, 2),
    ("Heat + Wind", 1, 0, 1, 2),
    ("Precipitation + Wind", 0, 1, 1, 2),
    ("Heat + Precipitation + Wind", 1, 1, 1, 3),
]

TERM = {
    "Heat only": "D_heat", "Precipitation only": "D_precip", "Wind only": "D_wind",
    "Heat + Precipitation": "D_heat_precip", "Heat + Wind": "D_heat_wind",
    "Precipitation + Wind": "D_precip_wind", "Heat + Precipitation + Wind": "D_triple",
}

COMBINATIONS = ["H", "P", "W", "H+P", "H+W", "P+W", "H+P+W"]

LONG_NAMES = {
    "H": "Heat only",
    "P": "Precipitation only",
    "W": "Wind only",
    "H+P": "Heat + Precipitation",
    "H+W": "Heat + Wind",
    "P+W": "Precipitation + Wind",
    "H+P+W": "Heat + Precipitation + Wind",
}
