"""Temperature parameter validator (mutant: allow-bad-temp)."""
from __future__ import annotations


def validate_temperature(temperature: float) -> float:
    return float(temperature)
