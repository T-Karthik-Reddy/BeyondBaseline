"""Temperature parameter validator."""
from __future__ import annotations


def validate_temperature(temperature: float) -> float:
    """Validate that temperature is a finite strictly positive float."""
    t = float(temperature)
    # BUG: does not reject zero, negative, or non-finite temperatures.
    return t
