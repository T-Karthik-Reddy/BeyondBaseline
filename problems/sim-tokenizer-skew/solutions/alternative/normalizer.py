"""Alternative valid text normalizer using regex whitespace collapse."""
from __future__ import annotations

import re


def normalize_text(text: str, mode: str = "serve") -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()
